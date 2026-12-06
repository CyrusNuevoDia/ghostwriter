import { computeStylometry, readCorpusJSONL, splitCorpus } from "./corpus.ts"
import type { Turn } from "./corpus.ts"
import { evaluateCheckpointOnHoldout, rankCandidatesWithReranker } from "./pipeline.ts"
import { buildWriterMessages, formatThread } from "./prompt.ts"
import { listRunStates, readActiveModel, resolveStateDir } from "./state.ts"
import type { ActiveModel, CandidateMetrics } from "./state.ts"
import { DEFAULT_EXPORT_TTL_SECONDS, openTinkerSession, pruneCheckpoints } from "./tinker.ts"
import type { TinkerClient } from "./tinker.ts"
import type { Tokenizer } from "./tokenizer.ts"
import { voiceGate } from "./voice-gate.ts"

export type DraftCandidate = {
  text: string
  winRate?: number
  voiceGateOk: boolean
  violations: Array<string>
}

export type DraftResult = {
  winner: DraftCandidate
  candidates: Array<DraftCandidate>
  baseDraft?: string
  model: string
  mode: "fast" | "tournament"
}

export const draftReply = async (input: {
  client: TinkerClient
  active: ActiveModel
  messages: Array<Turn>
  intent?: string
  exampleContext?: string
  fast?: boolean
  compareBase?: boolean
  temperature?: number
  tokenizer?: Tokenizer
}): Promise<DraftResult> => {
  const {
    client,
    active,
    messages,
    intent,
    exampleContext,
    fast = false,
    compareBase = false,
    temperature = 0.72,
  } = input

  const promptMessages = buildWriterMessages(
    { context: exampleContext, intent, messages },
    active.systemContext,
  )
  const threadText = formatThread(messages, exampleContext, intent)

  const useTournament = !fast && Boolean(active.rerankerPath)
  const numSamples = useTournament ? 4 : 1

  const rawDrafts: Array<string> = []
  if (useTournament) {
    const samples = await client.chat({
      maxTokens: 240,
      messages: promptMessages,
      model: active.writerPath,
      n: numSamples,
      temperature: Math.max(temperature, 0.78),
    })
    rawDrafts.push(...samples.map((s) => s.trim()).filter((s) => s.length > 0))
  } else {
    // Single-shot + up to 2 voice_gate retries if the first sample trips the gate.
    for (let attempt = 0; attempt < 3; attempt++) {
      const [sample] = await client.chat({
        maxTokens: 240,
        messages: promptMessages,
        model: active.writerPath,
        temperature: attempt === 0 ? temperature : Math.min(temperature + 0.1 * attempt, 0.95),
      })
      const trimmed = (sample ?? "").trim()
      if (!trimmed) {
        continue
      }
      rawDrafts.push(trimmed)
      if (voiceGate(trimmed, threadText, active.stylometry).ok) {
        break
      }
    }
  }

  let ranked: Array<DraftCandidate> = rawDrafts.map((text) => {
    const gate = voiceGate(text, threadText, active.stylometry)
    return {
      text,
      violations: gate.violations,
      voiceGateOk: gate.ok,
    }
  })

  if (useTournament && active.rerankerPath && ranked.length > 1 && input.tokenizer) {
    const session = await openTinkerSession(client, { tags: ["voice-lm-draft"] })
    try {
      const reranker = await session.createSampler({ modelPath: active.rerankerPath })
      const tournament = await rankCandidatesWithReranker(
        reranker,
        input.tokenizer,
        threadText,
        ranked.map((c) => c.text),
      )
      const byText = new Map(ranked.map((c) => [c.text, c]))
      ranked = tournament.flatMap((entry) => {
        const base = byText.get(entry.draft)
        if (!base) {
          return []
        }
        return [
          {
            text: base.text,
            violations: base.violations,
            voiceGateOk: base.voiceGateOk,
            winRate: Math.round(entry.winRate * 1000) / 1000,
          },
        ]
      })
    } finally {
      session.close()
    }
  }

  // Prefer voice-gate passing drafts first, then reranker win rate / order.
  ranked.sort((a, b) => {
    if (a.voiceGateOk !== b.voiceGateOk) {
      return a.voiceGateOk ? -1 : 1
    }
    return (b.winRate ?? 0) - (a.winRate ?? 0)
  })

  let baseDraft: string | undefined
  if (compareBase) {
    const [base] = await client.chat({
      maxTokens: 640,
      messages: promptMessages,
      model: active.baseModel,
      temperature,
    })
    baseDraft = (base ?? "").trim()
  }

  const winner = ranked[0] ?? {
    text: "",
    violations: ["empty"],
    voiceGateOk: false,
  }

  const result: DraftResult = {
    candidates: ranked,
    mode: useTournament ? "tournament" : "fast",
    model: active.writerPath,
    winner,
  }
  if (baseDraft !== undefined) {
    result.baseDraft = baseDraft
  }
  return result
}

export type EvalReport = {
  modelPath: string
  metrics: CandidateMetrics
  baseMetrics?: CandidateMetrics
  realStylometry: ReturnType<typeof computeStylometry>
}

export const evaluateActiveModel = async (input: {
  client: TinkerClient
  tokenizer: Tokenizer
  corpusPath: string
  active: ActiveModel
  modelPath?: string
  compareBase?: boolean
  holdoutSampleCap?: number
  concurrency?: number
}): Promise<EvalReport> => {
  const examples = await readCorpusJSONL(input.corpusPath)
  const { holdout } = splitCorpus(examples, 0.12)
  const slice = holdout.slice(0, input.holdoutSampleCap ?? 40)
  const realStylometry = computeStylometry(slice.map((e) => e.reply))
  const modelPath = input.modelPath ?? input.active.writerPath
  const concurrency = input.concurrency ?? 6

  const session = await openTinkerSession(input.client, { tags: ["voice-lm-eval"] })
  try {
    const [writerSampler, rerankerSampler] = await Promise.all([
      session.createSampler({ modelPath }),
      input.active.rerankerPath
        ? session.createSampler({ modelPath: input.active.rerankerPath })
        : Promise.resolve(undefined),
    ])

    const mainEval = await evaluateCheckpointOnHoldout({
      concurrency,
      holdout: slice,
      reranker: rerankerSampler,
      sampler: writerSampler,
      stylometry: input.active.stylometry,
      systemContext: input.active.systemContext,
      tokenizer: input.tokenizer,
    })

    let baseMetrics: CandidateMetrics | undefined
    if (input.compareBase) {
      const baseSampler = await session.createSampler({ baseModel: input.active.baseModel })
      const baseEval = await evaluateCheckpointOnHoldout({
        concurrency,
        holdout: slice,
        isBaseModel: true,
        reranker: rerankerSampler,
        sampler: baseSampler,
        stylometry: input.active.stylometry,
        systemContext: input.active.systemContext,
        tokenizer: input.tokenizer,
      })
      baseMetrics = baseEval.metrics
    }

    const result: EvalReport = {
      metrics: mainEval.metrics,
      modelPath,
      realStylometry,
    }
    if (baseMetrics) {
      result.baseMetrics = baseMetrics
    }
    return result
  } finally {
    session.close()
  }
}

export const cleanupCheckpoints = async (input: {
  client: TinkerClient
  stateDir?: string
  includeActive?: boolean
  dryRun?: boolean
}): Promise<{
  kept: Array<string>
  deleted: Array<string>
  trainingRunIdsScanned: Array<string>
}> => {
  const stateDir = resolveStateDir(input.stateDir)
  const [active, runs] = await Promise.all([readActiveModel(stateDir), listRunStates(stateDir)])

  const keepSet = new Set<string>()
  if (!input.includeActive && active) {
    keepSet.add(active.writerPath)
    if (active.rerankerPath) {
      keepSet.add(active.rerankerPath)
    }
  }

  const trainingRunIds = new Set<string>()
  for (const run of runs) {
    for (const id of run.trainingRunIds) {
      trainingRunIds.add(id)
    }
  }

  const deleted: Array<string> = []
  for (const trainingRunId of trainingRunIds) {
    if (input.dryRun) {
      const checkpoints = await input.client.listCheckpoints(trainingRunId)
      for (const cp of checkpoints) {
        if (!keepSet.has(cp.tinker_path)) {
          deleted.push(cp.tinker_path)
        }
      }
    } else {
      const pruned = await pruneCheckpoints(input.client, trainingRunId, [...keepSet])
      deleted.push(...pruned)
    }
  }

  return {
    deleted,
    kept: [...keepSet],
    trainingRunIdsScanned: [...trainingRunIds],
  }
}

export const exportAdapterWeights = async (input: {
  client: TinkerClient
  statePath: string
  exportName?: string
  ttlSeconds?: number
}): Promise<{ externalPath: string; expires?: string | null; urls: Record<string, string> }> => {
  const session = await openTinkerSession(input.client, { tags: ["voice-lm-export"] })
  try {
    const model = await session.loadWeights({ optimizer: false, path: input.statePath })
    const externalPath = await model.saveExternal(
      input.exportName ?? `export-${Date.now()}`,
      input.ttlSeconds ?? DEFAULT_EXPORT_TTL_SECONDS,
    )
    const urls = await input.client.exportURLs(externalPath)
    return { expires: urls.expires, externalPath, urls: urls.urls }
  } finally {
    session.close()
  }
}
