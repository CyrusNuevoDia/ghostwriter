import { computeStylometry, readCorpusJSONL, splitCorpus } from "./corpus.ts"
import type { CorpusExample, Turn } from "./corpus.ts"
import { appendDraftLog, generateDraftId, hashDraftText, readGoldCorpus } from "./feedback.ts"
import { readRubric, runBlindAuthorshipEval } from "./judge.ts"
import type { BlindAuthorshipReport, JudgeCompleteFn } from "./judge.ts"
import { evaluateCheckpointOnHoldout, rankCandidatesWithReranker } from "./pipeline.ts"
import { buildWriterMessages, formatThread } from "./prompt.ts"
import { listRunStates, readActiveModel, resolveStateDir } from "./state.ts"
import type { ActiveModel, CandidateMetrics } from "./state.ts"
import { evaluateStylometryAuthorship } from "./stylometry-classifier.ts"
import type { StylometryClassifierReport } from "./stylometry-classifier.ts"
import { DEFAULT_EXPORT_TTL_SECONDS, openTinkerSession, pruneCheckpoints } from "./tinker.ts"
import type { TinkerClient } from "./tinker.ts"
import type { Tokenizer } from "./tokenizer.ts"
import { voiceGate } from "./voice-gate.ts"

export type DraftCandidate = {
  index: number
  hash: string
  text: string
  winRate?: number
  voiceGateOk: boolean
  violations: Array<string>
}

export type DraftResult = {
  draftId?: string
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
  n?: number
  stateDir?: string
  logDraft?: boolean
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
    n,
    stateDir,
    logDraft = true,
  } = input

  const promptMessages = buildWriterMessages(
    { context: exampleContext, intent, messages },
    active.systemContext,
  )
  const threadText = formatThread(messages, exampleContext, intent)

  const useTournament = !fast && Boolean(active.rerankerPath)
  const numSamples = n ?? (useTournament ? 4 : 1)

  const rawDrafts: Array<string> = []
  if (useTournament || numSamples > 1) {
    // Tinker's OpenAI-compatible chat/completions rejects n > 1, so fan out parallel n=1 calls.
    const sampledGroups = await Promise.all(
      Array.from({ length: numSamples }, () =>
        client.chat({
          maxTokens: 240,
          messages: promptMessages,
          model: active.writerPath,
          n: 1,
          temperature: Math.max(temperature, 0.78),
        }),
      ),
    )
    const samples = sampledGroups.flat()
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

  // Deduplicate identical candidates while preserving order.
  const uniqueDrafts = [...new Set(rawDrafts)]

  let ranked: Array<DraftCandidate> = uniqueDrafts.map((text, index) => {
    const gate = voiceGate(text, threadText, active.stylometry)
    return {
      hash: hashDraftText(text),
      index,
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
            hash: base.hash,
            index: base.index,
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

  // Reassign clean 0-based indices in final ranked order so agents can reference candidates[i].index directly.
  ranked = ranked.map((c, index) => ({ ...c, index }))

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
    hash: hashDraftText(""),
    index: 0,
    text: "",
    violations: ["empty"],
    voiceGateOk: false,
  }

  let draftId: string | undefined
  if (stateDir && logDraft && ranked.length > 0) {
    draftId = generateDraftId()
    const mode: "fast" | "tournament" = useTournament ? "tournament" : "fast"
    const logEntry: Parameters<typeof appendDraftLog>[1] = {
      candidates: ranked,
      createdAt: new Date().toISOString(),
      draftId,
      messages,
      mode,
      model: active.writerPath,
      winnerIndex: winner.index,
    }
    if (exampleContext) {
      logEntry.context = exampleContext
    }
    if (intent) {
      logEntry.intent = intent
    }
    await appendDraftLog(stateDir, logEntry)
  }

  const result: DraftResult = {
    candidates: ranked,
    mode: useTournament ? "tournament" : "fast",
    model: active.writerPath,
    winner,
  }
  if (draftId) {
    result.draftId = draftId
  }
  if (baseDraft !== undefined) {
    result.baseDraft = baseDraft
  }
  return result
}

export type EvalReport = {
  modelPath: string
  dataset: "holdout" | "gold"
  metrics: CandidateMetrics
  baseMetrics?: CandidateMetrics
  realStylometry: ReturnType<typeof computeStylometry>
  stylometryAuthorship: StylometryClassifierReport
  blindAuthorship?: BlindAuthorshipReport
}

export const evaluateActiveModel = async (input: {
  client: TinkerClient
  tokenizer: Tokenizer
  corpusPath: string
  active: ActiveModel
  stateDir?: string
  modelPath?: string
  compareBase?: boolean
  useGold?: boolean
  judgeComplete?: JudgeCompleteFn
  holdoutSampleCap?: number
  concurrency?: number
}): Promise<EvalReport> => {
  const examples = await readCorpusJSONL(input.corpusPath)
  const { holdout, train } = splitCorpus(examples, 0.12)
  let slice: Array<CorpusExample>
  let dataset: "holdout" | "gold" = "holdout"

  if (input.useGold) {
    if (!input.stateDir) {
      throw new Error("--gold requires a stateDir")
    }
    const gold = await readGoldCorpus(input.stateDir)
    if (gold.length === 0) {
      throw new Error(
        `No gold examples in ${input.stateDir}/gold.jsonl yet. Record edited drafts with \`ghost feedback\` or \`ghost feedback reconcile\` first.`,
      )
    }
    slice = gold.slice(0, input.holdoutSampleCap ?? 40)
    dataset = "gold"
  } else {
    slice = holdout.slice(0, input.holdoutSampleCap ?? 40)
  }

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

    const stylometryAuthorship = evaluateStylometryAuthorship(
      mainEval.samples.map((s) => s.reply),
      mainEval.samples.map((s) => s.draft),
    )

    let blindAuthorship: BlindAuthorshipReport | undefined
    if (input.judgeComplete && mainEval.samples.length > 0) {
      const rubric = input.stateDir ? await readRubric(input.stateDir) : undefined
      const byId = new Map(slice.map((ex) => [ex.id, ex]))
      const blindItems = mainEval.samples.map((sample) => {
        const ex = byId.get(sample.id)
        return {
          aiDraft: sample.draft,
          id: sample.id,
          realReply: sample.reply,
          threadText: ex ? formatThread(ex.messages, ex.context, ex.intent) : "",
        }
      })
      blindAuthorship = await runBlindAuthorshipEval({
        complete: input.judgeComplete,
        concurrency: Math.min(concurrency, 4),
        items: blindItems,
        referenceSamples: train.slice(-8).map((ex) => ex.reply),
        rubric,
      })
      mainEval.metrics.blindDistinguishability = blindAuthorship.distinguishability
    }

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
      dataset,
      metrics: mainEval.metrics,
      modelPath,
      realStylometry,
      stylometryAuthorship,
    }
    if (baseMetrics) {
      result.baseMetrics = baseMetrics
    }
    if (blindAuthorship) {
      result.blindAuthorship = blindAuthorship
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
