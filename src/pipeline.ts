import { computeStylometry, hashCorpus, readCorpusJSONL, splitCorpus } from "./corpus.ts"
import type { CorpusExample, StylometryProfile } from "./corpus.ts"
import { computeLNDPOBatch, DEFAULT_DPO_CONFIG, linearDecayLR } from "./dpo.ts"
import type { DPOPairLogprobs } from "./dpo.ts"
import { readStoredDPOPairs } from "./feedback.ts"
import {
  buildCasualNegativeMessages,
  buildIntentExtractorMessages,
  buildLogicGateMessages,
  buildRerankerMessages,
  buildWriterMessages,
  formatThread,
  parseLogicGateVerdict,
  parseRerankerChoice,
} from "./prompt.ts"
import {
  createInitialRunState,
  generateRunId,
  loadRunArtifact,
  loadRunState,
  markStageDone,
  readActiveModel,
  recordCheckpoint,
  resolveStateDir,
  saveRunArtifact,
  saveRunState,
  writeActiveModel,
} from "./state.ts"
import type { CandidateMetrics, RunState } from "./state.ts"
import {
  baseModelForTier,
  datumFrom,
  DEFAULT_INTERMEDIATE_TTL_SECONDS,
  openTinkerSession,
  parseTinkerPath,
  pruneCheckpoints,
} from "./tinker.ts"
import type {
  AwaitFutureOptions,
  Datum,
  LoraConfig,
  SamplerHandle,
  TinkerClient,
  TinkerTier,
  TrainingHandle,
} from "./tinker.ts"
import { cleanDecodedReply } from "./tokenizer.ts"
import type { Tokenizer } from "./tokenizer.ts"
import { evaluateStylometryAuthorship } from "./stylometry-classifier.ts"
import { echoCheck, voiceGate } from "./voice-gate.ts"

const DEFAULT_LORA: LoraConfig = {
  rank: 32,
  train_attn: true,
  train_mlp: true,
  train_unembed: true,
}

const MAX_SEQUENCE_TOKENS = 2048
// Base Inkling emits a thinking block even at reasoning_effort 0, so always sample >= 640 tokens.
const BASE_MODEL_MAX_TOKENS = 640
const FINE_TUNED_MAX_TOKENS = 240
const MIN_FULL_RECIPE_EXAMPLES = 24

export type TrainRecipe = "full" | "fast"

export type Logger = (message: string) => void

export type TrainPipelineOptions = {
  client: TinkerClient
  tokenizer: Tokenizer
  corpusPath: string
  stateDir?: string
  tier?: TinkerTier
  recipe?: TrainRecipe
  systemContext?: string
  resumeRunId?: string
  keepReranker?: boolean
  keepPrevious?: boolean
  maxExamples?: number
  sftEpochs?: number
  rerankerEpochs?: number
  batchSize?: number
  restSamplesPerExample?: number
  restMaxExamples?: number
  negativesMaxExamples?: number
  holdoutSampleCap?: number
  concurrency?: number
  signal?: AbortSignal
  log?: Logger
  awaitOptions?: AwaitFutureOptions
}

export type TrainPipelineResult = {
  run: RunState
  promotedWriterPath: string
  promotedRerankerPath?: string
  prunedCheckpoints: Array<string>
  deletedPreviousCheckpoints: Array<string>
}

type SplitArtifact = {
  train: Array<CorpusExample>
  holdout: Array<CorpusExample>
}

type NegativeRecord = {
  exampleId: string
  threadText: string
  humanReply: string
  aiReply: string
  source: "v1" | "base"
}

type DPOPairRecord = {
  exampleId: string
  messages: CorpusExample["messages"]
  context?: string
  intent?: string
  chosen: string
  rejected: string
}

type ReSTArtifact = {
  winners: Array<CorpusExample>
  dpoPairs: Array<DPOPairRecord>
}

// Deterministic Fisher-Yates shuffle for reproducible batches across resumes.
const seededShuffle = <T>(items: Array<T>, seed: number): Array<T> => {
  const copy = [...items]
  let s = seed >>> 0
  for (let i = copy.length - 1; i > 0; i--) {
    s = (Math.imul(s, 1_664_525) + 1_013_904_223) >>> 0
    const j = s % (i + 1)
    const tmp = copy[i]
    const swap = copy[j]
    if (tmp !== undefined && swap !== undefined) {
      copy[i] = swap
      copy[j] = tmp
    }
  }
  return copy
}

export const mapConcurrent = async <T, R>(
  items: Array<T>,
  concurrency: number,
  fn: (item: T, index: number) => Promise<R>,
): Promise<Array<R>> => {
  const results = Array.from<R>({ length: items.length })
  let nextIndex = 0
  const workerCount = Math.max(1, Math.min(concurrency, items.length))

  const workers = Array.from({ length: workerCount }, async () => {
    while (nextIndex < items.length) {
      const idx = nextIndex++
      const item = items[idx]
      if (item !== undefined) {
        results[idx] = await fn(item, idx)
      }
    }
  })

  await Promise.all(workers)
  return results
}

const makeSFTDatum = (
  tokenizer: Tokenizer,
  messages: Array<{ role: "system" | "user" | "assistant"; content: string }>,
  reply: string,
): Datum | null => {
  const encoded = tokenizer.trainExample(messages, reply)
  if (encoded.tokens.length < 2 || encoded.tokens.length > MAX_SEQUENCE_TOKENS) {
    return null
  }
  const weights = encoded.tokens.map((_, i) => (i < encoded.promptLen ? 0 : 1))
  return datumFrom(encoded.tokens, weights)
}

const trainSFTEpochs = async (input: {
  model: TrainingHandle
  datums: Array<Datum>
  epochs: number
  batchSize: number
  peakLR: number
  minLRRatio?: number
  seed: number
  label: string
  log: Logger
  signal?: AbortSignal
}): Promise<{ finalLoss: number; steps: number }> => {
  const { model, datums, epochs, peakLR, minLRRatio = 0.25, seed, label, log, signal } = input
  if (datums.length === 0) {
    throw new Error(`${label}: no valid training datums after tokenization`)
  }

  const effectiveBatch = Math.max(1, Math.min(input.batchSize, datums.length))
  const stepsPerEpoch = Math.ceil(datums.length / effectiveBatch)
  const totalSteps = Math.max(1, stepsPerEpoch * epochs)
  let globalStep = 0
  let lastLoss = 0

  for (let epoch = 0; epoch < epochs; epoch++) {
    const shuffled = seededShuffle(datums, seed + epoch * 97)
    let epochLossSum = 0
    let epochWeightSum = 0
    let epochBatches = 0

    for (let start = 0; start < shuffled.length; start += effectiveBatch) {
      signal?.throwIfAborted()
      const batch = shuffled.slice(start, start + effectiveBatch)
      const lr = linearDecayLR(globalStep, totalSteps, peakLR, minLRRatio)

      const fb = await model.forwardBackward(batch)
      await model.optimStep({ beta1: 0.9, beta2: 0.95, eps: 1e-12, learning_rate: lr })

      const batchWeights = batch.reduce(
        (sum, d) => sum + d.loss_fn_inputs.weights.data.reduce((a, b) => a + b, 0),
        0,
      )
      const rawLoss = fb.metrics["loss:sum"] ?? fb.metrics["loss"] ?? 0
      const stepNLL = batchWeights > 0 ? rawLoss / batchWeights : rawLoss
      lastLoss = stepNLL
      epochLossSum += rawLoss
      epochWeightSum += batchWeights
      epochBatches++
      globalStep++

      if (epochBatches % 5 === 0 && epochBatches < stepsPerEpoch) {
        log(
          `[${label}] epoch ${epoch + 1}/${epochs} step ${epochBatches}/${stepsPerEpoch} (nll/tok ${stepNLL.toFixed(3)})`,
        )
      }
    }

    const avgNLL =
      epochWeightSum > 0
        ? epochLossSum / epochWeightSum
        : epochBatches > 0
          ? epochLossSum / epochBatches
          : 0
    log(
      `[${label}] epoch ${epoch + 1}/${epochs} complete (${epochBatches} steps, avg nll/tok ${avgNLL.toFixed(3)})`,
    )
  }

  return { finalLoss: lastLoss, steps: globalStep }
}

const sampleReplyText = async (
  sampler: SamplerHandle,
  tokenizer: Tokenizer,
  messages: Array<{ role: "system" | "user" | "assistant"; content: string }>,
  params: { maxTokens: number; temperature: number; numSamples?: number },
): Promise<Array<string>> => {
  const prompt = tokenizer.promptTokens(messages)
  const sampled = await sampler.sample({
    numSamples: params.numSamples ?? 1,
    params: {
      max_tokens: params.maxTokens,
      stop: [tokenizer.endMessageToken],
      temperature: params.temperature,
    },
    prompt,
  })
  return sampled.sequences.map((seq) => cleanDecodedReply(tokenizer.decode(seq.tokens)))
}

export const comparePairwiseSwapDebiased = async (
  reranker: SamplerHandle,
  tokenizer: Tokenizer,
  threadText: string,
  candidateA: string,
  candidateB: string,
): Promise<{ scoreA: number; consistent: boolean }> => {
  const [forwardRaw, reverseRaw] = await Promise.all([
    sampleReplyText(
      reranker,
      tokenizer,
      buildRerankerMessages(threadText, candidateA, candidateB),
      {
        maxTokens: 8,
        temperature: 0,
      },
    ),
    sampleReplyText(
      reranker,
      tokenizer,
      buildRerankerMessages(threadText, candidateB, candidateA),
      {
        maxTokens: 8,
        temperature: 0,
      },
    ),
  ])

  const forward = parseRerankerChoice(forwardRaw[0] ?? "")
  const reverse = parseRerankerChoice(reverseRaw[0] ?? "")

  if (forward === "A" && reverse === "B") {
    return { consistent: true, scoreA: 1 }
  }
  if (forward === "B" && reverse === "A") {
    return { consistent: true, scoreA: 0 }
  }
  return { consistent: false, scoreA: 0.5 }
}

export const rankCandidatesWithReranker = async (
  reranker: SamplerHandle,
  tokenizer: Tokenizer,
  threadText: string,
  candidates: Array<string>,
): Promise<Array<{ draft: string; winRate: number }>> => {
  if (candidates.length <= 1) {
    return candidates.map((draft) => ({ draft, winRate: 1 }))
  }

  const wins = Array.from({ length: candidates.length }, () => 0)
  const matches = Array.from({ length: candidates.length }, () => 0)
  const pairs: Array<[number, number]> = []

  for (let i = 0; i < candidates.length; i++) {
    for (let j = i + 1; j < candidates.length; j++) {
      pairs.push([i, j])
    }
  }

  await Promise.all(
    pairs.map(async ([i, j]) => {
      const candA = candidates[i]
      const candB = candidates[j]
      if (candA === undefined || candB === undefined) {
        return
      }
      const outcome = await comparePairwiseSwapDebiased(
        reranker,
        tokenizer,
        threadText,
        candA,
        candB,
      )
      wins[i] = (wins[i] ?? 0) + outcome.scoreA
      wins[j] = (wins[j] ?? 0) + (1 - outcome.scoreA)
      matches[i] = (matches[i] ?? 0) + 1
      matches[j] = (matches[j] ?? 0) + 1
    }),
  )

  return candidates
    .map((draft, i) => {
      const m = matches[i] ?? 0
      const w = wins[i] ?? 0
      return {
        draft,
        winRate: m > 0 ? w / m : 0.5,
      }
    })
    .toSorted((a, b) => b.winRate - a.winRate)
}

const round4 = (n: number): number => Math.round(n * 10_000) / 10_000

export const evaluateCheckpointOnHoldout = async (input: {
  sampler: SamplerHandle
  tokenizer: Tokenizer
  holdout: Array<CorpusExample>
  stylometry: StylometryProfile
  systemContext?: string
  reranker?: SamplerHandle
  concurrency: number
  isBaseModel?: boolean
}): Promise<{
  metrics: CandidateMetrics
  samples: Array<{ id: string; reply: string; draft: string }>
}> => {
  const { sampler, tokenizer, holdout, stylometry, systemContext, reranker, concurrency } = input
  if (holdout.length === 0) {
    return {
      metrics: {
        avgChars: 0,
        meanNLL: 0,
        multilineRate: 0,
        sampleCount: 0,
        voiceGatePassRate: 1,
      },
      samples: [],
    }
  }

  const maxTokens = input.isBaseModel ? BASE_MODEL_MAX_TOKENS : FINE_TUNED_MAX_TOKENS

  const rows = await mapConcurrent(holdout, concurrency, async (example) => {
    const messages = buildWriterMessages(example, systemContext)
    const encoded = tokenizer.trainExample(messages, example.reply)
    const threadText = formatThread(example.messages, example.context)

    const [scored, drafts] = await Promise.all([
      sampler.sample({
        params: { max_tokens: 1, temperature: 1 },
        prompt: encoded.tokens,
        promptLogprobs: true,
      }),
      sampleReplyText(sampler, tokenizer, messages, { maxTokens, temperature: 0.72 }),
    ])

    const promptLPs = scored.prompt_logprobs ?? []
    const replyLPs = promptLPs
      .slice(encoded.promptLen)
      .filter((lp): lp is number => typeof lp === "number")
    const nllSum = -replyLPs.reduce((sum, lp) => sum + lp, 0)
    const draft = drafts[0] ?? ""
    const gate = voiceGate(draft, threadText, stylometry)

    let rerankerScore: number | undefined
    if (reranker && draft.length > 0) {
      const cmp = await comparePairwiseSwapDebiased(
        reranker,
        tokenizer,
        threadText,
        draft,
        example.reply,
      )
      rerankerScore = cmp.scoreA
    }

    return {
      draft,
      gateOk: gate.ok,
      id: example.id,
      nllSum,
      reply: example.reply,
      rerankerScore,
      tokenCount: replyLPs.length,
    }
  })

  const totalNLL = rows.reduce((sum, r) => sum + r.nllSum, 0)
  const totalTokens = rows.reduce((sum, r) => sum + r.tokenCount, 0)
  const draftStylometry = computeStylometry(rows.map((r) => r.draft))
  const voiceGatePassRate = rows.filter((r) => r.gateOk).length / rows.length
  const rerankerScores = rows
    .map((r) => r.rerankerScore)
    .filter((s): s is number => typeof s === "number")

  const stylometryReport = evaluateStylometryAuthorship(
    rows.map((r) => r.reply),
    rows.map((r) => r.draft),
  )

  const metrics: CandidateMetrics = {
    avgChars: draftStylometry.avgChars,
    meanNLL: totalTokens > 0 ? round4(totalNLL / totalTokens) : 0,
    multilineRate: draftStylometry.multilineRate,
    sampleCount: rows.length,
    voiceGatePassRate: round4(voiceGatePassRate),
  }
  if (stylometryReport.folds > 0) {
    metrics.stylometryAUC = stylometryReport.rocAUC
  }
  if (rerankerScores.length > 0) {
    metrics.rerankerWinRate = round4(
      rerankerScores.reduce((sum, s) => sum + s, 0) / rerankerScores.length,
    )
  }

  return {
    metrics,
    samples: rows.map((r) => ({ draft: r.draft, id: r.id, reply: r.reply })),
  }
}

export const selectGatekeeperWinner = (
  candidates: Partial<Record<"v1" | "v2" | "v3", CandidateMetrics>>,
  realStylometry: StylometryProfile,
): "v1" | "v2" | "v3" => {
  const available = (["v1", "v2", "v3"] as const).filter((k) => candidates[k] !== undefined)
  if (available.length === 0) {
    throw new Error("Gatekeeper requires at least one evaluated candidate")
  }

  const firstAvailable = available[0]
  if (!firstAvailable) {
    throw new Error("Gatekeeper requires at least one evaluated candidate")
  }
  let best: "v1" | "v2" | "v3" = firstAvailable
  const realAvg = Math.max(realStylometry.avgChars, 40)

  const prefers = (challenger: CandidateMetrics, incumbent: CandidateMetrics): boolean => {
    // Reject verbosity blowups (classic DPO failure mode).
    const maxAllowedChars = Math.max(incumbent.avgChars * 1.15, realAvg * 1.35, 160)
    if (challenger.avgChars > maxAllowedChars) {
      return false
    }
    if (challenger.voiceGatePassRate + 0.03 < incumbent.voiceGatePassRate) {
      return false
    }
    if (
      challenger.stylometryAUC !== undefined &&
      incumbent.stylometryAUC !== undefined &&
      challenger.stylometryAUC > incumbent.stylometryAUC + 0.05
    ) {
      return false
    }
    if (
      challenger.blindDistinguishability !== undefined &&
      incumbent.blindDistinguishability !== undefined
    ) {
      return challenger.blindDistinguishability <= incumbent.blindDistinguishability + 0.01
    }
    if (challenger.rerankerWinRate !== undefined && incumbent.rerankerWinRate !== undefined) {
      return challenger.rerankerWinRate >= incumbent.rerankerWinRate - 0.01
    }
    return challenger.meanNLL <= incumbent.meanNLL + 0.1
  }

  for (const next of available.slice(1)) {
    const challenger = candidates[next]
    const incumbent = candidates[best]
    if (challenger && incumbent && prefers(challenger, incumbent)) {
      best = next
    }
  }

  return best
}

const recordSavedPath = (state: RunState, stage: string, path: string): void => {
  const parsed = parseTinkerPath(path)
  recordCheckpoint(state, {
    kind: parsed.kind,
    path,
    stage,
    trainingRunId: parsed.trainingRunId,
  })
}

export const runTrainingPipeline = async (
  options: TrainPipelineOptions,
): Promise<TrainPipelineResult> => {
  const {
    client,
    tokenizer,
    corpusPath,
    tier = "free",
    recipe = "full",
    systemContext,
    keepReranker = true,
    keepPrevious = false,
    sftEpochs = 3,
    rerankerEpochs = 2,
    batchSize = 16,
    restSamplesPerExample = 6,
    restMaxExamples = 240,
    negativesMaxExamples = 320,
    holdoutSampleCap = 40,
    concurrency = 6,
    signal,
    log = () => {},
    awaitOptions,
  } = options

  const stateDir = resolveStateDir(options.stateDir)
  const baseModel = baseModelForTier(tier)
  let run: RunState
  let split: SplitArtifact

  // Stage 0: Prepare or resume run state.
  if (options.resumeRunId) {
    run = await loadRunState(stateDir, options.resumeRunId)
    run.status = "running"
    run.error = undefined
    await saveRunState(stateDir, run)
    split = await loadRunArtifact<SplitArtifact>(stateDir, run.runId, "split.json")
    log(
      `[resume] Loaded ${run.runId} (completed stages: ${run.completedStages.join(", ") || "none"})`,
    )
  } else {
    const allExamples = await readCorpusJSONL(corpusPath)
    const trimmed =
      options.maxExamples && options.maxExamples > 0
        ? allExamples.slice(-options.maxExamples)
        : allExamples

    if (trimmed.length < 4) {
      throw new Error(`Need at least 4 examples to train, found ${trimmed.length}`)
    }

    split = splitCorpus(trimmed, 0.12)
    const stylometry = computeStylometry(split.train.map((e) => e.reply))
    const runId = generateRunId()

    run = createInitialRunState({
      baseModel,
      corpusHash: hashCorpus(trimmed),
      corpusPath,
      holdoutCount: split.holdout.length,
      recipe,
      runId,
      stylometry,
      systemContext,
      tier,
      trainCount: split.train.length,
    })

    await saveRunArtifact(stateDir, run.runId, "split.json", split)
    markStageDone(run, "prepare")
    await saveRunState(stateDir, run)
    log(
      `[prepare] ${run.runId}: ${split.train.length} train / ${split.holdout.length} holdout (avg ${stylometry.avgChars} chars, cap ${stylometry.maxCharsCap})`,
    )
  }

  const effectiveContext = run.systemContext
  const runFullStages = run.recipe === "full" && split.train.length >= MIN_FULL_RECIPE_EXAMPLES
  if (run.recipe === "full" && !runFullStages) {
    log(
      `[prepare] Only ${split.train.length} training examples (< ${MIN_FULL_RECIPE_EXAMPLES}); running SFT-only to avoid overfitting ReST/DPO.`,
    )
  }

  const pendingLogAt = { lastWallMs: 0 }
  const session = await openTinkerSession(client, {
    defaultAwaitOptions: {
      ...awaitOptions,
      onPending: ({ queueState, elapsedMs }) => {
        const now = Date.now()
        if (elapsedMs >= 15_000 && now - pendingLogAt.lastWallMs >= 15_000) {
          pendingLogAt.lastWallMs = now
          log(
            `[tinker] Waiting in queue (${queueState || "queued"}, ${Math.round(elapsedMs / 1000)}s elapsed)...`,
          )
        }
      },
      signal,
    },
    onHeartbeatError: (error) => {
      log(`[tinker] heartbeat warning: ${String(error)}`)
    },
    tags: ["voice-lm", run.runId],
  })

  try {
    // Stage 0.5: Reverse-generate style-neutral rough intents for examples that lack one.
    if (!run.completedStages.includes("extract_intents")) {
      const missingCount =
        split.train.filter((e) => !e.intent).length + split.holdout.filter((e) => !e.intent).length

      if (missingCount > 0) {
        log(
          `[intents] Extracting style-neutral rough intents for ${missingCount} example(s) via base model...`,
        )
        const baseSampler = await session.createSampler({ baseModel: run.baseModel })

        const fillIntents = (items: Array<CorpusExample>) =>
          mapConcurrent(items, concurrency, async (ex) => {
            if (ex.intent) {
              return ex
            }
            const raw = await sampleReplyText(
              baseSampler,
              tokenizer,
              buildIntentExtractorMessages(ex.messages, ex.reply, ex.context),
              { maxTokens: BASE_MODEL_MAX_TOKENS, temperature: 0.2 },
            )
            const intent = (raw[0] ?? "").replaceAll(/^["']|["']$/g, "").trim()
            return intent.length > 0 ? { ...ex, intent } : ex
          })

        split = {
          holdout: await fillIntents(split.holdout),
          train: await fillIntents(split.train),
        }
        await saveRunArtifact(stateDir, run.runId, "split.json", split)
        log(
          `[intents] Populated intents (${split.train.filter((e) => e.intent).length}/${split.train.length} train, ${split.holdout.filter((e) => e.intent).length}/${split.holdout.length} holdout).`,
        )
      }

      markStageDone(run, "extract_intents")
      await saveRunState(stateDir, run)
    }

    // Stage 1: v1 SFT
    if (!run.completedStages.includes("v1_sft")) {
      log(`[v1_sft] Starting rank-32 LoRA SFT on ${run.baseModel}...`)
      const v1Datums = split.train
        .map((ex) => makeSFTDatum(tokenizer, buildWriterMessages(ex, effectiveContext), ex.reply))
        .filter((d): d is Datum => d !== null)

      const model = await session.createModel({ baseModel: run.baseModel, lora: DEFAULT_LORA })
      await trainSFTEpochs({
        batchSize,
        datums: v1Datums,
        epochs: sftEpochs,
        label: "v1_sft",
        log,
        model,
        peakLR: 9e-5,
        seed: 101,
        signal,
      })

      const v1Path = await model.saveForSampler(
        `${run.runId}-v1-sampler`,
        DEFAULT_INTERMEDIATE_TTL_SECONDS,
      )
      run.v1SamplerPath = v1Path
      recordSavedPath(run, "v1_sft", v1Path)
      markStageDone(run, "v1_sft")
      await saveRunState(stateDir, run)
      log(`[v1_sft] Saved ${v1Path}`)
    }

    // Stage 2: Negatives + per-user pairwise reranker
    if (runFullStages && !run.completedStages.includes("negatives_and_reranker")) {
      log(`[reranker] Mining matched-context AI negatives (v1 + casual base model)...`)
      const negPool = seededShuffle(split.train, 202).slice(
        0,
        Math.min(split.train.length, negativesMaxExamples),
      )

      const v1PathForNegs = run.v1SamplerPath
      if (!v1PathForNegs) {
        throw new Error("Missing v1SamplerPath before negatives_and_reranker stage")
      }
      const [v1Sampler, baseSampler] = await Promise.all([
        session.createSampler({ modelPath: v1PathForNegs }),
        session.createSampler({ baseModel: run.baseModel }),
      ])

      const minedLists = await mapConcurrent(negPool, concurrency, async (ex) => {
        const threadText = formatThread(ex.messages, ex.context)
        const [v1Drafts, baseDrafts] = await Promise.all([
          sampleReplyText(v1Sampler, tokenizer, buildWriterMessages(ex, effectiveContext), {
            maxTokens: FINE_TUNED_MAX_TOKENS,
            temperature: 0.85,
          }),
          sampleReplyText(baseSampler, tokenizer, buildCasualNegativeMessages(ex), {
            maxTokens: BASE_MODEL_MAX_TOKENS,
            temperature: 0.85,
          }),
        ])

        const records: Array<NegativeRecord> = []
        for (const [source, draft] of [
          ["v1", v1Drafts[0] ?? ""],
          ["base", baseDrafts[0] ?? ""],
        ] as const) {
          if (draft.length > 0 && draft.trim().toLowerCase() !== ex.reply.trim().toLowerCase()) {
            records.push({
              aiReply: draft,
              exampleId: ex.id,
              humanReply: ex.reply,
              source,
              threadText,
            })
          }
        }
        return records
      })

      const negatives = minedLists.flat()
      await saveRunArtifact(stateDir, run.runId, "negatives.json", negatives)

      if (negatives.length >= 16) {
        const shuffledNegs = seededShuffle(negatives, 303)
        const valSize = Math.max(4, Math.min(30, Math.round(shuffledNegs.length * 0.12)))
        const valNegs = shuffledNegs.slice(0, valSize)
        const trainNegs = shuffledNegs.slice(valSize)

        const rerankerDatums: Array<Datum> = []
        for (const neg of trainNegs) {
          const dA = makeSFTDatum(
            tokenizer,
            buildRerankerMessages(neg.threadText, neg.humanReply, neg.aiReply),
            "A",
          )
          const dB = makeSFTDatum(
            tokenizer,
            buildRerankerMessages(neg.threadText, neg.aiReply, neg.humanReply),
            "B",
          )
          if (dA) {
            rerankerDatums.push(dA)
          }
          if (dB) {
            rerankerDatums.push(dB)
          }
        }

        const rerankerModel = await session.createModel({
          baseModel: run.baseModel,
          lora: DEFAULT_LORA,
        })
        await trainSFTEpochs({
          batchSize: Math.max(batchSize, 32),
          datums: rerankerDatums,
          epochs: rerankerEpochs,
          label: "reranker",
          log,
          model: rerankerModel,
          peakLR: 9e-5,
          seed: 404,
          signal,
        })

        const rerankerPath = await rerankerModel.saveForSampler(
          `${run.runId}-reranker`,
          DEFAULT_INTERMEDIATE_TTL_SECONDS,
        )
        run.rerankerSamplerPath = rerankerPath
        recordSavedPath(run, "negatives_and_reranker", rerankerPath)

        // Validate reranker accuracy + swap consistency on internal train-val slice.
        const rerankerSampler = await session.createSampler({ modelPath: rerankerPath })
        const checks = await mapConcurrent(valNegs, concurrency, (neg) =>
          comparePairwiseSwapDebiased(
            rerankerSampler,
            tokenizer,
            neg.threadText,
            neg.humanReply,
            neg.aiReply,
          ),
        )

        const consistency = checks.filter((c) => c.consistent).length / checks.length
        const accuracy = checks.reduce((sum, c) => sum + c.scoreA, 0) / checks.length
        const accepted = consistency >= 0.8 && accuracy >= 0.65

        run.rerankerSwapConsistency = Math.round(consistency * 1000) / 1000
        run.rerankerAccuracy = Math.round(accuracy * 1000) / 1000
        run.rerankerAccepted = accepted
        log(
          `[reranker] Saved ${rerankerPath} (acc=${(accuracy * 100).toFixed(1)}%, swap=${(consistency * 100).toFixed(1)}%, accepted=${accepted})`,
        )
      } else {
        run.rerankerAccepted = false
        log(`[reranker] Only ${negatives.length} negatives mined; skipping reranker training.`)
      }

      markStageDone(run, "negatives_and_reranker")
      await saveRunState(stateDir, run)
    }

    // Stage 3: ReST mining + logic gate + DPO pair harvesting + v2 joint SFT
    if (runFullStages && !run.completedStages.includes("rest_and_v2_sft")) {
      log(`[rest_v2] Mining ReST candidates and length-matched DPO pairs...`)
      const restPool = seededShuffle(split.train, 505).slice(
        0,
        Math.min(split.train.length, restMaxExamples),
      )

      const v1PathForRest = run.v1SamplerPath
      if (!v1PathForRest) {
        throw new Error("Missing v1SamplerPath before rest_and_v2_sft stage")
      }
      const [v1Sampler, baseSampler, rerankerSampler] = await Promise.all([
        session.createSampler({ modelPath: v1PathForRest }),
        session.createSampler({ baseModel: run.baseModel }),
        run.rerankerAccepted && run.rerankerSamplerPath
          ? session.createSampler({ modelPath: run.rerankerSamplerPath })
          : Promise.resolve(undefined),
      ])

      const mined = await mapConcurrent(restPool, concurrency, async (ex) => {
        const threadText = formatThread(ex.messages, ex.context)
        const drafts = await sampleReplyText(
          v1Sampler,
          tokenizer,
          buildWriterMessages(ex, effectiveContext),
          {
            maxTokens: FINE_TUNED_MAX_TOKENS,
            numSamples: restSamplesPerExample,
            temperature: 0.82,
          },
        )

        const uniqueDrafts = [...new Set(drafts.map((d) => d.trim()).filter((d) => d.length > 0))]
        const passed: Array<string> = []
        const failed: Array<string> = []

        for (const draft of uniqueDrafts) {
          const gate = voiceGate(draft, threadText, run.stylometry)
          const nonEcho = echoCheck(threadText, draft)
          if (gate.ok && nonEcho) {
            passed.push(draft)
          } else {
            failed.push(draft)
          }
        }

        const rankedPassed =
          rerankerSampler && passed.length > 1
            ? (
                await rankCandidatesWithReranker(
                  rerankerSampler,
                  tokenizer,
                  threadText,
                  passed.slice(0, 4),
                )
              ).map((r) => r.draft)
            : passed.toSorted(
                (a, b) =>
                  Math.abs(a.length - run.stylometry.medianChars) -
                  Math.abs(b.length - run.stylometry.medianChars),
              )

        let winner: CorpusExample | null = null
        for (const candidate of rankedPassed.slice(0, 2)) {
          const verdictRaw = await sampleReplyText(
            baseSampler,
            tokenizer,
            buildLogicGateMessages(threadText, candidate),
            { maxTokens: BASE_MODEL_MAX_TOKENS, temperature: 0 },
          )
          const verdict = parseLogicGateVerdict(verdictRaw[0] ?? "")
          if (verdict?.makesSense && verdict.faithful) {
            winner = { ...ex, id: `${ex.id}_rest`, reply: candidate }
            break
          }
        }

        // Harvest length-matched DPO pair: len(chosen) <= len(rejected) + 30 prevents verbosity bias.
        const chosenText = winner?.reply ?? ex.reply
        const rejectedCandidate =
          failed.find((f) => chosenText.length <= f.length + 30) ?? rankedPassed.at(-1)
        let dpoPair: DPOPairRecord | null = null
        if (
          rejectedCandidate &&
          rejectedCandidate !== chosenText &&
          chosenText.length <= rejectedCandidate.length + 30
        ) {
          dpoPair = {
            chosen: chosenText,
            exampleId: ex.id,
            messages: ex.messages,
            rejected: rejectedCandidate,
          }
          if (ex.context) {
            dpoPair.context = ex.context
          }
          if (ex.intent) {
            dpoPair.intent = ex.intent
          }
        }

        return { dpoPair, winner }
      })

      const winners = mined.map((m) => m.winner).filter((w): w is CorpusExample => w !== null)
      const dpoPairs = mined.map((m) => m.dpoPair).filter((p): p is DPOPairRecord => p !== null)
      await saveRunArtifact(stateDir, run.runId, "rest.json", {
        dpoPairs,
        winners,
      } satisfies ReSTArtifact)
      log(
        `[rest_v2] Verified ${winners.length} ReST winners and ${dpoPairs.length} length-matched DPO pairs.`,
      )

      // Train fresh v2 LoRA on real examples + 2x verified ReST winners.
      const jointExamples = [...split.train, ...winners, ...winners]
      const v2Datums = jointExamples.flatMap((ex) => {
        const datum = makeSFTDatum(tokenizer, buildWriterMessages(ex, effectiveContext), ex.reply)
        return datum ? [datum] : []
      })

      const v2Model = await session.createModel({ baseModel: run.baseModel, lora: DEFAULT_LORA })
      await trainSFTEpochs({
        batchSize,
        datums: v2Datums,
        epochs: sftEpochs,
        label: "v2_sft",
        log,
        model: v2Model,
        peakLR: 9e-5,
        seed: 606,
        signal,
      })

      const [v2StatePath, v2SamplerPath] = [
        await v2Model.saveState(`${run.runId}-v2-state`, DEFAULT_INTERMEDIATE_TTL_SECONDS),
        await v2Model.saveForSampler(`${run.runId}-v2-sampler`, DEFAULT_INTERMEDIATE_TTL_SECONDS),
      ]
      run.v2StatePath = v2StatePath
      run.v2SamplerPath = v2SamplerPath
      recordSavedPath(run, "rest_and_v2_sft", v2StatePath)
      recordSavedPath(run, "rest_and_v2_sft", v2SamplerPath)
      markStageDone(run, "rest_and_v2_sft")
      await saveRunState(stateDir, run)
      log(`[rest_v2] Saved ${v2SamplerPath} (+ training state for LN-DPO)`)
    }

    // Stage 4: Gentle 1-epoch Length-Normalized DPO (v3) in pure TypeScript
    if (runFullStages && !run.completedStages.includes("v3_dpo")) {
      const restArtifact = await loadRunArtifact<ReSTArtifact>(stateDir, run.runId, "rest.json")
      const feedbackPairs = await readStoredDPOPairs(stateDir)
      const realDPOPairs: Array<DPOPairRecord> = feedbackPairs.map((pair) => {
        const rec: DPOPairRecord = {
          chosen: pair.chosen,
          exampleId: pair.id,
          messages: pair.messages,
          rejected: pair.rejected,
        }
        if (pair.context) {
          rec.context = pair.context
        }
        if (pair.intent) {
          rec.intent = pair.intent
        }
        return rec
      })
      // Upweight real human-pick/edit DPO pairs 2x alongside synthetic ReST pairs.
      const dpoPairs = [...realDPOPairs, ...realDPOPairs, ...restArtifact.dpoPairs]
      if (realDPOPairs.length > 0) {
        log(
          `[v3_dpo] Merging ${realDPOPairs.length} real feedback DPO pair(s) (2x weight) with ${restArtifact.dpoPairs.length} synthetic pair(s).`,
        )
      }

      if (dpoPairs.length >= 8 && run.v2StatePath && run.v2SamplerPath) {
        log(
          `[v3_dpo] Precomputing reference logprobs from v2 on ${dpoPairs.length} pairs, then running 1-epoch LN-DPO...`,
        )
        const v2Sampler = await session.createSampler({ modelPath: run.v2SamplerPath })

        type PreparedDPOPair = {
          chosenTokens: Array<number>
          chosenMask: Array<number>
          chosenRefLPs: Array<number>
          rejectedTokens: Array<number>
          rejectedMask: Array<number>
          rejectedRefLPs: Array<number>
        }

        const prepared = (
          await mapConcurrent(
            dpoPairs,
            concurrency,
            async (pair): Promise<PreparedDPOPair | null> => {
              const msgs = buildWriterMessages(
                { context: pair.context, intent: pair.intent, messages: pair.messages },
                effectiveContext,
              )
              const chosenEnc = tokenizer.trainExample(msgs, pair.chosen)
              const rejectedEnc = tokenizer.trainExample(msgs, pair.rejected)

              if (
                chosenEnc.tokens.length < 2 ||
                rejectedEnc.tokens.length < 2 ||
                chosenEnc.tokens.length > MAX_SEQUENCE_TOKENS ||
                rejectedEnc.tokens.length > MAX_SEQUENCE_TOKENS
              ) {
                return null
              }

              const [chosenSampled, rejectedSampled] = await Promise.all([
                v2Sampler.sample({
                  params: { max_tokens: 1, temperature: 1 },
                  prompt: chosenEnc.tokens,
                  promptLogprobs: true,
                }),
                v2Sampler.sample({
                  params: { max_tokens: 1, temperature: 1 },
                  prompt: rejectedEnc.tokens,
                  promptLogprobs: true,
                }),
              ])

              const chosenRefLPs = (chosenSampled.prompt_logprobs ?? []).slice(1).map((x) => x ?? 0)
              const rejectedRefLPs = (rejectedSampled.prompt_logprobs ?? [])
                .slice(1)
                .map((x) => x ?? 0)

              if (
                chosenRefLPs.length !== chosenEnc.tokens.length - 1 ||
                rejectedRefLPs.length !== rejectedEnc.tokens.length - 1
              ) {
                return null
              }

              return {
                chosenMask: chosenEnc.tokens.map((_, i) => (i < chosenEnc.promptLen ? 0 : 1)),
                chosenRefLPs,
                chosenTokens: chosenEnc.tokens,
                rejectedMask: rejectedEnc.tokens.map((_, i) => (i < rejectedEnc.promptLen ? 0 : 1)),
                rejectedRefLPs,
                rejectedTokens: rejectedEnc.tokens,
              }
            },
          )
        ).filter((p): p is PreparedDPOPair => p !== null)

        if (prepared.length >= 4) {
          const dpoModel = await session.loadWeights({
            optimizer: true,
            path: run.v2StatePath,
          })

          const shuffled = seededShuffle(prepared, 707)
          const dpoBatchSize = Math.min(16, shuffled.length)
          let totalMargin = 0
          let totalAcc = 0
          let steps = 0

          for (let start = 0; start < shuffled.length; start += dpoBatchSize) {
            signal?.throwIfAborted()
            const batch = shuffled.slice(start, start + dpoBatchSize)
            const probeDatums: Array<Datum> = [
              ...batch.map((p) => datumFrom(p.chosenTokens, p.chosenMask)),
              ...batch.map((p) => datumFrom(p.rejectedTokens, p.rejectedMask)),
            ]

            // Step 1: Forward-only pass to obtain current policy logprobs without accumulating grads.
            const fwd = await dpoModel.forward(probeDatums)
            const b = batch.length
            const pairInputs: Array<DPOPairLogprobs> = batch.map((p, i) => {
              const chosenOut = fwd.loss_fn_outputs[i]
              const rejectedOut = fwd.loss_fn_outputs[b + i]
              if (!chosenOut || !rejectedOut) {
                throw new Error(`Missing forward logprobs output at batch index ${i}`)
              }
              return {
                chosenLogprobs: chosenOut.logprobs.data,
                chosenRefLogprobs: p.chosenRefLPs,
                chosenWeights: p.chosenMask.slice(1),
                rejectedLogprobs: rejectedOut.logprobs.data,
                rejectedRefLogprobs: p.rejectedRefLPs,
                rejectedWeights: p.rejectedMask.slice(1),
              }
            })

            // Step 2: Compute exact per-token LN-DPO Tinker weights in TypeScript.
            const dpoBatch = computeLNDPOBatch(pairInputs, DEFAULT_DPO_CONFIG)

            // Step 3: Send negative/positive gradient weights to forward_backward + optim_step.
            const weightedDatums: Array<Datum> = [
              ...batch.map((p, i) =>
                datumFrom(p.chosenTokens, [0, ...(dpoBatch.chosenTinkerWeights[i] ?? [])]),
              ),
              ...batch.map((p, i) =>
                datumFrom(p.rejectedTokens, [0, ...(dpoBatch.rejectedTinkerWeights[i] ?? [])]),
              ),
            ]
            await dpoModel.forwardBackward(weightedDatums)
            await dpoModel.optimStep({
              beta1: 0.9,
              beta2: 0.95,
              eps: 1e-12,
              learning_rate: 8e-6,
            })

            totalMargin += dpoBatch.meanMargin
            totalAcc += dpoBatch.accuracy
            steps++
          }

          const v3Path = await dpoModel.saveForSampler(
            `${run.runId}-v3-dpo`,
            DEFAULT_INTERMEDIATE_TTL_SECONDS,
          )
          run.v3SamplerPath = v3Path
          recordSavedPath(run, "v3_dpo", v3Path)
          log(
            `[v3_dpo] Saved ${v3Path} (${steps} steps, mean margin ${(totalMargin / Math.max(steps, 1)).toFixed(3)}, acc ${((totalAcc / Math.max(steps, 1)) * 100).toFixed(1)}%)`,
          )
        } else {
          log(`[v3_dpo] Too few valid tokenized DPO pairs (${prepared.length}); skipping v3.`)
        }
      } else {
        log(`[v3_dpo] Fewer than 8 DPO pairs (${dpoPairs.length}); skipping v3 LN-DPO.`)
      }

      markStageDone(run, "v3_dpo")
      await saveRunState(stateDir, run)
    }

    // Stage 5: Gatekeeper evaluation, promotion, and automatic checkpoint cleanup
    const previousActive = await readActiveModel(stateDir)
    const prunedCheckpoints: Array<string> = []
    const deletedPreviousCheckpoints: Array<string> = []

    if (!run.completedStages.includes("gatekeeper_and_promote")) {
      const evalHoldout = split.holdout.slice(0, holdoutSampleCap)
      log(`[gatekeeper] Evaluating candidates on ${evalHoldout.length} held-out examples...`)

      const rerankerSampler =
        run.rerankerAccepted && run.rerankerSamplerPath
          ? await session.createSampler({ modelPath: run.rerankerSamplerPath })
          : undefined

      const candidatePaths: Partial<Record<"v1" | "v2" | "v3", string>> = {}
      if (run.v1SamplerPath) {
        candidatePaths.v1 = run.v1SamplerPath
      }
      if (run.v2SamplerPath) {
        candidatePaths.v2 = run.v2SamplerPath
      }
      if (run.v3SamplerPath) {
        candidatePaths.v3 = run.v3SamplerPath
      }

      const candidateMetrics: Partial<Record<"v1" | "v2" | "v3", CandidateMetrics>> = {}
      const evalDump: Partial<
        Record<"v1" | "v2" | "v3", Awaited<ReturnType<typeof evaluateCheckpointOnHoldout>>>
      > = {}

      for (const label of ["v1", "v2", "v3"] as const) {
        const path = candidatePaths[label]
        if (!path) {
          continue
        }
        const sampler = await session.createSampler({ modelPath: path })
        const evaluated = await evaluateCheckpointOnHoldout({
          concurrency,
          holdout: evalHoldout,
          reranker: rerankerSampler,
          sampler,
          stylometry: run.stylometry,
          systemContext: effectiveContext,
          tokenizer,
        })
        candidateMetrics[label] = evaluated.metrics
        run.metricsByCandidate[label] = evaluated.metrics
        evalDump[label] = evaluated
        log(
          `[gatekeeper] ${label}: NLL=${evaluated.metrics.meanNLL.toFixed(3)}, gate=${(evaluated.metrics.voiceGatePassRate * 100).toFixed(1)}%, avgChars=${evaluated.metrics.avgChars}${evaluated.metrics.stylometryAUC !== undefined ? `, stylometryAUC=${evaluated.metrics.stylometryAUC.toFixed(3)}` : ""}${evaluated.metrics.rerankerWinRate !== undefined ? `, reranker=${(evaluated.metrics.rerankerWinRate * 100).toFixed(1)}%` : ""}`,
        )
      }

      await saveRunArtifact(stateDir, run.runId, "eval.json", evalDump)

      const winner = selectGatekeeperWinner(candidateMetrics, run.stylometry)
      const promotedWriterPath = candidatePaths[winner]
      if (!promotedWriterPath) {
        throw new Error(`Missing sampler path for gatekeeper winner "${winner}"`)
      }
      const promotedRerankerPath =
        keepReranker && run.rerankerAccepted ? run.rerankerSamplerPath : undefined

      log(`[promote] Promoting ${winner} (${promotedWriterPath}) with TTL=null...`)
      await client.setCheckpointTTL(promotedWriterPath, null)
      if (promotedRerankerPath) {
        await client.setCheckpointTTL(promotedRerankerPath, null)
      }

      const keepPaths = [
        promotedWriterPath,
        ...(promotedRerankerPath ? [promotedRerankerPath] : []),
      ]

      for (const trainingRunId of run.trainingRunIds) {
        const deleted = await pruneCheckpoints(client, trainingRunId, keepPaths)
        prunedCheckpoints.push(...deleted)
      }
      log(`[cleanup] Pruned ${prunedCheckpoints.length} intermediate checkpoint(s).`)

      run.gatekeeperWinner = winner
      run.promotedWriterPath = promotedWriterPath
      run.promotedRerankerPath = promotedRerankerPath
      run.status = "completed"
      markStageDone(run, "gatekeeper_and_promote")
      await saveRunState(stateDir, run)

      const activeModel: Parameters<typeof writeActiveModel>[1] = {
        baseModel: run.baseModel,
        metrics: candidateMetrics[winner],
        runId: run.runId,
        stylometry: run.stylometry,
        tier: run.tier,
        updatedAt: new Date().toISOString(),
        writerPath: promotedWriterPath,
      }
      if (promotedRerankerPath) {
        activeModel.rerankerPath = promotedRerankerPath
      }
      if (effectiveContext) {
        activeModel.systemContext = effectiveContext
      }
      await writeActiveModel(stateDir, activeModel)

      // Delete previously active checkpoints only after the new active model is safely persisted.
      if (!keepPrevious && previousActive) {
        const oldPaths = [
          previousActive.writerPath,
          ...(previousActive.rerankerPath ? [previousActive.rerankerPath] : []),
        ].filter((p) => !keepPaths.includes(p))

        for (const oldPath of oldPaths) {
          try {
            await client.deleteCheckpoint(oldPath)
            deletedPreviousCheckpoints.push(oldPath)
          } catch {
            // Ignore if already pruned or expired.
          }
        }
        if (deletedPreviousCheckpoints.length > 0) {
          log(
            `[cleanup] Deleted ${deletedPreviousCheckpoints.length} previously active checkpoint(s).`,
          )
        }
      }
    }

    if (!run.promotedWriterPath) {
      throw new Error("Pipeline finished without a promotedWriterPath")
    }

    return {
      deletedPreviousCheckpoints,
      promotedRerankerPath: run.promotedRerankerPath,
      promotedWriterPath: run.promotedWriterPath,
      prunedCheckpoints,
      run,
    }
  } catch (error) {
    run.status = "failed"
    run.error = error instanceof Error ? error.message : String(error)
    await saveRunState(stateDir, run)
    throw error
  } finally {
    session.close()
  }
}
