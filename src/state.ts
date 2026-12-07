import { mkdir, readdir, readFile, writeFile } from "node:fs/promises"
import { homedir } from "node:os"
import { dirname, join, resolve } from "node:path"

import { z } from "zod"

import { StylometryProfileSchema } from "./corpus.ts"
import type { StylometryProfile } from "./corpus.ts"

export const DEFAULT_STATE_DIR = join(homedir(), ".config", "ghostwriter")

export const resolveStateDir = (override?: string): string =>
  resolve(override ?? process.env["GHOSTWRITER_CONFIG_DIR"] ?? DEFAULT_STATE_DIR)

export const CandidateMetricsSchema = z.object({
  avgChars: z.number(),
  blindDistinguishability: z.number().optional(),
  meanNLL: z.number(),
  multilineRate: z.number(),
  rerankerWinRate: z.number().optional(),
  sampleCount: z.number(),
  stylometryAUC: z.number().optional(),
  voiceGatePassRate: z.number(),
})

export type CandidateMetrics = z.infer<typeof CandidateMetricsSchema>

export const ActiveModelSchema = z.object({
  baseModel: z.string(),
  metrics: CandidateMetricsSchema.optional(),
  rerankerPath: z.string().optional(),
  runId: z.string(),
  stylometry: StylometryProfileSchema,
  systemContext: z.string().optional(),
  tier: z.enum(["free", "paid"]),
  updatedAt: z.string(),
  writerPath: z.string(),
})

export type ActiveModel = z.infer<typeof ActiveModelSchema>

export const CheckpointRecordSchema = z.object({
  createdAt: z.string(),
  kind: z.enum(["sampler_weights", "weights", "external_weights"]),
  path: z.string(),
  stage: z.string(),
  trainingRunId: z.string(),
})

export type CheckpointRecord = z.infer<typeof CheckpointRecordSchema>

export const RunStageSchema = z.enum([
  "prepare",
  "extract_intents",
  "v1_sft",
  "negatives_and_reranker",
  "rest_and_v2_sft",
  "v3_dpo",
  "gatekeeper_and_promote",
])

export type RunStage = z.infer<typeof RunStageSchema>

export const RunStateSchema = z.object({
  baseModel: z.string(),
  checkpoints: z.array(CheckpointRecordSchema),
  completedStages: z.array(RunStageSchema),
  corpusHash: z.string(),
  corpusPath: z.string(),
  createdAt: z.string(),
  error: z.string().optional(),
  gatekeeperWinner: z.enum(["v1", "v2", "v3"]).optional(),
  holdoutCount: z.number(),
  metricsByCandidate: z.record(z.string(), CandidateMetricsSchema).default({}),
  promotedRerankerPath: z.string().optional(),
  promotedWriterPath: z.string().optional(),
  recipe: z.enum(["full", "fast"]),
  rerankerAccepted: z.boolean().optional(),
  rerankerAccuracy: z.number().optional(),
  rerankerSamplerPath: z.string().optional(),
  rerankerSwapConsistency: z.number().optional(),
  runId: z.string(),
  status: z.enum(["running", "completed", "failed"]),
  stylometry: StylometryProfileSchema,
  systemContext: z.string().optional(),
  tier: z.enum(["free", "paid"]),
  trainCount: z.number(),
  trainingRunIds: z.array(z.string()),
  updatedAt: z.string(),
  v1SamplerPath: z.string().optional(),
  v2SamplerPath: z.string().optional(),
  v2StatePath: z.string().optional(),
  v3SamplerPath: z.string().optional(),
})

export type RunState = z.infer<typeof RunStateSchema>

export const activeModelPath = (stateDir: string): string => join(stateDir, "active.json")
export const runsDirPath = (stateDir: string): string => join(stateDir, "runs")
export const runDirPath = (stateDir: string, runId: string): string =>
  join(runsDirPath(stateDir), runId)
export const runStatePath = (stateDir: string, runId: string): string =>
  join(runDirPath(stateDir, runId), "run.json")
export const runArtifactPath = (stateDir: string, runId: string, name: string): string =>
  join(runDirPath(stateDir, runId), name)

const writeJSON = async (filePath: string, value: unknown): Promise<void> => {
  await mkdir(dirname(filePath), { recursive: true })
  await writeFile(filePath, `${JSON.stringify(value, null, 2)}\n`, "utf8")
}

const isENOENT = (error: unknown): boolean =>
  typeof error === "object" &&
  error !== null &&
  "code" in error &&
  (error as { code?: unknown }).code === "ENOENT"

export const readActiveModel = async (stateDir: string): Promise<ActiveModel | null> => {
  try {
    const raw = await readFile(activeModelPath(stateDir), "utf8")
    return ActiveModelSchema.parse(JSON.parse(raw))
  } catch (error) {
    if (isENOENT(error)) {
      return null
    }
    throw error
  }
}

export const writeActiveModel = async (stateDir: string, active: ActiveModel): Promise<void> => {
  await writeJSON(activeModelPath(stateDir), active)
}

export const createInitialRunState = (input: {
  runId: string
  corpusPath: string
  corpusHash: string
  tier: "free" | "paid"
  baseModel: string
  recipe: "full" | "fast"
  trainCount: number
  holdoutCount: number
  stylometry: StylometryProfile
  systemContext?: string
}): RunState => {
  const now = new Date().toISOString()
  const state: RunState = {
    baseModel: input.baseModel,
    checkpoints: [],
    completedStages: [],
    corpusHash: input.corpusHash,
    corpusPath: input.corpusPath,
    createdAt: now,
    holdoutCount: input.holdoutCount,
    metricsByCandidate: {},
    recipe: input.recipe,
    runId: input.runId,
    status: "running",
    stylometry: input.stylometry,
    tier: input.tier,
    trainCount: input.trainCount,
    trainingRunIds: [],
    updatedAt: now,
  }
  if (input.systemContext) {
    state.systemContext = input.systemContext
  }
  return state
}

export const saveRunState = async (stateDir: string, state: RunState): Promise<void> => {
  state.updatedAt = new Date().toISOString()
  await writeJSON(runStatePath(stateDir, state.runId), state)
}

export const loadRunState = async (stateDir: string, runId: string): Promise<RunState> => {
  const raw = await readFile(runStatePath(stateDir, runId), "utf8")
  return RunStateSchema.parse(JSON.parse(raw))
}

export const listRunStates = async (stateDir: string): Promise<Array<RunState>> => {
  let entries: Array<string>
  try {
    entries = await readdir(runsDirPath(stateDir))
  } catch (error) {
    if (isENOENT(error)) {
      return []
    }
    throw error
  }

  const runs: Array<RunState> = []
  for (const entry of entries) {
    try {
      runs.push(await loadRunState(stateDir, entry))
    } catch {
      // Ignore malformed or partial directories.
    }
  }

  return runs.toSorted((a, b) => Date.parse(b.updatedAt) - Date.parse(a.updatedAt))
}

export const saveRunArtifact = async (
  stateDir: string,
  runId: string,
  name: string,
  value: unknown,
): Promise<void> => {
  await writeJSON(runArtifactPath(stateDir, runId, name), value)
}

export const loadRunArtifact = async <T>(
  stateDir: string,
  runId: string,
  name: string,
): Promise<T> => {
  const raw = await readFile(runArtifactPath(stateDir, runId, name), "utf8")
  // oxlint-disable-next-line typescript/no-unsafe-return
  return JSON.parse(raw)
}

export const recordCheckpoint = (
  state: RunState,
  record: Omit<CheckpointRecord, "createdAt">,
): void => {
  if (!state.trainingRunIds.includes(record.trainingRunId)) {
    state.trainingRunIds.push(record.trainingRunId)
  }
  if (!state.checkpoints.some((c) => c.path === record.path)) {
    state.checkpoints.push({ ...record, createdAt: new Date().toISOString() })
  }
}

export const markStageDone = (state: RunState, stage: RunStage): void => {
  if (!state.completedStages.includes(stage)) {
    state.completedStages.push(stage)
  }
}

export const generateRunId = (): string => {
  const stamp = new Date()
    .toISOString()
    .replaceAll(/[-:.TZ]/g, "")
    .slice(0, 14)
  const rand = Math.random().toString(36).slice(2, 6)
  return `run_${stamp}_${rand}`
}
