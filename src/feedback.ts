import { createHash } from "node:crypto"
import { appendFile, mkdir, readFile } from "node:fs/promises"
import { dirname, join } from "node:path"

import { z } from "zod"

import { TurnSchema } from "./corpus.ts"
import type { CorpusExample, Turn } from "./corpus.ts"

export const FeedbackSourceSchema = z.enum(["interactive", "agent", "passive"])
export type FeedbackSource = z.infer<typeof FeedbackSourceSchema>

export const LoggedCandidateSchema = z.object({
  hash: z.string(),
  index: z.number().int().nonnegative(),
  text: z.string(),
  violations: z.array(z.string()),
  voiceGateOk: z.boolean(),
  winRate: z.number().optional(),
})
export type LoggedCandidate = z.infer<typeof LoggedCandidateSchema>

export const DraftLogEntrySchema = z.object({
  candidates: z.array(LoggedCandidateSchema).min(1),
  context: z.string().optional(),
  createdAt: z.string(),
  draftId: z.string(),
  intent: z.string().optional(),
  messages: z.array(TurnSchema).default([]),
  mode: z.enum(["fast", "tournament"]),
  model: z.string(),
  winnerIndex: z.number().int().nonnegative(),
})
export type DraftLogEntry = z.infer<typeof DraftLogEntrySchema>

export const FeedbackEntrySchema = z.object({
  chosenIndex: z.number().int().nonnegative().optional(),
  createdAt: z.string(),
  draftId: z.string(),
  editDistance: z.number().int().nonnegative().optional(),
  editRatio: z.number().min(0).max(1).optional(),
  finalText: z.string().optional(),
  id: z.string(),
  matchedSentId: z.string().optional(),
  note: z.string().optional(),
  ranking: z.array(z.number().int().nonnegative()).optional(),
  source: FeedbackSourceSchema,
})
export type FeedbackEntry = z.infer<typeof FeedbackEntrySchema>

export const StoredDPOPairSchema = z.object({
  chosen: z.string().min(1),
  context: z.string().optional(),
  createdAt: z.string(),
  draftId: z.string().optional(),
  id: z.string(),
  intent: z.string().optional(),
  messages: z.array(TurnSchema).default([]),
  rejected: z.string().min(1),
  source: FeedbackSourceSchema,
})
export type StoredDPOPair = z.infer<typeof StoredDPOPairSchema>

export const draftsLogPath = (stateDir: string): string => join(stateDir, "drafts.jsonl")
export const feedbackLogPath = (stateDir: string): string => join(stateDir, "feedback.jsonl")
export const dpoPairsPath = (stateDir: string): string => join(stateDir, "dpo-pairs.jsonl")
export const goldCorpusPath = (stateDir: string): string => join(stateDir, "gold.jsonl")

export const generateDraftId = (): string => {
  const stamp = new Date()
    .toISOString()
    .replaceAll(/[-:.TZ]/g, "")
    .slice(0, 14)
  const rand = Math.random().toString(36).slice(2, 6)
  return `dft_${stamp}_${rand}`
}

export const normalizeForHash = (text: string): string =>
  text.trim().toLowerCase().replaceAll(/\s+/g, " ")

export const hashDraftText = (text: string): string =>
  createHash("sha256").update(normalizeForHash(text)).digest("hex").slice(0, 16)

export const charEditDistance = (a: string, b: string): number => {
  if (a === b) {
    return 0
  }
  if (a.length === 0) {
    return b.length
  }
  if (b.length === 0) {
    return a.length
  }

  let prev = Array.from({ length: b.length + 1 }, (_, i) => i)
  let curr = Array.from({ length: b.length + 1 }, () => 0)

  for (let i = 1; i <= a.length; i++) {
    curr[0] = i
    const charA = a.charCodeAt(i - 1)
    for (let j = 1; j <= b.length; j++) {
      const cost = charA === b.charCodeAt(j - 1) ? 0 : 1
      const del = (prev[j] ?? 0) + 1
      const ins = (curr[j - 1] ?? 0) + 1
      const sub = (prev[j - 1] ?? 0) + cost
      curr[j] = Math.min(del, ins, sub)
    }
    const swap = prev
    prev = curr
    curr = swap
  }

  return prev[b.length] ?? 0
}

export const editDistanceRatio = (draft: string, sent: string): number => {
  const a = normalizeForHash(draft)
  const b = normalizeForHash(sent)
  const denom = Math.max(a.length, b.length, 1)
  const ratio = Math.min(1, charEditDistance(a, b) / denom)
  return Math.round(ratio * 10_000) / 10_000
}

const charTrigrams = (text: string): Set<string> => {
  const norm = normalizeForHash(text)
  const out = new Set<string>()
  if (norm.length < 3) {
    if (norm.length > 0) {
      out.add(norm)
    }
    return out
  }
  for (let i = 0; i <= norm.length - 3; i++) {
    out.add(norm.slice(i, i + 3))
  }
  return out
}

export const trigramSimilarity = (a: string, b: string): number => {
  const setA = charTrigrams(a)
  const setB = charTrigrams(b)
  if (setA.size === 0 || setB.size === 0) {
    return 0
  }
  let intersection = 0
  for (const gram of setA) {
    if (setB.has(gram)) {
      intersection++
    }
  }
  const union = setA.size + setB.size - intersection
  return union > 0 ? intersection / union : 0
}

const isENOENT = (error: unknown): boolean =>
  typeof error === "object" &&
  error !== null &&
  "code" in error &&
  (error as { code?: unknown }).code === "ENOENT"

const readJSONL = async <T>(filePath: string, schema: z.ZodType<T>): Promise<Array<T>> => {
  let raw: string
  try {
    raw = await readFile(filePath, "utf8")
  } catch (error) {
    if (isENOENT(error)) {
      return []
    }
    throw error
  }

  const items: Array<T> = []
  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim()
    if (!trimmed) {
      continue
    }
    try {
      const parsed = schema.safeParse(JSON.parse(trimmed))
      if (parsed.success) {
        items.push(parsed.data)
      }
    } catch {
      // Skip corrupted lines rather than breaking appends.
    }
  }
  return items
}

const appendJSONL = async (filePath: string, rows: Array<unknown>): Promise<void> => {
  if (rows.length === 0) {
    return
  }
  await mkdir(dirname(filePath), { recursive: true })
  const payload = `${rows.map((r) => JSON.stringify(r)).join("\n")}\n`
  await appendFile(filePath, payload, "utf8")
}

export const appendDraftLog = async (stateDir: string, entry: DraftLogEntry): Promise<void> => {
  await appendJSONL(draftsLogPath(stateDir), [entry])
}

export const readDraftLogs = async (stateDir: string): Promise<Array<DraftLogEntry>> =>
  readJSONL(draftsLogPath(stateDir), DraftLogEntrySchema)

export const findDraftLog = async (
  stateDir: string,
  draftId: string,
): Promise<DraftLogEntry | null> => {
  const logs = await readDraftLogs(stateDir)
  return logs.find((entry) => entry.draftId === draftId) ?? null
}

export const readFeedbackLogs = async (stateDir: string): Promise<Array<FeedbackEntry>> =>
  readJSONL(feedbackLogPath(stateDir), FeedbackEntrySchema)

export const readStoredDPOPairs = async (stateDir: string): Promise<Array<StoredDPOPair>> =>
  readJSONL(dpoPairsPath(stateDir), StoredDPOPairSchema)

const GoldExampleSchema = z.object({
  context: z.string().optional(),
  id: z.string().min(1),
  intent: z.string().optional(),
  messages: z.array(TurnSchema).default([]),
  reply: z.string().min(1),
  timestamp: z.string().optional(),
})

export const readGoldCorpus = async (stateDir: string): Promise<Array<CorpusExample>> =>
  readJSONL(goldCorpusPath(stateDir), GoldExampleSchema)

const makePairId = (draftId: string | undefined, chosen: string, rejected: string): string =>
  `dpo_${createHash("sha256")
    .update(`${draftId ?? ""}\0${normalizeForHash(chosen)}\0${normalizeForHash(rejected)}`)
    .digest("hex")
    .slice(0, 12)}`

export type RecordFeedbackInput = {
  draftId: string
  chosenIndex?: number
  ranking?: Array<number>
  finalText?: string
  note?: string
  source?: FeedbackSource
  matchedSentId?: string
}

export type RecordFeedbackResult = {
  feedback: FeedbackEntry
  dpoPairsAdded: number
  goldAdded: boolean
}

export const recordDraftFeedback = async (
  stateDir: string,
  input: RecordFeedbackInput,
): Promise<RecordFeedbackResult> => {
  const draft = await findDraftLog(stateDir, input.draftId)
  if (!draft) {
    throw new Error(`Unknown draftId "${input.draftId}". Check ${draftsLogPath(stateDir)}.`)
  }

  const maxIdx = draft.candidates.length - 1
  if (input.chosenIndex !== undefined && (input.chosenIndex < 0 || input.chosenIndex > maxIdx)) {
    throw new Error(`Invalid chosenIndex ${input.chosenIndex}: draft has 0..${maxIdx}`)
  }

  if (input.ranking !== undefined) {
    if (input.ranking.length < 2) {
      throw new Error("Ranking must contain at least 2 candidate indices.")
    }
    const seen = new Set<number>()
    for (const idx of input.ranking) {
      if (idx < 0 || idx > maxIdx) {
        throw new Error(`Invalid ranking index ${idx}: draft has 0..${maxIdx}`)
      }
      if (seen.has(idx)) {
        throw new Error(`Duplicate candidate index ${idx} in ranking.`)
      }
      seen.add(idx)
    }
  }

  const resolvedChosenIndex = input.chosenIndex ?? input.ranking?.[0] ?? draft.winnerIndex
  const baseCandidate = draft.candidates[resolvedChosenIndex] ?? draft.candidates[0]
  if (!baseCandidate) {
    throw new Error(`Draft "${input.draftId}" has no candidates.`)
  }

  const cleanFinal = input.finalText?.trim()
  const now = new Date().toISOString()
  const editDistance = cleanFinal ? charEditDistance(baseCandidate.text, cleanFinal) : undefined
  const editRatio = cleanFinal ? editDistanceRatio(baseCandidate.text, cleanFinal) : undefined

  const feedbackId = `fb_${createHash("sha256")
    .update(`${draft.draftId}\0${now}\0${cleanFinal ?? ""}\0${resolvedChosenIndex}`)
    .digest("hex")
    .slice(0, 12)}`

  const feedback: FeedbackEntry = {
    chosenIndex: resolvedChosenIndex,
    createdAt: now,
    draftId: draft.draftId,
    id: feedbackId,
    source: input.source ?? "agent",
  }
  if (input.ranking) {
    feedback.ranking = input.ranking
  }
  if (cleanFinal) {
    feedback.finalText = cleanFinal
  }
  if (editDistance !== undefined) {
    feedback.editDistance = editDistance
  }
  if (editRatio !== undefined) {
    feedback.editRatio = editRatio
  }
  if (input.note?.trim()) {
    feedback.note = input.note.trim()
  }
  if (input.matchedSentId) {
    feedback.matchedSentId = input.matchedSentId
  }

  await appendJSONL(feedbackLogPath(stateDir), [feedback])

  const existingPairs = await readStoredDPOPairs(stateDir)
  const existingPairIds = new Set(existingPairs.map((p) => p.id))
  const newPairs: Array<StoredDPOPair> = []

  const addPair = (chosen: string, rejected: string) => {
    const c = chosen.trim()
    const r = rejected.trim()
    if (!c || !r || normalizeForHash(c) === normalizeForHash(r)) {
      return
    }
    const id = makePairId(draft.draftId, c, r)
    if (existingPairIds.has(id)) {
      return
    }
    existingPairIds.add(id)
    const pair: StoredDPOPair = {
      chosen: c,
      createdAt: now,
      draftId: draft.draftId,
      id,
      messages: draft.messages,
      rejected: r,
      source: feedback.source,
    }
    if (draft.context) {
      pair.context = draft.context
    }
    if (draft.intent) {
      pair.intent = draft.intent
    }
    newPairs.push(pair)
  }

  // 1. Ordered pairs from explicit ranking (best-to-worst).
  if (input.ranking) {
    for (let i = 0; i < input.ranking.length; i++) {
      for (let j = i + 1; j < input.ranking.length; j++) {
        const better = draft.candidates[input.ranking[i] ?? -1]
        const worse = draft.candidates[input.ranking[j] ?? -1]
        if (better && worse) {
          addPair(better.text, worse.text)
        }
      }
    }
  } else if (input.chosenIndex !== undefined) {
    // 2. Single chosen candidate vs all unpicked candidates.
    for (const candidate of draft.candidates) {
      if (candidate.index !== input.chosenIndex) {
        addPair(baseCandidate.text, candidate.text)
      }
    }
  }

  // 3. Human-edited final text vs the unedited AI candidate.
  let goldAdded = false
  if (cleanFinal && editRatio !== undefined && editRatio >= 0.05) {
    addPair(cleanFinal, baseCandidate.text)

    const existingGold = await readGoldCorpus(stateDir)
    const existingGoldHashes = new Set(existingGold.map((ex) => hashDraftText(ex.reply)))
    if (!existingGoldHashes.has(hashDraftText(cleanFinal))) {
      const goldExample: CorpusExample = {
        id: `gold_${hashDraftText(cleanFinal).slice(0, 10)}`,
        messages: draft.messages,
        reply: cleanFinal,
        timestamp: now,
      }
      if (draft.context) {
        goldExample.context = draft.context
      }
      if (draft.intent) {
        goldExample.intent = draft.intent
      }
      await appendJSONL(goldCorpusPath(stateDir), [goldExample])
      goldAdded = true
    }
  }

  await appendJSONL(dpoPairsPath(stateDir), newPairs)

  return {
    dpoPairsAdded: newPairs.length,
    feedback,
    goldAdded,
  }
}

export const buildContaminationSet = (
  drafts: Array<DraftLogEntry>,
  feedback: Array<FeedbackEntry>,
): Set<string> => {
  const hashes = new Set<string>()
  for (const draft of drafts) {
    for (const candidate of draft.candidates) {
      hashes.add(candidate.hash)
    }
  }
  for (const fb of feedback) {
    if (fb.finalText && fb.editRatio !== undefined && fb.editRatio < 0.15) {
      hashes.add(hashDraftText(fb.finalText))
    }
  }
  return hashes
}

export type ContaminationFilterResult = {
  clean: Array<CorpusExample>
  quarantined: Array<CorpusExample>
}

export const filterContaminatedExamples = (
  examples: Array<CorpusExample>,
  contaminatedHashes: Set<string>,
): ContaminationFilterResult => {
  if (contaminatedHashes.size === 0) {
    return { clean: examples, quarantined: [] }
  }
  const clean: Array<CorpusExample> = []
  const quarantined: Array<CorpusExample> = []
  for (const ex of examples) {
    if (contaminatedHashes.has(hashDraftText(ex.reply))) {
      quarantined.push(ex)
    } else {
      clean.push(ex)
    }
  }
  return { clean, quarantined }
}

export type ReconcileMatch = {
  draftId: string
  candidateIndex: number
  sentId: string
  similarity: number
  editDistance: number
  editRatio: number
  status: "unedited" | "edited"
}

export type ReconcileResult = {
  matchedCount: number
  uneditedCount: number
  editedCount: number
  dpoPairsAdded: number
  goldAdded: number
  matches: Array<ReconcileMatch>
}

const DEFAULT_RECONCILE_WINDOW_MS = 6 * 60 * 60 * 1000
const DEFAULT_RECONCILE_LEAD_MS = 2 * 60 * 1000

const lastThemText = (messages: Array<Turn>): string | undefined => {
  for (let i = messages.length - 1; i >= 0; i--) {
    const turn = messages[i]
    if (turn?.role === "them") {
      return turn.text
    }
  }
  return undefined
}

export const reconcileDraftsWithSent = async (
  stateDir: string,
  sentExamples: Array<CorpusExample>,
  options?: { maxWindowMs?: number; minSimilarity?: number },
): Promise<ReconcileResult> => {
  const maxWindowMs = options?.maxWindowMs ?? DEFAULT_RECONCILE_WINDOW_MS
  const minSimilarity = options?.minSimilarity ?? 0.35

  const [drafts, existingFeedback] = await Promise.all([
    readDraftLogs(stateDir),
    readFeedbackLogs(stateDir),
  ])

  const reconciledDraftIds = new Set(
    existingFeedback.filter((f) => f.source === "passive").map((f) => f.draftId),
  )
  const usedSentIds = new Set(
    existingFeedback.map((f) => f.matchedSentId).filter((id): id is string => Boolean(id)),
  )

  const matches: Array<ReconcileMatch> = []
  let uneditedCount = 0
  let editedCount = 0
  let dpoPairsAdded = 0
  let goldAdded = 0

  for (const draft of drafts) {
    if (reconciledDraftIds.has(draft.draftId)) {
      continue
    }
    const draftTime = Date.parse(draft.createdAt)
    if (Number.isNaN(draftTime)) {
      continue
    }
    const draftThem = lastThemText(draft.messages)

    let best: {
      sent: CorpusExample
      candidateIndex: number
      candidateText: string
      similarity: number
    } | null = null

    for (const sent of sentExamples) {
      if (usedSentIds.has(sent.id) || !sent.timestamp) {
        continue
      }
      const sentTime = Date.parse(sent.timestamp)
      if (Number.isNaN(sentTime)) {
        continue
      }
      const deltaMs = sentTime - draftTime
      if (deltaMs < -DEFAULT_RECONCILE_LEAD_MS || deltaMs > maxWindowMs) {
        continue
      }

      const sentThem = lastThemText(sent.messages)
      const contextBonus =
        draftThem && sentThem && trigramSimilarity(draftThem, sentThem) >= 0.6 ? 0.15 : 0

      for (const candidate of draft.candidates) {
        const textSim = Math.max(
          trigramSimilarity(candidate.text, sent.reply),
          1 - editDistanceRatio(candidate.text, sent.reply),
        )
        const score = Math.min(1, textSim + contextBonus)
        if (score >= minSimilarity && (!best || score > best.similarity)) {
          best = {
            candidateIndex: candidate.index,
            candidateText: candidate.text,
            sent,
            similarity: Math.round(score * 10_000) / 10_000,
          }
        }
      }
    }

    if (!best) {
      continue
    }

    usedSentIds.add(best.sent.id)
    const dist = charEditDistance(best.candidateText, best.sent.reply)
    const ratio = editDistanceRatio(best.candidateText, best.sent.reply)
    const status = ratio < 0.05 ? "unedited" : "edited"

    const recorded = await recordDraftFeedback(stateDir, {
      chosenIndex: best.candidateIndex,
      draftId: draft.draftId,
      finalText: best.sent.reply,
      matchedSentId: best.sent.id,
      source: "passive",
    })

    if (status === "unedited") {
      uneditedCount++
    } else {
      editedCount++
    }
    dpoPairsAdded += recorded.dpoPairsAdded
    if (recorded.goldAdded) {
      goldAdded++
    }

    matches.push({
      candidateIndex: best.candidateIndex,
      draftId: draft.draftId,
      editDistance: dist,
      editRatio: ratio,
      sentId: best.sent.id,
      similarity: best.similarity,
      status,
    })
  }

  return {
    dpoPairsAdded,
    editedCount,
    goldAdded,
    matchedCount: matches.length,
    matches,
    uneditedCount,
  }
}

export type FeedbackTelemetry = {
  draftsLogged: number
  feedbackCount: number
  matchedSends: number
  avgEditRatio: number | null
  lowEditRate: number | null
  dpoPairsCount: number
  goldCount: number
}

export const summarizeFeedbackTelemetry = async (stateDir: string): Promise<FeedbackTelemetry> => {
  const [drafts, feedback, dpoPairs, gold] = await Promise.all([
    readDraftLogs(stateDir),
    readFeedbackLogs(stateDir),
    readStoredDPOPairs(stateDir),
    readGoldCorpus(stateDir),
  ])

  const withEditRatio = feedback.filter((f) => f.editRatio !== undefined)
  const avgEditRatio =
    withEditRatio.length > 0
      ? Math.round(
          (withEditRatio.reduce((sum, f) => sum + (f.editRatio ?? 0), 0) / withEditRatio.length) *
            10_000,
        ) / 10_000
      : null
  const lowEditRate =
    withEditRatio.length > 0
      ? Math.round(
          (withEditRatio.filter((f) => (f.editRatio ?? 1) < 0.15).length / withEditRatio.length) *
            10_000,
        ) / 10_000
      : null

  return {
    avgEditRatio,
    dpoPairsCount: dpoPairs.length,
    draftsLogged: drafts.length,
    feedbackCount: feedback.length,
    goldCount: gold.length,
    lowEditRate,
    matchedSends: feedback.filter((f) => f.source === "passive").length,
  }
}
