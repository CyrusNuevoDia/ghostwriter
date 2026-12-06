import { createHash } from "node:crypto"
import { mkdir, readFile, writeFile } from "node:fs/promises"
import { dirname } from "node:path"

import { z } from "zod"

export const TurnSchema = z.object({
  role: z.enum(["them", "me"]),
  text: z.string().min(1),
})

export const CorpusExampleInputSchema = z.object({
  context: z.string().optional(),
  id: z.string().min(1).optional(),
  intent: z.string().min(1).optional(),
  messages: z.array(TurnSchema).default([]),
  reply: z.string().min(1),
  timestamp: z.string().min(1).optional(),
})

export type Turn = z.infer<typeof TurnSchema>
export type CorpusExampleInput = z.infer<typeof CorpusExampleInputSchema>

export type CorpusExample = {
  id: string
  messages: Array<Turn>
  intent?: string
  reply: string
  timestamp?: string
  context?: string
}

export const StylometryProfileSchema = z.object({
  avgChars: z.number(),
  avgLines: z.number(),
  count: z.number(),
  emDashRate: z.number(),
  emojiRate: z.number(),
  lowercaseStartRate: z.number(),
  maxCharsCap: z.number(),
  medianChars: z.number(),
  multilineRate: z.number(),
  p90Chars: z.number(),
  p95Chars: z.number(),
})

export type StylometryProfile = z.infer<typeof StylometryProfileSchema>

const deterministicId = (example: CorpusExampleInput, index: number): string => {
  const hash = createHash("sha256")
    .update(JSON.stringify({ index, messages: example.messages, reply: example.reply }))
    .digest("hex")
    .slice(0, 12)
  return `ex_${hash}`
}

export const normalizeExample = (input: CorpusExampleInput, index = 0): CorpusExample => {
  const example: CorpusExample = {
    id: input.id ?? deterministicId(input, index),
    messages: input.messages,
    reply: input.reply,
  }
  if (input.context) {
    example.context = input.context
  }
  if (input.intent) {
    example.intent = input.intent
  }
  if (input.timestamp) {
    example.timestamp = input.timestamp
  }
  return example
}

export const parseCorpusJSONL = (raw: string): Array<CorpusExample> => {
  const lines = raw.split(/\r?\n/)
  const examples: Array<CorpusExample> = []

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]?.trim()
    if (!line) {
      continue
    }
    let parsedJSON: unknown
    try {
      parsedJSON = JSON.parse(line)
    } catch (error) {
      throw new Error(`Invalid JSON on corpus line ${i + 1}: ${String(error)}`, { cause: error })
    }
    const parsed = CorpusExampleInputSchema.safeParse(parsedJSON)
    if (!parsed.success) {
      throw new Error(`Invalid corpus example on line ${i + 1}: ${parsed.error.message}`)
    }
    examples.push(normalizeExample(parsed.data, examples.length))
  }

  return examples
}

export const readCorpusJSONL = async (filePath: string): Promise<Array<CorpusExample>> => {
  const raw = await readFile(filePath, "utf8")
  return parseCorpusJSONL(raw)
}

export const writeCorpusJSONL = async (
  filePath: string,
  examples: Array<CorpusExample>,
): Promise<void> => {
  await mkdir(dirname(filePath), { recursive: true })
  const content = `${examples.map((ex) => JSON.stringify(ex)).join("\n")}${examples.length > 0 ? "\n" : ""}`
  await writeFile(filePath, content, "utf8")
}

export const hashCorpus = (examples: Array<CorpusExample>): string => {
  const hasher = createHash("sha256")
  for (const ex of examples) {
    hasher.update(ex.id)
    hasher.update("\0")
    hasher.update(ex.reply)
    hasher.update("\n")
  }
  return hasher.digest("hex").slice(0, 16)
}

const parseTimestampMs = (value: string | undefined): number | null => {
  if (!value) {
    return null
  }
  const ms = Date.parse(value)
  return Number.isNaN(ms) ? null : ms
}

export type CorpusSplit = { train: Array<CorpusExample>; holdout: Array<CorpusExample> }

// Holds out the newest `holdoutFraction` (default 12%) chronologically when timestamps are present,
// or the final 12% deterministically when timestamps are omitted.
export const splitCorpus = (
  examples: Array<CorpusExample>,
  holdoutFraction = 0.12,
): CorpusSplit => {
  if (examples.length < 4) {
    return { holdout: [], train: [...examples] }
  }

  const withTime = examples.map((example, index) => ({
    example,
    index,
    ms: parseTimestampMs(example.timestamp),
  }))

  const timestampedCount = withTime.filter((item) => item.ms !== null).length
  const ordered =
    timestampedCount >= Math.ceil(examples.length / 2)
      ? [...withTime].toSorted((a, b) => {
          if (a.ms !== null && b.ms !== null && a.ms !== b.ms) {
            return a.ms - b.ms
          }
          if (a.ms !== null && b.ms === null) {
            return 1
          }
          if (a.ms === null && b.ms !== null) {
            return -1
          }
          return a.index - b.index
        })
      : withTime

  const holdoutCount = Math.max(1, Math.round(ordered.length * holdoutFraction))
  const splitIndex = ordered.length - holdoutCount

  return {
    holdout: ordered.slice(splitIndex).map((item) => item.example),
    train: ordered.slice(0, splitIndex).map((item) => item.example),
  }
}

const percentile = (sorted: Array<number>, p: number): number => {
  if (sorted.length === 0) {
    return 0
  }
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((sorted.length - 1) * p)))
  return sorted[idx] ?? 0
}

const round3 = (n: number): number => Math.round(n * 1000) / 1000
const EMOJI_RE = /\p{Extended_Pictographic}/u

export const computeStylometry = (replies: Array<string>): StylometryProfile => {
  const cleaned = replies.flatMap((r) => {
    const trimmed = r.trim()
    return trimmed.length > 0 ? [trimmed] : []
  })
  if (cleaned.length === 0) {
    return {
      avgChars: 0,
      avgLines: 1,
      count: 0,
      emDashRate: 0,
      emojiRate: 0,
      lowercaseStartRate: 0,
      maxCharsCap: 320,
      medianChars: 0,
      multilineRate: 0,
      p90Chars: 0,
      p95Chars: 0,
    }
  }

  const lengths = cleaned.map((r) => r.length).toSorted((a, b) => a - b)
  const totalChars = lengths.reduce((sum, n) => sum + n, 0)
  const totalLines = cleaned.reduce((sum, r) => sum + r.split("\n").length, 0)
  const multilineCount = cleaned.filter((r) => r.includes("\n")).length
  const lowercaseStartCount = cleaned.filter((r) => /^[a-z]/.test(r)).length
  const emDashCount = cleaned.filter((r) => /—|--/.test(r)).length
  const emojiCount = cleaned.filter((r) => EMOJI_RE.test(r)).length

  const p90Chars = percentile(lengths, 0.9)
  const p95Chars = percentile(lengths, 0.95)
  const medianChars = percentile(lengths, 0.5)
  const maxCharsCap = Math.max(180, Math.min(3000, Math.round(p95Chars * 1.5)))

  return {
    avgChars: round3(totalChars / cleaned.length),
    avgLines: round3(totalLines / cleaned.length),
    count: cleaned.length,
    emDashRate: round3(emDashCount / cleaned.length),
    emojiRate: round3(emojiCount / cleaned.length),
    lowercaseStartRate: round3(lowercaseStartCount / cleaned.length),
    maxCharsCap,
    medianChars,
    multilineRate: round3(multilineCount / cleaned.length),
    p90Chars,
    p95Chars,
  }
}
