import { Database } from "bun:sqlite"
import { execFile } from "node:child_process"
import { promisify } from "node:util"

import { z } from "zod"

import { computeStylometry, normalizeExample } from "./corpus.ts"
import type { CorpusExample, CorpusExampleInput, StylometryProfile, Turn } from "./corpus.ts"
import { scrubContactDetails } from "./scrub.ts"

const execFileAsync = promisify(execFile)

const DEFAULT_BURST_WINDOW_MS = 5 * 60 * 1000
const DEFAULT_CONVERSATION_GAP_MS = 24 * 60 * 60 * 1000
const DEFAULT_MAX_CONTEXT_TURNS = 6
const DEFAULT_MAX_CONTEXT_CHARS = 1600

const RETWEET_RE = /^RT\s+@/i
const TCO_URL_RE = /https?:\/\/t\.co\/[A-Za-z0-9]+/gi
const TRIVIAL_ACK_RE =
  /^(?:k|kk|ok|okay|okey|yes|yeah|yep|yup|ya|no|nah|nope|lol|lmao|haha|hahaha|thx|thanks|thank you|ty|np|bet|cool|nice|sure|gotcha|sounds good|for sure|will do|awesome|great)[.!?]*$/i

const SocialSQLInfoSchema = z.object({
  data: z.object({
    path: z.string().min(1),
  }),
})

export type SocialPlatform = "x" | "linkedin"

export const resolveSocialDBPath = async (
  platform: SocialPlatform,
  account?: string,
): Promise<string> => {
  const args = [platform, "sql", ...(account ? ["--account", account] : [])]
  let stdout: string
  try {
    const result = await execFileAsync("social", args, { maxBuffer: 4 * 1024 * 1024 })
    stdout = result.stdout
  } catch (error) {
    const msg =
      typeof error === "object" && error !== null && "code" in error && error.code === "ENOENT"
        ? "The `social` CLI (@usesocial/cli) is not installed. Install it via `curl -fsSL https://usesocial.dev/install.sh | bash` (see https://www.usesocial.dev/llms.txt) or pass --db <path> to a synced SQLite mirror."
        : `Failed to locate @usesocial/cli ${platform} mirror via \`social ${platform} sql\`: ${String(error)}`
    throw new Error(msg, { cause: error })
  }

  let parsedJSON: unknown
  try {
    parsedJSON = JSON.parse(stdout)
  } catch (error) {
    throw new Error(`Unexpected non-JSON output from \`social ${platform} sql\`.`, { cause: error })
  }

  const parsed = SocialSQLInfoSchema.safeParse(parsedJSON)
  if (!parsed.success) {
    throw new Error(
      `Could not read local mirror path from \`social ${platform} sql\`: ${parsed.error.message}`,
    )
  }
  return parsed.data.data.path
}

const cleanPostText = (raw: string, stripTco: boolean): string => {
  const stripped = stripTco ? raw.replaceAll(TCO_URL_RE, "") : raw
  return stripped
    .replaceAll(/\r\n?/g, "\n")
    .replaceAll(/[ \t]+\n/g, "\n")
    .replaceAll(/\n{3,}/g, "\n\n")
    .replaceAll(/[ \t]{2,}/g, " ")
    .trim()
}

const parseEpochMs = (value: number | bigint | null): number | null => {
  if (value === null || value === 0 || value === 0n) {
    return null
  }
  const n = typeof value === "bigint" ? Number(value) : value
  if (!Number.isFinite(n) || n <= 0) {
    return null
  }
  // @usesocial/cli stores epoch milliseconds; normalize seconds if an older mirror used seconds.
  return n < 1e12 ? n * 1000 : n
}

const isShortPost = (text: string, minChars: number, minWords: number): boolean => {
  const words = text.split(/\s+/).filter((w) => w.length > 0)
  return text.length < minChars && words.length < minWords
}

const isTrivialReply = (text: string, minChars: number, minWords: number): boolean => {
  const trimmed = text.trim()
  if (TRIVIAL_ACK_RE.test(trimmed)) {
    return true
  }
  const words = trimmed.split(/\s+/).filter((w) => w.length > 0)
  return trimmed.length < minChars && words.length < minWords
}

const trimContextTurns = (turns: Array<Turn>, maxTurns: number, maxChars: number): Array<Turn> => {
  const sliced = turns.slice(-maxTurns)
  const kept: Array<Turn> = []
  let totalChars = 0

  for (let i = sliced.length - 1; i >= 0; i--) {
    const turn = sliced[i]
    if (!turn) {
      continue
    }
    if (kept.length > 0 && totalChars + turn.text.length > maxChars) {
      break
    }
    kept.push(turn)
    totalChars += turn.text.length
  }

  return kept.toReversed()
}

export type IngestXPostsOptions = {
  dbPath?: string
  account?: string
  includeReplies?: boolean
  scrub?: boolean
  since?: Date
  limit?: number
  minChars?: number
  minWords?: number
}

export type IngestSocialPostsStats = {
  dbPath: string
  rowsScanned: number
  droppedReposts: number
  droppedReplies: number
  droppedEmptyOrShort: number
  examplesExported: number
  stylometry: StylometryProfile
}

export type IngestSocialPostsResult = {
  examples: Array<CorpusExample>
  stats: IngestSocialPostsStats
}

type RawXTweetRow = {
  id: string
  created_at: number | bigint | null
  text: string | null
  in_reply_to_user_id: string | null
}

export const ingestXPosts = async (
  options: IngestXPostsOptions = {},
): Promise<IngestSocialPostsResult> => {
  const dbPath = options.dbPath ?? (await resolveSocialDBPath("x", options.account))
  const includeReplies = options.includeReplies ?? false
  const scrub = options.scrub ?? true
  const minChars = options.minChars ?? 20
  const minWords = options.minWords ?? 4
  const sinceMs = options.since?.getTime() ?? null

  const db = new Database(dbPath, { readonly: true })
  try {
    const rows = db
      .query<RawXTweetRow, []>(
        `
        SELECT id, created_at, text, in_reply_to_user_id
        FROM x_tweets
        ORDER BY created_at ASC, id ASC
      `,
      )
      .all()

    let droppedReposts = 0
    let droppedReplies = 0
    let droppedEmptyOrShort = 0
    const examples: Array<CorpusExample> = []

    for (const row of rows) {
      const raw = row.text?.trim() ?? ""
      if (!raw) {
        droppedEmptyOrShort++
        continue
      }
      if (RETWEET_RE.test(raw)) {
        droppedReposts++
        continue
      }
      if (!includeReplies && row.in_reply_to_user_id !== null && row.in_reply_to_user_id !== "") {
        droppedReplies++
        continue
      }

      const timestampMs = parseEpochMs(row.created_at)
      if (sinceMs !== null && timestampMs !== null && timestampMs < sinceMs) {
        continue
      }

      const cleaned = cleanPostText(raw, true)
      const text = scrub ? scrubContactDetails(cleaned) : cleaned
      if (!text || isShortPost(text, minChars, minWords)) {
        droppedEmptyOrShort++
        continue
      }

      const exampleInput: CorpusExampleInput = {
        context: "X post",
        id: `xpost_${row.id}`,
        messages: [],
        reply: text,
      }
      if (timestampMs !== null) {
        exampleInput.timestamp = new Date(timestampMs).toISOString()
      }
      examples.push(normalizeExample(exampleInput))
    }

    examples.sort((a, b) => {
      const ta = a.timestamp ? Date.parse(a.timestamp) : 0
      const tb = b.timestamp ? Date.parse(b.timestamp) : 0
      return ta - tb
    })

    const finalExamples =
      options.limit !== undefined && options.limit > 0 ? examples.slice(-options.limit) : examples

    return {
      examples: finalExamples,
      stats: {
        dbPath,
        droppedEmptyOrShort,
        droppedReplies,
        droppedReposts,
        examplesExported: finalExamples.length,
        rowsScanned: rows.length,
        stylometry: computeStylometry(finalExamples.map((e) => e.reply)),
      },
    }
  } finally {
    db.close()
  }
}

export type IngestLinkedInPostsOptions = {
  dbPath?: string
  account?: string
  scrub?: boolean
  since?: Date
  limit?: number
  minChars?: number
  minWords?: number
}

type RawLinkedInPostRow = {
  id: string
  created_at: number | bigint | null
  text: string | null
  is_repost: number | null
}

export const ingestLinkedInPosts = async (
  options: IngestLinkedInPostsOptions = {},
): Promise<IngestSocialPostsResult> => {
  const dbPath = options.dbPath ?? (await resolveSocialDBPath("linkedin", options.account))
  const scrub = options.scrub ?? true
  const minChars = options.minChars ?? 24
  const minWords = options.minWords ?? 5
  const sinceMs = options.since?.getTime() ?? null

  const db = new Database(dbPath, { readonly: true })
  try {
    const rows = db
      .query<RawLinkedInPostRow, []>(
        `
        SELECT id, created_at, text, is_repost
        FROM li_posts
        ORDER BY created_at ASC, id ASC
      `,
      )
      .all()

    let droppedReposts = 0
    let droppedEmptyOrShort = 0
    const examples: Array<CorpusExample> = []

    for (const row of rows) {
      if (row.is_repost === 1) {
        droppedReposts++
        continue
      }
      const raw = row.text?.trim() ?? ""
      if (!raw) {
        droppedEmptyOrShort++
        continue
      }

      const timestampMs = parseEpochMs(row.created_at)
      if (sinceMs !== null && timestampMs !== null && timestampMs < sinceMs) {
        continue
      }

      const cleaned = cleanPostText(raw, false)
      const text = scrub ? scrubContactDetails(cleaned) : cleaned
      if (!text || isShortPost(text, minChars, minWords)) {
        droppedEmptyOrShort++
        continue
      }

      const exampleInput: CorpusExampleInput = {
        context: "LinkedIn post",
        id: `lipost_${row.id}`,
        messages: [],
        reply: text,
      }
      if (timestampMs !== null) {
        exampleInput.timestamp = new Date(timestampMs).toISOString()
      }
      examples.push(normalizeExample(exampleInput))
    }

    examples.sort((a, b) => {
      const ta = a.timestamp ? Date.parse(a.timestamp) : 0
      const tb = b.timestamp ? Date.parse(b.timestamp) : 0
      return ta - tb
    })

    const finalExamples =
      options.limit !== undefined && options.limit > 0 ? examples.slice(-options.limit) : examples

    return {
      examples: finalExamples,
      stats: {
        dbPath,
        droppedEmptyOrShort,
        droppedReplies: 0,
        droppedReposts,
        examplesExported: finalExamples.length,
        rowsScanned: rows.length,
        stylometry: computeStylometry(finalExamples.map((e) => e.reply)),
      },
    }
  } finally {
    db.close()
  }
}

export type IngestLinkedInDMsOptions = {
  dbPath?: string
  account?: string
  includeGroups?: boolean
  scrub?: boolean
  since?: Date
  limit?: number
  burstWindowMs?: number
  maxContextTurns?: number
  minReplyChars?: number
  minReplyWords?: number
}

export type IngestLinkedInDMsStats = {
  dbPath: string
  chatsScanned: number
  chatsSkippedGroup: number
  rawMessagesScanned: number
  droppedFiltered: number
  droppedTrivial: number
  examplesExported: number
  stylometry: StylometryProfile
}

export type IngestLinkedInDMsResult = {
  examples: Array<CorpusExample>
  stats: IngestLinkedInDMsStats
}

type RawLinkedInMessageRow = {
  id: string
  chat_id: string
  created_at: number | bigint | null
  text: string | null
  is_sender: number | null
  is_deleted: number | null
  is_event: number | null
  is_hidden: number | null
  chat_type: string | null
}

export const ingestLinkedInDMs = async (
  options: IngestLinkedInDMsOptions = {},
): Promise<IngestLinkedInDMsResult> => {
  const dbPath = options.dbPath ?? (await resolveSocialDBPath("linkedin", options.account))
  const includeGroups = options.includeGroups ?? false
  const scrub = options.scrub ?? true
  const burstWindowMs = options.burstWindowMs ?? DEFAULT_BURST_WINDOW_MS
  const maxContextTurns = options.maxContextTurns ?? DEFAULT_MAX_CONTEXT_TURNS
  const minReplyChars = options.minReplyChars ?? 12
  const minReplyWords = options.minReplyWords ?? 2
  const sinceMs = options.since?.getTime() ?? null

  const db = new Database(dbPath, { readonly: true })
  try {
    const rows = db
      .query<RawLinkedInMessageRow, []>(
        `
        SELECT
          m.id AS id,
          m.chat_id AS chat_id,
          m.created_at AS created_at,
          m.text AS text,
          m.is_sender AS is_sender,
          m.is_deleted AS is_deleted,
          m.is_event AS is_event,
          m.is_hidden AS is_hidden,
          c.type AS chat_type
        FROM li_messages m
        LEFT JOIN li_conversations c ON c.chat_id = m.chat_id
        ORDER BY m.chat_id ASC, m.created_at ASC, m.id ASC
      `,
      )
      .all()

    type NormalizedMsg = {
      id: string
      role: "me" | "them"
      text: string
      timestampMs: number | null
    }

    const byChat = new Map<string, Array<NormalizedMsg>>()
    const skippedGroupChats = new Set<string>()
    let rawMessagesScanned = 0
    let droppedFiltered = 0

    for (const row of rows) {
      if (!includeGroups && row.chat_type === "group") {
        skippedGroupChats.add(row.chat_id)
        continue
      }
      rawMessagesScanned++

      if (row.is_deleted === 1 || row.is_event === 1 || row.is_hidden === 1) {
        droppedFiltered++
        continue
      }

      const cleaned = row.text ? cleanPostText(row.text, false) : ""
      if (!cleaned) {
        droppedFiltered++
        continue
      }

      const list = byChat.get(row.chat_id) ?? []
      list.push({
        id: row.id,
        role: row.is_sender === 1 ? "me" : "them",
        text: cleaned,
        timestampMs: parseEpochMs(row.created_at),
      })
      byChat.set(row.chat_id, list)
    }

    type MergedTurn = {
      role: "me" | "them"
      text: string
      startMs: number | null
      endMs: number | null
      lastMessageId: string
    }

    const examples: Array<CorpusExample> = []
    let droppedTrivial = 0

    for (const msgs of byChat.values()) {
      if (!msgs.some((m) => m.role === "me") || !msgs.some((m) => m.role === "them")) {
        continue
      }

      const turns: Array<MergedTurn> = []
      for (const msg of msgs) {
        const prev = turns.at(-1)
        const withinBurst =
          prev !== undefined &&
          prev.role === msg.role &&
          (prev.endMs === null ||
            msg.timestampMs === null ||
            msg.timestampMs - prev.endMs <= burstWindowMs)

        if (withinBurst && prev) {
          prev.text = `${prev.text}\n${msg.text}`
          prev.endMs = msg.timestampMs ?? prev.endMs
          prev.lastMessageId = msg.id
        } else {
          turns.push({
            endMs: msg.timestampMs,
            lastMessageId: msg.id,
            role: msg.role,
            startMs: msg.timestampMs,
            text: msg.text,
          })
        }
      }

      for (let i = 1; i < turns.length; i++) {
        const current = turns[i]
        if (!current || current.role !== "me") {
          continue
        }
        if (sinceMs !== null && current.endMs !== null && current.endMs < sinceMs) {
          continue
        }

        const windowTurns: Array<Turn> = []
        let anchorMs = current.startMs

        for (let j = i - 1; j >= 0 && windowTurns.length < maxContextTurns; j--) {
          const prev = turns[j]
          if (!prev) {
            break
          }
          if (
            anchorMs !== null &&
            prev.endMs !== null &&
            anchorMs - prev.endMs > DEFAULT_CONVERSATION_GAP_MS
          ) {
            break
          }
          windowTurns.push({
            role: prev.role,
            text: scrub ? scrubContactDetails(prev.text) : prev.text,
          })
          anchorMs = prev.startMs
        }

        if (windowTurns.length === 0) {
          continue
        }

        const contextTurns = trimContextTurns(
          windowTurns.toReversed(),
          maxContextTurns,
          DEFAULT_MAX_CONTEXT_CHARS,
        )

        if (contextTurns.at(-1)?.role !== "them") {
          continue
        }

        const scrubbedReply = scrub ? scrubContactDetails(current.text) : current.text
        if (isTrivialReply(scrubbedReply, minReplyChars, minReplyWords)) {
          droppedTrivial++
          continue
        }

        const exampleInput: CorpusExampleInput = {
          context: "LinkedIn DM",
          id: `lidm_${current.lastMessageId}`,
          messages: contextTurns,
          reply: scrubbedReply,
        }
        if (current.endMs !== null) {
          exampleInput.timestamp = new Date(current.endMs).toISOString()
        }
        examples.push(normalizeExample(exampleInput))
      }
    }

    examples.sort((a, b) => {
      const ta = a.timestamp ? Date.parse(a.timestamp) : 0
      const tb = b.timestamp ? Date.parse(b.timestamp) : 0
      return ta - tb
    })

    const finalExamples =
      options.limit !== undefined && options.limit > 0 ? examples.slice(-options.limit) : examples

    return {
      examples: finalExamples,
      stats: {
        chatsScanned: byChat.size,
        chatsSkippedGroup: skippedGroupChats.size,
        dbPath,
        droppedFiltered,
        droppedTrivial,
        examplesExported: finalExamples.length,
        rawMessagesScanned,
        stylometry: computeStylometry(finalExamples.map((e) => e.reply)),
      },
    }
  } finally {
    db.close()
  }
}
