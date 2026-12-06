import { Database } from "bun:sqlite"
import { copyFile, mkdtemp, rm } from "node:fs/promises"
import { homedir, tmpdir } from "node:os"
import { join } from "node:path"

import { computeStylometry, normalizeExample } from "./corpus.ts"
import type { CorpusExample, CorpusExampleInput, StylometryProfile, Turn } from "./corpus.ts"
import { scrubContactDetails } from "./scrub.ts"

export const DEFAULT_IMESSAGE_DB = join(homedir(), "Library", "Messages", "chat.db")

// Apple Core Data epoch: 2001-01-01T00:00:00.000Z in Unix milliseconds.
const APPLE_EPOCH_MS = 978_307_200_000

const DEFAULT_BURST_WINDOW_MS = 5 * 60 * 1000
const DEFAULT_CONVERSATION_GAP_MS = 24 * 60 * 60 * 1000
const DEFAULT_MAX_CONTEXT_TURNS = 6
const DEFAULT_MAX_CONTEXT_CHARS = 1600

// Tapbacks stored as legacy plain text before associated_message_type filtering.
const LEGACY_TAPBACK_RE =
  /^(?:Liked|Loved|Disliked|Laughed at|Emphasized|Questioned)\s+[“"][\s\S]*[”"]$/

const SHORT_CODE_HANDLE_RE = /^\d{4,6}$/

const AUTOMATED_TEXT_RE =
  /\b(?:verification code|security code|one-time (?:code|passcode|password)|two-factor|2fa code|is your (?:\w+\s+)?code|do not share this code|reply stop to|msg\s*&\s*data rates|text stop to opt out|your parcel|delivery alert)\b/i

const TRIVIAL_ACK_RE =
  /^(?:k|kk|ok|okay|okey|yes|yeah|yep|yup|ya|no|nah|nope|lol|lmao|lmfao|haha|hahaha|hehe|thx|thanks|ty|tyty|np|bet|word|cool|nice|sure|true|same|yup|gotcha|sounds good|for sure|omw|brb|gn|gm)[.!?]*$/i

export class FullDiskAccessError extends Error {
  readonly dbPath: string

  constructor(dbPath: string, cause?: unknown) {
    super(
      `Cannot read iMessage database at ${dbPath}. Grant Full Disk Access to your terminal in macOS System Settings → Privacy & Security → Full Disk Access, or pass --db <path> to a copied chat.db.`,
    )
    this.name = "FullDiskAccessError"
    this.dbPath = dbPath
    this.cause = cause
  }
}

const findSubsequence = (haystack: Uint8Array, needle: Uint8Array, fromIndex = 0): number => {
  const limit = haystack.length - needle.length
  for (let i = fromIndex; i <= limit; i++) {
    let matched = true
    for (let j = 0; j < needle.length; j++) {
      if (haystack[i + j] !== needle[j]) {
        matched = false
        break
      }
    }
    if (matched) {
      return i
    }
  }
  return -1
}

const NSSTRING_MARKER = new TextEncoder().encode("NSString")
const UTF8_DECODER = new TextDecoder("utf-8", { fatal: false })

// Decodes the UTF-8 message string out of macOS Messages.app `attributedBody` typedstream blobs.
// On macOS Ventura+, most sent/received messages leave `message.text` NULL and store an archived
// NSAttributedString in `attributedBody`.
export const decodeAttributedBody = (blob: Uint8Array | null | undefined): string | null => {
  if (!blob || blob.length === 0) {
    return null
  }

  const markerIndex = findSubsequence(blob, NSSTRING_MARKER)
  if (markerIndex === -1) {
    return null
  }

  // Locate the typedstream '+' (0x2b) marker indicating the start of the UTF-8 byte string.
  let plusIndex = -1
  const searchEnd = Math.min(blob.length - 1, markerIndex + 40)
  for (let i = markerIndex + NSSTRING_MARKER.length; i < searchEnd; i++) {
    if (blob[i] === 0x2b) {
      plusIndex = i
      break
    }
  }

  if (plusIndex === -1 || plusIndex + 1 >= blob.length) {
    return null
  }

  let cursor = plusIndex + 1
  const firstByte = blob[cursor]
  if (firstByte === undefined) {
    return null
  }
  let byteLength: number

  if (firstByte < 0x80) {
    byteLength = firstByte
    cursor += 1
  } else if (firstByte === 0x81) {
    if (cursor + 2 >= blob.length) {
      return null
    }
    const view = new DataView(blob.buffer, blob.byteOffset + cursor + 1, 2)
    byteLength = view.getUint16(0, true)
    cursor += 3
  } else if (firstByte === 0x82) {
    if (cursor + 4 >= blob.length) {
      return null
    }
    const view = new DataView(blob.buffer, blob.byteOffset + cursor + 1, 4)
    byteLength = view.getUint32(0, true)
    cursor += 5
  } else {
    return null
  }

  if (byteLength <= 0 || cursor + byteLength > blob.length) {
    return null
  }

  const text = UTF8_DECODER.decode(blob.subarray(cursor, cursor + byteLength))
  const cleaned = cleanMessageText(text)
  return cleaned.length > 0 ? cleaned : null
}

const cleanMessageText = (raw: string): string =>
  raw.replaceAll("\uFFFC", "").replaceAll("\uFFFD", "").replaceAll(/\r\n?/g, "\n").trim()

export const appleDateToUnixMs = (appleDate: number | bigint | null): number | null => {
  if (appleDate === null || appleDate === 0 || appleDate === 0n) {
    return null
  }
  const numeric = typeof appleDate === "bigint" ? Number(appleDate) : appleDate
  if (!Number.isFinite(numeric) || numeric <= 0) {
    return null
  }
  // macOS High Sierra+ stores nanoseconds since 2001-01-01; older databases stored seconds.
  const msOffset = numeric > 1e12 ? Math.floor(numeric / 1e6) : Math.floor(numeric * 1000)
  return APPLE_EPOCH_MS + msOffset
}

export type IngestIMessageOptions = {
  dbPath?: string
  includeGroups?: boolean
  scrub?: boolean
  since?: Date
  limit?: number
  burstWindowMs?: number
  maxContextTurns?: number
  minReplyChars?: number
  minReplyWords?: number
}

export type IngestIMessageStats = {
  dbPath: string
  chatsScanned: number
  chatsSkippedGroup: number
  chatsSkippedAutomated: number
  rawMessagesScanned: number
  droppedTapbacks: number
  droppedEmpty: number
  droppedAutomated: number
  droppedTrivial: number
  examplesExported: number
  stylometry: StylometryProfile
}

export type IngestIMessageResult = {
  examples: Array<CorpusExample>
  stats: IngestIMessageStats
}

type RawChatRow = {
  chat_id: number
  style: number | null
  chat_identifier: string | null
  participant_count: number
}

type RawMessageRow = {
  message_id: number
  chat_id: number
  is_from_me: number
  text: string | null
  attributed_body: Uint8Array | null
  date: number | bigint | null
  associated_message_type: number | null
}

const isTrivialReply = (text: string, minChars: number, minWords: number): boolean => {
  const trimmed = text.trim()
  if (TRIVIAL_ACK_RE.test(trimmed)) {
    return true
  }
  const words = trimmed.split(/\s+/).filter((w) => w.length > 0)
  return trimmed.length < minChars && words.length < minWords
}

const isPermissionError = (error: unknown): boolean => {
  const message = error instanceof Error ? error.message : String(error)
  return /EACCES|EPERM|operation not permitted|unable to open database|authorization denied/i.test(
    message,
  )
}

const copyDatabaseSnapshot = async (
  sourcePath: string,
): Promise<{ dir: string; dbPath: string }> => {
  const dir = await mkdtemp(join(tmpdir(), "voice-lm-imessage-"))
  const dbPath = join(dir, "chat.db")

  try {
    await copyFile(sourcePath, dbPath)
    for (const suffix of ["-wal", "-shm"]) {
      try {
        await copyFile(`${sourcePath}${suffix}`, `${dbPath}${suffix}`)
      } catch {
        // WAL/SHM sidecars are optional depending on SQLite journal mode.
      }
    }
    return { dbPath, dir }
  } catch (error) {
    await rm(dir, { force: true, recursive: true })
    if (isPermissionError(error)) {
      throw new FullDiskAccessError(sourcePath, error)
    }
    throw error
  }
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

export const ingestIMessage = async (
  options: IngestIMessageOptions = {},
): Promise<IngestIMessageResult> => {
  const dbPath = options.dbPath ?? DEFAULT_IMESSAGE_DB
  const includeGroups = options.includeGroups ?? false
  const scrub = options.scrub ?? true
  const burstWindowMs = options.burstWindowMs ?? DEFAULT_BURST_WINDOW_MS
  const maxContextTurns = options.maxContextTurns ?? DEFAULT_MAX_CONTEXT_TURNS
  const minReplyChars = options.minReplyChars ?? 12
  const minReplyWords = options.minReplyWords ?? 2
  const sinceMs = options.since?.getTime() ?? null

  const snapshot = await copyDatabaseSnapshot(dbPath)
  let db: Database | undefined

  try {
    try {
      db = new Database(snapshot.dbPath, { readonly: true })
    } catch (error) {
      if (isPermissionError(error)) {
        throw new FullDiskAccessError(dbPath, error)
      }
      throw error
    }

    const chats = db
      .query<RawChatRow, []>(
        `
        SELECT
          c.ROWID AS chat_id,
          c.style AS style,
          c.chat_identifier AS chat_identifier,
          COUNT(chj.handle_id) AS participant_count
        FROM chat c
        LEFT JOIN chat_handle_join chj ON chj.chat_id = c.ROWID
        GROUP BY c.ROWID
      `,
      )
      .all()

    const eligibleChatIds = new Set<number>()
    let chatsSkippedGroup = 0
    let chatsSkippedAutomated = 0

    for (const chat of chats) {
      const isGroup = chat.style === 43 || chat.participant_count > 1
      if (isGroup && !includeGroups) {
        chatsSkippedGroup++
        continue
      }
      if (chat.chat_identifier && SHORT_CODE_HANDLE_RE.test(chat.chat_identifier.trim())) {
        chatsSkippedAutomated++
        continue
      }
      eligibleChatIds.add(chat.chat_id)
    }

    const rows = db
      .query<RawMessageRow, []>(
        `
        SELECT
          m.ROWID AS message_id,
          cmj.chat_id AS chat_id,
          m.is_from_me AS is_from_me,
          m.text AS text,
          m.attributedBody AS attributed_body,
          m.date AS date,
          m.associated_message_type AS associated_message_type
        FROM message m
        INNER JOIN chat_message_join cmj ON cmj.message_id = m.ROWID
        ORDER BY cmj.chat_id ASC, m.date ASC, m.ROWID ASC
      `,
      )
      .all()

    type NormalizedMsg = {
      id: number
      role: "me" | "them"
      text: string
      timestampMs: number | null
    }

    const byChat = new Map<number, Array<NormalizedMsg>>()
    let rawMessagesScanned = 0
    let droppedTapbacks = 0
    let droppedEmpty = 0
    let droppedAutomated = 0

    for (const row of rows) {
      if (!eligibleChatIds.has(row.chat_id)) {
        continue
      }
      rawMessagesScanned++

      if (row.associated_message_type !== null && row.associated_message_type !== 0) {
        droppedTapbacks++
        continue
      }

      const rawText =
        (row.text ? cleanMessageText(row.text) : "") ||
        decodeAttributedBody(row.attributed_body) ||
        ""

      if (!rawText) {
        droppedEmpty++
        continue
      }

      if (LEGACY_TAPBACK_RE.test(rawText)) {
        droppedTapbacks++
        continue
      }

      if (AUTOMATED_TEXT_RE.test(rawText)) {
        droppedAutomated++
        continue
      }

      const timestampMs = appleDateToUnixMs(row.date)
      const list = byChat.get(row.chat_id) ?? []
      list.push({
        id: row.message_id,
        role: row.is_from_me === 1 ? "me" : "them",
        text: rawText,
        timestampMs,
      })
      byChat.set(row.chat_id, list)
    }

    type MergedTurn = {
      role: "me" | "them"
      text: string
      startMs: number | null
      endMs: number | null
      lastMessageId: number
    }

    const examples: Array<CorpusExample> = []
    let droppedTrivial = 0

    for (const msgs of byChat.values()) {
      // Skip one-way chats where the user never replied.
      if (!msgs.some((m) => m.role === "me") || !msgs.some((m) => m.role === "them")) {
        continue
      }

      // Merge rapid multi-message bursts from the same speaker into one multi-line turn.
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

        // Gather recent conversation window ending on `them`, stopping at >24h session gaps.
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
          id: `imsg_${current.lastMessageId}`,
          messages: contextTurns,
          reply: scrubbedReply,
        }
        if (current.endMs !== null) {
          exampleInput.timestamp = new Date(current.endMs).toISOString()
        }
        examples.push(normalizeExample(exampleInput))
      }
    }

    // Sort chronologically so downstream files are tidy and reproducible.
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
        chatsScanned: eligibleChatIds.size,
        chatsSkippedAutomated,
        chatsSkippedGroup,
        dbPath,
        droppedAutomated,
        droppedEmpty,
        droppedTapbacks,
        droppedTrivial,
        examplesExported: finalExamples.length,
        rawMessagesScanned,
        stylometry: computeStylometry(finalExamples.map((e) => e.reply)),
      },
    }
  } finally {
    db?.close()
    await rm(snapshot.dir, { force: true, recursive: true })
  }
}
