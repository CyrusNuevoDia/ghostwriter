import { Database } from "bun:sqlite"
import { describe, expect, test } from "bun:test"
import { mkdtemp, rm } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"

import { appleDateToUnixMs, decodeAttributedBody, ingestIMessage } from "./imessage.ts"

const buildTypedstreamNSString = (text: string): Uint8Array => {
  const prefix = new TextEncoder().encode(
    "streamtyped\u0004NSAttributedString\u0000NSString\u0001\u0094\u0084\u0001+",
  )
  const body = new TextEncoder().encode(text)
  let lengthBytes: Uint8Array
  if (body.length < 0x80) {
    lengthBytes = new Uint8Array([body.length])
  } else if (body.length <= 0xff_ff) {
    lengthBytes = new Uint8Array(3)
    lengthBytes[0] = 0x81
    new DataView(lengthBytes.buffer).setUint16(1, body.length, true)
  } else {
    lengthBytes = new Uint8Array(5)
    lengthBytes[0] = 0x82
    new DataView(lengthBytes.buffer).setUint32(1, body.length, true)
  }
  const suffix = new Uint8Array([0x86, 0x84, 0x02, 0x69, 0x49])
  const out = new Uint8Array(prefix.length + lengthBytes.length + body.length + suffix.length)
  out.set(prefix, 0)
  out.set(lengthBytes, prefix.length)
  out.set(body, prefix.length + lengthBytes.length)
  out.set(suffix, prefix.length + lengthBytes.length + body.length)
  return out
}

const toAppleNs = (iso: string): bigint => {
  const appleEpochMs = 978_307_200_000
  return BigInt(Date.parse(iso) - appleEpochMs) * 1_000_000n
}

describe("decodeAttributedBody", () => {
  test("decodes short, medium (0x81 uint16), and UTF-8 emoji typedstream strings", () => {
    expect(decodeAttributedBody(buildTypedstreamNSString("yo down for ramen 🍜"))).toBe(
      "yo down for ramen 🍜",
    )

    const medium = "a".repeat(260)
    expect(decodeAttributedBody(buildTypedstreamNSString(medium))).toBe(medium)

    expect(decodeAttributedBody(buildTypedstreamNSString("\uFFFC"))).toBeNull()
  })
})

describe("appleDateToUnixMs", () => {
  test("handles both modern nanoseconds and legacy seconds", () => {
    const iso = "2026-11-15T18:42:00.000Z"
    const ns = toAppleNs(iso)
    expect(appleDateToUnixMs(ns)).toBe(Date.parse(iso))

    const sec = Number(ns / 1_000_000_000n)
    expect(appleDateToUnixMs(sec)).toBe(Date.parse(iso))
  })
})

describe("ingestIMessage", () => {
  test("merges bursts, decodes attributedBody, drops tapbacks/groups/2FA/acks, and scrubs PII", async () => {
    const dir = await mkdtemp(join(tmpdir(), "voice-lm-imsg-test-"))
    const dbPath = join(dir, "chat.db")

    try {
      const db = new Database(dbPath)
      db.run(`
        CREATE TABLE chat (ROWID INTEGER PRIMARY KEY, style INTEGER, chat_identifier TEXT);
        CREATE TABLE chat_handle_join (chat_id INTEGER, handle_id INTEGER);
        CREATE TABLE message (
          ROWID INTEGER PRIMARY KEY,
          is_from_me INTEGER,
          text TEXT,
          attributedBody BLOB,
          date INTEGER,
          associated_message_type INTEGER
        );
        CREATE TABLE chat_message_join (chat_id INTEGER, message_id INTEGER);
      `)

      // Chat 1: 1:1 DM
      db.run("INSERT INTO chat VALUES (1, 45, '+14155550100')")
      db.run("INSERT INTO chat_handle_join VALUES (1, 1)")
      // Chat 2: Group chat (skipped by default)
      db.run("INSERT INTO chat VALUES (2, 43, 'chat12345')")
      db.run("INSERT INTO chat_handle_join VALUES (2, 1), (2, 2)")
      // Chat 3: SMS short code (skipped)
      db.run("INSERT INTO chat VALUES (3, 45, '22000')")
      db.run("INSERT INTO chat_handle_join VALUES (3, 3)")

      const addMsg = (
        id: number,
        chatId: number,
        fromMe: number,
        text: string | null,
        body: Uint8Array | null,
        iso: string,
        assoc = 0,
      ) => {
        db.run("INSERT INTO message VALUES (?, ?, ?, ?, ?, ?)", [
          id,
          fromMe,
          text,
          body,
          toAppleNs(iso),
          assoc,
        ])
        db.run("INSERT INTO chat_message_join VALUES (?, ?)", [chatId, id])
      }

      // Turn 1: them asks question (via attributedBody, text IS NULL)
      addMsg(
        1,
        1,
        0,
        null,
        buildTypedstreamNSString("hey are you free tonight? call me at 415-555-0199"),
        "2026-11-15T18:00:00.000Z",
      )
      // Tapback (should be dropped)
      addMsg(2, 1, 1, 'Liked "hey are you free tonight?"', null, "2026-11-15T18:00:10.000Z", 2001)
      // Burst reply from me (2 messages 20 seconds apart -> merged with \n)
      addMsg(3, 1, 1, "yeah after 7", null, "2026-11-15T18:01:00.000Z")
      addMsg(
        4,
        1,
        1,
        null,
        buildTypedstreamNSString("email me at me@example.com for the address"),
        "2026-11-15T18:01:20.000Z",
      )
      // Follow-up from them + trivial 1-word ack (should be dropped)
      addMsg(5, 1, 0, "cool see you then", null, "2026-11-15T18:02:00.000Z")
      addMsg(6, 1, 1, "ok", null, "2026-11-15T18:02:10.000Z")

      // Group chat message (skipped by default)
      addMsg(7, 2, 0, "dinner tonight?", null, "2026-11-15T19:00:00.000Z")
      addMsg(8, 2, 1, "count me in for dinner", null, "2026-11-15T19:01:00.000Z")

      // Short-code 2FA message (skipped)
      addMsg(9, 3, 0, "Your verification code is 123456", null, "2026-11-15T19:05:00.000Z")

      db.close()

      const res = await ingestIMessage({ dbPath })
      expect(res.stats.chatsScanned).toBe(1)
      expect(res.stats.chatsSkippedGroup).toBe(1)
      expect(res.stats.chatsSkippedAutomated).toBe(1)
      expect(res.stats.droppedTapbacks).toBe(1)
      expect(res.stats.droppedTrivial).toBe(1)
      expect(res.examples.length).toBe(1)

      const example = res.examples[0]!
      expect(example.messages).toEqual([
        { role: "them", text: "hey are you free tonight? call me at [phone]" },
      ])
      expect(example.reply).toBe("yeah after 7\nemail me at [email] for the address")
      expect("conversation_id" in example).toBe(false)

      // Opt-in to group chats
      const withGroups = await ingestIMessage({ dbPath, includeGroups: true })
      expect(withGroups.examples.length).toBe(2)
    } finally {
      await rm(dir, { force: true, recursive: true })
    }
  })
})
