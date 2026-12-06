import { Database } from "bun:sqlite"
import { mkdtemp, rm } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"

import { afterEach, describe, expect, test } from "bun:test"

import { ingestLinkedInDMs, ingestLinkedInPosts, ingestXPosts } from "./social.ts"

const tempDirs: Array<string> = []

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()
    if (dir) {
      await rm(dir, { force: true, recursive: true })
    }
  }
})

const createTempDB = async (name: string): Promise<string> => {
  const dir = await mkdtemp(join(tmpdir(), "ghostwriter-social-test-"))
  tempDirs.push(dir)
  return join(dir, name)
}

describe("social ingest adapters", () => {
  test("ingestXPosts filters retweets, replies by default, t.co links, and scrubs PII", async () => {
    const dbPath = await createTempDB("x.db")
    const db = new Database(dbPath)
    db.run(`
      CREATE TABLE x_tweets (
        id TEXT PRIMARY KEY,
        created_at INTEGER,
        text TEXT,
        in_reply_to_user_id TEXT
      )
    `)

    const insert = db.prepare(
      "INSERT INTO x_tweets (id, created_at, text, in_reply_to_user_id) VALUES (?, ?, ?, ?)",
    )
    const t0 = Date.UTC(2026, 9, 1, 12, 0, 0)
    insert.run("1", t0, "RT @someone: this is a retweet and should be dropped", null)
    insert.run("2", t0 + 1000, "@friend yeah totally agree with that take", "user_99")
    insert.run(
      "3",
      t0 + 2000,
      "just shipped ghostwriter in pure ts — trains a voice lora on tinker https://t.co/abc123",
      null,
    )
    insert.run("4", t0 + 3000, "dm me at founder@example.com if you want early access", null)
    insert.run("5", t0 + 4000, "lol", null)
    db.close()

    const result = await ingestXPosts({ dbPath })
    expect(result.stats.droppedReposts).toBe(1)
    expect(result.stats.droppedReplies).toBe(1)
    expect(result.stats.droppedEmptyOrShort).toBe(1)
    expect(result.examples.length).toBe(2)
    expect(result.examples[0]?.id).toBe("xpost_3")
    expect(result.examples[0]?.messages).toEqual([])
    expect(result.examples[0]?.context).toBe("X post")
    expect(result.examples[0]?.reply).not.toContain("t.co")
    expect(result.examples[1]?.reply).toContain("[email]")
    expect(result.examples[1]?.reply).not.toContain("founder@example.com")

    const withReplies = await ingestXPosts({ dbPath, includeReplies: true })
    expect(withReplies.examples.length).toBe(3)
  })

  test("ingestLinkedInDMs merges bursts, filters groups and deleted rows, and scrubs PII", async () => {
    const dbPath = await createTempDB("linkedin.db")
    const db = new Database(dbPath)
    db.run(`
      CREATE TABLE li_conversations (
        chat_id TEXT PRIMARY KEY,
        type TEXT
      );
      CREATE TABLE li_messages (
        id TEXT PRIMARY KEY,
        chat_id TEXT,
        created_at INTEGER,
        text TEXT,
        is_sender INTEGER,
        is_deleted INTEGER,
        is_event INTEGER,
        is_hidden INTEGER
      );
    `)

    db.run("INSERT INTO li_conversations (chat_id, type) VALUES ('c1', '1to1'), ('c2', 'group')")
    const insert = db.prepare(
      "INSERT INTO li_messages (id, chat_id, created_at, text, is_sender, is_deleted, is_event, is_hidden) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
    )
    const t0 = Date.UTC(2026, 9, 10, 15, 0, 0)
    insert.run("m1", "c1", t0, "hey saw your launch, are you free to chat Thursday?", 0, 0, 0, 0)
    insert.run("m2", "c1", t0 + 60_000, "yeah totally down", 1, 0, 0, 0)
    insert.run(
      "m3",
      "c1",
      t0 + 90_000,
      "email me at me@example.com and we can lock in a time",
      1,
      0,
      0,
      0,
    )
    insert.run("m4", "c1", t0 + 120_000, "deleted message", 1, 1, 0, 0)
    insert.run("m5", "c2", t0, "group intro message", 0, 0, 0, 0)
    insert.run("m6", "c2", t0 + 60_000, "thanks for looping me into this group thread", 1, 0, 0, 0)
    db.close()

    const result = await ingestLinkedInDMs({ dbPath })
    expect(result.stats.chatsSkippedGroup).toBe(1)
    expect(result.stats.droppedFiltered).toBe(1)
    expect(result.examples.length).toBe(1)
    expect(result.examples[0]?.context).toBe("LinkedIn DM")
    expect(result.examples[0]?.messages).toEqual([
      { role: "them", text: "hey saw your launch, are you free to chat Thursday?" },
    ])
    expect(result.examples[0]?.reply).toBe(
      "yeah totally down\nemail me at [email] and we can lock in a time",
    )
  })

  test("ingestLinkedInPosts skips reposts and exports standalone posts", async () => {
    const dbPath = await createTempDB("linkedin-posts.db")
    const db = new Database(dbPath)
    db.run(`
      CREATE TABLE li_posts (
        id TEXT PRIMARY KEY,
        created_at INTEGER,
        text TEXT,
        is_repost INTEGER
      )
    `)
    const insert = db.prepare(
      "INSERT INTO li_posts (id, created_at, text, is_repost) VALUES (?, ?, ?, ?)",
    )
    const t0 = Date.UTC(2026, 9, 12, 10, 0, 0)
    insert.run("p1", t0, "reposted someone else's update", 1)
    insert.run("p2", t0 + 1000, "We built a pure TypeScript pipeline for personal voice LoRAs.", 0)
    db.close()

    const result = await ingestLinkedInPosts({ dbPath })
    expect(result.stats.droppedReposts).toBe(1)
    expect(result.examples.length).toBe(1)
    expect(result.examples[0]?.id).toBe("lipost_p2")
    expect(result.examples[0]?.context).toBe("LinkedIn post")
    expect(result.examples[0]?.messages).toEqual([])
  })
})
