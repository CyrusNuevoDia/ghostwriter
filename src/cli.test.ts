import { describe, expect, test } from "bun:test"
import { mkdtemp, rm } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"

import { runCLI } from "./cli.ts"
import { appendDraftLog, hashDraftText, readStoredDPOPairs } from "./feedback.ts"

describe("cli", () => {
  test("check returns 0 on clean reply and 1 on AI slop", async () => {
    const dir = await mkdtemp(join(tmpdir(), "voice-lm-cli-"))
    try {
      const okCode = await runCLI([
        "check",
        "yeah down for ramen at 7",
        "--state-dir",
        dir,
        "--json",
      ])
      expect(okCode).toBe(0)

      const failCode = await runCLI([
        "check",
        "Certainly! It's not just dinner, it's a paradigm shift.",
        "--state-dir",
        dir,
        "--json",
      ])
      expect(failCode).toBe(1)

      const statusCode = await runCLI(["status", "--state-dir", dir, "--json"])
      expect(statusCode).toBe(0)
    } finally {
      await rm(dir, { force: true, recursive: true })
    }
  })

  test("feedback records deferred agent ranking and rubric show succeeds", async () => {
    const dir = await mkdtemp(join(tmpdir(), "voice-lm-cli-fb-"))
    try {
      await appendDraftLog(dir, {
        candidates: [
          {
            hash: hashDraftText("Certainly, I can meet at 7!"),
            index: 0,
            text: "Certainly, I can meet at 7!",
            violations: ["ai_opener"],
            voiceGateOk: false,
          },
          {
            hash: hashDraftText("yeah 7 works"),
            index: 1,
            text: "yeah 7 works",
            violations: [],
            voiceGateOk: true,
          },
        ],
        createdAt: new Date().toISOString(),
        draftId: "dft_cli_001",
        messages: [{ role: "them", text: "7pm?" }],
        mode: "fast",
        model: "tinker://run/sampler_weights/v1",
        winnerIndex: 1,
      })

      const fbCode = await runCLI([
        "feedback",
        "dft_cli_001",
        "--ranking",
        "1,0",
        "--final",
        "yeah 7 works for me",
        "--state-dir",
        dir,
        "--json",
      ])
      expect(fbCode).toBe(0)

      const pairs = await readStoredDPOPairs(dir)
      expect(pairs.length).toBeGreaterThanOrEqual(2)

      const rubricCode = await runCLI(["rubric", "show", "--state-dir", dir, "--json"])
      expect(rubricCode).toBe(0)
    } finally {
      await rm(dir, { force: true, recursive: true })
    }
  })
})
