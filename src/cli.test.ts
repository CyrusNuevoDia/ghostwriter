import { describe, expect, test } from "bun:test"
import { mkdtemp, rm } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"

import { runCLI } from "./cli.ts"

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
})
