import { mkdtemp, rm } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"

import { afterEach, describe, expect, test } from "bun:test"

import {
  appendRubricRules,
  bootstrapCI95,
  distillRubricFromFeedback,
  parseRubricMarkdown,
  readRubric,
  runBlindAuthorshipEval,
} from "./judge.ts"

const tempDirs: Array<string> = []

const makeTempDir = async (): Promise<string> => {
  const dir = await mkdtemp(join(tmpdir(), "ghostwriter-judge-"))
  tempDirs.push(dir)
  return dir
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()
    if (dir) {
      await rm(dir, { force: true, recursive: true })
    }
  }
})

describe("rubric markdown round-trip and deduplication", () => {
  test("parses, appends, and deduplicates severe and mild rules", async () => {
    const dir = await makeTempDir()
    const first = await appendRubricRules(dir, [
      { addedAt: "2026-12-06", severity: "severe", text: "Never open with Sure! or Certainly!" },
      {
        addedAt: "2026-12-06",
        severity: "mild",
        text: "Prefer lowercase starts for casual replies",
      },
    ])
    expect(first.added).toBe(2)

    const second = await appendRubricRules(dir, [
      { severity: "severe", text: "never open with sure! or certainly!" },
      { severity: "mild", text: "Drop trailing periods on one-line texts" },
    ])
    expect(second.added).toBe(1)

    const loaded = await readRubric(dir)
    expect(loaded.severe).toHaveLength(1)
    expect(loaded.mild).toHaveLength(2)
    expect(parseRubricMarkdown(loaded.raw).mild[1]?.text).toBe(
      "Drop trailing periods on one-line texts",
    )
  })
})

describe("blind A/B authorship eval and diff distillation", () => {
  test("computes distinguishability, bootstrap CI, and violation averages", async () => {
    const items = [
      {
        aiDraft: "Sure, let's meet at 8.",
        id: "ex_1",
        realReply: "yeah 8 works",
        threadText: "8?",
      },
      { aiDraft: "yeah 9 works", id: "ex_2", realReply: "9 is good", threadText: "9?" },
      { aiDraft: "omw now", id: "ex_3", realReply: "heading over", threadText: "eta?" },
      { aiDraft: "sounds good", id: "ex_4", realReply: "cool", threadText: "tuesday?" },
    ]

    // Mock judge that always guesses "tie" for indistinguishable drafts except ex_1 where it spots "Sure,"
    const report = await runBlindAuthorshipEval({
      complete: async (prompt) => {
        if (prompt.includes("Sure, let's meet at 8.")) {
          const isA = prompt.includes("<candidate_a>\nSure, let's meet at 8.")
          return JSON.stringify({
            human_guess: isA ? "B" : "A",
            mild_violations_a: [],
            mild_violations_b: [],
            reason: "Spotted formal AI opener.",
            severe_violations_a: isA ? ["AI opener"] : [],
            severe_violations_b: isA ? [] : ["AI opener"],
          })
        }
        return JSON.stringify({
          human_guess: "tie",
          mild_violations_a: [],
          mild_violations_b: [],
          reason: "Both match the user's brief casual voice.",
          severe_violations_a: [],
          severe_violations_b: [],
        })
      },
      items,
      referenceSamples: ["yeah down", "omw 5m", "lmk when ur free"],
    })

    expect(report.evaluatedCount).toBe(4)
    expect(report.correctHumanGuesses).toBe(1)
    expect(report.ties).toBe(3)
    expect(report.distinguishability).toBe(0.625)
    expect(report.avgAISevereViolations).toBe(0.25)
    expect(report.ci95[0]).toBeLessThanOrEqual(report.distinguishability)
    expect(report.ci95[1]).toBeGreaterThanOrEqual(report.distinguishability)
  })

  test("distills rubric amendments from edit pairs", async () => {
    const proposed = await distillRubricFromFeedback({
      complete: async () =>
        '```json\n{"proposed":[{"severity":"severe","text":"Never use em-dashes in short DMs","rationale":"Removed in 3/3 edits"}]}\n```',
      pairs: [{ draft: "Sounds great — let's do it!", sent: "sounds good lets do it" }],
    })
    expect(proposed).toHaveLength(1)
    expect(proposed[0]?.severity).toBe("severe")
    expect(bootstrapCI95([1, 1, 0, 0])[0]).toBeGreaterThanOrEqual(0)
  })
})
