import { describe, expect, test } from "bun:test"

import { computeStylometry, parseCorpusJSONL, splitCorpus } from "./corpus.ts"

describe("corpus", () => {
  test("parseCorpusJSONL validates generic source-agnostic lines and assigns deterministic ids", () => {
    const raw = [
      JSON.stringify({
        messages: [{ role: "them", text: "free tonight?" }],
        reply: "yeah after 7",
        timestamp: "2026-10-01T18:00:00.000Z",
      }),
      JSON.stringify({
        context: "coworker",
        id: "custom-2",
        messages: [
          { role: "them", text: "can you review the PR?" },
          { role: "me", text: "on it" },
          { role: "them", text: "thanks, mostly worried about the migration" },
        ],
        reply: "looks clean, left one small comment on the index",
      }),
    ].join("\n")

    const examples = parseCorpusJSONL(raw)
    expect(examples.length).toBe(2)
    expect(examples[0]?.id).toStartWith("ex_")
    expect(examples[1]?.id).toBe("custom-2")
    expect(examples[1]?.context).toBe("coworker")
  })

  test("parseCorpusJSONL accepts standalone post examples with empty or omitted messages", () => {
    const raw = [
      JSON.stringify({
        context: "X post",
        reply: "just shipped ghostwriter in pure ts",
        timestamp: "2026-10-02T12:00:00.000Z",
      }),
      JSON.stringify({
        messages: [],
        reply: "second standalone post",
      }),
    ].join("\n")

    const examples = parseCorpusJSONL(raw)
    expect(examples.length).toBe(2)
    expect(examples[0]?.messages).toEqual([])
    expect(examples[0]?.context).toBe("X post")
    expect(examples[1]?.messages).toEqual([])
  })

  test("splitCorpus holds out newest 12% chronologically when timestamps exist", () => {
    const examples = Array.from({ length: 10 }, (_, i) => ({
      id: `id-${i}`,
      messages: [{ role: "them" as const, text: `msg ${i}` }],
      reply: `reply ${i}`,
      // Reverse chronological order in input to verify sorting.
      timestamp: new Date(Date.UTC(2026, 0, 20 - i)).toISOString(),
    }))

    const { train, holdout } = splitCorpus(examples, 0.2)
    expect(train.length).toBe(8)
    expect(holdout.length).toBe(2)
    expect(holdout.map((e) => e.id)).toEqual(["id-1", "id-0"])
  })

  test("computeStylometry measures length percentiles, burst rate, and lowercase norm", () => {
    const profile = computeStylometry([
      "yeah down for ramen\nsend me the spot",
      "running 10 mins late",
      "sounds good to me",
      "wait actually let's do 730",
    ])

    expect(profile.count).toBe(4)
    expect(profile.lowercaseStartRate).toBe(1)
    expect(profile.multilineRate).toBe(0.25)
    expect(profile.maxCharsCap).toBeGreaterThanOrEqual(180)
  })
})
