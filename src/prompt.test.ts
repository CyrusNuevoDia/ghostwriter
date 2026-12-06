import { describe, expect, test } from "bun:test"

import { buildWriterMessages, parseLogicGateVerdict, parseRerankerChoice } from "./prompt.ts"

describe("prompt", () => {
  test("buildWriterMessages keeps system prompt per-user and scrubs thread PII", () => {
    const msgsA = buildWriterMessages(
      { messages: [{ role: "them", text: "email me at bob@example.com" }] },
      "Lives in SF. Phone 415-555-0199.",
    )
    const msgsB = buildWriterMessages(
      { messages: [{ role: "them", text: "still on for 7?" }] },
      "Lives in SF. Phone 415-555-0199.",
    )

    // System message is identical across drafts for prefix caching, uses llml tags, and is scrubbed.
    expect(msgsA[0]?.content).toBe(msgsB[0]?.content)
    expect(msgsA[0]?.content).toContain("<instructions>")
    expect(msgsA[0]?.content).toContain("<rules-1>")
    expect(msgsA[0]?.content).toContain("[phone]")
    expect(msgsA[1]?.content).toContain("<conversation-1>")
    expect(msgsA[1]?.content).toContain("<task>Write my next message.</task>")
    expect(msgsA[1]?.content).toContain("[email]")
    expect(msgsA[1]?.content).not.toContain("bob@example.com")
  })

  test("buildWriterMessages omits conversation block for standalone posts", () => {
    const msgs = buildWriterMessages({
      context: "X post",
      intent: "Announce open-source TypeScript voice LoRA tool on Tinker",
      messages: [],
    })
    expect(msgs[1]?.content).not.toContain("<conversation")
    expect(msgs[1]?.content).toContain("<context>X post</context>")
    expect(msgs[1]?.content).toContain("<task>Rewrite my intent in my voice.</task>")
  })

  test("parseRerankerChoice and parseLogicGateVerdict parse model outputs cleanly", () => {
    expect(parseRerankerChoice("A")).toBe("A")
    expect(parseRerankerChoice("  b\n")).toBe("B")
    expect(parseRerankerChoice("neither")).toBeNull()

    expect(parseLogicGateVerdict('{"makes_sense": true, "faithful": true}')).toEqual({
      faithful: true,
      makesSense: true,
    })
    expect(parseLogicGateVerdict('Sure: {"makes_sense": true, "faithful": false}')).toEqual({
      faithful: false,
      makesSense: true,
    })
    expect(parseLogicGateVerdict("not json")).toBeNull()
  })
})
