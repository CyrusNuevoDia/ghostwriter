import { describe, expect, test } from "bun:test"

import { computeROCAUC, evaluateStylometryAuthorship } from "./stylometry-classifier.ts"

describe("forensic stylometry authorship classifier", () => {
  test("computes exact ROC-AUC for separable and tied scores", () => {
    expect(computeROCAUC([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1])).toBe(1)
    expect(computeROCAUC([1, 1, 0, 0], [0.5, 0.5, 0.5, 0.5])).toBe(0.5)
    expect(computeROCAUC([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9])).toBe(0)
  })

  test("detects strong stylometric tells between casual human texts and formal AI drafts", () => {
    const human = [
      "yeah down for 830",
      "lol wait really??",
      "omw 5 mins",
      "nah lets do tomorrow instead",
      "wait what happened w that",
      "sounds good lmk when ur here",
      "haha fair enough",
      "busy til 7 then free",
      "yo did u see that",
      "k cool see u then",
    ]
    const ai = [
      "Sure! I would love to meet up at 8:30 PM.",
      "That sounds wonderful — please let me know when you arrive.",
      "I am currently on my way and should arrive in five minutes.",
      "Let's reschedule for tomorrow, if that works for your calendar.",
      "Certainly! Could you share a bit more context about what happened?",
      "Sounds great! Feel free to reach out once you are there.",
      "I completely understand — that makes total sense.",
      "I am tied up until 7:00 PM, but I am available afterward.",
      "Hello! Did you happen to see the update earlier?",
      "Perfect, I look forward to seeing you then.",
    ]

    const report = evaluateStylometryAuthorship(human, ai)
    expect(report.rocAUC).toBeGreaterThan(0.9)
    expect(report.accuracy).toBeGreaterThanOrEqual(0.8)
    expect(report.humanTells.some((t) => t.feature === "lowercase_start")).toBe(true)
    expect(report.aiTells.some((t) => t.feature === "ends_with_period")).toBe(true)
  })

  test("scores near coin-flip when two samples come from the same voice", () => {
    const groupA = [
      "yeah down for 830",
      "omw 5 mins",
      "nah lets do tomorrow",
      "lmk when ur here",
      "busy til 7 then free",
      "k cool see u then",
    ]
    const groupB = [
      "yeah down for 9",
      "omw 10 mins",
      "nah lets do friday",
      "lmk when ur outside",
      "busy til 8 then free",
      "k cool see u soon",
    ]

    const report = evaluateStylometryAuthorship(groupA, groupB)
    expect(report.rocAUC).toBeLessThan(0.75)
  })
})
