import { mkdtemp, rm } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"

import { afterEach, describe, expect, test } from "bun:test"

import type { CorpusExample } from "./corpus.ts"
import {
  appendDraftLog,
  buildContaminationSet,
  charEditDistance,
  editDistanceRatio,
  filterContaminatedExamples,
  hashDraftText,
  readFeedbackLogs,
  readGoldCorpus,
  readStoredDPOPairs,
  reconcileDraftsWithSent,
  recordDraftFeedback,
  summarizeFeedbackTelemetry,
  trigramSimilarity,
} from "./feedback.ts"

const tempDirs: Array<string> = []

const makeTempDir = async (): Promise<string> => {
  const dir = await mkdtemp(join(tmpdir(), "ghostwriter-feedback-"))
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

describe("edit distance and similarity helpers", () => {
  test("computes Levenshtein distance and normalized ratio", () => {
    expect(charEditDistance("hello", "hello")).toBe(0)
    expect(charEditDistance("kitten", "sitting")).toBe(3)
    expect(editDistanceRatio("down for drinks after 830", "down for drinks after 830")).toBe(0)
    expect(editDistanceRatio("down for drinks after 830", "down for drinks at 9")).toBeGreaterThan(
      0.1,
    )
    expect(
      trigramSimilarity("busy til 830, down for drinks", "busy til 830 down for drinks"),
    ).toBeGreaterThan(0.7)
  })
})

describe("deferred agent ranking, edit feedback, and contamination guard", () => {
  test("records agent ranking and edited final text into DPO pairs and gold corpus", async () => {
    const stateDir = await makeTempDir()
    await appendDraftLog(stateDir, {
      candidates: [
        {
          hash: hashDraftText("Sure, I would love to grab drinks after 8:30 PM!"),
          index: 0,
          text: "Sure, I would love to grab drinks after 8:30 PM!",
          violations: ["ai_opener"],
          voiceGateOk: false,
        },
        {
          hash: hashDraftText("busy til 830, down for drinks after"),
          index: 1,
          text: "busy til 830, down for drinks after",
          violations: [],
          voiceGateOk: true,
        },
        {
          hash: hashDraftText("cant make dinner but down for drinks after 830"),
          index: 2,
          text: "cant make dinner but down for drinks after 830",
          violations: [],
          voiceGateOk: true,
        },
      ],
      createdAt: "2026-12-06T20:00:00.000Z",
      draftId: "dft_test_001",
      intent: "busy til 830, down for drinks after",
      messages: [{ role: "them", text: "free for dinner at 7?" }],
      mode: "fast",
      model: "tinker://run/sampler_weights/v1",
      winnerIndex: 1,
    })

    const result = await recordDraftFeedback(stateDir, {
      draftId: "dft_test_001",
      finalText: "busy til 830, down to grab a drink after tho",
      note: "prefer tho at the end",
      ranking: [2, 1, 0],
      source: "agent",
    })

    expect(result.goldAdded).toBe(true)
    // 3 pairs from ranking (2>1, 2>0, 1>0) + 1 edit pair (final > candidate 2)
    expect(result.dpoPairsAdded).toBe(4)

    const pairs = await readStoredDPOPairs(stateDir)
    expect(pairs).toHaveLength(4)
    expect(pairs.some((p) => p.chosen === "busy til 830, down to grab a drink after tho")).toBe(
      true,
    )

    const gold = await readGoldCorpus(stateDir)
    expect(gold).toHaveLength(1)
    expect(gold[0]?.reply).toBe("busy til 830, down to grab a drink after tho")
  })

  test("passively reconciles sent messages and quarantines unedited AI sends", async () => {
    const stateDir = await makeTempDir()
    const uneditedText = "down for drinks after 830"
    const editedDraft = "sounds good, let me check my calendar and get back to you"
    const editedSent = "lemme check my cal and get back to u"

    await appendDraftLog(stateDir, {
      candidates: [
        {
          hash: hashDraftText(uneditedText),
          index: 0,
          text: uneditedText,
          violations: [],
          voiceGateOk: true,
        },
      ],
      createdAt: "2026-12-06T20:00:00.000Z",
      draftId: "dft_unedited",
      messages: [{ role: "them", text: "drinks tonight?" }],
      mode: "fast",
      model: "tinker://run/sampler_weights/v1",
      winnerIndex: 0,
    })

    await appendDraftLog(stateDir, {
      candidates: [
        {
          hash: hashDraftText(editedDraft),
          index: 0,
          text: editedDraft,
          violations: [],
          voiceGateOk: true,
        },
      ],
      createdAt: "2026-12-06T21:00:00.000Z",
      draftId: "dft_edited",
      messages: [{ role: "them", text: "can we meet thursday?" }],
      mode: "fast",
      model: "tinker://run/sampler_weights/v1",
      winnerIndex: 0,
    })

    const sent: Array<CorpusExample> = [
      {
        id: "msg_1",
        messages: [{ role: "them", text: "drinks tonight?" }],
        reply: uneditedText,
        timestamp: "2026-12-06T20:03:00.000Z",
      },
      {
        id: "msg_2",
        messages: [{ role: "them", text: "can we meet thursday?" }],
        reply: editedSent,
        timestamp: "2026-12-06T21:05:00.000Z",
      },
      {
        id: "msg_organic",
        messages: [{ role: "them", text: "where are you" }],
        reply: "omw 5 mins",
        timestamp: "2026-12-06T22:00:00.000Z",
      },
    ]

    const reconciled = await reconcileDraftsWithSent(stateDir, sent)
    expect(reconciled.matchedCount).toBe(2)
    expect(reconciled.uneditedCount).toBe(1)
    expect(reconciled.editedCount).toBe(1)
    expect(reconciled.dpoPairsAdded).toBe(1)
    expect(reconciled.goldAdded).toBe(1)

    const feedback = await readFeedbackLogs(stateDir)
    const contaminated = buildContaminationSet(
      [
        {
          candidates: [
            {
              hash: hashDraftText(uneditedText),
              index: 0,
              text: uneditedText,
              violations: [],
              voiceGateOk: true,
            },
          ],
          createdAt: "2026-12-06T20:00:00.000Z",
          draftId: "dft_unedited",
          messages: [],
          mode: "fast",
          model: "m",
          winnerIndex: 0,
        },
      ],
      feedback,
    )
    const filtered = filterContaminatedExamples(sent, contaminated)
    expect(filtered.quarantined.map((x) => x.id)).toEqual(["msg_1"])
    expect(filtered.clean.map((x) => x.id)).toEqual(["msg_2", "msg_organic"])

    const telemetry = await summarizeFeedbackTelemetry(stateDir)
    expect(telemetry.draftsLogged).toBe(2)
    expect(telemetry.matchedSends).toBe(2)
    expect(telemetry.dpoPairsCount).toBe(1)
    expect(telemetry.goldCount).toBe(1)
    expect(telemetry.lowEditRate).toBe(0.5)
  })
})
