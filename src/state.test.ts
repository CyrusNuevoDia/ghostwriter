import { describe, expect, test } from "bun:test"
import { mkdtemp, rm } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"

import { computeStylometry } from "./corpus.ts"
import {
  createInitialRunState,
  listRunStates,
  loadRunState,
  markStageDone,
  readActiveModel,
  recordCheckpoint,
  saveRunState,
  writeActiveModel,
} from "./state.ts"

describe("state", () => {
  test("persists and reloads run state and active model inside .state/", async () => {
    const dir = await mkdtemp(join(tmpdir(), "voice-lm-state-"))
    try {
      expect(await readActiveModel(dir)).toBeNull()

      const stylometry = computeStylometry(["yeah down for dinner"])
      const run = createInitialRunState({
        baseModel: "thinkingmachines/Inkling-2-Mini:peft:65536:free",
        corpusHash: "abc123",
        corpusPath: "corpus.jsonl",
        holdoutCount: 12,
        recipe: "full",
        runId: "run_test_1",
        stylometry,
        tier: "free",
        trainCount: 88,
      })

      recordCheckpoint(run, {
        kind: "sampler_weights",
        path: "tinker://tr-1/sampler_weights/v1",
        stage: "v1_sft",
        trainingRunId: "tr-1",
      })
      markStageDone(run, "v1_sft")
      await saveRunState(dir, run)

      const loaded = await loadRunState(dir, "run_test_1")
      expect(loaded.completedStages).toEqual(["v1_sft"])
      expect(loaded.trainingRunIds).toEqual(["tr-1"])

      const all = await listRunStates(dir)
      expect(all.map((r) => r.runId)).toEqual(["run_test_1"])

      await writeActiveModel(dir, {
        baseModel: run.baseModel,
        runId: run.runId,
        stylometry,
        tier: "free",
        updatedAt: new Date().toISOString(),
        writerPath: "tinker://tr-1/sampler_weights/v1",
      })

      const active = await readActiveModel(dir)
      expect(active?.writerPath).toBe("tinker://tr-1/sampler_weights/v1")
    } finally {
      await rm(dir, { force: true, recursive: true })
    }
  })
})
