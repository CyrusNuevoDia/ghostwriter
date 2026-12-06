import { describe, expect, test } from "bun:test"

import { computeLNDPOBatch, linearDecayLR } from "./dpo.ts"
import type { DPOPairLogprobs } from "./dpo.ts"

describe("computeLNDPOBatch", () => {
  test("matches finite-difference gradient of LN-DPO + NLL loss", () => {
    const config = { lnBeta: 1.8, nllWeight: 0.25 }
    const basePairs: Array<DPOPairLogprobs> = [
      {
        chosenLogprobs: [-5, -1.2, -0.8],
        chosenRefLogprobs: [-5, -1.5, -1.0],
        chosenWeights: [0, 1, 1],
        rejectedLogprobs: [-4, -0.9, -1.1, -0.7],
        rejectedRefLogprobs: [-4, -1.0, -1.2, -0.9],
        rejectedWeights: [0, 1, 1, 1],
      },
      {
        chosenLogprobs: [-3, -2.0],
        chosenRefLogprobs: [-3, -1.8],
        chosenWeights: [0, 1],
        rejectedLogprobs: [-3, -1.5, -1.4],
        rejectedRefLogprobs: [-3, -1.7, -1.6],
        rejectedWeights: [0, 1, 1],
      },
    ]

    const result = computeLNDPOBatch(basePairs, config)
    const eps = 1e-6

    // Tinker's cross_entropy loss is -Σ w_t * logp_t, so w_t must equal -∂L/∂logp_t.
    for (let pairIndex = 0; pairIndex < basePairs.length; pairIndex++) {
      const pair = basePairs[pairIndex]!
      for (let t = 0; t < pair.chosenLogprobs.length; t++) {
        const plus = structuredClone(basePairs)
        const minus = structuredClone(basePairs)
        plus[pairIndex]!.chosenLogprobs[t]! += eps
        minus[pairIndex]!.chosenLogprobs[t]! -= eps
        const numericGrad =
          (computeLNDPOBatch(plus, config).loss - computeLNDPOBatch(minus, config).loss) / (2 * eps)
        expect(result.chosenTinkerWeights[pairIndex]![t]).toBeCloseTo(-numericGrad, 5)
      }

      for (let t = 0; t < pair.rejectedLogprobs.length; t++) {
        const plus = structuredClone(basePairs)
        const minus = structuredClone(basePairs)
        plus[pairIndex]!.rejectedLogprobs[t]! += eps
        minus[pairIndex]!.rejectedLogprobs[t]! -= eps
        const numericGrad =
          (computeLNDPOBatch(plus, config).loss - computeLNDPOBatch(minus, config).loss) / (2 * eps)
        expect(result.rejectedTinkerWeights[pairIndex]![t]).toBeCloseTo(-numericGrad, 5)
      }
    }
  })

  test("keeps prompt tokens masked at 0 and assigns positive chosen / negative rejected weights", () => {
    const result = computeLNDPOBatch([
      {
        chosenLogprobs: [-2.0, -1.0, -1.0],
        chosenRefLogprobs: [-2.0, -1.0, -1.0],
        chosenWeights: [0, 1, 1],
        rejectedLogprobs: [-2.0, -1.0, -1.0],
        rejectedRefLogprobs: [-2.0, -1.0, -1.0],
        rejectedWeights: [0, 1, 1],
      },
    ])

    expect(result.chosenTinkerWeights[0]![0]).toBe(0)
    expect(result.rejectedTinkerWeights[0]![0]).toBe(0)
    expect(result.chosenTinkerWeights[0]![1]!).toBeGreaterThan(0)
    expect(result.rejectedTinkerWeights[0]![1]!).toBeLessThan(0)
    expect(result.meanMargin).toBeCloseTo(0, 6)
  })

  test("linearDecayLR decays smoothly from peak to minRatio", () => {
    expect(linearDecayLR(0, 5, 1e-4, 0.25)).toBeCloseTo(1e-4, 10)
    expect(linearDecayLR(2, 5, 1e-4, 0.25)).toBeCloseTo(6.25e-5, 10)
    expect(linearDecayLR(4, 5, 1e-4, 0.25)).toBeCloseTo(2.5e-5, 10)
  })
})
