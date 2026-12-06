// Pure TypeScript Length-Normalized DPO (LN-DPO) gradient math for Tinker.
//
// Tinker's cross_entropy loss is `-Σ w_t * logp_t`, whose gradient w.r.t. logp_t is `-w_t`.
// Sending `w_t = -∂L/∂logp_t` to `forward_backward` trains any per-token-differentiable loss
// without PyTorch.

export type DPOConfig = {
  lnBeta: number
  nllWeight: number
}

export const DEFAULT_DPO_CONFIG: DPOConfig = {
  lnBeta: 1.8,
  nllWeight: 0.25,
}

export type DPOPairLogprobs = {
  chosenWeights: Array<number>
  chosenLogprobs: Array<number>
  chosenRefLogprobs: Array<number>
  rejectedWeights: Array<number>
  rejectedLogprobs: Array<number>
  rejectedRefLogprobs: Array<number>
}

export type DPOBatchResult = {
  // Per-token weights aligned to shifted target_tokens (length T - 1) to send to forward_backward.
  chosenTinkerWeights: Array<Array<number>>
  rejectedTinkerWeights: Array<Array<number>>
  loss: number
  meanMargin: number
  accuracy: number
  chosenNLL: number
}

const sigmoid = (x: number): number => {
  if (x >= 0) {
    const z = Math.exp(-x)
    return 1 / (1 + z)
  }
  const z = Math.exp(x)
  return z / (1 + z)
}

const logSigmoid = (x: number): number => {
  if (x >= 0) {
    return -Math.log1p(Math.exp(-x))
  }
  return x - Math.log1p(Math.exp(x))
}

const weightedMean = (values: Array<number>, weights: Array<number>) => {
  let sum = 0
  let weightSum = 0

  for (let i = 0; i < values.length; i++) {
    const w = weights[i] ?? 0
    if (w !== 0) {
      sum += w * (values[i] ?? 0)
      weightSum += w
    }
  }

  return { mean: weightSum > 0 ? sum / weightSum : 0, weightSum }
}

const weightedDiffMean = (policy: Array<number>, ref: Array<number>, weights: Array<number>) => {
  if (policy.length !== ref.length || policy.length !== weights.length) {
    throw new Error(
      `DPO array length mismatch: policy=${policy.length}, ref=${ref.length}, weights=${weights.length}`,
    )
  }

  let sum = 0
  let weightSum = 0
  for (let i = 0; i < policy.length; i++) {
    const w = weights[i] ?? 0
    if (w !== 0) {
      sum += w * ((policy[i] ?? 0) - (ref[i] ?? 0))
      weightSum += w
    }
  }

  return { mean: weightSum > 0 ? sum / weightSum : 0, weightSum }
}

// Computes exact LN-DPO + NLL Tinker weights for one batch of B pairs.
//
// For each pair i in a batch of B:
//   c_rat = Σ c_w * (c_lp - c_ref) / Σ c_w
//   r_rat = Σ r_w * (r_lp - r_ref) / Σ r_w
//   margin = c_rat - r_rat
//   s = σ(-β * margin)
//   ∂L/∂c_lp_t = (-β * s - λ) * c_w_t / (B * Σ c_w)
//   ∂L/∂r_lp_t = ( β * s    ) * r_w_t / (B * Σ r_w)
//
// Since Tinker's cross_entropy gradient is -w_t, we return w_t = -∂L/∂logp_t:
//   chosen_tinker_w_t   =  (β * s + λ) * c_w_t / (B * Σ c_w)
//   rejected_tinker_w_t = -(β * s    ) * r_w_t / (B * Σ r_w)
export const computeLNDPOBatch = (
  pairs: Array<DPOPairLogprobs>,
  config: DPOConfig = DEFAULT_DPO_CONFIG,
): DPOBatchResult => {
  if (pairs.length === 0) {
    throw new Error("computeLNDPOBatch requires at least one pair")
  }

  const batchSize = pairs.length
  const { lnBeta, nllWeight } = config
  const chosenTinkerWeights: Array<Array<number>> = []
  const rejectedTinkerWeights: Array<Array<number>> = []

  let totalLoss = 0
  let totalMargin = 0
  let totalChosenNLL = 0
  let correctCount = 0

  for (const pair of pairs) {
    const chosen = weightedDiffMean(pair.chosenLogprobs, pair.chosenRefLogprobs, pair.chosenWeights)
    const rejected = weightedDiffMean(
      pair.rejectedLogprobs,
      pair.rejectedRefLogprobs,
      pair.rejectedWeights,
    )

    if (chosen.weightSum <= 0 || rejected.weightSum <= 0) {
      throw new Error("DPO pair has zero active reply weight")
    }

    const margin = chosen.mean - rejected.mean
    const scaledMargin = lnBeta * margin
    const s = sigmoid(-scaledMargin)
    const chosenMeanLP = weightedMean(pair.chosenLogprobs, pair.chosenWeights).mean
    const chosenNLL = -chosenMeanLP

    totalLoss += -logSigmoid(scaledMargin) + nllWeight * chosenNLL
    totalMargin += margin
    totalChosenNLL += chosenNLL
    if (margin > 0) {
      correctCount++
    }

    const chosenScale = (lnBeta * s + nllWeight) / (batchSize * chosen.weightSum)
    const rejectedScale = -(lnBeta * s) / (batchSize * rejected.weightSum)

    chosenTinkerWeights.push(pair.chosenWeights.map((w) => (w === 0 ? 0 : w * chosenScale)))
    rejectedTinkerWeights.push(pair.rejectedWeights.map((w) => (w === 0 ? 0 : w * rejectedScale)))
  }

  return {
    accuracy: correctCount / batchSize,
    chosenNLL: totalChosenNLL / batchSize,
    chosenTinkerWeights,
    loss: totalLoss / batchSize,
    meanMargin: totalMargin / batchSize,
    rejectedTinkerWeights,
  }
}

// Linear decay from peakLR down to peakLR * minRatio over totalSteps.
export const linearDecayLR = (
  step: number,
  totalSteps: number,
  peakLR: number,
  minRatio = 0.25,
): number => {
  if (totalSteps <= 1) {
    return peakLR
  }
  const progress = Math.min(Math.max(step / (totalSteps - 1), 0), 1)
  return peakLR * (1 - progress * (1 - minRatio))
}
