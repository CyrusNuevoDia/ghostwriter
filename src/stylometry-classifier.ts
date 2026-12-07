export type StylometryTell = {
  feature: string
  weight: number
  humanMean: number
  aiMean: number
}

export type StylometryClassifierReport = {
  sampleCount: number
  humanCount: number
  aiCount: number
  folds: number
  rocAUC: number
  accuracy: number
  humanTells: Array<StylometryTell>
  aiTells: Array<StylometryTell>
}

const CONTRACTION_RE = /\b[a-z]+'[a-z]+\b/gi
const WORD_RE = /[a-z0-9']+/gi

const extractBaseFeatures = (text: string): Map<string, number> => {
  const trimmed = text.trim()
  const chars = Math.max(trimmed.length, 1)
  const words = trimmed.match(WORD_RE) ?? []
  const wordCount = words.length
  const avgWordLen = wordCount > 0 ? words.reduce((sum, w) => sum + w.length, 0) / wordCount : 0
  const lines = trimmed.split(/\r?\n/)
  const firstChar = trimmed[0] ?? ""
  const upperCount = (trimmed.match(/[A-Z]/g) ?? []).length
  const alphaCount = Math.max((trimmed.match(/[A-Za-z]/g) ?? []).length, 1)
  const digitCount = (trimmed.match(/[0-9]/g) ?? []).length
  const exclamations = (trimmed.match(/!/g) ?? []).length
  const questions = (trimmed.match(/\?/g) ?? []).length
  const commas = (trimmed.match(/,/g) ?? []).length
  const ellipses = (trimmed.match(/\.{3}|…/g) ?? []).length
  const emDashes = (trimmed.match(/—|--/g) ?? []).length
  const contractions = (trimmed.match(CONTRACTION_RE) ?? []).length

  const features = new Map<string, number>([
    ["avg_word_len", avgWordLen],
    ["char_len_log", Math.log1p(trimmed.length)],
    ["comma_rate", (commas / chars) * 100],
    ["contraction_rate", wordCount > 0 ? contractions / wordCount : 0],
    ["digit_ratio", digitCount / chars],
    ["ellipsis_rate", (ellipses / chars) * 100],
    ["em_dash_rate", (emDashes / chars) * 100],
    ["ends_with_period", trimmed.endsWith(".") && !trimmed.endsWith("...") ? 1 : 0],
    ["exclamation_rate", (exclamations / chars) * 100],
    ["lowercase_start", firstChar >= "a" && firstChar <= "z" ? 1 : 0],
    ["newline_count", lines.length - 1],
    ["question_rate", (questions / chars) * 100],
    ["uppercase_ratio", upperCount / alphaCount],
    ["word_count_log", Math.log1p(wordCount)],
  ])

  const firstWord = words[0]?.toLowerCase()
  if (firstWord && firstWord.length >= 2) {
    features.set(`opener:${firstWord}`, 1)
  }

  for (const w of words) {
    const lw = w.toLowerCase()
    if (lw.length >= 2) {
      const key = `word:${lw}`
      features.set(key, (features.get(key) ?? 0) + 1 / Math.max(wordCount, 1))
    }
  }

  const norm = trimmed.toLowerCase().replaceAll(/\s+/g, " ")
  if (norm.length >= 3) {
    const totalGrams = norm.length - 2
    for (let i = 0; i < totalGrams; i++) {
      const gram = norm.slice(i, i + 3)
      if (gram.trim().length < 2) {
        continue
      }
      const key = `c3:${gram}`
      features.set(key, (features.get(key) ?? 0) + 1 / totalGrams)
    }
  }

  return features
}

const buildVocabulary = (
  featureMaps: Array<Map<string, number>>,
  maxDynamicFeatures = 250,
): Array<string> => {
  const staticNames = new Set<string>()
  const docFreq = new Map<string, number>()

  for (const fmap of featureMaps) {
    for (const key of fmap.keys()) {
      if (!key.includes(":")) {
        staticNames.add(key)
      } else {
        docFreq.set(key, (docFreq.get(key) ?? 0) + 1)
      }
    }
  }

  const minDF = Math.max(2, Math.floor(featureMaps.length * 0.04))
  const dynamic = [...docFreq.entries()]
    .filter(([, count]) => count >= minDF)
    .toSorted((a, b) => b[1] - a[1])
    .slice(0, maxDynamicFeatures)
    .map(([key]) => key)

  return [...[...staticNames].toSorted(), ...dynamic]
}

const vectorize = (
  featureMaps: Array<Map<string, number>>,
  vocab: Array<string>,
): Array<Array<number>> => featureMaps.map((fmap) => vocab.map((key) => fmap.get(key) ?? 0))

const sigmoid = (z: number): number => {
  if (z >= 0) {
    const e = Math.exp(-z)
    return 1 / (1 + e)
  }
  const e = Math.exp(z)
  return e / (1 + e)
}

type TrainedLogReg = {
  weights: Array<number>
  bias: number
  means: Array<number>
  stds: Array<number>
}

const fitLogReg = (
  X: Array<Array<number>>,
  y: Array<number>,
  options?: { epochs?: number; lr?: number; l2?: number },
): TrainedLogReg => {
  const n = X.length
  const d = X[0]?.length ?? 0
  const epochs = options?.epochs ?? 140
  const lr = options?.lr ?? 0.35
  const l2 = options?.l2 ?? 0.08

  const means = Array.from({ length: d }, () => 0)
  const stds = Array.from({ length: d }, () => 1)

  for (let j = 0; j < d; j++) {
    let sum = 0
    for (let i = 0; i < n; i++) {
      sum += X[i]?.[j] ?? 0
    }
    const mean = n > 0 ? sum / n : 0
    means[j] = mean

    let varSum = 0
    for (let i = 0; i < n; i++) {
      const diff = (X[i]?.[j] ?? 0) - mean
      varSum += diff * diff
    }
    const std = Math.sqrt(varSum / Math.max(n, 1))
    stds[j] = std > 1e-6 ? std : 1
  }

  const Xs = X.map((row) => row.map((v, j) => (v - (means[j] ?? 0)) / (stds[j] ?? 1)))
  const weights = Array.from({ length: d }, () => 0)
  let bias = 0

  for (let epoch = 0; epoch < epochs; epoch++) {
    const gradW = Array.from({ length: d }, () => 0)
    let gradB = 0

    for (let i = 0; i < n; i++) {
      const row = Xs[i]
      if (!row) {
        continue
      }
      let z = bias
      for (let j = 0; j < d; j++) {
        z += (weights[j] ?? 0) * (row[j] ?? 0)
      }
      const err = sigmoid(z) - (y[i] ?? 0)
      gradB += err
      for (let j = 0; j < d; j++) {
        gradW[j] = (gradW[j] ?? 0) + err * (row[j] ?? 0)
      }
    }

    const invN = 1 / Math.max(n, 1)
    bias -= lr * gradB * invN
    for (let j = 0; j < d; j++) {
      const g = (gradW[j] ?? 0) * invN + l2 * (weights[j] ?? 0)
      weights[j] = (weights[j] ?? 0) - lr * g
    }
  }

  return { bias, means, stds, weights }
}

const predictProb = (model: TrainedLogReg, row: Array<number>): number => {
  let z = model.bias
  for (let j = 0; j < model.weights.length; j++) {
    const scaled = ((row[j] ?? 0) - (model.means[j] ?? 0)) / (model.stds[j] ?? 1)
    z += (model.weights[j] ?? 0) * scaled
  }
  return sigmoid(z)
}

export const computeROCAUC = (labels: Array<number>, scores: Array<number>): number => {
  const pos: Array<number> = []
  const neg: Array<number> = []
  for (let i = 0; i < labels.length; i++) {
    const score = scores[i] ?? 0.5
    if (labels[i] === 1) {
      pos.push(score)
    } else {
      neg.push(score)
    }
  }
  if (pos.length === 0 || neg.length === 0) {
    return 0.5
  }

  let wins = 0
  for (const p of pos) {
    for (const n of neg) {
      if (p > n) {
        wins += 1
      } else if (p === n) {
        wins += 0.5
      }
    }
  }
  return Math.round((wins / (pos.length * neg.length)) * 10_000) / 10_000
}

export const evaluateStylometryAuthorship = (
  humanTexts: Array<string>,
  aiTexts: Array<string>,
  options?: { folds?: number; topK?: number },
): StylometryClassifierReport => {
  const cleanHuman = humanTexts.flatMap((t) => {
    const trimmed = t.trim()
    return trimmed.length > 0 ? [trimmed] : []
  })
  const cleanAI = aiTexts.flatMap((t) => {
    const trimmed = t.trim()
    return trimmed.length > 0 ? [trimmed] : []
  })
  const total = cleanHuman.length + cleanAI.length

  if (cleanHuman.length < 3 || cleanAI.length < 3) {
    return {
      accuracy: 0.5,
      aiCount: cleanAI.length,
      aiTells: [],
      folds: 0,
      humanCount: cleanHuman.length,
      humanTells: [],
      rocAUC: 0.5,
      sampleCount: total,
    }
  }

  const allTexts = [...cleanHuman, ...cleanAI]
  const labels = [
    ...Array.from({ length: cleanHuman.length }, () => 1),
    ...Array.from({ length: cleanAI.length }, () => 0),
  ]

  const featureMaps = allTexts.map(extractBaseFeatures)
  const vocab = buildVocabulary(featureMaps)
  const X = vectorize(featureMaps, vocab)

  const minClass = Math.min(cleanHuman.length, cleanAI.length)
  const folds = Math.max(2, Math.min(options?.folds ?? 5, minClass))

  // Stratified fold assignment.
  const foldAssign = Array.from({ length: total }, () => 0)
  for (let i = 0; i < cleanHuman.length; i++) {
    foldAssign[i] = i % folds
  }
  for (let i = 0; i < cleanAI.length; i++) {
    foldAssign[cleanHuman.length + i] = i % folds
  }

  const oofScores = Array.from({ length: total }, () => 0.5)
  for (let fold = 0; fold < folds; fold++) {
    const trainX: Array<Array<number>> = []
    const trainY: Array<number> = []
    for (let i = 0; i < total; i++) {
      if (foldAssign[i] !== fold) {
        const row = X[i]
        if (row) {
          trainX.push(row)
          trainY.push(labels[i] ?? 0)
        }
      }
    }

    const model = fitLogReg(trainX, trainY)
    for (let i = 0; i < total; i++) {
      if (foldAssign[i] === fold) {
        const row = X[i]
        if (row) {
          oofScores[i] = predictProb(model, row)
        }
      }
    }
  }

  const rocAUC = computeROCAUC(labels, oofScores)
  let correct = 0
  for (let i = 0; i < total; i++) {
    const pred = (oofScores[i] ?? 0.5) >= 0.5 ? 1 : 0
    if (pred === labels[i]) {
      correct++
    }
  }
  const accuracy = Math.round((correct / total) * 10_000) / 10_000

  // Fit on full set to inspect top distinguishing tells.
  const fullModel = fitLogReg(X, labels)
  const topK = options?.topK ?? 6
  const tells: Array<StylometryTell> = vocab.map((feature, j) => {
    let humanSum = 0
    for (let i = 0; i < cleanHuman.length; i++) {
      humanSum += X[i]?.[j] ?? 0
    }
    let aiSum = 0
    for (let i = 0; i < cleanAI.length; i++) {
      aiSum += X[cleanHuman.length + i]?.[j] ?? 0
    }
    return {
      aiMean: Math.round((aiSum / cleanAI.length) * 1000) / 1000,
      feature,
      humanMean: Math.round((humanSum / cleanHuman.length) * 1000) / 1000,
      weight: Math.round((fullModel.weights[j] ?? 0) * 1000) / 1000,
    }
  })

  const humanTells = tells
    .filter((t) => t.weight > 0.05)
    .toSorted((a, b) => b.weight - a.weight)
    .slice(0, topK)
  const aiTells = tells
    .filter((t) => t.weight < -0.05)
    .toSorted((a, b) => a.weight - b.weight)
    .slice(0, topK)

  return {
    accuracy,
    aiCount: cleanAI.length,
    aiTells,
    folds,
    humanCount: cleanHuman.length,
    humanTells,
    rocAUC,
    sampleCount: total,
  }
}
