import { mkdir, readFile, writeFile } from "node:fs/promises"
import { dirname, join } from "node:path"

import { z } from "zod"

import { llml } from "./llml.ts"
import { mapConcurrent } from "./pipeline.ts"

export type JudgeProvider = "auto" | "gemini-api" | "ant" | "openai"
export type ResolvedJudgeProvider = Exclude<JudgeProvider, "auto">
export type JudgeCompleteFn = (prompt: string) => Promise<string>

export type RubricSeverity = "severe" | "mild"

export type RubricRule = {
  severity: RubricSeverity
  text: string
  addedAt?: string
}

export type VoiceRubric = {
  severe: Array<RubricRule>
  mild: Array<RubricRule>
  raw: string
}

export const rubricPath = (stateDir: string): string => join(stateDir, "rubric.md")

const isENOENT = (error: unknown): boolean =>
  typeof error === "object" &&
  error !== null &&
  "code" in error &&
  (error as { code?: unknown }).code === "ENOENT"

const normalizeRule = (text: string): string => text.trim().toLowerCase().replaceAll(/\s+/g, " ")

export const parseRubricMarkdown = (raw: string): VoiceRubric => {
  const severe: Array<RubricRule> = []
  const mild: Array<RubricRule> = []
  let current: RubricSeverity | null = null

  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim()
    if (/^##\s+severe\b/i.test(trimmed)) {
      current = "severe"
      continue
    }
    if (/^##\s+mild\b/i.test(trimmed)) {
      current = "mild"
      continue
    }
    if (!current || !trimmed.startsWith("- ")) {
      continue
    }
    const body = trimmed.slice(2).trim()
    if (!body) {
      continue
    }
    const dateMatch = /\s*\((\d{4}-\d{2}-\d{2})\)\s*$/.exec(body)
    const rule: RubricRule = {
      severity: current,
      text: dateMatch ? body.slice(0, dateMatch.index).trim() : body,
    }
    if (dateMatch?.[1]) {
      rule.addedAt = dateMatch[1]
    }
    if (current === "severe") {
      severe.push(rule)
    } else {
      mild.push(rule)
    }
  }

  return { mild, raw, severe }
}

const formatRubricItem = (rule: RubricRule): string =>
  `- ${rule.text}${rule.addedAt ? ` (${rule.addedAt})` : ""}`

export const formatRubricMarkdown = (rubric: Pick<VoiceRubric, "severe" | "mild">): string =>
  [
    "# Voice Rubric",
    "",
    "Rules are curated by hand and amended from your real edits. Severe rules fail a draft; mild rules are soft nudges.",
    "",
    "## Severe",
    ...(rubric.severe.length > 0 ? rubric.severe.map(formatRubricItem) : ["<!-- none yet -->"]),
    "",
    "## Mild",
    ...(rubric.mild.length > 0 ? rubric.mild.map(formatRubricItem) : ["<!-- none yet -->"]),
    "",
  ].join("\n")

export const readRubric = async (stateDir: string): Promise<VoiceRubric> => {
  try {
    const raw = await readFile(rubricPath(stateDir), "utf8")
    return parseRubricMarkdown(raw)
  } catch (error) {
    if (isENOENT(error)) {
      return { mild: [], raw: "", severe: [] }
    }
    throw error
  }
}

export const writeRubric = async (
  stateDir: string,
  rubric: Pick<VoiceRubric, "severe" | "mild">,
): Promise<string> => {
  const target = rubricPath(stateDir)
  await mkdir(dirname(target), { recursive: true })
  const markdown = formatRubricMarkdown(rubric)
  await writeFile(target, markdown, "utf8")
  return target
}

export const appendRubricRules = async (
  stateDir: string,
  rules: Array<Omit<RubricRule, "addedAt"> & { addedAt?: string }>,
): Promise<{ added: number; rubric: VoiceRubric }> => {
  const existing = await readRubric(stateDir)
  const seen = new Set([
    ...existing.severe.map((r) => normalizeRule(r.text)),
    ...existing.mild.map((r) => normalizeRule(r.text)),
  ])
  const today = new Date().toISOString().slice(0, 10)
  let added = 0

  for (const rule of rules) {
    const key = normalizeRule(rule.text)
    if (!key || seen.has(key)) {
      continue
    }
    seen.add(key)
    const entry: RubricRule = {
      addedAt: rule.addedAt ?? today,
      severity: rule.severity,
      text: rule.text.trim(),
    }
    if (entry.severity === "severe") {
      existing.severe.push(entry)
    } else {
      existing.mild.push(entry)
    }
    added++
  }

  await writeRubric(stateDir, existing)
  return {
    added,
    rubric: {
      mild: existing.mild,
      raw: formatRubricMarkdown(existing),
      severe: existing.severe,
    },
  }
}

const parseJSONObjectWithSchema = <T>(raw: string, schema: z.ZodType<T>): T => {
  const cleaned = raw
    .replaceAll(/```json\s*/gi, "")
    .replaceAll(/```\s*/g, "")
    .trim()
  const start = cleaned.indexOf("{")
  const end = cleaned.lastIndexOf("}")
  if (start === -1 || end === -1 || end <= start) {
    throw new Error(`Judge response did not contain a JSON object: ${raw.slice(0, 200)}`)
  }
  return schema.parse(JSON.parse(cleaned.slice(start, end + 1)))
}

const hasBinary = (name: string): boolean => Boolean(Bun.which(name))

export const resolveJudgeProvider = (requested: JudgeProvider = "auto"): ResolvedJudgeProvider => {
  if (requested !== "auto") {
    return requested
  }
  if (process.env["GEMINI_API_KEY"]?.trim() && hasBinary("gemini-api")) {
    return "gemini-api"
  }
  if (process.env["ANTHROPIC_API_KEY"]?.trim() && hasBinary("ant")) {
    return "ant"
  }
  if (process.env["OPENAI_API_KEY"]?.trim()) {
    return "openai"
  }
  throw new Error(
    "No external frontier judge configured. Set GEMINI_API_KEY (with `gemini-api`), ANTHROPIC_API_KEY (with `ant`), or OPENAI_API_KEY, or pass --judge explicitly.",
  )
}

const runSubprocess = async (cmd: Array<string>): Promise<string> => {
  const proc = Bun.spawn(cmd, { stderr: "pipe", stdout: "pipe" })
  const [stdout, stderr, exitCode] = await Promise.all([
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
    proc.exited,
  ])
  if (exitCode !== 0) {
    throw new Error(
      `Judge command \`${cmd[0]}\` failed (exit ${exitCode}): ${stderr.trim() || stdout.trim()}`,
    )
  }
  return stdout.trim()
}

export type JudgeCompleter = {
  provider: ResolvedJudgeProvider
  complete: JudgeCompleteFn
}

export const createJudgeCompleter = (options?: {
  provider?: JudgeProvider
  model?: string
}): JudgeCompleter => {
  const provider = resolveJudgeProvider(options?.provider ?? "auto")
  const model = options?.model

  if (provider === "gemini-api") {
    return {
      complete: async (prompt: string) => {
        const cmd = ["gemini-api", "generate", prompt, "--stream=false"]
        if (model) {
          cmd.push("--model", model)
        }
        return runSubprocess(cmd)
      },
      provider,
    }
  }

  if (provider === "ant") {
    const AntResponseSchema = z.object({
      content: z.array(z.object({ text: z.string().optional(), type: z.string() })),
    })
    return {
      complete: async (prompt: string) => {
        const raw = await runSubprocess([
          "ant",
          "messages",
          "create",
          "--model",
          model ?? "claude-sonnet-4-5",
          "--max-tokens",
          "1024",
          "--message",
          JSON.stringify({ content: prompt, role: "user" }),
        ])
        const parsed = AntResponseSchema.safeParse(JSON.parse(raw))
        if (!parsed.success) {
          return raw
        }
        return parsed.data.content
          .filter((block) => block.type === "text" && typeof block.text === "string")
          .map((block) => block.text ?? "")
          .join("\n")
          .trim()
      },
      provider,
    }
  }

  const OpenAIResponseSchema = z.object({
    choices: z.array(
      z.object({
        message: z.object({ content: z.string().nullable().optional() }),
      }),
    ),
  })

  return {
    complete: async (prompt: string) => {
      const apiKey = process.env["OPENAI_API_KEY"]?.trim()
      if (!apiKey) {
        throw new Error("Missing OPENAI_API_KEY for --judge openai")
      }
      const res = await fetch("https://api.openai.com/v1/chat/completions", {
        body: JSON.stringify({
          messages: [{ content: prompt, role: "user" }],
          model: model ?? "gpt-4.1-mini",
          temperature: 0,
        }),
        headers: {
          Authorization: `Bearer ${apiKey}`,
          "Content-Type": "application/json",
        },
        method: "POST",
      })
      if (!res.ok) {
        throw new Error(`OpenAI judge HTTP ${res.status}: ${await res.text()}`)
      }
      const parsed = OpenAIResponseSchema.parse(await res.json())
      return (parsed.choices[0]?.message.content ?? "").trim()
    },
    provider,
  }
}

const BlindVerdictSchema = z.object({
  human_guess: z.enum(["A", "B", "tie"]),
  mild_violations_a: z.array(z.string()).default([]),
  mild_violations_b: z.array(z.string()).default([]),
  reason: z.string().default(""),
  severe_violations_a: z.array(z.string()).default([]),
  severe_violations_b: z.array(z.string()).default([]),
})

export type BlindEvalInputItem = {
  id: string
  threadText: string
  realReply: string
  aiDraft: string
}

export type BlindEvalItemResult = {
  id: string
  realPosition: "A" | "B"
  judgeGuess: "A" | "B" | "tie"
  identifiedHuman: boolean
  tie: boolean
  reason: string
  aiSevereViolations: Array<string>
  aiMildViolations: Array<string>
}

export type BlindAuthorshipReport = {
  evaluatedCount: number
  correctHumanGuesses: number
  wrongHumanGuesses: number
  ties: number
  distinguishability: number
  loraWinOrTieRate: number
  ci95: [number, number]
  passedTarget: boolean
  avgAISevereViolations: number
  avgAIMildViolations: number
  items: Array<BlindEvalItemResult>
}

const deterministicFlip = (id: string, seed: number): boolean => {
  let hash = seed >>> 0
  for (let i = 0; i < id.length; i++) {
    hash = (Math.imul(hash, 31) + id.charCodeAt(i)) >>> 0
  }
  return (hash & 1) === 0
}

export const bootstrapCI95 = (
  values: Array<number>,
  iterations = 1000,
  seed = 42,
): [number, number] => {
  if (values.length === 0) {
    return [0.5, 0.5]
  }
  const n = values.length
  const means: Array<number> = []
  let s = seed >>> 0

  for (let iter = 0; iter < iterations; iter++) {
    let sum = 0
    for (let i = 0; i < n; i++) {
      s = (Math.imul(s, 1_664_525) + 1_013_904_223) >>> 0
      sum += values[s % n] ?? 0
    }
    means.push(sum / n)
  }

  means.sort((a, b) => a - b)
  const low = means[Math.floor(iterations * 0.025)] ?? 0
  const high = means[Math.min(iterations - 1, Math.floor(iterations * 0.975))] ?? 1
  return [Math.round(low * 10_000) / 10_000, Math.round(high * 10_000) / 10_000]
}

type BlindJudgePayload = {
  candidate_a: string
  candidate_b: string
  reference_samples: Array<string>
  rubric?: { mild: Array<string>; severe: Array<string> }
  thread: string
}

const buildBlindJudgePrompt = (input: {
  threadText: string
  candidateA: string
  candidateB: string
  referenceSamples: Array<string>
  rubric?: VoiceRubric
}): string => {
  const rubricPayload =
    input.rubric && (input.rubric.severe.length > 0 || input.rubric.mild.length > 0)
      ? {
          mild: input.rubric.mild.map((r) => r.text),
          severe: input.rubric.severe.map((r) => r.text),
        }
      : undefined

  const payload: BlindJudgePayload = {
    candidate_a: input.candidateA,
    candidate_b: input.candidateB,
    reference_samples: input.referenceSamples.slice(0, 8),
    thread: input.threadText,
  }
  if (rubricPayload) {
    payload.rubric = rubricPayload
  }

  return [
    "You are an impartial forensic authorship judge.",
    "One of Candidate A or Candidate B was written by the real user; the other was generated by an AI trying to imitate their voice.",
    "Compare both against the user's real reference samples (cadence, casing, punctuation, brevity, directness) and optional rubric.",
    "Reply ONLY with a valid JSON object matching:",
    '{"human_guess":"A"|"B"|"tie","reason":"one concise sentence","severe_violations_a":[],"mild_violations_a":[],"severe_violations_b":[],"mild_violations_b":[]}',
    "",
    llml(payload),
  ].join("\n")
}

export const runBlindAuthorshipEval = async (input: {
  items: Array<BlindEvalInputItem>
  referenceSamples: Array<string>
  rubric?: VoiceRubric
  complete: JudgeCompleteFn
  concurrency?: number
  seed?: number
}): Promise<BlindAuthorshipReport> => {
  const seed = input.seed ?? 1337
  const concurrency = input.concurrency ?? 4

  const evaluated = await mapConcurrent(input.items, concurrency, async (item) => {
    const realIsA = deterministicFlip(item.id, seed)
    const candidateA = realIsA ? item.realReply : item.aiDraft
    const candidateB = realIsA ? item.aiDraft : item.realReply
    const prompt = buildBlindJudgePrompt({
      candidateA,
      candidateB,
      referenceSamples: input.referenceSamples,
      rubric: input.rubric,
      threadText: item.threadText,
    })

    const raw = await input.complete(prompt)
    const verdict = parseJSONObjectWithSchema(raw, BlindVerdictSchema)
    const realPosition = realIsA ? "A" : "B"
    const tie = verdict.human_guess === "tie"
    const identifiedHuman = !tie && verdict.human_guess === realPosition
    const aiSevereViolations = realIsA ? verdict.severe_violations_b : verdict.severe_violations_a
    const aiMildViolations = realIsA ? verdict.mild_violations_b : verdict.mild_violations_a

    return {
      aiMildViolations,
      aiSevereViolations,
      id: item.id,
      identifiedHuman,
      judgeGuess: verdict.human_guess,
      realPosition,
      reason: verdict.reason,
      tie,
    } satisfies BlindEvalItemResult
  })

  const evaluatedCount = evaluated.length
  const correctHumanGuesses = evaluated.filter((r) => r.identifiedHuman).length
  const ties = evaluated.filter((r) => r.tie).length
  const wrongHumanGuesses = evaluatedCount - correctHumanGuesses - ties

  const perItemScores = evaluated.map((r) => (r.tie ? 0.5 : r.identifiedHuman ? 1 : 0))
  const distinguishability =
    evaluatedCount > 0
      ? Math.round(((correctHumanGuesses + 0.5 * ties) / evaluatedCount) * 10_000) / 10_000
      : 0.5
  const loraWinOrTieRate =
    evaluatedCount > 0
      ? Math.round(((wrongHumanGuesses + ties) / evaluatedCount) * 10_000) / 10_000
      : 0.5
  const avgAISevereViolations =
    evaluatedCount > 0
      ? Math.round(
          (evaluated.reduce((sum, r) => sum + r.aiSevereViolations.length, 0) / evaluatedCount) *
            1000,
        ) / 1000
      : 0
  const avgAIMildViolations =
    evaluatedCount > 0
      ? Math.round(
          (evaluated.reduce((sum, r) => sum + r.aiMildViolations.length, 0) / evaluatedCount) *
            1000,
        ) / 1000
      : 0

  return {
    avgAIMildViolations,
    avgAISevereViolations,
    ci95: bootstrapCI95(perItemScores, 1000, seed),
    correctHumanGuesses,
    distinguishability,
    evaluatedCount,
    items: evaluated,
    loraWinOrTieRate,
    passedTarget: distinguishability <= 0.55,
    ties,
    wrongHumanGuesses,
  }
}

const ProposedRubricSchema = z.object({
  proposed: z.array(
    z.object({
      rationale: z.string().default(""),
      severity: z.enum(["severe", "mild"]),
      text: z.string().min(4),
    }),
  ),
})

export type ProposedRubricAmendment = z.infer<typeof ProposedRubricSchema>["proposed"][number]

type DistillEditItem = { ai_draft: string; human_sent: string; note?: string }
type DistillPayload = {
  edits: Array<DistillEditItem>
  existing_rubric?: { mild: Array<string>; severe: Array<string> }
}

export const distillRubricFromFeedback = async (input: {
  pairs: Array<{ draft: string; sent: string; note?: string }>
  existingRubric?: VoiceRubric
  complete: JudgeCompleteFn
}): Promise<Array<ProposedRubricAmendment>> => {
  if (input.pairs.length === 0) {
    return []
  }

  const edits = input.pairs.slice(0, 30).map((p) => {
    const entry: DistillEditItem = {
      ai_draft: p.draft,
      human_sent: p.sent,
    }
    if (p.note) {
      entry.note = p.note
    }
    return entry
  })
  const payload: DistillPayload = { edits }
  if (input.existingRubric) {
    payload.existing_rubric = {
      mild: input.existingRubric.mild.map((r) => r.text),
      severe: input.existingRubric.severe.map((r) => r.text),
    }
  }

  const prompt = [
    "You are a sharp copy editor distilling recurring voice rules from a writer's real edits.",
    "Inspect each (ai_draft -> human_sent) pair and optional note. Identify concrete, recurring habits the AI gets wrong (cuts, formality, openers, punctuation, hedging, length).",
    "Propose only concise, non-redundant rules not already in existing_rubric. Rate each rule as 'severe' (breaks the voice) or 'mild' (subtle polish).",
    'Reply ONLY with JSON: {"proposed":[{"severity":"severe"|"mild","text":"concise rule","rationale":"which edits showed this"}]}',
    "",
    llml(payload),
  ].join("\n")

  const raw = await input.complete(prompt)
  const parsed = parseJSONObjectWithSchema(raw, ProposedRubricSchema)
  return parsed.proposed
}
