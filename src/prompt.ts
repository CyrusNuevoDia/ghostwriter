import { z } from "zod"

import type { Turn } from "./corpus.ts"
import { llml } from "./llml.ts"
import { scrubContactDetails } from "./scrub.ts"
import type { ChatMessage } from "./tinker.ts"

const WRITER_INSTRUCTIONS =
  "Write as the user in their own natural voice. Output only the text they would send or post."

const WRITER_RULES = [
  "Match the user's cadence, brevity, casing, punctuation, and line-break rhythm.",
  "When <intent> is provided, rewrite that rough thought into the user's natural voice while preserving its meaning and concrete details.",
  "State only facts grounded in the conversation, intent, or user context; never invent plans, links, or contact details.",
  "Output only the reply or post text with no preamble, explanation, or surrounding quotes.",
]

type WriterSystemPayload = {
  instructions: string
  rules: Array<string>
  context?: string
}

type ThreadPayload = {
  context?: string
  conversation?: Array<string>
  intent?: string
  task?: string
  reply?: string
}

// System message holds only static per-user content so Tinker caches one prefix across all drafts.
export const buildWriterSystemPrompt = (systemContext?: string): string => {
  const trimmed = systemContext?.trim()
  const payload: WriterSystemPayload = {
    instructions: WRITER_INSTRUCTIONS,
    rules: WRITER_RULES,
  }
  if (trimmed) {
    payload.context = scrubContactDetails(trimmed)
  }
  return llml(payload)
}

export const formatThread = (
  messages: Array<Turn>,
  exampleContext?: string,
  intent?: string,
): string => {
  const turns = messages.map(
    (turn) => `${turn.role === "me" ? "Me" : "Them"}: ${scrubContactDetails(turn.text)}`,
  )
  const ctx = exampleContext?.trim()
  const cleanIntent = intent?.trim()
  const payload: ThreadPayload = {}
  if (turns.length > 0) {
    payload.conversation = turns
  }
  if (ctx) {
    payload.context = scrubContactDetails(ctx)
  }
  if (cleanIntent) {
    payload.intent = scrubContactDetails(cleanIntent)
  }
  if (turns.length === 0 && !ctx && !cleanIntent) {
    payload.task = "standalone post"
  }
  return llml(payload)
}

export const buildWriterMessages = (
  input: { messages: Array<Turn>; context?: string; intent?: string },
  systemContext?: string,
): Array<ChatMessage> => {
  const turns = input.messages.map(
    (turn) => `${turn.role === "me" ? "Me" : "Them"}: ${scrubContactDetails(turn.text)}`,
  )
  const hasTurns = turns.length > 0
  const ctx = input.context?.trim()
  const cleanIntent = input.intent?.trim()
  const task = hasTurns
    ? cleanIntent
      ? "Rewrite my intent as my next message in my voice."
      : "Write my next message."
    : cleanIntent
      ? "Rewrite my intent in my voice."
      : "Write a post in my voice."
  const payload: ThreadPayload = { task }
  if (hasTurns) {
    payload.conversation = turns
  }
  if (ctx) {
    payload.context = scrubContactDetails(ctx)
  }
  if (cleanIntent) {
    payload.intent = scrubContactDetails(cleanIntent)
  }
  return [
    { content: buildWriterSystemPrompt(systemContext), role: "system" },
    {
      content: llml(payload),
      role: "user",
    },
  ]
}

export const buildCasualNegativeMessages = (input: {
  messages: Array<Turn>
  context?: string
  intent?: string
}): Array<ChatMessage> => {
  const turns = input.messages.map(
    (turn) => `${turn.role === "me" ? "Me" : "Them"}: ${scrubContactDetails(turn.text)}`,
  )
  const hasTurns = turns.length > 0
  const ctx = input.context?.trim()
  const cleanIntent = input.intent?.trim()
  const task = hasTurns
    ? cleanIntent
      ? "Express this intent as my next message."
      : "Write my next message."
    : cleanIntent
      ? "Express this intent as a natural post."
      : "Write a short post."
  const payload: ThreadPayload = { task }
  if (hasTurns) {
    payload.conversation = turns
  }
  if (ctx) {
    payload.context = scrubContactDetails(ctx)
  }
  if (cleanIntent) {
    payload.intent = scrubContactDetails(cleanIntent)
  }
  return [
    {
      content: llml({
        instructions: hasTurns
          ? "Write a casual, natural text-message reply as a friendly person texting a friend. Output only the reply text."
          : "Write a casual, natural social post as a friendly person. Output only the post text.",
      }),
      role: "system",
    },
    {
      content: llml(payload),
      role: "user",
    },
  ]
}

const INTENT_EXTRACTOR_SYSTEM = llml({
  instructions:
    "Summarize the user's real message or post into a short, plain, style-neutral rough thought (intent) describing what they want to communicate.",
  rules: [
    "Keep concrete facts, times, places, names, numbers, and yes/no decisions from the reply.",
    "Do NOT copy the user's exact phrasing, slang, casing, line breaks, or emoticons.",
    "Write one concise sentence (6 to 22 words) with no preamble or quotes.",
  ],
})

export const buildIntentExtractorMessages = (
  messages: Array<Turn>,
  reply: string,
  exampleContext?: string,
): Array<ChatMessage> => {
  const turns = messages.map(
    (turn) => `${turn.role === "me" ? "Me" : "Them"}: ${scrubContactDetails(turn.text)}`,
  )
  const hasTurns = turns.length > 0
  const ctx = exampleContext?.trim()
  const payload: ThreadPayload = {
    reply: scrubContactDetails(reply),
    task: hasTurns
      ? "Write the plain rough intent behind this reply."
      : "Write the plain rough intent behind this post.",
  }
  if (hasTurns) {
    payload.conversation = turns
  }
  if (ctx) {
    payload.context = scrubContactDetails(ctx)
  }
  return [
    { content: INTENT_EXTRACTOR_SYSTEM, role: "system" },
    {
      content: llml(payload),
      role: "user",
    },
  ]
}

const RERANKER_SYSTEM = llml({
  instructions:
    'You are a voice classifier. Given a message thread and two candidate replies (A and B), decide which reply was written by the real user rather than an AI assistant. Respond with a single letter: "A" or "B".',
})

export const buildRerankerMessages = (
  threadText: string,
  candidateA: string,
  candidateB: string,
): Array<ChatMessage> => [
  { content: RERANKER_SYSTEM, role: "system" },
  {
    content: llml({
      candidateA,
      candidateB,
      task: "Which candidate matches the real user's voice? Answer A or B.",
      thread: threadText,
    }),
    role: "user",
  },
]

const LOGIC_GATE_SYSTEM = llml({
  instructions:
    'Verify whether a drafted reply makes coherent sense given the thread and avoids inventing unsupported facts. Reply with strict JSON only: {"makes_sense": true, "faithful": true}.',
})

export const buildLogicGateMessages = (threadText: string, draft: string): Array<ChatMessage> => [
  { content: LOGIC_GATE_SYSTEM, role: "system" },
  {
    content: llml({
      draft,
      task: "Return strict JSON with boolean fields makes_sense and faithful.",
      thread: threadText,
    }),
    role: "user",
  },
]

export const parseRerankerChoice = (raw: string): "A" | "B" | null => {
  const match = /\b([AB])\b/i.exec(raw.trim())
  if (!match?.[1]) {
    return null
  }
  const upper = match[1].toUpperCase()
  return upper === "A" || upper === "B" ? upper : null
}

const LogicGateVerdictSchema = z.object({
  faithful: z.boolean(),
  makes_sense: z.boolean(),
})

export const parseLogicGateVerdict = (
  raw: string,
): { makesSense: boolean; faithful: boolean } | null => {
  const match = /\{[\s\S]*\}/.exec(raw)
  if (!match) {
    return null
  }
  try {
    const parsed = LogicGateVerdictSchema.safeParse(JSON.parse(match[0]))
    if (parsed.success) {
      return { faithful: parsed.data.faithful, makesSense: parsed.data.makes_sense }
    }
    return null
  } catch {
    return null
  }
}
