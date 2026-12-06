import type { StylometryProfile } from "./corpus.ts"
import { containsScrubPlaceholder } from "./scrub.ts"

export type VoiceGateResult = {
  ok: boolean
  score: number
  violations: Array<string>
}

const ANTITHESIS_PATTERNS: Array<[string, RegExp]> = [
  [
    "not_x_its_y",
    /\b(?:it(?:'s|’s| is)|that(?:'s|’s| is)|this is|they(?:'re|’re| are))\s+not\s+[^.!?\n]{2,65}[.,;:\n]+\s*(?:it(?:'s|’s| is)|that(?:'s|’s| is)|this is|they(?:'re|’re| are))\b/i,
  ],
  [
    "isnt_x_its_y",
    /\b(?:isn't|isn’t|aren't|aren’t|wasn't|wasn’t|weren't|weren’t)\s+[^.!?\n]{2,65}[.,;:\n]+\s*(?:it(?:'s|’s| is| was)|they(?:'re|’re| are| were)|that(?:'s|’s| is| was))\b/i,
  ],
  [
    "not_about_x_about_y",
    /\bnot\s+(?:just\s+)?about\s+[^.!?\n]{2,55}[.,;:\n]+\s*(?:it(?:'s|’s| is)\s+)?about\b/i,
  ],
  [
    "not_x_comma_its_y",
    /\bnot\s+(?:a\s+|an\s+|the\s+)?[A-Za-z0-9\s-]{2,40},\s*(?:it(?:'s|’s| is)|but\s+(?:a|an|the|it))\b/i,
  ],
]

const AI_SLOP_PATTERNS: Array<[string, RegExp]> = [
  [
    "meta_preamble",
    /^(?:here(?:'s|’s| is)\s+(?:a\s+|the\s+|my\s+)?(?:draft|reply|response|message)|sure[,!:]|certainly[,!:]|of course[,!:]|i(?:'d| would) be (?:happy|delighted|glad) to|as an ai\b)/i,
  ],
  [
    "ai_buzzword",
    /\b(?:revolutionize|game[- ]changer|tapestry|delve|seamlessly|unlock the power|supercharge|elevate your|in today's fast[- ]paced|paradigm shift|synergy|let that sink in|read that again)\b/i,
  ],
  [
    "copywriter_opener",
    /(?:^|\n)\s*(?:the\s+#?1\s+(?:reason|mistake)|the\s+(?:secret|truth|reality)\s+is\b|today\s+i(?:'m| am)\s+excited\s+to\s+(?:share|announce)\b)/i,
  ],
  ["emoji_spam", /[1-9]️⃣|🚨|👇/],
  [
    "template_placeholder",
    /@?\[(?:name|company|handle|url|product|tool|insert|your\s+[^\]]+)[^\]]*\]/i,
  ],
  ["control_token", /<\|[^|>\n]{1,48}\|>/],
  ["runaway_repeat", /([^\s0-9a-zA-Z])\1{5,}|([a-zA-Z])\2{7,}/],
]

const URL_RE = /(?:https?:\/\/\S+|\b[a-z0-9-]+\.(?:com|dev|ai|io|org|co|net|app)(?:\/\S*)?)/gi
const HANDLE_RE = /(?<![A-Za-z0-9_])@([A-Za-z0-9_]{2,25})/g
const HASHTAG_RE = /(?:^|\s)#[A-Za-z][A-Za-z0-9_]*/

const coherenceViolations = (draft: string): Array<string> => {
  const violations: Array<string> = []
  const trimmed = draft.trim()
  const lower = trimmed.toLowerCase()

  const words = lower.match(/[a-z0-9']+/g) ?? []
  if (words.length >= 12) {
    const trigrams = new Map<string, number>()
    for (let i = 0; i <= words.length - 3; i++) {
      const key = `${words[i]} ${words[i + 1]} ${words[i + 2]}`
      const count = (trigrams.get(key) ?? 0) + 1
      trigrams.set(key, count)
      if (count >= 3) {
        violations.push(`coherence:repeat_3gram:${key}`)
        break
      }
    }
  }

  const dup = /\b([a-z]{3,})\s+\1\b/.exec(lower)
  if (dup?.[1] && !["very", "really", "had", "that", "haha"].includes(dup[1])) {
    violations.push(`coherence:dup_word:${dup[1]}`)
  }

  if (trimmed.endsWith(":")) {
    violations.push("coherence:dangling_colon")
  }

  return violations
}

const groundingViolations = (draft: string, threadText: string): Array<string> => {
  if (!threadText.trim()) {
    return []
  }

  const violations: Array<string> = []
  const threadLower = threadText.toLowerCase()

  const threadHandles = new Set(
    Array.from(threadText.matchAll(HANDLE_RE), (m) => (m[1] ?? "").toLowerCase()),
  )
  for (const match of draft.matchAll(HANDLE_RE)) {
    const handle = (match[1] ?? "").toLowerCase()
    if (handle && !threadHandles.has(handle)) {
      violations.push(`invented_handle:@${handle}`)
    }
  }

  const threadURLs = new Set(
    Array.from(threadText.matchAll(URL_RE), (m) => m[0].toLowerCase().replace(/[.,)\]]+$/, "")),
  )
  for (const match of draft.matchAll(URL_RE)) {
    const url = match[0].toLowerCase().replace(/[.,)\]]+$/, "")
    if (url && !threadURLs.has(url) && !threadLower.includes(url)) {
      violations.push(`invented_url:${url}`)
    }
  }

  if (HASHTAG_RE.test(draft) && !HASHTAG_RE.test(threadText)) {
    violations.push("slop:hashtag")
  }

  return violations
}

// Rejects drafts that parrot long verbatim spans from the incoming thread instead of replying.
export const echoCheck = (
  threadText: string,
  draft: string,
  maxShared5GramRatio = 0.35,
): boolean => {
  const threadWords = threadText.toLowerCase().match(/[a-z0-9']+/g) ?? []
  const draftWords = draft.toLowerCase().match(/[a-z0-9']+/g) ?? []

  if (threadWords.length < 6 || draftWords.length < 6) {
    return true
  }

  const thread5 = new Set<string>()
  for (let i = 0; i <= threadWords.length - 5; i++) {
    thread5.add(threadWords.slice(i, i + 5).join(" "))
  }

  let total = 0
  let shared = 0
  for (let i = 0; i <= draftWords.length - 5; i++) {
    total++
    if (thread5.has(draftWords.slice(i, i + 5).join(" "))) {
      shared++
    }
  }

  return total === 0 || shared / total <= maxShared5GramRatio
}

export const voiceGate = (
  draft: string,
  threadText = "",
  stylometry?: StylometryProfile,
): VoiceGateResult => {
  const trimmed = draft.trim()
  const violations: Array<string> = []

  if (trimmed.length === 0) {
    return { ok: false, score: 0, violations: ["empty"] }
  }

  const maxCharsCap = stylometry?.maxCharsCap ?? 360
  if (trimmed.length > maxCharsCap) {
    violations.push(`length:too_long:${trimmed.length}>${maxCharsCap}`)
  }

  if (containsScrubPlaceholder(trimmed)) {
    violations.push("placeholder:scrub_token")
  }

  for (const [name, pattern] of AI_SLOP_PATTERNS) {
    if (pattern.test(trimmed)) {
      violations.push(`slop:${name}`)
    }
  }

  for (const [name, pattern] of ANTITHESIS_PATTERNS) {
    if (pattern.test(trimmed)) {
      violations.push(`antithesis:${name}`)
    }
  }

  const emDashCount = (trimmed.match(/—/g) ?? []).length
  const allowedEmDashes = stylometry && stylometry.emDashRate >= 0.05 ? 1 : 0
  if (emDashCount > allowedEmDashes) {
    violations.push(`style:em_dash:${emDashCount}>${allowedEmDashes}`)
  }

  violations.push(...coherenceViolations(trimmed), ...groundingViolations(trimmed, threadText))

  const score = violations.length === 0 ? 1 : violations.length === 1 ? 0.5 : 0
  return { ok: violations.length === 0, score, violations }
}
