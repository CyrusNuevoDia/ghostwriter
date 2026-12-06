import { describe, expect, test } from "bun:test"

import { computeStylometry } from "./corpus.ts"
import { echoCheck, voiceGate } from "./voice-gate.ts"

describe("voiceGate", () => {
  test("passes natural human replies and adapts em-dash / length limits to user stylometry", () => {
    const profile = computeStylometry([
      "yeah down for ramen\nsend me the spot",
      "running 10 mins late",
      "sounds good — see you at 7",
    ])

    const clean = voiceGate("yeah 100% down\nsee you there", "Them: ramen at 7?", profile)
    expect(clean.ok).toBe(true)
    expect(clean.score).toBe(1)

    // Since user uses em-dashes (>= 5% rate), 1 em-dash is allowed, 2 is rejected.
    expect(voiceGate("yeah — down for 7", "Them: ramen?", profile).ok).toBe(true)
    expect(voiceGate("yeah — down — see you", "Them: ramen?", profile).ok).toBe(false)
  })

  test("rejects AI slop, scrub placeholders, invented URLs, and verbosity", () => {
    const slop = voiceGate(
      "Certainly! It's not just dinner, it's a game-changer. Email me at [email] or visit https://invented.example.com",
      "Them: dinner tonight?",
    )

    expect(slop.ok).toBe(false)
    expect(slop.violations).toContain("slop:meta_preamble")
    expect(slop.violations).toContain("slop:ai_buzzword")
    expect(slop.violations).toContain("antithesis:not_x_its_y")
    expect(slop.violations).toContain("placeholder:scrub_token")
    expect(slop.violations).toContain("invented_url:https://invented.example.com")
  })

  test("echoCheck rejects verbatim parroting of the incoming message", () => {
    const thread = "Them: hey can we move our dinner meeting to seven thirty tonight downtown"
    expect(echoCheck(thread, "can we move our dinner meeting to seven thirty tonight")).toBe(false)
    expect(echoCheck(thread, "yeah 730 works great for me")).toBe(true)
  })
})
