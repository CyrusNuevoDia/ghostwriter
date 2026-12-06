import { describe, expect, test } from "bun:test"

import { containsScrubPlaceholder, scrubContactDetails } from "./scrub.ts"

describe("scrubContactDetails", () => {
  test("scrubs emails, tokenized links, meeting links, phone numbers, and OTP codes", () => {
    const input =
      "Email me at alex@example.com or call +1 (415) 555-0199. Join https://zoom.us/j/123456 or https://docs.example.com/file?token=abc123. My verification code is 482910."
    const out = scrubContactDetails(input)

    expect(out).toBe(
      "Email me at [email] or call [phone]. Join [link] or [link]. My verification code is [code].",
    )
    expect(containsScrubPlaceholder(out)).toBe(true)
  })

  test("preserves numeric IDs after slashes or equals signs and short numbers", () => {
    const input = "Check https://github.com/org/repo/issues/12345678 and meet at 730"
    expect(scrubContactDetails(input)).toBe(input)
    expect(containsScrubPlaceholder(input)).toBe(false)
  })
})
