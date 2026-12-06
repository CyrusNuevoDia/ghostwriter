// Strips contact details and secrets before text leaves the machine for Tinker.
// Order matters: emails and URLs are scrubbed before phone numbers so digits inside
// addresses and URL paths/query strings are not misclassified.

const EMAIL = /[\w.%+-]+@[\w-]+(?:\.[\w-]+)+/g

// Links with query strings often carry session/invite tokens.
const QUERY_LINK = /\bhttps?:\/\/[^\s]+\?[^\s]*[^\s.,!?;:)\]]/gi

const MEETING_LINK =
  /\b(?:https?:\/\/)?(?:www\.)?(?:cal\.com|calendly\.com|zoom\.us|meet\.google\.com|wa\.me)\/[^\s]*[^\s.,!?;:)\]]/gi

const PROFILE_LINK = /\b(?:https?:\/\/)?(?:[a-z]{2,3}\.)?linkedin\.com\/in\/[^\s/?#]+\/?/gi

const OTP_PHRASE =
  /\b((?:verification|security|login|auth|passcode|otp|2fa|confirmation)\s+code(?:\s+is)?[:\s#-]+)(\d{4,8})\b/gi

// 7+ digits with optional +country code and common separators, avoiding URL path/query IDs.
const PHONE = /(?<![\w./=])\+?\d[\d\s().-]{5,}\d(?![\w])/g

const MIN_PHONE_DIGITS = 7

const SCRUB_PLACEHOLDER = /\[(?:email|phone|link|profile|code)\]/i

export const scrubContactDetails = (text: string): string =>
  text
    .replaceAll(EMAIL, "[email]")
    .replaceAll(QUERY_LINK, "[link]")
    .replaceAll(MEETING_LINK, "[link]")
    .replaceAll(PROFILE_LINK, "[profile]")
    .replaceAll(OTP_PHRASE, "$1[code]")
    .replaceAll(PHONE, (match) =>
      match.replaceAll(/\D/g, "").length >= MIN_PHONE_DIGITS ? "[phone]" : match,
    )

export const containsScrubPlaceholder = (text: string): boolean => SCRUB_PLACEHOLDER.test(text)
