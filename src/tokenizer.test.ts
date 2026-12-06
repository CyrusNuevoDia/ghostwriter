import { describe, expect, test } from "bun:test"

import { cleanDecodedReply, createTokenizerFromRaw } from "./tokenizer.ts"

const fakeApplyChatTemplate = (
  messages: Array<{ role: string; content: string }>,
  options: { chat_template: string; reasoning_effort: number; tokenize: boolean },
): string => {
  expect(options.reasoning_effort).toBe(0)
  expect(options.chat_template).toBe("jinja-template")
  return messages
    .map((m) =>
      m.role === "assistant"
        ? `<|message_model|><|content_text|>${m.content}<|end_message|>`
        : `<|message_${m.role}|>${m.content}<|end_message|>`,
    )
    .join("")
}

const makeFakeRawTokenizer = () => {
  const vocab = new Map<string, number>([
    ["<|end_message|>", 200_010],
    ["<|message_model|>", 200_005],
    ["<|content_text|>", 200_006],
  ])
  const reverse = new Map<number, string>()
  for (const [k, v] of vocab) {
    reverse.set(v, k)
  }
  let nextId = 100

  const encode = (text: string): Array<number> => {
    const tokens = text.match(/<\|[^|>]+\|>|[^\s<]+|\s+|</g) ?? []
    return tokens.map((piece) => {
      let id = vocab.get(piece)
      if (id === undefined) {
        id = nextId++
        vocab.set(piece, id)
        reverse.set(id, piece)
      }
      return id
    })
  }

  const decode = (ids: Array<number>) => ids.map((id) => reverse.get(id) ?? "").join("")

  return { apply_chat_template: fakeApplyChatTemplate, decode, encode }
}

describe("tokenizer", () => {
  test("promptTokens appends forced text-message header and trainExample keeps prefix aligned", () => {
    const tok = createTokenizerFromRaw(makeFakeRawTokenizer(), "jinja-template")
    expect(tok.endMessageToken).toBe(200_010)

    const messages = [
      { content: "Be yourself.", role: "system" as const },
      { content: "hey free tonight?", role: "user" as const },
    ]
    const prompt = tok.promptTokens(messages)
    expect(tok.decode(prompt)).toEndWith("<|message_model|><|content_text|>")

    const example = tok.trainExample(messages, "yeah down")
    expect(example.promptLen).toBeLessThan(example.tokens.length)
    expect(tok.decode(example.tokens.slice(example.promptLen))).toBe(
      "<|message_model|><|content_text|>yeah down<|end_message|>",
    )
  })

  test("cleanDecodedReply removes thinking blocks and special tokens", () => {
    const raw =
      "<|content_thought|>thinking about stuff<|content_text|>down for ramen<|end_message|>"
    expect(cleanDecodedReply(raw)).toBe("down for ramen")
  })
})
