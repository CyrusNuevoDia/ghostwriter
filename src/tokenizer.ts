import { mkdir, readFile, writeFile } from "node:fs/promises"
import { dirname, join } from "node:path"

import { AutoTokenizer } from "@huggingface/transformers"

import { INKLING_2_MINI_PAID, INKLING_END_MESSAGE_TOKEN } from "./tinker.ts"
import type { ChatMessage } from "./tinker.ts"

export const DEFAULT_TOKENIZER_MODEL = INKLING_2_MINI_PAID
const CHAT_TEMPLATE_URL = `https://huggingface.co/${DEFAULT_TOKENIZER_MODEL}/resolve/main/chat_template.jinja`
const MODEL_TEXT_HEADER = "<|message_model|><|content_text|>"
const END_MESSAGE_MARKER = "<|end_message|>"

export type TokenizedExample = { tokens: Array<number>; promptLen: number }

type ChatTemplateOptions = {
  chat_template: string
  reasoning_effort: number
  tokenize: boolean
}

export type Tokenizer = {
  readonly endMessageToken: number
  encode: (text: string) => Array<number>
  decode: (ids: Array<number>, options?: { skipSpecialTokens?: boolean }) => string
  renderChat: (messages: Array<ChatMessage>) => string
  promptTokens: (messages: Array<ChatMessage>) => Array<number>
  trainExample: (messages: Array<ChatMessage>, reply: string) => TokenizedExample
}

type RawTokenizer = {
  encode: (text: string, options?: { add_special_tokens?: boolean }) => Array<number>
  decode: (ids: Array<number>, options?: { skip_special_tokens?: boolean }) => string
  apply_chat_template: (
    messages: Array<ChatMessage>,
    options: ChatTemplateOptions,
  ) => string | Array<number>
}

export const createTokenizerFromRaw = (raw: RawTokenizer, chatTemplate: string): Tokenizer => {
  const renderChat = (messages: Array<ChatMessage>): string => {
    const rendered = raw.apply_chat_template(messages, {
      chat_template: chatTemplate,
      reasoning_effort: 0,
      tokenize: false,
    })

    if (typeof rendered !== "string") {
      throw new Error("Expected string output from apply_chat_template")
    }
    return rendered
  }

  const encode = (text: string): Array<number> => raw.encode(text, { add_special_tokens: false })

  const decode = (ids: Array<number>, options?: { skipSpecialTokens?: boolean }): string =>
    raw.decode(ids, { skip_special_tokens: options?.skipSpecialTokens ?? false })

  const encodedEnd = encode(END_MESSAGE_MARKER)
  const endMessageToken = encodedEnd[0] ?? INKLING_END_MESSAGE_TOKEN

  const promptTokens = (messages: Array<ChatMessage>): Array<number> =>
    encode(`${renderChat(messages)}${MODEL_TEXT_HEADER}`)

  const trainExample = (messages: Array<ChatMessage>, reply: string): TokenizedExample => {
    const prompt = encode(renderChat(messages))
    const tokens = encode(renderChat([...messages, { content: reply, role: "assistant" }]))

    if (!prompt.every((token, index) => tokens[index] === token)) {
      throw new Error("Prompt is not a token prefix of the full sequence")
    }

    return { promptLen: prompt.length, tokens }
  }

  return {
    decode,
    encode,
    endMessageToken,
    promptTokens,
    renderChat,
    trainExample,
  }
}

const loadChatTemplate = async (cacheDir?: string): Promise<string> => {
  const cachePath = cacheDir ? join(cacheDir, "chat_template.jinja") : undefined

  if (cachePath) {
    try {
      return await readFile(cachePath, "utf8")
    } catch {
      // Cache miss — fetch from Hugging Face below.
    }
  }

  const response = await fetch(CHAT_TEMPLATE_URL)
  if (!response.ok) {
    throw new Error(`Failed to fetch Inkling chat_template.jinja: HTTP ${response.status}`)
  }

  const template = await response.text()
  if (cachePath) {
    await mkdir(dirname(cachePath), { recursive: true })
    await writeFile(cachePath, template, "utf8")
  }
  return template
}

let cachedTokenizerPromise: Promise<Tokenizer> | undefined

export const loadTokenizer = (options?: { cacheDir?: string }): Promise<Tokenizer> => {
  if (!cachedTokenizerPromise) {
    cachedTokenizerPromise = (async () => {
      const [raw, chatTemplate] = await Promise.all([
        AutoTokenizer.from_pretrained(DEFAULT_TOKENIZER_MODEL),
        loadChatTemplate(options?.cacheDir),
      ])

      const adapter: RawTokenizer = {
        apply_chat_template: (messages, opts) => {
          const result = raw.apply_chat_template(messages, opts)
          if (typeof result === "string" || Array.isArray(result)) {
            return result
          }
          throw new Error("Unexpected apply_chat_template output type")
        },
        decode: (ids, opts) => raw.decode(ids, opts),
        encode: (text, opts) => raw.encode(text, opts),
      }
      return createTokenizerFromRaw(adapter, chatTemplate)
    })()
  }

  return cachedTokenizerPromise
}

// Strips Inkling special control tokens and any leaked thinking block from decoded samples.
export const cleanDecodedReply = (decoded: string): string => {
  const withoutThinking = decoded.replaceAll(
    /<\|content_thought\|>[\s\S]*?(?:<\|content_text\|>|<\|end_content\|>)/g,
    "",
  )
  return withoutThinking.replaceAll(/<\|[^|>\n]{1,48}\|>/g, "").trim()
}
