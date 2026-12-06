import { describe, expect, test } from "bun:test"
import { mkdtemp, rm } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"

import { computeStylometry, writeCorpusJSONL } from "./corpus.ts"
import { runTrainingPipeline, selectGatekeeperWinner } from "./pipeline.ts"
import { readActiveModel } from "./state.ts"
import { createTinkerClient } from "./tinker.ts"
import { createTokenizerFromRaw } from "./tokenizer.ts"

const fakeTemplate = (messages: Array<{ role: string; content: string }>): string =>
  messages
    .map((m) =>
      m.role === "assistant"
        ? `<|message_model|><|content_text|>${m.content}<|end_message|>`
        : `<|message_${m.role}|>${m.content}<|end_message|>`,
    )
    .join("")

const makeFakeTokenizer = () => {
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

  return createTokenizerFromRaw(
    {
      apply_chat_template: fakeTemplate,
      decode: (ids) => ids.map((id) => reverse.get(id) ?? "").join(""),
      encode,
    },
    "template",
  )
}

describe("selectGatekeeperWinner", () => {
  test("rejects verbose DPO candidate and keeps v2", () => {
    const real = computeStylometry(["yeah down for 7", "sounds good see you then"])
    const winner = selectGatekeeperWinner(
      {
        v1: {
          avgChars: 28,
          meanNLL: 2.5,
          multilineRate: 0.1,
          sampleCount: 10,
          voiceGatePassRate: 0.8,
        },
        v2: {
          avgChars: 24,
          meanNLL: 2.2,
          multilineRate: 0.2,
          rerankerWinRate: 0.65,
          sampleCount: 10,
          voiceGatePassRate: 0.9,
        },
        v3: {
          avgChars: 210, // Verbosity blowup
          meanNLL: 2.1,
          multilineRate: 0.5,
          rerankerWinRate: 0.72,
          sampleCount: 10,
          voiceGatePassRate: 0.9,
        },
      },
      real,
    )
    expect(winner).toBe("v2")
  })

  test("promotes v3 when concise and stronger on reranker and voice gate", () => {
    const real = computeStylometry(["yeah down for 7", "sounds good see you then"])
    const winner = selectGatekeeperWinner(
      {
        v1: {
          avgChars: 28,
          meanNLL: 2.5,
          multilineRate: 0.1,
          sampleCount: 10,
          voiceGatePassRate: 0.8,
        },
        v2: {
          avgChars: 26,
          meanNLL: 2.2,
          multilineRate: 0.2,
          rerankerWinRate: 0.62,
          sampleCount: 10,
          voiceGatePassRate: 0.9,
        },
        v3: {
          avgChars: 25,
          meanNLL: 2.25,
          multilineRate: 0.2,
          rerankerWinRate: 0.71,
          sampleCount: 10,
          voiceGatePassRate: 0.95,
        },
      },
      real,
    )
    expect(winner).toBe("v3")
  })
})

const jsonResponse = (payload: unknown, status = 200) =>
  status === 204
    ? new Response(null, { status: 204 })
    : new Response(JSON.stringify(payload), {
        headers: { "content-type": "application/json" },
        status,
      })

describe("runTrainingPipeline (mocked Tinker)", () => {
  test("runs fast recipe end-to-end, promotes winner with TTL=null, and prunes intermediates", async () => {
    const dir = await mkdtemp(join(tmpdir(), "voice-lm-pipe-"))
    const stateDir = join(dir, ".state")
    const corpusPath = join(dir, "corpus.jsonl")

    const examples = Array.from({ length: 12 }, (_, i) => ({
      id: `ex_${i}`,
      messages: [{ role: "them" as const, text: `hey want to grab food at ${i + 1}?` }],
      reply: `yeah down for ${i + 1}pm`,
      timestamp: new Date(Date.UTC(2026, 10, i + 1)).toISOString(),
    }))
    await writeCorpusJSONL(corpusPath, examples)

    const tok = makeFakeTokenizer()
    let reqCounter = 0
    const futures = new Map<string, unknown>()
    const checkpointsByRun = new Map<string, Array<string>>()
    const ttlUpdates: Array<{ url: string; ttl: number | null }> = []
    const deletedURLs: Array<string> = []
    const sampleReplyTokens = tok.encode("yeah down for sure")

    const mockFetch = (async (input: string | URL | Request, init?: RequestInit) => {
      const isReq = typeof input === "object" && input !== null && "url" in input
      const url = typeof input === "string" ? input : isReq ? input.url : input.toString()
      const method = (init?.method ?? (isReq ? input.method : "GET")).toUpperCase()
      const rawBody = init?.body ?? (isReq ? await input.clone().text() : undefined)
      const body =
        typeof rawBody === "string" && rawBody.length > 0 ? JSON.parse(rawBody) : undefined

      if (url.endsWith("/create_session")) {
        return jsonResponse({ session_id: "sess-1" })
      }
      if (url.endsWith("/session_heartbeat")) {
        return jsonResponse({})
      }
      if (url.endsWith("/create_model")) {
        const id = `req-${++reqCounter}`
        futures.set(id, { model_id: "tr-run-1" })
        return jsonResponse({ request_id: id }, 202)
      }
      if (url.endsWith("/forward_backward") || url.endsWith("/forward")) {
        const id = `req-${++reqCounter}`
        const data = (body.forward_backward_input ?? body.forward_input).data as Array<{
          loss_fn_inputs: { target_tokens: { data: Array<number> } }
        }>
        futures.set(id, {
          loss_fn_outputs: data.map((d) => ({
            logprobs: { data: d.loss_fn_inputs.target_tokens.data.map(() => -1.5) },
          })),
          metrics: { loss: 1.5 },
        })
        return jsonResponse({ request_id: id }, 202)
      }
      if (url.endsWith("/optim_step")) {
        const id = `req-${++reqCounter}`
        futures.set(id, { metrics: {} })
        return jsonResponse({ request_id: id }, 202)
      }
      if (url.endsWith("/save_weights_for_sampler")) {
        const id = `req-${++reqCounter}`
        const path = `tinker://tr-run-1/sampler_weights/${body.path}`
        const list = checkpointsByRun.get("tr-run-1") ?? []
        list.push(path, "tinker://tr-run-1/weights/orphan-intermediate")
        checkpointsByRun.set("tr-run-1", list)
        futures.set(id, { path })
        return jsonResponse({ request_id: id }, 202)
      }
      if (url.endsWith("/create_sampling_session")) {
        return jsonResponse({ sampling_session_id: "ss-1" })
      }
      if (url.endsWith("/asample")) {
        const id = `req-${++reqCounter}`
        const tokens = body.prompt.chunks[0].tokens as Array<number>
        futures.set(id, {
          prompt_logprobs: body.prompt_logprobs
            ? tokens.map((_, idx) => (idx === 0 ? null : -1.2))
            : null,
          sequences: [{ stop_reason: "stop", tokens: sampleReplyTokens }],
        })
        return jsonResponse({ request_id: id }, 202)
      }
      if (url.endsWith("/retrieve_future")) {
        return jsonResponse(futures.get(body.request_id) ?? {})
      }
      if (method === "PUT" && url.endsWith("/ttl")) {
        ttlUpdates.push({ ttl: body.ttl_seconds, url })
        return jsonResponse({}, 204)
      }
      if (method === "GET" && url.includes("/checkpoints")) {
        const list = checkpointsByRun.get("tr-run-1") ?? []
        return jsonResponse({
          checkpoints: list.map((p) => ({
            checkpoint_id: p.split("/").slice(3).join("/"),
            checkpoint_type: "sampler",
            tinker_path: p,
          })),
        })
      }
      if (method === "DELETE") {
        deletedURLs.push(url)
        return jsonResponse({}, 204)
      }
      return jsonResponse({})
    }) as typeof fetch

    try {
      const client = createTinkerClient({ apiKey: "test-key", fetch: mockFetch })
      const res = await runTrainingPipeline({
        awaitOptions: { intervalMs: 1 },
        batchSize: 4,
        client,
        corpusPath,
        recipe: "fast",
        sftEpochs: 1,
        stateDir,
        tier: "free",
        tokenizer: tok,
      })

      expect(res.run.status).toBe("completed")
      expect(res.run.gatekeeperWinner).toBe("v1")
      expect(res.promotedWriterPath).toStartWith("tinker://tr-run-1/sampler_weights/")
      expect(ttlUpdates.some((u) => u.ttl === null)).toBe(true)
      expect(res.prunedCheckpoints).toEqual(["tinker://tr-run-1/weights/orphan-intermediate"])
      expect(deletedURLs.length).toBe(1)

      const active = await readActiveModel(stateDir)
      expect(active?.writerPath).toBe(res.promotedWriterPath)
      expect(active?.tier).toBe("free")
    } finally {
      await rm(dir, { force: true, recursive: true })
    }
  })
})
