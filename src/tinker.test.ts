import { describe, expect, test } from "bun:test"

import {
  createTinkerClient,
  datumFrom,
  openTinkerSession,
  parseTinkerPath,
  pruneCheckpoints,
  TinkerFutureFailedError,
  TinkerResult,
} from "./tinker.ts"

type MockCall = {
  url: string
  method: string
  headers: Record<string, string>
  body: unknown
}

const makeMockFetch = (handler: (call: MockCall) => { status?: number; body?: unknown }) => {
  const calls: Array<MockCall> = []

  const mockFetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const isReq = typeof input === "object" && input !== null && "url" in input
    const url = typeof input === "string" ? input : isReq ? input.url : input.toString()
    const method = (init?.method ?? (isReq ? input.method : "GET")).toUpperCase()
    const rawHeaders = new Headers(init?.headers ?? (isReq ? input.headers : undefined))
    const headers: Record<string, string> = {}
    for (const [k, v] of rawHeaders.entries()) {
      headers[k.toLowerCase()] = v
    }

    let body: unknown = undefined
    const rawBody = init?.body ?? (isReq ? await input.clone().text() : undefined)
    if (typeof rawBody === "string" && rawBody.length > 0) {
      body = JSON.parse(rawBody)
    }

    const call: MockCall = { body, headers, method, url }
    calls.push(call)

    const res = handler(call)
    const status = res.status ?? 200
    if (status === 204) {
      return new Response(null, { status: 204 })
    }
    return new Response(JSON.stringify(res.body ?? {}), {
      headers: { "content-type": "application/json" },
      status,
    })
  }) as typeof fetch

  return { calls, fetch: mockFetch }
}

describe("tinker helpers", () => {
  test("datumFrom shifts inputs and targets/weights by 1", () => {
    const datum = datumFrom([10, 20, 30, 40], [0, 0, 1, 1])
    expect(datum.model_input.chunks[0]?.tokens).toEqual([10, 20, 30])
    expect(datum.loss_fn_inputs.target_tokens).toEqual({
      data: [20, 30, 40],
      dtype: "int64",
      shape: [3],
    })
    expect(datum.loss_fn_inputs.weights).toEqual({
      data: [0, 1, 1],
      dtype: "float32",
      shape: [3],
    })
  })

  test("datumFrom rejects mismatched or short inputs", () => {
    expect(() => datumFrom([1], [1])).toThrow()
    expect(() => datumFrom([1, 2], [1])).toThrow()
  })

  test("parseTinkerPath parses all valid checkpoint kinds", () => {
    expect(parseTinkerPath("tinker://run-1:train:0/sampler_weights/v1-final")).toEqual({
      checkpointId: "sampler_weights/v1-final",
      kind: "sampler_weights",
      name: "v1-final",
      trainingRunId: "run-1:train:0",
    })
    expect(parseTinkerPath("tinker://run-1/weights/state-0")).toEqual({
      checkpointId: "weights/state-0",
      kind: "weights",
      name: "state-0",
      trainingRunId: "run-1",
    })
    expect(() => parseTinkerPath("tinker://run-1/bad_kind/x")).toThrow()
  })
})

describe("createTinkerClient", () => {
  test("awaitFuture polls across 408 and try_again until done", async () => {
    let polls = 0
    const mock = makeMockFetch((call) => {
      if (call.url.endsWith("/retrieve_future")) {
        polls++
        if (polls === 1) {
          return { body: { queue_state: "paused_capacity", type: "try_again" }, status: 408 }
        }
        if (polls === 2) {
          return { body: { queue_state: "running", type: "try_again" }, status: 200 }
        }
        return { body: { path: "tinker://run-1/sampler_weights/v1" }, status: 200 }
      }
      return { body: {} }
    })

    const client = createTinkerClient({ apiKey: "test-key", fetch: mock.fetch })
    const saved = await client.awaitFuture("req-1", TinkerResult.saved, { intervalMs: 1 })
    expect(saved.path).toBe("tinker://run-1/sampler_weights/v1")
    expect(polls).toBe(3)
  })

  test("awaitFuture throws TinkerFutureFailedError on failure payload", async () => {
    const mock = makeMockFetch(() => ({
      body: { category: "user_error", error: "bad datum" },
      status: 200,
    }))
    const client = createTinkerClient({ apiKey: "test-key", fetch: mock.fetch })

    await expect(
      client.awaitFuture("req-err", TinkerResult.saved, { intervalMs: 1 }),
    ).rejects.toBeInstanceOf(TinkerFutureFailedError)
  })

  test("sample includes X-Tinker-Sampling-Backpressure header", async () => {
    const mock = makeMockFetch(() => ({ body: { request_id: "sample-1" }, status: 202 }))
    const client = createTinkerClient({ apiKey: "test-key", fetch: mock.fetch })

    const reqId = await client.sample({
      params: { max_tokens: 64, temperature: 0.7 },
      prompt: [1, 2, 3],
      samplingSessionId: "ss-1",
      seqId: 0,
    })

    expect(reqId).toBe("sample-1")
    expect(mock.calls[0]?.headers["x-tinker-sampling-backpressure"]).toBe("1")
    expect(mock.calls[0]?.headers["x-api-key"]).toBe("test-key")
  })

  test("setCheckpointTTL rejects 0 and accepts null", async () => {
    const mock = makeMockFetch(() => ({ status: 204 }))
    const client = createTinkerClient({ apiKey: "test-key", fetch: mock.fetch })

    await expect(client.setCheckpointTTL("tinker://run-1/sampler_weights/v1", 0)).rejects.toThrow()

    await client.setCheckpointTTL("tinker://run-1/sampler_weights/v1", null)
    expect(mock.calls[0]?.method).toBe("PUT")
    expect(mock.calls[0]?.body).toEqual({ ttl_seconds: null })
  })

  test("pruneCheckpoints deletes everything except kept paths", async () => {
    const deleted: Array<string> = []
    const mock = makeMockFetch((call) => {
      if (call.method === "GET") {
        return {
          body: {
            checkpoints: [
              {
                checkpoint_id: "sampler_weights/v1",
                checkpoint_type: "sampler",
                tinker_path: "tinker://run-1/sampler_weights/v1",
              },
              {
                checkpoint_id: "sampler_weights/v3",
                checkpoint_type: "sampler",
                tinker_path: "tinker://run-1/sampler_weights/v3",
              },
              {
                checkpoint_id: "weights/v2-state",
                checkpoint_type: "training",
                tinker_path: "tinker://run-1/weights/v2-state",
              },
            ],
          },
        }
      }
      if (call.method === "DELETE") {
        deleted.push(call.url)
        return { status: 204 }
      }
      return {}
    })

    const client = createTinkerClient({ apiKey: "test-key", fetch: mock.fetch })
    const pruned = await pruneCheckpoints(client, "run-1", ["tinker://run-1/sampler_weights/v3"])

    expect(pruned).toEqual(["tinker://run-1/sampler_weights/v1", "tinker://run-1/weights/v2-state"])
    expect(deleted.length).toBe(2)
  })

  test("openTinkerSession increments training seq_id strictly from 1 and sampling from 0", async () => {
    let reqCounter = 0
    const results = new Map<string, unknown>()
    const mock = makeMockFetch((call) => {
      if (call.url.endsWith("/create_session")) {
        return { body: { session_id: "sess-1" } }
      }
      if (call.url.endsWith("/create_model")) {
        const id = `r-${++reqCounter}`
        results.set(id, { model_id: "model-1" })
        return { body: { request_id: id }, status: 202 }
      }
      if (call.url.endsWith("/forward") || call.url.endsWith("/forward_backward")) {
        const id = `r-${++reqCounter}`
        results.set(id, { loss_fn_outputs: [{ logprobs: { data: [-1.0] } }], metrics: {} })
        return { body: { request_id: id }, status: 202 }
      }
      if (call.url.endsWith("/optim_step")) {
        const id = `r-${++reqCounter}`
        results.set(id, { metrics: {} })
        return { body: { request_id: id }, status: 202 }
      }
      if (call.url.endsWith("/save_weights_for_sampler")) {
        const id = `r-${++reqCounter}`
        results.set(id, { path: "tinker://run-1/sampler_weights/v1" })
        return { body: { request_id: id }, status: 202 }
      }
      if (call.url.endsWith("/create_sampling_session")) {
        return { body: { sampling_session_id: "ss-1" } }
      }
      if (call.url.endsWith("/asample")) {
        const id = `r-${++reqCounter}`
        results.set(id, { sequences: [{ stop_reason: "stop", tokens: [42] }] })
        return { body: { request_id: id }, status: 202 }
      }
      if (call.url.endsWith("/retrieve_future")) {
        const reqId = (call.body as { request_id: string }).request_id
        return { body: results.get(reqId) ?? {} }
      }
      return { body: {} }
    })

    const client = createTinkerClient({ apiKey: "test-key", fetch: mock.fetch })
    const session = await openTinkerSession(client, {
      defaultAwaitOptions: { intervalMs: 1 },
      heartbeatIntervalMs: 60_000,
    })

    try {
      const model = await session.createModel({
        baseModel: "thinkingmachines/Inkling-2-Mini:peft:65536:free",
        lora: { rank: 32, train_attn: true, train_mlp: true, train_unembed: true },
      })
      const datum = datumFrom([1, 2], [0, 1])
      await model.forward([datum])
      await model.forwardBackward([datum])
      await model.optimStep({ learning_rate: 1e-4 })
      await model.saveForSampler("v1")

      const sampler = await session.createSampler({ baseModel: "base" })
      await sampler.sample({ params: { max_tokens: 10, temperature: 0.5 }, prompt: [1, 2] })
      await sampler.sample({ params: { max_tokens: 10, temperature: 0.5 }, prompt: [1, 2] })
    } finally {
      session.close()
    }

    const trainSeqs = mock.calls
      .filter((c) =>
        ["/forward", "/forward_backward", "/optim_step", "/save_weights_for_sampler"].some((p) =>
          c.url.endsWith(p),
        ),
      )
      .map((c) => (c.body as { seq_id: number }).seq_id)
    expect(trainSeqs).toEqual([1, 2, 3, 4])

    const sampleSeqs = mock.calls
      .filter((c) => c.url.endsWith("/asample"))
      .map((c) => (c.body as { seq_id: number }).seq_id)
    expect(sampleSeqs).toEqual([0, 1])
  })
})
