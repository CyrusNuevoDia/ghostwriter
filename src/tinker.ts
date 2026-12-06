import { setTimeout as sleep } from "node:timers/promises"

import ky, { HTTPError } from "ky"
import type { KyInstance } from "ky"
import { z } from "zod"

// Tinker's training API over plain JSON. Routes and payloads mirror the official Python SDK
// (github.com/thinking-machines-lab/tinker, src/tinker/resources and types).

export const TINKER_API_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/api/v1/"

export const TINKER_OPENAI_URL =
  "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1/"

export const INKLING_2_MINI_FREE = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
export const INKLING_2_MINI_PAID = "thinkingmachines/Inkling-2-Mini"

// `<|end_message|>` in the Inkling 2 tokenizer: the stop token for sampling.
export const INKLING_END_MESSAGE_TOKEN = 200_010

export const DEFAULT_INTERMEDIATE_TTL_SECONDS = 7 * 24 * 60 * 60
export const DEFAULT_EXPORT_TTL_SECONDS = 24 * 60 * 60

export type TinkerTier = "free" | "paid"

export const baseModelForTier = (tier: TinkerTier): string =>
  tier === "paid" ? INKLING_2_MINI_PAID : INKLING_2_MINI_FREE

const SDK_VERSION = "0.41.0"
const TINKER_TIMEOUT_MS = 90_000
const HEARTBEAT_INTERVAL_MS = 10_000

export type TinkerClientConfig = {
  apiKey: string
  apiURL?: string
  openAIURL?: string
  fetch?: typeof fetch
}

export type TensorData = {
  data: Array<number>
  dtype: "int64" | "float32"
  shape: Array<number>
}

type JSONValue =
  | string
  | number
  | boolean
  | null
  | undefined
  | Array<JSONValue>
  | { [key: string]: JSONValue }

type RequestBody = { [key: string]: JSONValue }

export type ModelInput = {
  chunks: Array<{ type: "encoded_text"; tokens: Array<number> }>
}

export type Datum = {
  model_input: ModelInput
  loss_fn_inputs: {
    target_tokens: TensorData
    weights: TensorData
  }
}

export type LoraConfig = {
  rank: number
  train_attn?: boolean
  train_mlp?: boolean
  train_unembed?: boolean
}

export type AdamParams = {
  learning_rate: number
  beta1?: number
  beta2?: number
  eps?: number
  weight_decay?: number
  grad_clip_norm?: number
}

export type SamplingParams = {
  max_tokens: number
  temperature: number
  top_p?: number
  top_k?: number
  stop?: Array<number>
}

export type ChatMessage = {
  role: "system" | "user" | "assistant"
  content: string
}

const CheckpointKindSchema = z.enum(["sampler_weights", "weights", "external_weights"])

export type CheckpointKind = z.infer<typeof CheckpointKindSchema>

export class TinkerAPIError extends Error {
  readonly status: number
  readonly path: string
  readonly body: unknown

  constructor({ status, path, body }: { status: number; path: string; body: unknown }) {
    super(`Tinker API request failed with status ${status}: ${path}`)
    this.name = "TinkerAPIError"
    this.status = status
    this.path = path
    this.body = body
  }
}

export class TinkerFutureFailedError extends Error {
  readonly requestId: string
  readonly category: string

  constructor({
    requestId,
    error,
    category,
  }: {
    requestId: string
    error: string
    category: string
  }) {
    super(`Tinker request ${requestId} failed (${category}): ${error}`)
    this.name = "TinkerFutureFailedError"
    this.requestId = requestId
    this.category = category
  }
}

const FutureSchema = z.object({ request_id: z.string() })

export type FutureState =
  | { status: "pending"; queueState: string }
  | { status: "done"; result: unknown }

const TryAgainSchema = z.object({
  queue_state: z.string().default(""),
  type: z.literal("try_again"),
})

const FutureFailedSchema = z.object({
  category: z.string().default("unknown"),
  error: z.string(),
})

const SessionCreatedSchema = z.object({ session_id: z.string() })
const ModelCreatedSchema = z.object({ model_id: z.string() })
const ModelInfoSchema = z.object({
  model_data: z.object({
    model_name: z.string().nullish(),
    tokenizer_id: z.string().nullish(),
  }),
})
const SavedPathSchema = z.object({ path: z.string() })
const SamplingSessionCreatedSchema = z.object({ sampling_session_id: z.string() })

const SampledSchema = z.object({
  prompt_logprobs: z.array(z.number().nullable()).nullish(),
  sequences: z.array(z.object({ stop_reason: z.string(), tokens: z.array(z.number()) })),
})

const ForwardResultSchema = z.object({
  loss_fn_outputs: z.array(z.object({ logprobs: z.object({ data: z.array(z.number()) }) })),
  metrics: z.record(z.string(), z.number()).default({}),
})

const OptimStepResultSchema = z.object({
  metrics: z.record(z.string(), z.number()).nullish(),
})

const CheckpointSchema = z.object({
  checkpoint_id: z.string(),
  checkpoint_type: z.string(),
  expires_at: z.string().nullish(),
  size_bytes: z.number().nullish(),
  tinker_path: z.string(),
})

const CheckpointsSchema = z.object({ checkpoints: z.array(CheckpointSchema) })

const ExternalURLsSchema = z.object({
  expires: z.string().nullish(),
  urls: z.record(z.string(), z.string()),
})

const ChatCompletionSchema = z.object({
  choices: z.array(z.object({ message: z.object({ content: z.string().nullable() }) })),
})

export type Checkpoint = z.infer<typeof CheckpointSchema>
export type SampledResult = z.infer<typeof SampledSchema>
export type ForwardResult = z.infer<typeof ForwardResultSchema>

export const TinkerResult = {
  forward: ForwardResultSchema,
  model: ModelCreatedSchema,
  optim: OptimStepResultSchema,
  sampled: SampledSchema,
  saved: SavedPathSchema,
}

const pathFrom = (url: string, base: string): string => url.replace(base, "")

const createHTTP = (
  apiKey: string,
  prefix: string,
  auth: "x-api-key" | "bearer",
  customFetch?: typeof fetch,
): KyInstance =>
  ky.create({
    fetch: customFetch ?? (async (input, init) => await fetch(input, init)),
    headers: auth === "x-api-key" ? { "X-API-Key": apiKey } : { Authorization: `Bearer ${apiKey}` },
    hooks: {
      beforeError: [
        ({ request, error }) =>
          error instanceof HTTPError
            ? new TinkerAPIError({
                body: error.data ?? null,
                path: pathFrom(request.url, prefix),
                status: error.response.status,
              })
            : error,
      ],
    },
    prefix,
    // Training calls are ordered by seq_id and carry no idempotency key, so POSTs never retry.
    retry: { jitter: true, limit: 2, methods: ["get", "delete"] },
    timeout: TINKER_TIMEOUT_MS,
  })

export type ParsedTinkerPath = {
  trainingRunId: string
  kind: CheckpointKind
  name: string
  checkpointId: string
}

// Parses `tinker://<run>/<kind>/<name>` into the ids the checkpoint routes take.
export const parseTinkerPath = (tinkerPath: string): ParsedTinkerPath => {
  const match = /^tinker:\/\/(?<trainingRunId>[^/]+)\/(?<kind>[^/]+)\/(?<name>[^/]+)$/.exec(
    tinkerPath,
  )

  const kind = CheckpointKindSchema.safeParse(match?.groups?.kind)
  const trainingRunId = match?.groups?.trainingRunId
  const name = match?.groups?.name

  if (!trainingRunId || !name || !kind.success) {
    throw new Error(`Invalid tinker path: ${tinkerPath}`)
  }

  return { checkpointId: `${kind.data}/${name}`, kind: kind.data, name, trainingRunId }
}

export const tensorFrom = (data: Array<number>, dtype: TensorData["dtype"]): TensorData => ({
  data,
  dtype,
  shape: [data.length],
})

// Next-token training: inputs drop the last token, targets and weights drop the first.
export const datumFrom = (tokens: Array<number>, weights: Array<number>): Datum => {
  if (tokens.length !== weights.length || tokens.length < 2) {
    throw new Error("datumFrom needs equal-length tokens and weights, at least 2 long")
  }

  return {
    loss_fn_inputs: {
      target_tokens: tensorFrom(tokens.slice(1), "int64"),
      weights: tensorFrom(weights.slice(1), "float32"),
    },
    model_input: { chunks: [{ tokens: tokens.slice(0, -1), type: "encoded_text" }] },
  }
}

export type AwaitFutureOptions = {
  intervalMs?: number
  maxIntervalMs?: number
  timeoutMs?: number
  signal?: AbortSignal
  onPending?: (info: { queueState: string; elapsedMs: number }) => void
}

export type SaveInput = {
  modelId: string
  seqId: number
  name: string
  ttlSeconds: number
}

export type SamplingTarget = { modelPath: string } | { baseModel: string }

export const createTinkerClient = (cfg: TinkerClientConfig) => {
  const apiURL = cfg.apiURL ?? TINKER_API_URL
  const api: KyInstance = createHTTP(cfg.apiKey, apiURL, "x-api-key", cfg.fetch)
  const openAI: KyInstance = createHTTP(
    cfg.apiKey,
    cfg.openAIURL ?? TINKER_OPENAI_URL,
    "bearer",
    cfg.fetch,
  )

  const post = async <T>(
    path: string,
    json: RequestBody,
    schema: z.ZodType<T>,
    headers: Record<string, string> = {},
  ): Promise<T> => schema.parse(await api.post(path, { headers, json }).json())

  const submit = async (
    path: string,
    json: RequestBody,
    headers: Record<string, string> = {},
  ): Promise<string> => {
    const future = await post(path, json, FutureSchema, headers)
    return future.request_id
  }

  const retrieveFuture = async (requestId: string): Promise<FutureState> => {
    const response = await api.post("retrieve_future", {
      json: { request_id: requestId },
      // A 408 is Tinker's "still queued", not a failure.
      throwHttpErrors: (status) => status !== 408,
    })

    const body: unknown = await response.json()
    const tryAgain = TryAgainSchema.safeParse(body)

    if (response.status === 408 || tryAgain.success) {
      return { queueState: tryAgain.data?.queue_state ?? "", status: "pending" }
    }

    const failed = FutureFailedSchema.safeParse(body)
    if (failed.success) {
      throw new TinkerFutureFailedError({ ...failed.data, requestId })
    }

    return { result: body, status: "done" }
  }

  const awaitFuture = async <T>(
    requestId: string,
    schema: z.ZodType<T>,
    options: AwaitFutureOptions = {},
  ): Promise<T> => {
    const {
      intervalMs = 1000,
      maxIntervalMs = 5000,
      timeoutMs = 120 * 60_000,
      signal,
      onPending,
    } = options
    const startedAt = Date.now()
    let currentInterval = intervalMs

    while (true) {
      signal?.throwIfAborted()
      const state = await retrieveFuture(requestId)

      if (state.status === "done") {
        return schema.parse(state.result)
      }

      const elapsedMs = Date.now() - startedAt
      onPending?.({ elapsedMs, queueState: state.queueState })

      if (elapsedMs >= timeoutMs) {
        throw new Error(
          `Tinker request ${requestId} timed out after ${Math.round(elapsedMs / 1000)}s (${state.queueState || "queued"})`,
        )
      }

      await sleep(currentInterval, undefined, { signal })
      currentInterval = Math.min(Math.round(currentInterval * 1.25), maxIntervalMs)
    }
  }

  const getJSON = async <T>(path: string, schema: z.ZodType<T>): Promise<T> => {
    const response = await api.get(path)
    return schema.parse(await response.json())
  }

  const save = (type: string, input: SaveInput): Promise<string> =>
    submit(type, {
      model_id: input.modelId,
      path: input.name,
      seq_id: input.seqId,
      ttl_seconds: input.ttlSeconds,
      type,
    })

  return {
    awaitFuture,
    chat: async (input: {
      model: string
      messages: Array<ChatMessage>
      maxTokens: number
      temperature: number
      n?: number
      stop?: Array<string>
    }): Promise<Array<string>> => {
      type ChatRequest = {
        max_tokens: number
        messages: Array<ChatMessage>
        model: string
        n: number
        stop?: Array<string>
        temperature: number
      }
      const payload: ChatRequest = {
        max_tokens: input.maxTokens,
        messages: input.messages,
        model: input.model,
        n: input.n ?? 1,
        temperature: input.temperature,
      }
      if (input.stop) {
        payload.stop = input.stop
      }
      const response = await openAI.post("chat/completions", {
        json: payload,
      })

      const completion = ChatCompletionSchema.parse(await response.json())
      return completion.choices.map((choice) => choice.message.content ?? "")
    },
    createModel: (input: {
      sessionId: string
      modelSeqId: number
      baseModel: string
      lora: LoraConfig
    }) =>
      submit("create_model", {
        base_model: input.baseModel,
        lora_config: input.lora,
        model_seq_id: input.modelSeqId,
        optimizer_config: { type: "adamw" },
        session_id: input.sessionId,
        type: "create_model",
      }),
    createSamplingSession: async (
      input: {
        sessionId: string
        seqId: number
      } & SamplingTarget,
    ): Promise<string> => {
      const targetFields: RequestBody =
        "modelPath" in input ? { model_path: input.modelPath } : { base_model: input.baseModel }

      const created = await post(
        "create_sampling_session",
        {
          ...targetFields,
          sampling_session_seq_id: input.seqId,
          session_id: input.sessionId,
          type: "create_sampling_session",
        },
        SamplingSessionCreatedSchema,
      )

      return created.sampling_session_id
    },
    createSession: async (tags: Array<string> = []): Promise<string> => {
      const created = await post(
        "create_session",
        { sdk_version: SDK_VERSION, tags, type: "create_session", user_metadata: {} },
        SessionCreatedSchema,
      )

      return created.session_id
    },
    deleteCheckpoint: async (tinkerPath: string): Promise<void> => {
      const { trainingRunId, checkpointId } = parseTinkerPath(tinkerPath)
      await api.delete(`training_runs/${trainingRunId}/checkpoints/${checkpointId}`)
    },
    exportURLs: (tinkerPath: string) => {
      const { trainingRunId, checkpointId, kind } = parseTinkerPath(tinkerPath)

      if (kind !== "external_weights") {
        throw new Error(`exportURLs needs an external_weights path, got ${kind}`)
      }

      return getJSON(
        `training_runs/${trainingRunId}/checkpoints/${checkpointId}/external_weights_urls`,
        ExternalURLsSchema,
      )
    },
    // Logprobs without gradients. Takes a training seq_id.
    forward: (input: { modelId: string; seqId: number; data: Array<Datum> }) =>
      submit("forward", {
        forward_input: { data: input.data, loss_fn: "cross_entropy" },
        model_id: input.modelId,
        seq_id: input.seqId,
      }),
    // Accumulates gradients for the next optimStep. Weights may be negative (used for LN-DPO).
    forwardBackward: (input: { modelId: string; seqId: number; data: Array<Datum> }) =>
      submit("forward_backward", {
        forward_backward_input: { data: input.data, loss_fn: "cross_entropy" },
        model_id: input.modelId,
        seq_id: input.seqId,
      }),
    getInfo: async (modelId: string) => {
      const info = await post("get_info", { model_id: modelId, type: "get_info" }, ModelInfoSchema)
      return info.model_data
    },
    heartbeat: async (sessionId: string): Promise<void> => {
      await api.post("session_heartbeat", {
        json: { session_id: sessionId, type: "session_heartbeat" },
      })
    },
    listCheckpoints: async (trainingRunId: string): Promise<Array<Checkpoint>> => {
      const listed = await getJSON(`training_runs/${trainingRunId}/checkpoints`, CheckpointsSchema)
      return listed.checkpoints
    },
    loadWeights: (input: {
      sessionId: string
      modelSeqId: number
      path: string
      optimizer: boolean
    }) =>
      submit("load_weights", {
        model_seq_id: input.modelSeqId,
        optimizer: input.optimizer,
        path: input.path,
        session_id: input.sessionId,
        type: "load_weights",
      }),
    optimStep: (input: { modelId: string; seqId: number; adam: AdamParams }) =>
      submit("optim_step", {
        adam_params: {
          beta1: 0.9,
          beta2: 0.95,
          eps: 1e-12,
          grad_clip_norm: 0,
          weight_decay: 0,
          ...input.adam,
        },
        model_id: input.modelId,
        seq_id: input.seqId,
        type: "optim_step",
      }),
    retrieveFuture,
    // seqId counts samples within the sampling session from 0. Without the backpressure header
    // Tinker answers 422 "Tinker SDK is outdated".
    sample: (input: {
      samplingSessionId: string
      seqId: number
      prompt: Array<number>
      params: SamplingParams
      numSamples?: number
      promptLogprobs?: boolean
    }) =>
      submit(
        "asample",
        {
          num_samples: input.numSamples ?? 1,
          prompt: { chunks: [{ tokens: input.prompt, type: "encoded_text" }] },
          prompt_logprobs: input.promptLogprobs,
          sampling_params: { top_k: -1, top_p: 1, ...input.params },
          sampling_session_id: input.samplingSessionId,
          seq_id: input.seqId,
          type: "sample",
        },
        { "X-Tinker-Sampling-Backpressure": "1" },
      ),
    saveExternal: (input: SaveInput) => save("save_weights_external", input),
    saveForSampler: (input: SaveInput) => save("save_weights_for_sampler", input),
    saveState: (input: SaveInput) => save("save_weights", input),
    // `null` removes the TTL so the checkpoint never expires. Tinker rejects 0 with a 400.
    setCheckpointTTL: async (tinkerPath: string, ttlSeconds: number | null): Promise<void> => {
      if (ttlSeconds !== null && ttlSeconds <= 0) {
        throw new Error(`ttlSeconds must be null or positive, got ${ttlSeconds}`)
      }
      const { trainingRunId, checkpointId } = parseTinkerPath(tinkerPath)
      await api.put(`training_runs/${trainingRunId}/checkpoints/${checkpointId}/ttl`, {
        json: { ttl_seconds: ttlSeconds },
      })
    },
  }
}

export type TinkerClient = ReturnType<typeof createTinkerClient>

// Deletes every checkpoint of a run except the paths to keep. Returns deleted paths.
export const pruneCheckpoints = async (
  client: TinkerClient,
  trainingRunId: string,
  keep: Array<string>,
): Promise<Array<string>> => {
  const keepSet = new Set(keep)
  const checkpoints = await client.listCheckpoints(trainingRunId)

  const doomed = checkpoints
    .map((checkpoint) => checkpoint.tinker_path)
    .filter((path) => !keepSet.has(path))

  await Promise.all(doomed.map((path) => client.deleteCheckpoint(path)))
  return doomed
}

export type TrainingHandle = {
  readonly modelId: string
  readonly nextSeqId: () => number
  forward: (data: Array<Datum>, options?: AwaitFutureOptions) => Promise<ForwardResult>
  forwardBackward: (data: Array<Datum>, options?: AwaitFutureOptions) => Promise<ForwardResult>
  optimStep: (adam: AdamParams, options?: AwaitFutureOptions) => Promise<void>
  saveState: (name: string, ttlSeconds?: number, options?: AwaitFutureOptions) => Promise<string>
  saveForSampler: (
    name: string,
    ttlSeconds?: number,
    options?: AwaitFutureOptions,
  ) => Promise<string>
  saveExternal: (name: string, ttlSeconds?: number, options?: AwaitFutureOptions) => Promise<string>
}

export type SamplerHandle = {
  readonly samplingSessionId: string
  sample: (
    input: {
      prompt: Array<number>
      params: SamplingParams
      numSamples?: number
      promptLogprobs?: boolean
    },
    options?: AwaitFutureOptions,
  ) => Promise<SampledResult>
}

export type TinkerSession = {
  readonly sessionId: string
  createModel: (
    input: { baseModel: string; lora: LoraConfig },
    options?: AwaitFutureOptions,
  ) => Promise<TrainingHandle>
  loadWeights: (
    input: { path: string; optimizer: boolean },
    options?: AwaitFutureOptions,
  ) => Promise<TrainingHandle>
  createSampler: (target: SamplingTarget) => Promise<SamplerHandle>
  close: () => void
}

const makeTrainingHandle = (
  client: TinkerClient,
  modelId: string,
  defaultOptions?: AwaitFutureOptions,
): TrainingHandle => {
  let seqId = 1
  const nextSeqId = () => seqId++
  const mergeOpts = (opts?: AwaitFutureOptions): AwaitFutureOptions => ({
    ...defaultOptions,
    ...opts,
  })

  return {
    modelId,
    nextSeqId,
    forward: async (data, opts) => {
      const requestId = await client.forward({ data, modelId, seqId: nextSeqId() })
      return client.awaitFuture(requestId, TinkerResult.forward, mergeOpts(opts))
    },
    forwardBackward: async (data, opts) => {
      const requestId = await client.forwardBackward({ data, modelId, seqId: nextSeqId() })
      return client.awaitFuture(requestId, TinkerResult.forward, mergeOpts(opts))
    },
    optimStep: async (adam, opts) => {
      const requestId = await client.optimStep({ adam, modelId, seqId: nextSeqId() })
      await client.awaitFuture(requestId, TinkerResult.optim, mergeOpts(opts))
    },
    saveExternal: async (name, ttlSeconds = DEFAULT_EXPORT_TTL_SECONDS, opts) => {
      const requestId = await client.saveExternal({ modelId, name, seqId: nextSeqId(), ttlSeconds })
      const saved = await client.awaitFuture(requestId, TinkerResult.saved, mergeOpts(opts))
      return saved.path
    },
    saveForSampler: async (name, ttlSeconds = DEFAULT_INTERMEDIATE_TTL_SECONDS, opts) => {
      const requestId = await client.saveForSampler({
        modelId,
        name,
        seqId: nextSeqId(),
        ttlSeconds,
      })
      const saved = await client.awaitFuture(requestId, TinkerResult.saved, mergeOpts(opts))
      return saved.path
    },
    saveState: async (name, ttlSeconds = DEFAULT_INTERMEDIATE_TTL_SECONDS, opts) => {
      const requestId = await client.saveState({ modelId, name, seqId: nextSeqId(), ttlSeconds })
      const saved = await client.awaitFuture(requestId, TinkerResult.saved, mergeOpts(opts))
      return saved.path
    },
  }
}

// Opens a Tinker session and keeps a 10s heartbeat alive until close().
// Stopping the heartbeat is the only way Tinker releases loaded training models.
export const openTinkerSession = async (
  client: TinkerClient,
  options: {
    tags?: Array<string>
    heartbeatIntervalMs?: number
    onHeartbeatError?: (error: unknown) => void
    defaultAwaitOptions?: AwaitFutureOptions
  } = {},
): Promise<TinkerSession> => {
  const sessionId = await client.createSession(options.tags ?? ["voice-lm"])
  let nextModelSeqId = 0
  let nextSamplingSeqId = 0
  let closed = false

  const interval = setInterval(() => {
    if (closed) {
      return
    }
    void client.heartbeat(sessionId).catch((error: unknown) => {
      options.onHeartbeatError?.(error)
    })
  }, options.heartbeatIntervalMs ?? HEARTBEAT_INTERVAL_MS)
  interval.unref?.()

  const close = () => {
    if (closed) {
      return
    }
    closed = true
    clearInterval(interval)
  }

  return {
    close,
    createModel: async ({ baseModel, lora }, awaitOptions) => {
      const requestId = await client.createModel({
        baseModel,
        lora,
        modelSeqId: nextModelSeqId++,
        sessionId,
      })
      const created = await client.awaitFuture(requestId, TinkerResult.model, {
        ...options.defaultAwaitOptions,
        ...awaitOptions,
      })
      return makeTrainingHandle(client, created.model_id, options.defaultAwaitOptions)
    },
    createSampler: async (target) => {
      const samplingSessionId = await client.createSamplingSession({
        ...target,
        seqId: nextSamplingSeqId++,
        sessionId,
      })
      let sampleSeqId = 0

      return {
        sample: async (input, awaitOptions) => {
          const requestId = await client.sample({
            ...input,
            samplingSessionId,
            seqId: sampleSeqId++,
          })
          return client.awaitFuture(requestId, TinkerResult.sampled, {
            ...options.defaultAwaitOptions,
            ...awaitOptions,
          })
        },
        samplingSessionId,
      }
    },
    loadWeights: async ({ path, optimizer }, awaitOptions) => {
      const requestId = await client.loadWeights({
        modelSeqId: nextModelSeqId++,
        optimizer,
        path,
        sessionId,
      })
      const created = await client.awaitFuture(requestId, TinkerResult.model, {
        ...options.defaultAwaitOptions,
        ...awaitOptions,
      })
      return makeTrainingHandle(client, created.model_id, options.defaultAwaitOptions)
    },
    sessionId,
  }
}
