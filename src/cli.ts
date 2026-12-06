import { readFile } from "node:fs/promises"
import { join } from "node:path"

import { cancel, confirm, intro, isCancel, log, outro, spinner, text } from "@clack/prompts"
import { defineCommand, runCommand, runMain } from "citty"
import { z } from "zod"

const clack = { cancel, confirm, intro, isCancel, log, outro, spinner, text }

import { TurnSchema, writeCorpusJSONL } from "./corpus.ts"
import type { Turn } from "./corpus.ts"
import { ingestIMessage } from "./imessage.ts"
import { runTrainingPipeline } from "./pipeline.ts"
import type { TrainRecipe } from "./pipeline.ts"
import {
  cleanupCheckpoints,
  draftReply,
  evaluateActiveModel,
  exportAdapterWeights,
} from "./serve.ts"
import { ingestLinkedInDMs, ingestLinkedInPosts, ingestXPosts } from "./social.ts"
import { listRunStates, readActiveModel, resolveStateDir } from "./state.ts"
import { createTinkerClient } from "./tinker.ts"
import type { TinkerTier } from "./tinker.ts"
import { loadTokenizer } from "./tokenizer.ts"
import { voiceGate } from "./voice-gate.ts"

const StdinThreadSchema = z.object({
  context: z.string().optional(),
  intent: z.string().optional(),
  messages: z.array(TurnSchema).min(1),
})

const isInteractive = (asJSON: boolean): boolean =>
  !asJSON && Boolean(process.stdin.isTTY) && Boolean(process.stdout.isTTY)

const requireTinkerAPIKey = (): string => {
  const key = process.env["TINKER_API_KEY"]?.trim()
  if (!key) {
    throw new Error(
      "Missing TINKER_API_KEY. Export TINKER_API_KEY in your shell or add it to a local .env file (get a key at https://tinker.thinkingmachines.dev).",
    )
  }
  return key
}

const parsePositiveInt = (raw: string | undefined, name: string): number | undefined => {
  if (raw === undefined || raw === "") {
    return undefined
  }
  const n = Number.parseInt(raw, 10)
  if (!Number.isFinite(n) || n <= 0) {
    throw new Error(`Invalid ${name}: expected positive integer, got "${raw}"`)
  }
  return n
}

const parseNumber = (raw: string | undefined, name: string): number | undefined => {
  if (raw === undefined || raw === "") {
    return undefined
  }
  const n = Number.parseFloat(raw)
  if (!Number.isFinite(n)) {
    throw new Error(`Invalid ${name}: expected number, got "${raw}"`)
  }
  return n
}

const readStdinIfPiped = async (): Promise<string> => {
  if (process.stdin.isTTY) {
    return ""
  }
  const chunks: Array<Uint8Array> = []
  for await (const chunk of process.stdin) {
    if (typeof chunk === "string") {
      chunks.push(Buffer.from(chunk, "utf8"))
    } else if (Buffer.isBuffer(chunk)) {
      chunks.push(chunk)
    }
  }
  return Buffer.concat(chunks).toString("utf8").trim()
}

const resolveContextValue = async (raw?: string): Promise<string | undefined> => {
  if (!raw) {
    return undefined
  }
  if (raw.startsWith("@")) {
    const filePath = raw.slice(1).trim()
    if (!filePath) {
      throw new Error("Expected a file path after @ in --context")
    }
    return (await readFile(filePath, "utf8")).trim()
  }
  return raw.trim()
}

type DraftInput = { messages: Array<Turn>; intent?: string; context?: string }

const parseDraftInput = async (
  intentArg: string | undefined,
  stdinText: string,
  contextFlag?: string,
): Promise<DraftInput> => {
  const intentText = (intentArg ?? "").trim()
  const resolvedContext = (await resolveContextValue(contextFlag)) ?? (stdinText || undefined)

  if (!intentText && !resolvedContext) {
    throw new Error(
      'Provide an <intent> (and optional --context <text|@file> or piped stdin), e.g. `ghost draft --context "hey free tonight?" "busy til 830, down for drinks after"`',
    )
  }

  if (resolvedContext?.startsWith("{")) {
    try {
      const parsed = StdinThreadSchema.safeParse(JSON.parse(resolvedContext))
      if (parsed.success) {
        const result: DraftInput = { ...parsed.data }
        if (intentText) {
          result.intent = intentText
        }
        return result
      }
    } catch {
      // Treat as plain text context if not valid JSON.
    }
  }

  const fallback: DraftInput = {
    messages: resolvedContext ? [{ role: "them", text: resolvedContext }] : [],
  }
  if (intentText) {
    fallback.intent = intentText
  }
  return fallback
}

const formatOutput = (data: unknown, asJSON: boolean, human: () => string): string =>
  asJSON ? JSON.stringify(data, null, 2) : human()

const sharedArgs = {
  json: {
    default: false,
    description: "Emit machine-readable JSON on stdout",
    type: "boolean" as const,
  },
  "state-dir": {
    description: "Override config directory (default: ~/.config/ghostwriter)",
    type: "string" as const,
  },
}

const ingestIMessageCommand = defineCommand({
  args: {
    ...sharedArgs,
    db: { description: "Path to chat.db (default: ~/Library/Messages/chat.db)", type: "string" },
    "include-groups": { default: false, description: "Include group chats", type: "boolean" },
    limit: { description: "Keep only the N most recent examples", type: "string" },
    "no-scrub": { default: false, description: "Disable PII scrubbing", type: "boolean" },
    out: { description: "Output JSONL path", type: "string" },
    since: { description: "Only export replies on or after YYYY-MM-DD", type: "string" },
  },
  meta: {
    description: "Export and PII-scrub macOS Messages chat.db into canonical JSONL",
    name: "imessage",
  },
  async run({ args }) {
    const stateDir = resolveStateDir(args["state-dir"])
    const outPath = args.out ?? join(stateDir, "imessage.jsonl")
    const since = args.since ? new Date(args.since) : undefined
    if (since && Number.isNaN(since.getTime())) {
      throw new Error(`Invalid --since date: "${args.since}"`)
    }

    const interactive = isInteractive(args.json)
    const spin = interactive ? clack.spinner() : undefined
    spin?.start("Reading and scrubbing macOS Messages database...")

    try {
      const result = await ingestIMessage({
        dbPath: args.db,
        includeGroups: args["include-groups"],
        limit: parsePositiveInt(args.limit, "--limit"),
        scrub: !args["no-scrub"],
        since,
      })

      await writeCorpusJSONL(outPath, result.examples)
      spin?.stop(`Exported ${result.stats.examplesExported} examples to ${outPath}`)

      const payload = { outPath, stats: result.stats }
      console.log(
        formatOutput(payload, args.json, () =>
          [
            ...(interactive
              ? []
              : [`Exported ${result.stats.examplesExported} examples to ${outPath}`]),
            `  Chats scanned: ${result.stats.chatsScanned} (skipped ${result.stats.chatsSkippedGroup} group, ${result.stats.chatsSkippedAutomated} short-code)`,
            `  Dropped: ${result.stats.droppedTapbacks} tapbacks, ${result.stats.droppedEmpty} empty, ${result.stats.droppedAutomated} automated, ${result.stats.droppedTrivial} trivial acks`,
            `  Stylometry: avg ${result.stats.stylometry.avgChars} chars (median ${result.stats.stylometry.medianChars}, p95 ${result.stats.stylometry.p95Chars}), multiline ${(result.stats.stylometry.multilineRate * 100).toFixed(0)}%, lowercase-start ${(result.stats.stylometry.lowercaseStartRate * 100).toFixed(0)}%`,
          ].join("\n"),
        ),
      )
    } catch (error) {
      spin?.stop("Failed to ingest iMessage database")
      throw error
    }
  },
})

const ingestXPostsCommand = defineCommand({
  args: {
    ...sharedArgs,
    account: {
      description: "@usesocial/cli account selector (e.g. @username)",
      type: "string",
    },
    db: {
      description: "Override path to @usesocial/cli X SQLite mirror",
      type: "string",
    },
    "include-replies": {
      default: false,
      description: "Include replies in addition to original posts",
      type: "boolean",
    },
    limit: { description: "Keep only the N most recent posts", type: "string" },
    "no-scrub": { default: false, description: "Disable PII scrubbing", type: "boolean" },
    out: { description: "Output JSONL path", type: "string" },
    since: { description: "Only export posts on or after YYYY-MM-DD", type: "string" },
  },
  meta: {
    description: "Export and PII-scrub X posts from the @usesocial/cli local SQLite mirror",
    name: "x-posts",
  },
  async run({ args }) {
    const stateDir = resolveStateDir(args["state-dir"])
    const outPath = args.out ?? join(stateDir, "x-posts.jsonl")
    const since = args.since ? new Date(args.since) : undefined
    if (since && Number.isNaN(since.getTime())) {
      throw new Error(`Invalid --since date: "${args.since}"`)
    }

    const interactive = isInteractive(args.json)
    const spin = interactive ? clack.spinner() : undefined
    spin?.start("Reading and scrubbing X posts from @usesocial/cli mirror...")

    try {
      const result = await ingestXPosts({
        account: args.account,
        dbPath: args.db,
        includeReplies: args["include-replies"],
        limit: parsePositiveInt(args.limit, "--limit"),
        scrub: !args["no-scrub"],
        since,
      })

      await writeCorpusJSONL(outPath, result.examples)
      spin?.stop(`Exported ${result.stats.examplesExported} X posts to ${outPath}`)

      const payload = { outPath, stats: result.stats }
      console.log(
        formatOutput(payload, args.json, () =>
          [
            ...(interactive
              ? []
              : [`Exported ${result.stats.examplesExported} X posts to ${outPath}`]),
            `  Rows scanned: ${result.stats.rowsScanned} (dropped ${result.stats.droppedReposts} reposts, ${result.stats.droppedReplies} replies, ${result.stats.droppedEmptyOrShort} empty/short)`,
            `  Stylometry: avg ${result.stats.stylometry.avgChars} chars (median ${result.stats.stylometry.medianChars}, p95 ${result.stats.stylometry.p95Chars}), multiline ${(result.stats.stylometry.multilineRate * 100).toFixed(0)}%, lowercase-start ${(result.stats.stylometry.lowercaseStartRate * 100).toFixed(0)}%`,
          ].join("\n"),
        ),
      )
    } catch (error) {
      spin?.stop("Failed to ingest X posts")
      throw error
    }
  },
})

const ingestLinkedInDMsCommand = defineCommand({
  args: {
    ...sharedArgs,
    account: {
      description: "@usesocial/cli account selector (e.g. @username)",
      type: "string",
    },
    db: {
      description: "Override path to @usesocial/cli LinkedIn SQLite mirror",
      type: "string",
    },
    "include-groups": { default: false, description: "Include group chats", type: "boolean" },
    limit: { description: "Keep only the N most recent examples", type: "string" },
    "no-scrub": { default: false, description: "Disable PII scrubbing", type: "boolean" },
    out: { description: "Output JSONL path", type: "string" },
    since: { description: "Only export replies on or after YYYY-MM-DD", type: "string" },
  },
  meta: {
    description: "Export and PII-scrub LinkedIn DMs from the @usesocial/cli local SQLite mirror",
    name: "linkedin-dms",
  },
  async run({ args }) {
    const stateDir = resolveStateDir(args["state-dir"])
    const outPath = args.out ?? join(stateDir, "linkedin-dms.jsonl")
    const since = args.since ? new Date(args.since) : undefined
    if (since && Number.isNaN(since.getTime())) {
      throw new Error(`Invalid --since date: "${args.since}"`)
    }

    const interactive = isInteractive(args.json)
    const spin = interactive ? clack.spinner() : undefined
    spin?.start("Reading and scrubbing LinkedIn DMs from @usesocial/cli mirror...")

    try {
      const result = await ingestLinkedInDMs({
        account: args.account,
        dbPath: args.db,
        includeGroups: args["include-groups"],
        limit: parsePositiveInt(args.limit, "--limit"),
        scrub: !args["no-scrub"],
        since,
      })

      await writeCorpusJSONL(outPath, result.examples)
      spin?.stop(`Exported ${result.stats.examplesExported} LinkedIn DM examples to ${outPath}`)

      const payload = { outPath, stats: result.stats }
      console.log(
        formatOutput(payload, args.json, () =>
          [
            ...(interactive
              ? []
              : [`Exported ${result.stats.examplesExported} LinkedIn DM examples to ${outPath}`]),
            `  Chats scanned: ${result.stats.chatsScanned} (skipped ${result.stats.chatsSkippedGroup} group)`,
            `  Dropped: ${result.stats.droppedFiltered} deleted/empty/event, ${result.stats.droppedTrivial} trivial acks`,
            `  Stylometry: avg ${result.stats.stylometry.avgChars} chars (median ${result.stats.stylometry.medianChars}, p95 ${result.stats.stylometry.p95Chars}), multiline ${(result.stats.stylometry.multilineRate * 100).toFixed(0)}%, lowercase-start ${(result.stats.stylometry.lowercaseStartRate * 100).toFixed(0)}%`,
          ].join("\n"),
        ),
      )
    } catch (error) {
      spin?.stop("Failed to ingest LinkedIn DMs")
      throw error
    }
  },
})

const ingestLinkedInPostsCommand = defineCommand({
  args: {
    ...sharedArgs,
    account: {
      description: "@usesocial/cli account selector (e.g. @username)",
      type: "string",
    },
    db: {
      description: "Override path to @usesocial/cli LinkedIn SQLite mirror",
      type: "string",
    },
    limit: { description: "Keep only the N most recent posts", type: "string" },
    "no-scrub": { default: false, description: "Disable PII scrubbing", type: "boolean" },
    out: { description: "Output JSONL path", type: "string" },
    since: { description: "Only export posts on or after YYYY-MM-DD", type: "string" },
  },
  meta: {
    description: "Export and PII-scrub LinkedIn posts from the @usesocial/cli local SQLite mirror",
    name: "linkedin-posts",
  },
  async run({ args }) {
    const stateDir = resolveStateDir(args["state-dir"])
    const outPath = args.out ?? join(stateDir, "linkedin-posts.jsonl")
    const since = args.since ? new Date(args.since) : undefined
    if (since && Number.isNaN(since.getTime())) {
      throw new Error(`Invalid --since date: "${args.since}"`)
    }

    const interactive = isInteractive(args.json)
    const spin = interactive ? clack.spinner() : undefined
    spin?.start("Reading and scrubbing LinkedIn posts from @usesocial/cli mirror...")

    try {
      const result = await ingestLinkedInPosts({
        account: args.account,
        dbPath: args.db,
        limit: parsePositiveInt(args.limit, "--limit"),
        scrub: !args["no-scrub"],
        since,
      })

      await writeCorpusJSONL(outPath, result.examples)
      spin?.stop(`Exported ${result.stats.examplesExported} LinkedIn posts to ${outPath}`)

      const payload = { outPath, stats: result.stats }
      console.log(
        formatOutput(payload, args.json, () =>
          [
            ...(interactive
              ? []
              : [`Exported ${result.stats.examplesExported} LinkedIn posts to ${outPath}`]),
            `  Rows scanned: ${result.stats.rowsScanned} (dropped ${result.stats.droppedReposts} reposts, ${result.stats.droppedEmptyOrShort} empty/short)`,
            `  Stylometry: avg ${result.stats.stylometry.avgChars} chars (median ${result.stats.stylometry.medianChars}, p95 ${result.stats.stylometry.p95Chars}), multiline ${(result.stats.stylometry.multilineRate * 100).toFixed(0)}%, lowercase-start ${(result.stats.stylometry.lowercaseStartRate * 100).toFixed(0)}%`,
          ].join("\n"),
        ),
      )
    } catch (error) {
      spin?.stop("Failed to ingest LinkedIn posts")
      throw error
    }
  },
})

const ingestCommand = defineCommand({
  meta: {
    description: "Ingest messages or posts from a local source into canonical JSONL",
    name: "ingest",
  },
  subCommands: {
    imessage: ingestIMessageCommand,
    "linkedin-dms": ingestLinkedInDMsCommand,
    "linkedin-posts": ingestLinkedInPostsCommand,
    "x-posts": ingestXPostsCommand,
  },
})

const trainCommand = defineCommand({
  args: {
    ...sharedArgs,
    "batch-size": { description: "Training batch size (default: 16)", type: "string" },
    concurrency: { description: "Sampling concurrency (default: 6)", type: "string" },
    context: { description: "Path to optional personal context markdown file", type: "string" },
    corpus: {
      description: "Path to canonical JSONL corpus",
      required: false,
      type: "positional",
    },
    epochs: { description: "SFT epochs (default: 3)", type: "string" },
    "keep-previous": {
      default: false,
      description: "Keep previously promoted checkpoints instead of deleting them",
      type: "boolean",
    },
    "max-examples": {
      description: "Cap training corpus to N most recent examples",
      type: "string",
    },
    "no-keep-reranker": {
      default: false,
      description: "Prune the reranker even if accepted",
      type: "boolean",
    },
    recipe: { default: "full", description: "Training recipe: full | fast", type: "string" },
    resume: { description: "Resume a previous run by run-id or 'latest'", type: "string" },
    tier: { default: "free", description: "Tinker tier: free | paid", type: "string" },
  },
  meta: {
    description: "Train a personal voice LoRA on Tinker (free or paid)",
    name: "train",
  },
  async run({ args }) {
    const stateDir = resolveStateDir(args["state-dir"])
    const rawTier = args.tier
    if (rawTier !== "free" && rawTier !== "paid") {
      throw new Error(`Invalid --tier "${rawTier}". Expected "free" or "paid".`)
    }
    const tier: TinkerTier = rawTier
    const rawRecipe = args.recipe
    if (rawRecipe !== "full" && rawRecipe !== "fast") {
      throw new Error(`Invalid --recipe "${rawRecipe}". Expected "full" or "fast".`)
    }
    const recipe: TrainRecipe = rawRecipe

    let resumeRunId = args.resume
    if (resumeRunId === "latest") {
      const runs = await listRunStates(stateDir)
      const resumable = runs.find((r) => r.status !== "completed")
      if (!resumable) {
        throw new Error(`No unfinished run found in ${stateDir} to resume.`)
      }
      resumeRunId = resumable.runId
    }

    const corpusPath = args.corpus ?? (resumeRunId ? "" : join(stateDir, "imessage.jsonl"))
    const systemContext = args.context ? await readFile(args.context, "utf8") : undefined

    const apiKey = requireTinkerAPIKey()
    const client = createTinkerClient({ apiKey })
    const interactive = isInteractive(args.json)

    if (interactive) {
      clack.intro(`ghostwriter — ${recipe} recipe on Tinker (${tier} tier)`)
    }

    const log = (msg: string) => {
      if (args.json) {
        console.error(msg)
      } else if (interactive) {
        clack.log.step(msg)
      } else {
        console.log(msg)
      }
    }

    log("Loading Inkling-2-Mini tokenizer...")
    const tokenizer = await loadTokenizer({ cacheDir: join(stateDir, "cache") })

    const abortController = new AbortController()
    const onSignal = () => {
      log("Received interrupt — stopping Tinker heartbeat cleanly...")
      abortController.abort(new Error("Interrupted by user"))
    }
    process.once("SIGINT", onSignal)
    process.once("SIGTERM", onSignal)

    try {
      const result = await runTrainingPipeline({
        batchSize: parsePositiveInt(args["batch-size"], "--batch-size"),
        client,
        concurrency: parsePositiveInt(args.concurrency, "--concurrency"),
        corpusPath,
        keepPrevious: args["keep-previous"],
        keepReranker: !args["no-keep-reranker"],
        log,
        maxExamples: parsePositiveInt(args["max-examples"], "--max-examples"),
        recipe,
        resumeRunId,
        sftEpochs: parsePositiveInt(args.epochs, "--epochs"),
        signal: abortController.signal,
        stateDir,
        systemContext,
        tier,
        tokenizer,
      })

      if (interactive) {
        clack.outro(
          `Promoted ${result.run.gatekeeperWinner} → ${result.promotedWriterPath} (pruned ${result.prunedCheckpoints.length} intermediate, deleted ${result.deletedPreviousCheckpoints.length} previous)`,
        )
      } else {
        console.log(
          formatOutput(result, args.json, () =>
            [
              "",
              `Training complete (${result.run.runId})`,
              `  Winner: ${result.run.gatekeeperWinner} → ${result.promotedWriterPath}`,
              ...(result.promotedRerankerPath
                ? [`  Reranker: ${result.promotedRerankerPath}`]
                : []),
              `  Pruned ${result.prunedCheckpoints.length} intermediate checkpoint(s), deleted ${result.deletedPreviousCheckpoints.length} previous active checkpoint(s).`,
            ].join("\n"),
          ),
        )
      }
    } finally {
      process.off("SIGINT", onSignal)
      process.off("SIGTERM", onSignal)
    }
  },
})

const draftCommand = defineCommand({
  args: {
    ...sharedArgs,
    all: { default: false, description: "Show all ranked candidates", type: "boolean" },
    compare: { default: false, description: "Compare against base model", type: "boolean" },
    context: {
      alias: "c",
      description: "Incoming message or @file path (also read from stdin)",
      type: "string",
    },
    fast: {
      default: false,
      description: "Single-shot without reranker tournament",
      type: "boolean",
    },
    intent: {
      description: "Rough thought / chain-of-thought reply to rewrite in your voice",
      required: false,
      type: "positional",
    },
    temperature: { description: "Sampling temperature (default: 0.72)", type: "string" },
  },
  meta: {
    description: "Rewrite a rough intent in your voice given optional context",
    name: "draft",
  },
  async run({ args }) {
    const stateDir = resolveStateDir(args["state-dir"])
    const active = await readActiveModel(stateDir)
    if (!active) {
      throw new Error(`No active model in ${stateDir}. Run \`ghost train\` first.`)
    }

    const stdinText = await readStdinIfPiped()
    let intentArg = args.intent
    let contextFlag = args.context

    if (!intentArg && !stdinText && !contextFlag && isInteractive(args.json)) {
      const ctxAnswer = await clack.text({
        message: "Incoming message / context (optional, leave blank to skip):",
        placeholder: "hey are you free for dinner around 7?",
      })
      if (clack.isCancel(ctxAnswer)) {
        clack.cancel("Cancelled")
        return
      }
      if (ctxAnswer.trim()) {
        contextFlag = ctxAnswer.trim()
      }

      const intentAnswer = await clack.text({
        message: "What do you want to say? (rough intent)",
        placeholder: "busy til 830, down for drinks after",
      })
      if (clack.isCancel(intentAnswer)) {
        clack.cancel("Cancelled")
        return
      }
      intentArg = intentAnswer.trim()
    }

    const input = await parseDraftInput(intentArg, stdinText, contextFlag)
    const client = createTinkerClient({ apiKey: requireTinkerAPIKey() })
    const needsTokenizer = !args.fast && Boolean(active.rerankerPath)
    const tokenizer = needsTokenizer
      ? await loadTokenizer({ cacheDir: join(stateDir, "cache") })
      : undefined

    const result = await draftReply({
      active,
      client,
      compareBase: args.compare,
      exampleContext: input.context,
      fast: args.fast,
      intent: input.intent,
      messages: input.messages,
      temperature: parseNumber(args.temperature, "--temperature"),
      tokenizer,
    })

    console.log(
      formatOutput(result, args.json, () => {
        if (!args.all && !args.compare) {
          return result.winner.text
        }
        const lines: Array<string> = []
        if (args.all) {
          for (const [idx, c] of result.candidates.entries()) {
            const meta = [
              c.winRate !== undefined ? `win=${(c.winRate * 100).toFixed(0)}%` : undefined,
              c.voiceGateOk ? "gate=ok" : `gate=fail(${c.violations.join(",")})`,
            ]
              .filter(Boolean)
              .join(" ")
            lines.push(`[${idx + 1}] (${meta})\n${c.text}`)
          }
        } else {
          lines.push(`[ghost]\n${result.winner.text}`)
        }
        if (result.baseDraft !== undefined) {
          lines.push(`\n[base ${active.baseModel}]\n${result.baseDraft}`)
        }
        return lines.join("\n\n")
      }),
    )
  },
})

const evalCommand = defineCommand({
  args: {
    ...sharedArgs,
    "compare-base": { default: false, description: "Also score the base model", type: "boolean" },
    corpus: {
      description: "Path to canonical JSONL corpus",
      required: false,
      type: "positional",
    },
    limit: { description: "Max held-out examples to evaluate (default: 40)", type: "string" },
    model: { description: "Override tinker:// checkpoint path", type: "string" },
  },
  meta: {
    description: "Evaluate a checkpoint on the held-out 12% split",
    name: "eval",
  },
  async run({ args }) {
    const stateDir = resolveStateDir(args["state-dir"])
    const active = await readActiveModel(stateDir)
    if (!active) {
      throw new Error(`No active model in ${stateDir}. Run \`ghost train\` first.`)
    }

    const corpusPath = args.corpus ?? join(stateDir, "imessage.jsonl")
    const client = createTinkerClient({ apiKey: requireTinkerAPIKey() })
    const spin = isInteractive(args.json) ? clack.spinner() : undefined
    spin?.start("Evaluating checkpoint on held-out split...")

    try {
      const tokenizer = await loadTokenizer({ cacheDir: join(stateDir, "cache") })
      const result = await evaluateActiveModel({
        active,
        client,
        compareBase: args["compare-base"],
        corpusPath,
        holdoutSampleCap: parsePositiveInt(args.limit, "--limit"),
        modelPath: args.model,
        tokenizer,
      })
      spin?.stop("Evaluation complete")

      console.log(
        formatOutput(result, args.json, () => {
          const lines = [
            `Eval (${result.metrics.sampleCount} held-out examples):`,
            `  Model: ${result.modelPath}`,
            `  NLL/token: ${result.metrics.meanNLL.toFixed(3)}`,
            `  voice_gate pass: ${(result.metrics.voiceGatePassRate * 100).toFixed(1)}%`,
            `  Avg chars: ${result.metrics.avgChars} (real holdout: ${result.realStylometry.avgChars})`,
            `  Multiline: ${(result.metrics.multilineRate * 100).toFixed(1)}% (real holdout: ${(result.realStylometry.multilineRate * 100).toFixed(1)}%)`,
          ]
          if (result.metrics.rerankerWinRate !== undefined) {
            lines.push(
              `  Reranker win rate vs real: ${(result.metrics.rerankerWinRate * 100).toFixed(1)}%`,
            )
          }
          if (result.baseMetrics) {
            lines.push(
              `  Base model: NLL=${result.baseMetrics.meanNLL.toFixed(3)}, gate=${(result.baseMetrics.voiceGatePassRate * 100).toFixed(1)}%, avgChars=${result.baseMetrics.avgChars}`,
            )
          }
          return lines.join("\n")
        }),
      )
    } catch (error) {
      spin?.stop("Evaluation failed")
      throw error
    }
  },
})

const checkCommand = defineCommand({
  args: {
    ...sharedArgs,
    text: {
      description: "Draft text to lint against voice_gate",
      required: false,
      type: "positional",
    },
    thread: { description: "Optional thread text for grounding checks", type: "string" },
  },
  meta: {
    description: "Check a draft against your calibrated voice_gate",
    name: "check",
  },
  async run({ args }) {
    const stateDir = resolveStateDir(args["state-dir"])
    const active = await readActiveModel(stateDir)
    const draft = (args.text ?? "").trim() || (await readStdinIfPiped())
    if (!draft) {
      throw new Error('Provide draft text to check, e.g. `ghost check "yeah down for 7"`')
    }

    const result = voiceGate(draft, args.thread ?? "", active?.stylometry)
    console.log(
      formatOutput(result, args.json, () =>
        result.ok
          ? `PASS (score ${result.score})`
          : `FAIL (score ${result.score}): ${result.violations.join(", ")}`,
      ),
    )
    if (!result.ok) {
      process.exitCode = 1
    }
  },
})

const statusCommand = defineCommand({
  args: { ...sharedArgs },
  meta: {
    description: "Show active promoted checkpoints, stylometry, and run history",
    name: "status",
  },
  async run({ args }) {
    const stateDir = resolveStateDir(args["state-dir"])
    const [active, runs] = await Promise.all([readActiveModel(stateDir), listRunStates(stateDir)])
    const payload = { active, runs, stateDir }

    console.log(
      formatOutput(payload, args.json, () => {
        const lines = [`State dir: ${stateDir}`]
        if (active) {
          lines.push(
            `Active writer: ${active.writerPath} (${active.tier}, run ${active.runId})`,
            ...(active.rerankerPath ? [`Active reranker: ${active.rerankerPath}`] : []),
            `Stylometry: avg ${active.stylometry.avgChars} chars, cap ${active.stylometry.maxCharsCap}, multiline ${(active.stylometry.multilineRate * 100).toFixed(0)}%`,
          )
        } else {
          lines.push("Active model: none")
        }
        lines.push(`Runs (${runs.length}):`)
        for (const run of runs.slice(0, 10)) {
          lines.push(
            `  ${run.runId}  ${run.status}  ${run.recipe}/${run.tier}  stages=${run.completedStages.join(",")}`,
          )
        }
        return lines.join("\n")
      }),
    )
  },
})

const cleanupCommand = defineCommand({
  args: {
    ...sharedArgs,
    all: {
      default: false,
      description: "Also delete active promoted checkpoints",
      type: "boolean",
    },
    "dry-run": {
      default: false,
      description: "List checkpoints without deleting",
      type: "boolean",
    },
    yes: { alias: "y", default: false, description: "Skip confirmation prompt", type: "boolean" },
  },
  meta: {
    description: "Prune non-promoted Tinker checkpoints",
    name: "cleanup",
  },
  async run({ args }) {
    if (args.all && !args["dry-run"] && !args.yes && isInteractive(args.json)) {
      const ok = await clack.confirm({
        initialValue: false,
        message: "Delete ALL Tinker checkpoints including your active promoted model?",
      })
      if (clack.isCancel(ok) || !ok) {
        clack.cancel("Aborted cleanup")
        return
      }
    }

    const client = createTinkerClient({ apiKey: requireTinkerAPIKey() })
    const result = await cleanupCheckpoints({
      client,
      dryRun: args["dry-run"],
      includeActive: args.all,
      stateDir: args["state-dir"],
    })

    console.log(
      formatOutput(result, args.json, () =>
        [
          `${args["dry-run"] ? "[dry-run] Would delete" : "Deleted"} ${result.deleted.length} checkpoint(s) across ${result.trainingRunIdsScanned.length} training run(s).`,
          ...result.deleted.map((p) => `  - ${p}`),
          `Kept ${result.kept.length} active checkpoint(s).`,
        ].join("\n"),
      ),
    )
  },
})

const ejectCommand = defineCommand({
  args: {
    ...sharedArgs,
    state: { description: "Training state path (tinker://<run>/weights/<name>)", type: "string" },
    ttl: { description: "Export TTL in seconds (default: 86400)", type: "string" },
  },
  meta: {
    description: "Export a PEFT LoRA adapter and print signed download URLs",
    name: "eject",
  },
  async run({ args }) {
    const stateDir = resolveStateDir(args["state-dir"])
    let statePath = args.state
    if (!statePath) {
      const runs = await listRunStates(stateDir)
      statePath = runs.find((r) => r.v2StatePath)?.v2StatePath
    }
    if (!statePath) {
      throw new Error(
        "No training state checkpoint found. Pass --state tinker://<run>/weights/<name>.",
      )
    }

    const client = createTinkerClient({ apiKey: requireTinkerAPIKey() })
    const spin = isInteractive(args.json) ? clack.spinner() : undefined
    spin?.start("Exporting PEFT adapter weights on Tinker...")

    try {
      const result = await exportAdapterWeights({
        client,
        statePath,
        ttlSeconds: parsePositiveInt(args.ttl, "--ttl"),
      })
      spin?.stop("Export ready")

      console.log(
        formatOutput(result, args.json, () =>
          [
            `Exported PEFT adapter: ${result.externalPath}`,
            ...(result.expires ? [`Links expire: ${result.expires}`] : []),
            ...Object.entries(result.urls).map(([name, url]) => `  ${name}: ${url}`),
          ].join("\n"),
        ),
      )
    } catch (error) {
      spin?.stop("Export failed")
      throw error
    }
  },
})

export const mainCommand = defineCommand({
  meta: {
    description: "Personal voice fine-tuning and drafting on Tinker (ghostwriter)",
    name: "ghost",
    version: "0.1.0",
  },
  subCommands: {
    check: checkCommand,
    cleanup: cleanupCommand,
    draft: draftCommand,
    eject: ejectCommand,
    eval: evalCommand,
    ingest: ingestCommand,
    status: statusCommand,
    train: trainCommand,
  },
})

export const runCLI = async (argv: Array<string>): Promise<number> => {
  process.exitCode = 0
  await runCommand(mainCommand, { rawArgs: argv })
  const code = typeof process.exitCode === "number" ? process.exitCode : 0
  process.exitCode = 0
  return code
}

if (import.meta.main) {
  await runMain(mainCommand)
}
