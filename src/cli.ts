import { readFile } from "node:fs/promises"
import { join } from "node:path"

import { cancel, confirm, intro, isCancel, log, outro, select, spinner, text } from "@clack/prompts"
import { defineCommand, runCommand, runMain } from "citty"
import { z } from "zod"

const clack = { cancel, confirm, intro, isCancel, log, outro, select, spinner, text }

import { readCorpusJSONL, TurnSchema, writeCorpusJSONL } from "./corpus.ts"
import type { CorpusExample, Turn } from "./corpus.ts"
import {
  buildContaminationSet,
  filterContaminatedExamples,
  readDraftLogs,
  readFeedbackLogs,
  readStoredDPOPairs,
  reconcileDraftsWithSent,
  recordDraftFeedback,
  summarizeFeedbackTelemetry,
} from "./feedback.ts"
import type { FeedbackSource, ReconcileResult } from "./feedback.ts"
import { ingestIMessage } from "./imessage.ts"
import {
  appendRubricRules,
  createJudgeCompleter,
  distillRubricFromFeedback,
  readRubric,
} from "./judge.ts"
import type { JudgeProvider } from "./judge.ts"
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

const parseNonNegativeInt = (raw: string | undefined, name: string): number | undefined => {
  if (raw === undefined || raw === "") {
    return undefined
  }
  const n = Number.parseInt(raw, 10)
  if (!Number.isFinite(n) || n < 0) {
    throw new Error(`Invalid ${name}: expected non-negative integer, got "${raw}"`)
  }
  return n
}

const parseRankingFlag = (raw: string | undefined): Array<number> | undefined => {
  if (raw === undefined || raw.trim() === "") {
    return undefined
  }
  return raw.split(",").map((part) => {
    const n = Number.parseInt(part.trim(), 10)
    if (!Number.isFinite(n) || n < 0) {
      throw new Error(`Invalid --ranking entry "${part}": expected comma-separated 0-based indices`)
    }
    return n
  })
}

const parseJudgeProvider = (raw: string | undefined): JudgeProvider | undefined => {
  if (!raw) {
    return undefined
  }
  if (raw === "auto" || raw === "gemini-api" || raw === "ant" || raw === "openai") {
    return raw
  }
  throw new Error(`Invalid --judge "${raw}". Expected auto | gemini-api | ant | openai.`)
}

const reconcileAndQuarantine = async (
  stateDir: string,
  examples: Array<CorpusExample>,
  quarantine: boolean,
): Promise<{
  examples: Array<CorpusExample>
  quarantinedCount: number
  reconciled: ReconcileResult
}> => {
  const reconciled = await reconcileDraftsWithSent(stateDir, examples)
  if (!quarantine) {
    return { examples, quarantinedCount: 0, reconciled }
  }
  const [drafts, feedback] = await Promise.all([
    readDraftLogs(stateDir),
    readFeedbackLogs(stateDir),
  ])
  const contaminated = buildContaminationSet(drafts, feedback)
  const filtered = filterContaminatedExamples(examples, contaminated)
  return {
    examples: filtered.clean,
    quarantinedCount: filtered.quarantined.length,
    reconciled,
  }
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
    "no-quarantine": {
      default: false,
      description: "Do not quarantine unedited AI drafts from SFT export",
      type: "boolean",
    },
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

      const guard = await reconcileAndQuarantine(stateDir, result.examples, !args["no-quarantine"])
      await writeCorpusJSONL(outPath, guard.examples)
      spin?.stop(`Exported ${guard.examples.length} examples to ${outPath}`)

      const payload = {
        outPath,
        quarantinedCount: guard.quarantinedCount,
        reconciled: guard.reconciled,
        stats: result.stats,
      }
      console.log(
        formatOutput(payload, args.json, () =>
          [
            ...(interactive ? [] : [`Exported ${guard.examples.length} examples to ${outPath}`]),
            `  Chats scanned: ${result.stats.chatsScanned} (skipped ${result.stats.chatsSkippedGroup} group, ${result.stats.chatsSkippedAutomated} short-code)`,
            `  Dropped: ${result.stats.droppedTapbacks} tapbacks, ${result.stats.droppedEmpty} empty, ${result.stats.droppedAutomated} automated, ${result.stats.droppedTrivial} trivial acks`,
            ...(guard.quarantinedCount > 0 || guard.reconciled.matchedCount > 0
              ? [
                  `  Closed loop: matched ${guard.reconciled.matchedCount} past draft(s) (${guard.reconciled.dpoPairsAdded} DPO pairs, ${guard.reconciled.goldAdded} gold), quarantined ${guard.quarantinedCount} unedited AI send(s)`,
                ]
              : []),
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
    "no-quarantine": {
      default: false,
      description: "Do not quarantine unedited AI drafts from SFT export",
      type: "boolean",
    },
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

      const guard = await reconcileAndQuarantine(stateDir, result.examples, !args["no-quarantine"])
      await writeCorpusJSONL(outPath, guard.examples)
      spin?.stop(`Exported ${guard.examples.length} X posts to ${outPath}`)

      const payload = {
        outPath,
        quarantinedCount: guard.quarantinedCount,
        reconciled: guard.reconciled,
        stats: result.stats,
      }
      console.log(
        formatOutput(payload, args.json, () =>
          [
            ...(interactive ? [] : [`Exported ${guard.examples.length} X posts to ${outPath}`]),
            `  Rows scanned: ${result.stats.rowsScanned} (dropped ${result.stats.droppedReposts} reposts, ${result.stats.droppedReplies} replies, ${result.stats.droppedEmptyOrShort} empty/short)`,
            ...(guard.quarantinedCount > 0 || guard.reconciled.matchedCount > 0
              ? [
                  `  Closed loop: matched ${guard.reconciled.matchedCount} past draft(s) (${guard.reconciled.dpoPairsAdded} DPO pairs, ${guard.reconciled.goldAdded} gold), quarantined ${guard.quarantinedCount} unedited AI send(s)`,
                ]
              : []),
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
    "no-quarantine": {
      default: false,
      description: "Do not quarantine unedited AI drafts from SFT export",
      type: "boolean",
    },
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

      const guard = await reconcileAndQuarantine(stateDir, result.examples, !args["no-quarantine"])
      await writeCorpusJSONL(outPath, guard.examples)
      spin?.stop(`Exported ${guard.examples.length} LinkedIn DM examples to ${outPath}`)

      const payload = {
        outPath,
        quarantinedCount: guard.quarantinedCount,
        reconciled: guard.reconciled,
        stats: result.stats,
      }
      console.log(
        formatOutput(payload, args.json, () =>
          [
            ...(interactive
              ? []
              : [`Exported ${guard.examples.length} LinkedIn DM examples to ${outPath}`]),
            `  Chats scanned: ${result.stats.chatsScanned} (skipped ${result.stats.chatsSkippedGroup} group)`,
            `  Dropped: ${result.stats.droppedFiltered} deleted/empty/event, ${result.stats.droppedTrivial} trivial acks`,
            ...(guard.quarantinedCount > 0 || guard.reconciled.matchedCount > 0
              ? [
                  `  Closed loop: matched ${guard.reconciled.matchedCount} past draft(s) (${guard.reconciled.dpoPairsAdded} DPO pairs, ${guard.reconciled.goldAdded} gold), quarantined ${guard.quarantinedCount} unedited AI send(s)`,
                ]
              : []),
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
    "no-quarantine": {
      default: false,
      description: "Do not quarantine unedited AI drafts from SFT export",
      type: "boolean",
    },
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

      const guard = await reconcileAndQuarantine(stateDir, result.examples, !args["no-quarantine"])
      await writeCorpusJSONL(outPath, guard.examples)
      spin?.stop(`Exported ${guard.examples.length} LinkedIn posts to ${outPath}`)

      const payload = {
        outPath,
        quarantinedCount: guard.quarantinedCount,
        reconciled: guard.reconciled,
        stats: result.stats,
      }
      console.log(
        formatOutput(payload, args.json, () =>
          [
            ...(interactive
              ? []
              : [`Exported ${guard.examples.length} LinkedIn posts to ${outPath}`]),
            `  Rows scanned: ${result.stats.rowsScanned} (dropped ${result.stats.droppedReposts} reposts, ${result.stats.droppedEmptyOrShort} empty/short)`,
            ...(guard.quarantinedCount > 0 || guard.reconciled.matchedCount > 0
              ? [
                  `  Closed loop: matched ${guard.reconciled.matchedCount} past draft(s) (${guard.reconciled.dpoPairsAdded} DPO pairs, ${guard.reconciled.goldAdded} gold), quarantined ${guard.quarantinedCount} unedited AI send(s)`,
                ]
              : []),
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
    all: {
      default: false,
      description: "Show all ranked candidates with 0-based indices",
      type: "boolean",
    },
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
    n: {
      description: "Number of candidates to generate (default: 4 in tournament, 1 in fast)",
      type: "string",
    },
    "no-log": {
      default: false,
      description: "Do not log this draft to drafts.jsonl",
      type: "boolean",
    },
    pick: {
      default: false,
      description: "Interactively pick/edit a candidate and record DPO feedback (TTY only)",
      type: "boolean",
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

    const requestedN = parsePositiveInt(args.n, "--n") ?? (args.pick ? 3 : undefined)

    const result = await draftReply({
      active,
      client,
      compareBase: args.compare,
      exampleContext: input.context,
      fast: args.fast,
      intent: input.intent,
      logDraft: !args["no-log"],
      messages: input.messages,
      n: requestedN,
      stateDir,
      temperature: parseNumber(args.temperature, "--temperature"),
      tokenizer,
    })

    if (args.pick && isInteractive(args.json) && result.draftId && result.candidates.length > 0) {
      const picked = await clack.select({
        message: "Pick the closest candidate to your voice:",
        options: result.candidates.map((c) => ({
          hint: c.voiceGateOk ? "gate=ok" : `gate=fail(${c.violations.join(",")})`,
          label: `[${c.index}] ${c.text.replaceAll(/\s+/g, " ").slice(0, 90)}`,
          value: c.index,
        })),
      })
      if (clack.isCancel(picked)) {
        clack.cancel("Skipped feedback")
        return
      }
      const chosenCandidate = result.candidates[picked]
      const edited = await clack.text({
        initialValue: chosenCandidate?.text ?? "",
        message: "Final text to send (press Enter to keep as-is):",
      })
      if (clack.isCancel(edited)) {
        clack.cancel("Skipped feedback")
        return
      }
      const noteAnswer = await clack.text({
        message: "Optional note on what you changed (blank to skip):",
      })
      const note = !clack.isCancel(noteAnswer) && noteAnswer.trim() ? noteAnswer.trim() : undefined

      const recorded = await recordDraftFeedback(stateDir, {
        chosenIndex: picked,
        draftId: result.draftId,
        finalText: edited.trim() || undefined,
        note,
        source: "interactive",
      })
      clack.log.success(
        `Saved feedback for ${result.draftId} (+${recorded.dpoPairsAdded} DPO pair(s)${recorded.goldAdded ? ", +1 gold" : ""})`,
      )
      console.log(edited.trim() || chosenCandidate?.text || "")
      return
    }

    console.log(
      formatOutput(result, args.json, () => {
        if (!args.all && !args.compare) {
          return result.winner.text
        }
        const lines: Array<string> = []
        if (args.all) {
          for (const c of result.candidates) {
            const meta = [
              c.winRate !== undefined ? `win=${(c.winRate * 100).toFixed(0)}%` : undefined,
              c.voiceGateOk ? "gate=ok" : `gate=fail(${c.violations.join(",")})`,
            ]
              .filter(Boolean)
              .join(" ")
            lines.push(`[${c.index}] (${meta})\n${c.text}`)
          }
          if (result.draftId) {
            lines.push(
              `draftId: ${result.draftId} (rank later with \`ghost feedback ${result.draftId} --ranking 0,1,...\`)`,
            )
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

const StdinFeedbackItemSchema = z.object({
  chosenIndex: z.number().int().nonnegative().optional(),
  draftId: z.string().min(1),
  finalText: z.string().optional(),
  note: z.string().optional(),
  ranking: z.array(z.number().int().nonnegative()).optional(),
  source: z.enum(["interactive", "agent", "passive"]).optional(),
})

const feedbackReconcileCommand = defineCommand({
  args: {
    ...sharedArgs,
    corpus: {
      description:
        "Path to canonical JSONL corpus of sent messages (default: <stateDir>/imessage.jsonl)",
      required: false,
      type: "positional",
    },
    "max-hours": {
      description: "Match window after draft creation in hours (default: 6)",
      type: "string",
    },
  },
  meta: {
    description:
      "Passively match logged drafts against sent messages to harvest DPO pairs and edit metrics",
    name: "reconcile",
  },
  async run({ args }) {
    const stateDir = resolveStateDir(args["state-dir"])
    const corpusPath = args.corpus ?? join(stateDir, "imessage.jsonl")
    const examples = await readCorpusJSONL(corpusPath)
    const maxHours = parseNumber(args["max-hours"], "--max-hours")
    const result = await reconcileDraftsWithSent(
      stateDir,
      examples,
      maxHours !== undefined ? { maxWindowMs: maxHours * 3600 * 1000 } : undefined,
    )

    console.log(
      formatOutput(result, args.json, () =>
        [
          `Reconciled against ${corpusPath} (${examples.length} sent examples):`,
          `  Matched drafts: ${result.matchedCount} (${result.uneditedCount} unedited, ${result.editedCount} edited)`,
          `  Harvested: +${result.dpoPairsAdded} DPO pair(s), +${result.goldAdded} gold example(s)`,
        ].join("\n"),
      ),
    )
  },
})

const feedbackCommand = defineCommand({
  args: {
    ...sharedArgs,
    chosen: {
      description: "0-based index of the chosen candidate",
      type: "string",
    },
    draftId: {
      description: "Draft ID returned by `ghost draft`",
      required: false,
      type: "positional",
    },
    final: {
      description: "Final edited text (or @file path) that was preferred/sent",
      type: "string",
    },
    note: {
      description: "Optional feedback note for rubric distillation",
      type: "string",
    },
    ranking: {
      description: "Comma-separated 0-based candidate indices from best to worst (e.g. 2,0,1)",
      type: "string",
    },
    source: {
      default: "agent",
      description: "Feedback source: agent | interactive",
      type: "string",
    },
    stdin: {
      default: false,
      description: "Read single or array JSON feedback payload from stdin",
      type: "boolean",
    },
  },
  meta: {
    description: "Submit deferred candidate rankings or edits for a logged draft (agent-friendly)",
    name: "feedback",
  },
  async run({ args }) {
    const stateDir = resolveStateDir(args["state-dir"])

    if (args.stdin) {
      const raw = await readStdinIfPiped()
      if (!raw) {
        throw new Error("Expected JSON feedback payload on stdin when --stdin is set.")
      }
      const parsedRaw: unknown = JSON.parse(raw)
      const items = Array.isArray(parsedRaw)
        ? z.array(StdinFeedbackItemSchema).parse(parsedRaw)
        : [StdinFeedbackItemSchema.parse(parsedRaw)]

      const results = []
      for (const item of items) {
        results.push(await recordDraftFeedback(stateDir, item))
      }
      const totalDPO = results.reduce((sum, r) => sum + r.dpoPairsAdded, 0)
      const totalGold = results.filter((r) => r.goldAdded).length
      console.log(
        formatOutput(
          { results, totalDPO, totalGold },
          args.json,
          () =>
            `Recorded ${results.length} feedback item(s): +${totalDPO} DPO pair(s), +${totalGold} gold example(s).`,
        ),
      )
      return
    }

    if (!args.draftId) {
      throw new Error(
        "Provide a <draftId> (or use --stdin / `ghost feedback reconcile`), e.g. `ghost feedback dft_... --ranking 2,0,1`",
      )
    }

    const rawSource = args.source
    if (rawSource !== "agent" && rawSource !== "interactive") {
      throw new Error(`Invalid --source "${rawSource}". Expected "agent" or "interactive".`)
    }
    const source: FeedbackSource = rawSource
    const finalText = await resolveContextValue(args.final)
    const chosenIndex = parseNonNegativeInt(args.chosen, "--chosen")
    const ranking = parseRankingFlag(args.ranking)

    if (chosenIndex === undefined && !ranking && !finalText) {
      throw new Error("Provide at least one of --chosen, --ranking, or --final.")
    }

    const result = await recordDraftFeedback(stateDir, {
      chosenIndex,
      draftId: args.draftId,
      finalText,
      note: args.note,
      ranking,
      source,
    })

    console.log(
      formatOutput(result, args.json, () =>
        [
          `Recorded feedback ${result.feedback.id} for ${result.feedback.draftId}`,
          `  DPO pairs added: ${result.dpoPairsAdded}`,
          `  Gold added: ${result.goldAdded ? "yes" : "no"}`,
          ...(result.feedback.editRatio !== undefined
            ? [
                `  Edit distance: ${result.feedback.editDistance} chars (${(result.feedback.editRatio * 100).toFixed(1)}%)`,
              ]
            : []),
        ].join("\n"),
      ),
    )
  },
})

const rubricShowCommand = defineCommand({
  args: { ...sharedArgs },
  meta: {
    description: "Display the current human-curated voice rubric",
    name: "show",
  },
  async run({ args }) {
    const stateDir = resolveStateDir(args["state-dir"])
    const rubric = await readRubric(stateDir)
    console.log(
      formatOutput(
        rubric,
        args.json,
        () =>
          rubric.raw.trim() ||
          `No rubric yet in ${stateDir}/rubric.md. Run \`ghost rubric distill\` after collecting edits.`,
      ),
    )
  },
})

const rubricDistillCommand = defineCommand({
  args: {
    ...sharedArgs,
    apply: {
      default: false,
      description: "Append proposed rules to rubric.md without interactive prompt",
      type: "boolean",
    },
    judge: {
      default: "auto",
      description: "External frontier judge: auto | gemini-api | ant | openai",
      type: "string",
    },
    model: {
      description: "Override judge model name",
      type: "string",
    },
  },
  meta: {
    description: "Distill recurring (AI draft -> human sent) edits into proposed rubric.md rules",
    name: "distill",
  },
  async run({ args }) {
    const stateDir = resolveStateDir(args["state-dir"])
    const [dpoPairs, feedback, existingRubric] = await Promise.all([
      readStoredDPOPairs(stateDir),
      readFeedbackLogs(stateDir),
      readRubric(stateDir),
    ])

    const notesByDraft = new Map<string, string>()
    for (const fb of feedback) {
      if (fb.note) {
        notesByDraft.set(fb.draftId, fb.note)
      }
    }

    type DistillInputPair = { draft: string; sent: string; note?: string }
    const editPairs = dpoPairs.map((pair) => {
      const note = pair.draftId ? notesByDraft.get(pair.draftId) : undefined
      const item: DistillInputPair = {
        draft: pair.rejected,
        sent: pair.chosen,
      }
      if (note) {
        item.note = note
      }
      return item
    })

    if (editPairs.length === 0) {
      throw new Error(
        `No edit or ranking pairs found in ${stateDir}/dpo-pairs.jsonl. Record feedback first with \`ghost feedback\` or \`ghost draft --pick\`.`,
      )
    }

    const provider = parseJudgeProvider(args.judge) ?? "auto"
    const { complete, provider: resolvedProvider } = createJudgeCompleter({
      model: args.model,
      provider,
    })

    const spin = isInteractive(args.json) ? clack.spinner() : undefined
    spin?.start(
      `Distilling rubric amendments from ${editPairs.length} edit pair(s) via ${resolvedProvider}...`,
    )

    try {
      const proposed = await distillRubricFromFeedback({
        complete,
        existingRubric,
        pairs: editPairs,
      })
      spin?.stop(`Proposed ${proposed.length} rubric amendment(s)`)

      let applied = false
      let addedCount = 0
      if (proposed.length > 0) {
        if (args.apply) {
          const updated = await appendRubricRules(stateDir, proposed)
          applied = true
          addedCount = updated.added
        } else if (isInteractive(args.json)) {
          for (const rule of proposed) {
            clack.log.info(`[${rule.severity.toUpperCase()}] ${rule.text} — ${rule.rationale}`)
          }
          const ok = await clack.confirm({
            initialValue: true,
            message: `Append these ${proposed.length} rule(s) to ${stateDir}/rubric.md?`,
          })
          if (!clack.isCancel(ok) && ok) {
            const updated = await appendRubricRules(stateDir, proposed)
            applied = true
            addedCount = updated.added
          }
        }
      }

      console.log(
        formatOutput(
          { addedCount, applied, proposed, provider: resolvedProvider },
          args.json,
          () => {
            if (proposed.length === 0) {
              return "No new rubric rules proposed."
            }
            const lines = proposed.map(
              (r) =>
                `  [${r.severity.toUpperCase()}] ${r.text}${r.rationale ? ` (${r.rationale})` : ""}`,
            )
            lines.push(
              applied
                ? `Applied ${addedCount} new rule(s) to ${stateDir}/rubric.md.`
                : "Preview only — re-run with --apply to append these rules to rubric.md.",
            )
            return lines.join("\n")
          },
        ),
      )
    } catch (error) {
      spin?.stop("Rubric distillation failed")
      throw error
    }
  },
})

const rubricCommand = defineCommand({
  meta: {
    description: "Inspect or distill your human-curated voice rubric (rubric.md)",
    name: "rubric",
  },
  subCommands: {
    distill: rubricDistillCommand,
    show: rubricShowCommand,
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
    gold: {
      default: false,
      description: "Evaluate on your human-approved gold.jsonl set instead of the 12% holdout",
      type: "boolean",
    },
    judge: {
      description:
        "Run randomized blind A/B authorship eval via external judge: auto | gemini-api | ant | openai",
      type: "string",
    },
    "judge-model": {
      description: "Override external judge model name",
      type: "string",
    },
    limit: { description: "Max held-out examples to evaluate (default: 40)", type: "string" },
    model: { description: "Override tinker:// checkpoint path", type: "string" },
  },
  meta: {
    description:
      "Evaluate a checkpoint with NLL, voice_gate, forensic stylometry, and optional blind judge",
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
    const judgeProvider = parseJudgeProvider(args.judge)
    const judgeCompleter = judgeProvider
      ? createJudgeCompleter({ model: args["judge-model"], provider: judgeProvider })
      : undefined

    const spin = isInteractive(args.json) ? clack.spinner() : undefined
    spin?.start(
      `Evaluating checkpoint on ${args.gold ? "gold set" : "held-out split"}${judgeCompleter ? ` (+ blind judge via ${judgeCompleter.provider})` : ""}...`,
    )

    try {
      const tokenizer = await loadTokenizer({ cacheDir: join(stateDir, "cache") })
      const result = await evaluateActiveModel({
        active,
        client,
        compareBase: args["compare-base"],
        corpusPath,
        holdoutSampleCap: parsePositiveInt(args.limit, "--limit"),
        judgeComplete: judgeCompleter?.complete,
        modelPath: args.model,
        stateDir,
        tokenizer,
        useGold: args.gold,
      })
      spin?.stop("Evaluation complete")

      console.log(
        formatOutput(result, args.json, () => {
          const lines = [
            `Eval (${result.metrics.sampleCount} ${result.dataset} examples):`,
            `  Model: ${result.modelPath}`,
            `  NLL/token: ${result.metrics.meanNLL.toFixed(3)}`,
            `  voice_gate pass: ${(result.metrics.voiceGatePassRate * 100).toFixed(1)}%`,
            `  Avg chars: ${result.metrics.avgChars} (real: ${result.realStylometry.avgChars})`,
            `  Multiline: ${(result.metrics.multilineRate * 100).toFixed(1)}% (real: ${(result.realStylometry.multilineRate * 100).toFixed(1)}%)`,
          ]
          if (result.metrics.rerankerWinRate !== undefined) {
            lines.push(
              `  Reranker win rate vs real: ${(result.metrics.rerankerWinRate * 100).toFixed(1)}%`,
            )
          }
          if (result.stylometryAuthorship.folds > 0) {
            lines.push(
              `  Forensic stylometry ROC-AUC: ${result.stylometryAuthorship.rocAUC.toFixed(3)} (acc ${(result.stylometryAuthorship.accuracy * 100).toFixed(1)}%, 0.50 = indistinguishable)`,
            )
            if (result.stylometryAuthorship.aiTells.length > 0) {
              lines.push(
                `    Top AI tells: ${result.stylometryAuthorship.aiTells
                  .slice(0, 4)
                  .map((t) => `${t.feature}(${t.weight.toFixed(2)})`)
                  .join(", ")}`,
              )
            }
            if (result.stylometryAuthorship.humanTells.length > 0) {
              lines.push(
                `    Top human tells: ${result.stylometryAuthorship.humanTells
                  .slice(0, 4)
                  .map((t) => `${t.feature}(+${t.weight.toFixed(2)})`)
                  .join(", ")}`,
              )
            }
          }
          if (result.blindAuthorship) {
            const b = result.blindAuthorship
            lines.push(
              `  Blind A/B authorship (${judgeCompleter?.provider ?? "judge"}): ${(b.distinguishability * 100).toFixed(1)}% distinguishability [95% CI ${(b.ci95[0] * 100).toFixed(1)}%–${(b.ci95[1] * 100).toFixed(1)}%] ${b.passedTarget ? "PASS (<=55%)" : "ABOVE TARGET (>55%)"}`,
              `    Human spotted: ${b.correctHumanGuesses}/${b.evaluatedCount}, LoRA win/tie: ${(b.loraWinOrTieRate * 100).toFixed(1)}%, rubric violations/draft: ${b.avgAISevereViolations} severe, ${b.avgAIMildViolations} mild`,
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
    const [active, runs, telemetry, rubric] = await Promise.all([
      readActiveModel(stateDir),
      listRunStates(stateDir),
      summarizeFeedbackTelemetry(stateDir),
      readRubric(stateDir),
    ])
    const payload = {
      active,
      rubric: { mild: rubric.mild.length, severe: rubric.severe.length },
      runs,
      stateDir,
      telemetry,
    }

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
        lines.push(
          `Closed loop: ${telemetry.draftsLogged} drafts logged, ${telemetry.feedbackCount} feedback (${telemetry.matchedSends} passive), ${telemetry.dpoPairsCount} real DPO pairs, ${telemetry.goldCount} gold, rubric ${rubric.severe.length} severe / ${rubric.mild.length} mild`,
        )
        if (telemetry.avgEditRatio !== null && telemetry.lowEditRate !== null) {
          lines.push(
            `  Live edit rate: avg ${(telemetry.avgEditRatio * 100).toFixed(1)}% edit distance, ${(telemetry.lowEditRate * 100).toFixed(1)}% sent with <15% edits`,
          )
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
    feedback: feedbackCommand,
    ingest: ingestCommand,
    reconcile: feedbackReconcileCommand,
    rubric: rubricCommand,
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
