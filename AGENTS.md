# AGENTS.md

`ghostwriter` is a TypeScript repository (Bun, `just`, `mise`, `oxlint`, and `oxfmt`) that trains a personal messaging voice LoRA on Tinker and exposes the `ghost` CLI.

## Setup for a new user

If a user hands you this repository and asks you to set it up, follow these steps:

1. Install the `ghost` CLI globally with `bun add -g github:CyrusNuevoDia/ghostwriter` or `npm install -g github:CyrusNuevoDia/ghostwriter`. If you are working from a local clone, run `mise trust && mise install && bun install && bun link`.
2. Verify that `TINKER_API_KEY` is set in the environment or in a local `.env` file. Never write API keys to tracked files or `~/.config/ghostwriter/`.
3. Ingest a corpus:
   - **iMessage:** Run `ghost ingest imessage`. If macOS blocks access to `~/Library/Messages/chat.db`, ask the user to grant Full Disk Access to their terminal in **System Settings > Privacy & Security > Full Disk Access**, or pass `--db <PATH>` to a copied `chat.db`.
   - **X posts or LinkedIn DMs/posts:** Install and sync via `@usesocial/cli` (follow `https://www.usesocial.dev/llms.txt`), then run `ghost ingest x-posts`, `ghost ingest linkedin-dms`, or `ghost ingest linkedin-posts`. See `RECIPES.md` for full commands and `--state-dir` separation per platform.
4. Run `ghost train ~/.config/ghostwriter/imessage.jsonl --tier free --max-examples 450` (or `--tier paid` if the user prefers the paid tier). If a free-tier rate-limit pause interrupts the run, resume from the last completed stage with `ghost train --resume latest`.
5. Verify the promoted model with `ghost draft --context "<INCOMING_MESSAGE>" "<ROUGH_INTENT>" --compare` and confirm zero leaked checkpoints with `ghost cleanup --dry-run`.

## Non-interactive agent workflow

When drafting on behalf of a user, always keep the loop non-interactive and pass rankings or edits back so future training runs compound:

1. Generate ranked candidates in JSON: `ghost draft --n 3 --json --context "<INCOMING_MESSAGE>" "<ROUGH_INTENT>"` (omit `--context` for standalone posts). Read `draftId` and `candidates[].index` (0-based).
2. Present the candidates (or top pick) to the user and capture their choice, ordering, or final edited message.
3. Submit deferred feedback with `ghost feedback <DRAFT_ID> --ranking 2,0,1 --final "<FINAL_SENT_TEXT>" --note "<REASON>" --json` (or pipe an array of `{ draftId, chosenIndex?, ranking?, finalText?, note? }` to `ghost feedback --stdin --json`).
4. Run `ghost eval --judge auto` to check both local forensic stylometry ROC-AUC and blind A/B authorship distinguishability against an external frontier model, and `ghost rubric distill` to propose `rubric.md` amendments for user approval (never pass `--apply` without explicit user sign-off).

## Architecture

- **Canonical JSONL (`src/corpus.ts`):** Every stage after `ingest` reads `{ messages: [{ role: "them" | "me", text }], intent?, reply, id?, timestamp?, context? }`. Standalone posts (such as X or LinkedIn posts) use `messages: []`. Do not add platform-specific fields such as `conversation_id` or phone handles to this schema.
- **iMessage adapter (`src/imessage.ts`):** Copies `chat.db` (plus `-wal` and `-shm` sidecars) to a temporary directory, opens the copy read-only with `bun:sqlite`, decodes `attributedBody` (`typedstream`) in pure TypeScript, merges consecutive same-sender messages within 5 minutes, drops tapbacks, 2FA short codes, and trivial acknowledgements, and scrubs PII with `src/scrub.ts` before writing JSONL.
- **Social adapter (`src/social.ts`):** Discovers the local SQLite mirror via `social <platform> sql` (or `--db <PATH>`), opens it read-only with `bun:sqlite`, and exports X posts (`x_tweets`), LinkedIn DMs (`li_messages` + `li_conversations`), or LinkedIn posts (`li_posts`) into canonical JSONL with PII scrubbing.
- **Prompts (`src/llml.ts`, `src/prompt.ts`):** All prompts render with `llml(...)`. The system message holds only static per-user content so Tinker caches one prefix across drafts.
- **Tinker client (`src/tinker.ts`):** Mirrors `thinking-machines-lab/tinker` JSON routes.
  - POST requests must never retry because training `seq_id` increments strictly from `1` without gaps or repeats.
  - Sampling sessions count `seq_id` from `0` and send `X-Tinker-Sampling-Backpressure: 1` on `asample`.
  - Every training and sampling call returns HTTP `202` with `{ request_id }`; `retrieve_future` treats HTTP `408` and `{ type: "try_again" }` as pending.
  - Stopping the 10-second `session_heartbeat` is the only way to release a loaded model (`unload_model` returns HTTP `404`).
  - Scoring without gradients uses `POST forward` or `asample` with `prompt_logprobs: true`. Do not pass `forward_only` to `forward_backward`.
  - Base `Inkling-2-Mini` emits a thinking block even at `reasoning_effort: 0`; sample the base model with `max_tokens >= 640`.
- **LN-DPO without PyTorch (`src/dpo.ts`):** Computes exact per-token weights `w_t = -dL/dlogp_t` (positive for chosen tokens, negative for rejected tokens) and sends them to Tinker's `cross_entropy` `forward_backward`.
- **Closed-loop feedback & contamination guard (`src/feedback.ts`):** Every `ghost draft` logs candidates and a `draftId` to `drafts.jsonl`. Non-interactive agents pass rankings/edits back later via `ghost feedback <draftId> --ranking 2,0,1 --final "..." --json` (or `--stdin` JSON), while `ghost ingest` and `ghost reconcile` passively match logged drafts against sent messages, harvest real `(ai_draft -> human_sent)` DPO pairs (`dpo-pairs.jsonl`) + `gold.jsonl`, and quarantine unedited AI sends from SFT. Stage 4 (`v3_dpo`) merges real feedback DPO pairs at 2x weight.
- **Forensic stylometry & external blind judge (`src/stylometry-classifier.ts`, `src/judge.ts`):** `ghost eval` runs a local L2-regularized logistic regression classifier (n-grams + stylometric features, stratified CV) to report ROC-AUC and top AI/human tells on every run, and `--judge auto|gemini-api|ant|openai` runs a randomized blind A/B authorship test with 95% bootstrap CI against `rubric.md`. `ghost rubric distill` proposes new severe/mild rubric rules from recurring edits without overwriting `rubric.md` unapproved.
- **State and checkpoints (`src/state.ts`, `src/pipeline.ts`):** All local state lives in `~/.config/ghostwriter/` (overridable with `GHOSTWRITER_CONFIG_DIR` or `--state-dir`). Every intermediate save sets a 7-day TTL (1 day for `save_weights_external`). Promotion sets `TTL = null` (Tinker rejects `0` with HTTP `400`), prunes all other checkpoints in the run, and deletes previously active checkpoints.

## Verification

Run `just check` before committing. It runs `oxfmt --check`, `oxlint`, `tsc --noEmit`, and `bun test`.
