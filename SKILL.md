---
name: ghostwriter
description: Draft messages and posts in the user's personal voice with the `ghost` CLI, submit deferred candidate rankings/edits for on-policy DPO, run forensic stylometry and blind A/B authorship evals, distill `rubric.md`, and train or update personal voice LoRAs on Tinker from iMessage, X posts, LinkedIn DMs, or LinkedIn posts. Use whenever the user asks to write/reply/post in their own voice, draft a text/DM/tweet/LinkedIn post via ghostwriter, log draft feedback, or train/eval their personal voice model.
---

# Ghostwriter (`ghost`)

Operate the `ghost` CLI (`CyrusNuevoDia/ghostwriter`) to draft in the user's fine-tuned voice, close the feedback loop with deferred rankings and edits, and keep their personal voice LoRA improving over time.

## Prerequisites

- Verify `ghost` is on `PATH` (`which ghost`). If missing, install with `bun add -g github:CyrusNuevoDia/ghostwriter`.
- Require `TINKER_API_KEY` in the shell environment or a local `.env` file. Never write API keys into tracked files or `~/.config/ghostwriter/`.
- Use `--state-dir <DIR>` (or `GHOSTWRITER_CONFIG_DIR`) whenever the user maintains separate voices per platform (for example `~/.config/ghostwriter-x` for X posts and `~/.config/ghostwriter-linkedin` for LinkedIn).

## Core drafting workflow (non-interactive agents)

Never invoke `--pick` from a non-interactive agent session — `--pick` opens a TTY prompt. Instead, always use `--json` + deferred `ghost feedback`:

1. **Generate candidates and capture `draftId`:**
   ```bash
   # Reply to a message or DM
   ghost draft --n 3 --json --context "<INCOMING_MESSAGE>" "<ROUGH_INTENT>"

   # Standalone X or LinkedIn post (no --context)
   ghost draft --n 3 --json --state-dir ~/.config/ghostwriter-x "<ROUGH_IDEA>"
   ```
   The JSON response includes `draftId`, `winner`, and `candidates: [{ index, text, hash, voiceGateOk, violations, winRate? }]` where `index` is 0-based.

2. **Supply intent, never fabricate facts or opinions:**
   Always pass the user's concrete facts, plans, or thesis in `<ROUGH_INTENT>`. Do not let the LoRA invent schedules, links, or stances the user did not state.

3. **Pass rankings and final edits back later:**
   Once the user picks a candidate, ranks options, or edits the draft before sending, log it back using the `draftId`:
   ```bash
   # Full ranking (best to worst, 0-based) + final edited text + optional critique note
   ghost feedback <DRAFT_ID> --ranking 2,0,1 --final "<FINAL_SENT_TEXT>" --note "<WHAT_CHANGED>" --json

   # Or single chosen index
   ghost feedback <DRAFT_ID> --chosen 1 --json

   # Or batch JSON via stdin
   echo '[{"draftId":"<DRAFT_ID>","ranking":[2,0,1],"finalText":"...","note":"..."}]' | ghost feedback --stdin --json
   ```
   This appends real on-policy DPO pairs to `dpo-pairs.jsonl` (merged at 2x weight during Stage 4 of `ghost train`) and saves human-edited finals to `gold.jsonl`.

## Ingesting, reconciling, and preventing self-contamination

Every `ghost ingest *` command automatically runs passive draft-to-sent reconciliation and quarantines unedited AI sends so the SFT corpus never self-contaminates:

```bash
# macOS iMessage (requires Full Disk Access for ~/Library/Messages/chat.db)
ghost ingest imessage

# X posts, LinkedIn DMs, or LinkedIn posts via @usesocial/cli (https://www.usesocial.dev/llms.txt)
ghost ingest x-posts --state-dir ~/.config/ghostwriter-x
ghost ingest linkedin-dms --state-dir ~/.config/ghostwriter-linkedin
ghost ingest linkedin-posts --state-dir ~/.config/ghostwriter-linkedin-posts

# Run passive reconciliation standalone against an existing JSONL corpus
ghost reconcile ~/.config/ghostwriter/imessage.jsonl --json
```

Do not pass `--no-quarantine` unless the user explicitly asks to include unedited AI sends.

## Evaluating, distilling `rubric.md`, and retraining

- **Check closed-loop telemetry and active checkpoints:**
  ```bash
  ghost status --json
  ```
- **Evaluate with forensic stylometry + external blind A/B judge:**
  ```bash
  # Local NLL + voice_gate + forensic stylometry ROC-AUC (0.50 = indistinguishable)
  ghost eval ~/.config/ghostwriter/imessage.jsonl --json

  # Add randomized blind A/B authorship test via external frontier judge (auto | gemini-api | ant | openai)
  ghost eval ~/.config/ghostwriter/imessage.jsonl --judge auto --limit 20 --json

  # Evaluate against human-approved gold.jsonl instead of the 12% holdout
  ghost eval ~/.config/ghostwriter/imessage.jsonl --gold --judge auto --json
  ```
  Targets: blind authorship distinguishability `<= 55%` (near coin-flip), stylometry ROC-AUC near `0.50`, and live send-time edit rate `>= 70%` of drafts sent with `< 15%` edit distance.

- **Distill recurring edits into `rubric.md`:**
  ```bash
  ghost rubric show
  ghost rubric distill --judge auto --json
  ```
  Always show proposed severe/mild rules to the user first. Only re-run with `--apply` after the user explicitly approves the amendments.

- **Retrain and promote:**
  ```bash
  ghost train ~/.config/ghostwriter/imessage.jsonl --tier free --max-examples 450
  # Resume after any free-tier pause:
  ghost train --resume latest
  # Verify no stale Tinker checkpoints remain:
  ghost cleanup --dry-run
  ```
