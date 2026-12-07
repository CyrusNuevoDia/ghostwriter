# ghostwriter

When you ask a normal AI to reply to a text for you, it sounds like an assistant.

Say a friend texts you:

> hey are you free for dinner around 7 tonight?

And what you want to say is:

> busy til 830, down for drinks after

A general AI turns that into: *"Hey! I'm busy until 8:30, but I'd love to grab drinks after if you're still around!"* You probably don't text like that. Maybe you skip capitalization, split your reply into two short bubbles, and drop the exclamation point:

> busy til 8:30
> down for drinks after

`ghostwriter` trains a small, private model on your real past messages so it learns *how* you write — your length, casing, punctuation, and multi-message rhythm — and gives you a terminal command (`ghost`) that rewrites any rough thought into your voice.

Everything runs remotely on [Tinker](https://tinker.thinkingmachines.dev) in TypeScript. You do not need Python, PyTorch, or a GPU on your Mac.

---

## How it works, one step at a time

### 1. Read your real messages, safely

On macOS, Messages stores your history in a local SQLite database (`~/Library/Messages/chat.db`). Most modern iMessages leave the plain `text` column empty and pack the real text into a binary column called `attributedBody`.

`ghost ingest imessage` makes a temporary read-only copy of `chat.db` (so it never locks Messages.app), decodes those binary bodies in pure TypeScript, and turns your 1:1 chats into clean training examples. Along the way it:

- Merges rapid texts you sent within 5 minutes into one multi-line reply, so the model learns your real multi-bubble cadence.
- Drops group chats (unless you pass `--include-groups`), tapbacks, attachment-only rows, 2FA short codes, and 1-word acknowledgements like `ok` or `lol`.
- Replaces emails, phone numbers, meeting links, tokenized URLs, and verification codes with placeholders (`[email]`, `[phone]`, `[link]`, `[code]`) before anything leaves your Mac.

The result is a plain JSONL file — one example per line — with no iMessage-specific fields. You can train on conversational threads (iMessage, LinkedIn DMs, WhatsApp, Slack, Discord) or standalone posts (`messages: []`, such as X posts or LinkedIn posts):

```json
{"messages":[{"role":"them","text":"hey are you free tonight?"}],"reply":"busy til 8:30\ndown for drinks after","timestamp":"2026-11-15T18:42:00.000Z"}
```

### Training on X posts or LinkedIn (via `@usesocial/cli`)

If you want to train a voice adapter on your **X posts**, **LinkedIn DMs**, or **LinkedIn posts**, install [`@usesocial/cli`](https://www.usesocial.dev/llms.txt) — it syncs your accounts into a local SQLite mirror that `ghost ingest` reads directly:

```bash
# Install @usesocial/cli (full setup & agent prompt: https://www.usesocial.dev/llms.txt)
curl -fsSL https://usesocial.dev/install.sh | bash

# Sync locally, ingest, and train
social x sync tweets && ghost ingest x-posts --state-dir ~/.config/ghostwriter-x
social linkedin sync messages && ghost ingest linkedin-dms --state-dir ~/.config/ghostwriter-linkedin
```

See [RECIPES.md](./RECIPES.md) for complete walkthroughs for X posts, LinkedIn DMs, LinkedIn posts, iMessage, and custom JSONL corpora.

### 2. Separate *what* you meant from *how* you said it

If a model only sees the incoming text (`hey are you free tonight?`) and your real reply (`busy til 8:30\ndown for drinks after`), it has to guess your schedule — so at draft time it invents fake plans.

Before training starts, `ghost train` asks Tinker's base model to summarize each real reply into a plain, style-neutral rough thought — called an **intent** — that keeps the facts (times, places, decisions) without copying your phrasing.

Now every training example teaches one clean skill: given the conversation and your rough intent, write the reply in your voice.

### 3. Train, filter, and pick the winner automatically

`ghost train` holds out your newest 12% of messages (so it can grade itself honestly on messages it never trained on) and runs a 5-stage remote pipeline on Tinker:

1. **First pass (`v1`):** Trains a small adapter (a rank-32 LoRA) on top of `thinkingmachines/Inkling-2-Mini` — either the free tier (`--tier free`, the default) or the paid tier (`--tier paid`).
2. **Voice discriminator:** Generates matched AI replies for the same conversations and trains a pairwise reranker to tell your real replies apart from AI replies. It only keeps the reranker if it stays consistent when candidate order is swapped.
3. **Self-improvement (`v2`):** Samples several replies per example from `v1`, filters out AI clichés and length blowups using a deterministic rule check calibrated to your own corpus (`voice_gate`), verifies coherence, and trains a fresh `v2` adapter on your real messages plus the best verified samples.
4. **Preference tuning (`v3`):** Runs one gentle epoch of length-normalized preference optimization (LN-DPO) in pure TypeScript — nudging the model toward your concise voice and away from failed rolls without rewarding longer text.
5. **Gatekeeper and cleanup:** Scores `v1`, `v2`, and `v3` on your held-out 12%, promotes the winner so it never expires, and deletes every intermediate checkpoint so Tinker does not bill you for leftover storage.

That's the whole system: scrub your messages locally, extract the plain intent behind each reply, train a small remote adapter on Tinker to map intent into your voice, and clean up every temporary checkpoint automatically.

---

## Install

Install globally with Bun or npm:

```bash
bun add -g github:CyrusNuevoDia/ghostwriter
# or from a local clone:
git clone https://github.com/CyrusNuevoDia/ghostwriter
cd ghostwriter && mise trust && mise install && bun install && bun link
```

Set your Tinker API key in your shell or `.env` (get one at [tinker.thinkingmachines.dev](https://tinker.thinkingmachines.dev)):

```bash
export TINKER_API_KEY="tml-..."
```

## Quick start

```bash
# 1. Export and scrub your 1:1 iMessages into ~/.config/ghostwriter/imessage.jsonl
ghost ingest imessage

# 2. Train on Tinker's free tier (uses your 450 most recent examples)
ghost train ~/.config/ghostwriter/imessage.jsonl --tier free --max-examples 450

# 3. Rewrite a rough thought in your voice
ghost draft --context "hey are you free for dinner around 7?" "busy til 830, down for drinks after"
ghost draft -c @thread.txt "busy til 830, down for drinks after"
echo "hey are you free for dinner around 7?" | ghost draft "busy til 830, down for drinks after"
```

## Commands

All commands store state in `~/.config/ghostwriter/` (override with `GHOSTWRITER_CONFIG_DIR` or `--state-dir`) and accept `--json`.

| Command | What it does |
| --- | --- |
| `ghost draft [--context <text\|@file>] <intent>` | Rewrite `<intent>` in your voice (`--n <N>`, `--fast`, `--all`, `--pick`, `--compare`, `--temperature`, `--no-log`; always returns `draftId` in `--json` for deferred ranking) |
| `ghost feedback <draftId>` | Submit deferred rankings or edits for a logged draft (`--ranking 2,0,1`, `--chosen <idx>`, `--final <text\|@file>`, `--note <text>`, or `--stdin` JSON) — feeds real DPO pairs and `gold.jsonl` |
| `ghost reconcile [corpus.jsonl]` | Passively match logged drafts against sent messages to measure live edit distance, harvest real DPO pairs, and quarantine unedited AI sends |
| `ghost rubric show\|distill` | Inspect `~/.config/ghostwriter/rubric.md` or distill recurring `(AI draft -> human sent)` edits into proposed severe/mild rules (`--judge`, `--apply`) |
| `ghost ingest imessage` | Export and scrub `~/Library/Messages/chat.db` with automatic passive reconciliation and AI-contamination quarantine (`--db`, `--out`, `--since`, `--limit`, `--include-groups`, `--no-quarantine`, `--no-scrub`) |
| `ghost ingest x-posts` | Export and scrub X posts from the [`@usesocial/cli`](https://www.usesocial.dev/llms.txt) local mirror (`--account`, `--db`, `--out`, `--since`, `--limit`, `--include-replies`, `--no-quarantine`, `--no-scrub`) |
| `ghost ingest linkedin-dms` | Export and scrub 1:1 LinkedIn DMs from the [`@usesocial/cli`](https://www.usesocial.dev/llms.txt) local mirror (`--account`, `--db`, `--out`, `--since`, `--limit`, `--include-groups`, `--no-quarantine`, `--no-scrub`) |
| `ghost ingest linkedin-posts` | Export and scrub LinkedIn posts from the [`@usesocial/cli`](https://www.usesocial.dev/llms.txt) local mirror (`--account`, `--db`, `--out`, `--since`, `--limit`, `--no-quarantine`, `--no-scrub`) |
| `ghost train <corpus.jsonl>` | Run remote training, merging real feedback DPO pairs into Stage 4 and gating on NLL, `voice_gate`, and stylometry AUC (`--tier free\|paid`, `--recipe full\|fast`, `--context <file.md>`, `--resume <run-id\|latest>`, `--max-examples <N>`) |
| `ghost eval <corpus.jsonl>` | Evaluate on the held-out 12% or `--gold` with NLL, `voice_gate`, forensic stylometry ROC-AUC, and optional blind frontier judge (`--judge auto\|gemini-api\|ant\|openai`, `--compare-base`, `--limit`) |
| `ghost check "<text>"` | Run your corpus-calibrated `voice_gate` on any draft |
| `ghost status` | Show active promoted checkpoints, stylometry profile, closed-loop feedback telemetry, and run history |
| `ghost cleanup` | Delete non-promoted Tinker checkpoints across recorded runs (`--dry-run`, `--all`) |
| `ghost eject` | Export a PEFT LoRA adapter (1-day TTL) and print signed download URLs |

## Development

- Using `ghost` from an AI coding agent? Drop [`SKILL.md`](./SKILL.md) into your skills directory (e.g. `~/.agents/skills/ghostwriter/SKILL.md`) for the non-interactive `draft` → `feedback` → `eval` workflow.

```bash
just check    # oxfmt --check, oxlint, tsc --noEmit, bun test
just install  # bun link
```
