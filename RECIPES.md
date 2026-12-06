# Recipes

`ghostwriter` trains on any corpus in its canonical JSONL format — conversational threads (iMessage, LinkedIn DMs, Slack, WhatsApp) or standalone posts (X posts, LinkedIn posts).

Keep separate voices isolated with `--state-dir` (for example, `~/.config/ghostwriter-x` vs `~/.config/ghostwriter-linkedin`) so your texting cadence does not bleed into your public posts or outreach DMs.

---

## X posts (via `@usesocial/cli`)

To train a voice adapter on your own X posts, use the [`@usesocial/cli`](https://www.usesocial.dev/llms.txt) local SQLite mirror. Full CLI install, login, and setup instructions (including an agent-ready install prompt) live at [www.usesocial.dev/llms.txt](https://www.usesocial.dev/llms.txt).

```bash
# 1. Install @usesocial/cli and connect your X account (see https://www.usesocial.dev/llms.txt)
curl -fsSL https://usesocial.dev/install.sh | bash
social account setup
social account connect x

# 2. Sync your own posts into the local SQLite mirror
social x sync tweets

# 3. Export and scrub original posts (drops retweets, replies, and t.co links by default)
ghost ingest x-posts --state-dir ~/.config/ghostwriter-x
# Pass --include-replies to include reply tweets, or --since 2025-01-01 to cap history.

# 4. Train a dedicated X voice LoRA on Tinker
ghost train ~/.config/ghostwriter-x/x-posts.jsonl \
  --state-dir ~/.config/ghostwriter-x \
  --tier free \
  --max-examples 450

# 5. Draft a post from a rough thought
ghost draft --state-dir ~/.config/ghostwriter-x \
  "open sourced ghostwriter, pure typescript lora training on tinker with zero python"
```

---

## LinkedIn DMs (via `@usesocial/cli`)

LinkedIn DMs work just like iMessage: `ghost ingest linkedin-dms` reads your synced 1:1 conversations from `@usesocial/cli`, merges rapid multi-message bursts within 5 minutes, drops deleted/event rows and trivial acknowledgements, and scrubs emails, phone numbers, and tokenized links.

```bash
# 1. Connect LinkedIn in @usesocial/cli (see https://www.usesocial.dev/llms.txt)
social account connect linkedin

# 2. Sync your LinkedIn inbox into the local SQLite mirror
social linkedin sync messages

# 3. Export and scrub 1:1 LinkedIn DMs into canonical JSONL
ghost ingest linkedin-dms --state-dir ~/.config/ghostwriter-linkedin

# 4. Train a dedicated LinkedIn DM voice LoRA on Tinker
ghost train ~/.config/ghostwriter-linkedin/linkedin-dms.jsonl \
  --state-dir ~/.config/ghostwriter-linkedin \
  --tier free \
  --max-examples 450

# 5. Draft a reply to an incoming LinkedIn DM
ghost draft --state-dir ~/.config/ghostwriter-linkedin \
  --context "Hey! Saw your post on voice LoRAs — are you open to a quick 15m chat next week?" \
  "happy to chat, send over a couple times that work Tuesday or Wednesday afternoon"
```

---

## LinkedIn posts (via `@usesocial/cli`)

```bash
# 1. Sync your LinkedIn posts locally
social linkedin sync posts

# 2. Export original posts (skips reposts)
ghost ingest linkedin-posts --state-dir ~/.config/ghostwriter-linkedin-posts

# 3. Train and draft
ghost train ~/.config/ghostwriter-linkedin-posts/linkedin-posts.jsonl \
  --state-dir ~/.config/ghostwriter-linkedin-posts \
  --tier free
ghost draft --state-dir ~/.config/ghostwriter-linkedin-posts \
  "why we moved our voice fine-tuning pipeline from python to pure typescript on tinker"
```

> **Tip:** All `@usesocial/cli` ingest commands accept `--account <@username>` if you have multiple connected accounts, and `--db <path>` if you want to point directly at a synced SQLite file.

---

## macOS iMessage

```bash
ghost ingest imessage
ghost train ~/.config/ghostwriter/imessage.jsonl --tier free --max-examples 450
ghost draft --context "hey are you free for dinner around 7?" "busy til 830, down for drinks after"
```

If macOS blocks access to `~/Library/Messages/chat.db`, grant Full Disk Access to your terminal in **System Settings > Privacy & Security > Full Disk Access**, or pass `--db <path>` to a copied `chat.db`.

---

## Any other source (WhatsApp, Slack, Discord, email)

Produce a JSONL file with one example per line and pass it straight to `ghost train <corpus.jsonl>`:

**Conversational reply:**

```json
{"messages":[{"role":"them","text":"hey are you free tonight?"}],"reply":"busy til 8:30\ndown for drinks after","timestamp":"2026-11-15T18:42:00.000Z"}
```

**Standalone post:**

```json
{"messages":[],"context":"X post","reply":"just shipped ghostwriter in pure ts","timestamp":"2026-11-15T18:42:00.000Z"}
```

Optional fields: `id` (auto-hashed if omitted), `intent` (auto-extracted before training if omitted), `timestamp` (used to hold out the newest 12% chronologically), and `context` (short per-example tag like `"X post"` or `"LinkedIn DM"`).
