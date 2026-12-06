---
name: ghostwriter
description: Train a personal messaging voice LoRA on a user's macOS iMessage history (or any canonical JSONL corpus) using Tinker's remote free or paid API, and draft replies with the `ghost` CLI.
---

# ghostwriter

Use this workflow when a user wants to set up `ghostwriter` and train a personal messaging voice model on their Mac. Everything runs remotely on Tinker in TypeScript — no Python, PyTorch, or local GPU required.

## Setup

1. Install the `ghost` CLI globally:
   ```bash
   bun add -g github:CyrusNuevoDia/ghostwriter
   # or: npm install -g github:CyrusNuevoDia/ghostwriter
   # or from a local clone: mise trust && mise install && bun install && bun link
   ```
2. Check that `TINKER_API_KEY` is set in the environment or a local `.env` file. Never write API keys to tracked files or `~/.config/ghostwriter/`.
3. Export and scrub the user's 1:1 iMessages:
   ```bash
   ghost ingest imessage --json
   ```
   If macOS blocks access to `~/Library/Messages/chat.db`, instruct the user to grant Full Disk Access to their terminal in **System Settings > Privacy & Security > Full Disk Access**, or pass `--db <PATH>` to a copied `chat.db`.

## Training and drafting

1. Train on Tinker's free tier (or `--tier paid`):
   ```bash
   ghost train ~/.config/ghostwriter/imessage.jsonl --tier free --max-examples 450
   ```
   If interrupted during a free-tier rate-limit pause, resume with `ghost train --resume latest`.
2. Test live drafts by passing incoming context and a rough intent:
   ```bash
   ghost draft --context "hey are you free tonight?" "busy til 830, down for drinks after" --compare
   echo "running 15 mins late sorry!" | ghost draft "no rush, grabbing a coffee nearby" --all
   ```
3. Confirm active model and zero leaked checkpoints:
   ```bash
   ghost status
   ghost cleanup --dry-run
   ```
