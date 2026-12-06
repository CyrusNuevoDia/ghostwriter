import { defineConfig } from "tsdown"

export default defineConfig([
  {
    banner: { js: "#!/usr/bin/env bun" },
    clean: true,
    dts: false,
    entry: { cli: "src/cli.ts" },
    external: ["bun:sqlite", "@huggingface/transformers"],
    format: "esm",
    platform: "node",
    target: "esnext",
  },
  {
    clean: false,
    dts: true,
    entry: { index: "src/index.ts" },
    external: ["bun:sqlite", "@huggingface/transformers"],
    format: "esm",
    platform: "node",
    target: "esnext",
  },
])
