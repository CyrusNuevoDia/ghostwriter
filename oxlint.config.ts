import cloudflare from "@cloudflare/oxlint-config"
import { defineConfig } from "oxlint"

export default defineConfig({
  extends: [cloudflare],
  env: cloudflare.env,
  globals: {
    Bun: "readonly",
  },
  ignorePatterns: [...(cloudflare.ignorePatterns ?? []), ".state"],
  overrides: [
    {
      files: ["**/*.test.ts"],
      rules: {
        // bun:test's expect(...).rejects matchers are typed as void | Promise<void>.
        "typescript/await-thenable": "off",
        "typescript/no-unsafe-type-assertion": "off",
      },
    },
  ],
  rules: {
    // CLI tool intentionally logs to stdout/stderr.
    "no-console": "off",
    // Sequential training steps and future polling loops intentionally await in order.
    "no-await-in-loop": "off",
  },
})
