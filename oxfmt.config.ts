import { defineConfig } from "oxfmt"

export default defineConfig({
  ignorePatterns: ["node_modules", "dist", ".state", "**/*.md"],
  printWidth: 100,
  semi: false,
  sortPackageJson: false,
})
