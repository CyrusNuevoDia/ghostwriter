// Minimal LLML (Lightweight Language Markup Language) serializer matching `langml` / `@usesocial/lib/llml`.
// Renders nested records and arrays as indented XML-like tags (`<key>`, `<key-1>`, ...).

export type LLMLValue =
  | string
  | number
  | boolean
  | null
  | undefined
  | Date
  | Array<LLMLValue>
  | { [key: string]: LLMLValue }

const SAFE_TAG_RE = /^[A-Za-z][A-Za-z0-9_-]*$/

const indent = (value: string, spaces: number): string =>
  value
    .split("\n")
    .map((line) => (line ? `${" ".repeat(spaces)}${line}` : ""))
    .join("\n")

const isDate = (value: LLMLValue): value is Date =>
  typeof value === "object" &&
  value !== null &&
  Object.prototype.toString.call(value) === "[object Date]"

const isPlainRecord = (value: LLMLValue): value is { [key: string]: LLMLValue } =>
  typeof value === "object" && value !== null && !Array.isArray(value) && !isDate(value)

const renderArrayForKey = (key: string, items: Array<LLMLValue>): string => {
  if (items.length === 0) {
    return ""
  }

  const lines = [`<${key}>`]
  for (let i = 0; i < items.length; i++) {
    const item = items[i]
    const itemTag = `${key}-${i + 1}`
    if (isPlainRecord(item)) {
      const rendered = llml(item)
      lines.push(
        rendered.includes("\n")
          ? `  <${itemTag}>\n${indent(rendered, 4)}\n  </${itemTag}>`
          : `  <${itemTag}>${rendered}</${itemTag}>`,
      )
      continue
    }

    const rendered = llml(item)
    if (rendered.includes("\n")) {
      lines.push(`  <${itemTag}>\n${indent(rendered, 4)}\n  </${itemTag}>`)
    } else {
      lines.push(`  <${itemTag}>${rendered}</${itemTag}>`)
    }
  }
  lines.push(`</${key}>`)
  return lines.join("\n")
}

const renderKeyValue = (key: string, value: LLMLValue): string => {
  if (!SAFE_TAG_RE.test(key)) {
    throw new Error(`Invalid LLML tag name: "${key}"`)
  }
  if (Array.isArray(value)) {
    return renderArrayForKey(key, value)
  }
  const rendered = llml(value)
  if (rendered.includes("\n")) {
    return `<${key}>\n${indent(rendered, 2)}\n</${key}>`
  }
  return `<${key}>${rendered}</${key}>`
}

export const llml = (value: LLMLValue): string => {
  if (value === undefined) {
    return ""
  }
  if (value === null) {
    return "null"
  }
  if (typeof value === "string") {
    return value.trim()
  }
  if (typeof value === "number" || typeof value === "boolean") {
    return String(value)
  }
  if (isDate(value)) {
    return value.toISOString()
  }
  if (Array.isArray(value)) {
    return value
      .map((item, idx) => {
        const rendered = llml(item)
        const tag = String(idx + 1)
        return rendered.includes("\n")
          ? `<${tag}>\n${indent(rendered, 2)}\n</${tag}>`
          : `<${tag}>${rendered}</${tag}>`
      })
      .join("\n")
  }

  return Object.entries(value)
    .filter(([, nested]) => nested !== undefined)
    .map(([key, nested]) => renderKeyValue(key, nested))
    .filter((block) => block.length > 0)
    .join("\n")
}
