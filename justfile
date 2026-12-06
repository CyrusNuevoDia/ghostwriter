set shell := ["bash", "-euo", "pipefail", "-c"]

default:
    @just --list

check:
    just fmt-check
    just lint
    just typecheck
    just build
    just test

build:
    bun run build

lint:
    bunx oxlint

lint-fix:
    bunx oxlint --fix

fmt:
    bunx oxfmt --write

fmt-check:
    bunx oxfmt --check

typecheck:
    bunx tsc --noEmit

test *args:
    bun test {{ args }}

install:
    just build
    bun link
