---
id: TASK-48310
title: 'Add --cwd instant repo launch and headless print/json/rpc CLI modes'
status: To Do
assignee: []
created_date: '2026-12-21 12:10'
labels:
  - harness-200dev
  - gate-2
  - cli
  - headless
dependencies:
  - TASK-48300
  - TASK-48309
references:
  - backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md
  - tldw_chatbook/Utils/launch_options.py
  - tldw_chatbook/cli.py
  - tldw_chatbook/Chat/console_runtime.py
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Eliminate Named Workspace setup ceremony for repo coding by adding `--cwd PATH` instant repo entry, and add non-interactive CLI modes (`-p` print, `--mode json` NDJSON events, `--mode rpc` stdio JSON-RPC) over the viewless `ConsoleRuntime` + `AgentService` (zero Textual import) to match Pi and Hermes automation ergonomics.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 `tldw-cli --cwd <dir>` (and optional `--workspace <name>`) opens the Console directly bound to `<dir>` with first-time repo consent, exposing `fs_*`/`git_*` tools immediately without manual workspace creation.
- [ ] #2 `tldw-cli -p "<prompt>" [--provider P] [--model M] [--cwd DIR] [--approval-mode fail-closed|sandbox-auto|policy-only]` executes a complete agent turn without importing Textual, writes final output to stdout, and exits with deterministic codes (0 done, non-zero error/stuck/denied).
- [ ] #3 `--mode json` emits structured NDJSON events (run start, text/thinking deltas, tool call/result metadata, usage/cost, terminal outcome) suitable for CI pipelines and scripting.
- [ ] #4 `--mode rpc` exposes a bidirectional JSON-RPC protocol over stdio supporting turn submission, streaming notifications, interactive approval responses, steering, and cancellation.
- [ ] #5 Non-interactive runs default to `--approval-mode fail-closed` so unapproved `ask` tools fail immediately with clear diagnostics instead of hanging on a missing TUI modal.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md
Reason: Establishes viewless headless CLI execution modes and instant repo-binding launch flags.
<!-- SECTION:PLAN:END -->
