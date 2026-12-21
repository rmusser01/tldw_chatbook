---
id: TASK-48310
title: 'Add --cwd instant repo launch and headless print/json/rpc CLI modes'
status: Done
assignee: []
created_date: '2026-12-21 12:10'
updated_date: '2026-12-21 14:22'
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
- [x] #1 `tldw-cli --cwd <dir>` (and optional `--workspace <name>`) opens the Console directly bound to `<dir>` with first-time repo consent, exposing `fs_*`/`git_*` tools immediately without manual workspace creation.
- [x] #2 `tldw-cli -p "<prompt>" [--provider P] [--model M] [--cwd DIR] [--approval-mode fail-closed|sandbox-auto|policy-only]` executes a complete agent turn without importing Textual, writes final output to stdout, and exits with deterministic codes (0 done, non-zero error/stuck/denied).
- [x] #3 `--mode json` emits structured NDJSON events (run start, text/thinking deltas, tool call/result metadata, usage/cost, terminal outcome) suitable for CI pipelines and scripting.
- [x] #4 `--mode rpc` exposes a bidirectional JSON-RPC protocol over stdio supporting turn submission, streaming notifications, interactive approval responses, steering, and cancellation.
- [x] #5 Non-interactive runs default to `--approval-mode fail-closed` so unapproved `ask` tools fail immediately with clear diagnostics instead of hanging on a missing TUI modal.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md
Reason: Establishes viewless headless CLI execution modes and instant repo-binding launch flags.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Spec: `Docs/superpowers/specs/2026-12-21-headless-cli-and-cwd-launch-design.md`
- Extended `tldw_chatbook/Utils/launch_options.py` with `--cwd`, `--workspace`, `-p`/`--print`, `--mode {tui,print,json,rpc}`, `--provider`, `--model`, `--approval-mode`, and `is_headless_launch()`.
- Implemented viewless `tldw_chatbook/Chat/headless_cli.py` (zero Textual imports) with `resolve_cwd_binding` (first-time repo consent), `HeadlessApprovalPolicy` (fail-closed default, verified-sandbox auto-allow, RPC interactive approver), `run_headless_turn` (print + NDJSON modes with deterministic exit codes 0/1/2/3), and `HeadlessRpcServer` (JSON-RPC 2.0 stdio with `initialize`, `turn.submit`, `approval.respond`, `turn.steer`, `turn.cancel`, `shutdown`).
- Wired headless dispatch into `tldw_chatbook/cli.py` before importing `tldw_chatbook.app`.
- Verified: 6/6 passed in `Tests/Chat/test_headless_cli.py` (including fresh-interpreter proof that Textual is never imported); `ruff_gate.py` and `mypy_gate.py` OK.
<!-- SECTION:NOTES:END -->
