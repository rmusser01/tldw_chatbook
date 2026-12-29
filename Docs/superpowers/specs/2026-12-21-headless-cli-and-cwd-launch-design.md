# Design Spec: Instant `--cwd` Repo Launch and Viewless Headless CLI Modes (`TASK-48310`)

- **Date:** 2026-12-21
- **Task:** `TASK-48310`
- **ADR:** `backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md` (amends ADR-244)
- **ADR required:** yes (`backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md`)

## Architecture

1. **CLI Launch Flags (`tldw_chatbook/Utils/launch_options.py`):**
   - Adds `--cwd PATH`, `--workspace NAME`, `-p` / `--print PROMPT`, `--mode {tui,print,json,rpc}`, `--provider PROVIDER`, `--model MODEL`, and `--approval-mode {fail-closed,sandbox-auto,policy-only}` (default `fail-closed`), plus `is_headless_launch(args)`.
   - Keeps `launch_options.py` free of Textual and config imports.
2. **Viewless Headless Runtime (`tldw_chatbook/Chat/headless_cli.py`):**
   - Dispatched directly from `tldw_chatbook/cli.py` before importing `tldw_chatbook.app`, guaranteeing **zero Textual imports** on headless paths.
   - `resolve_cwd_binding(...)` validates `--cwd` and records/checks first-time repo consent before exposing admitted workspace roots.
   - `HeadlessApprovalPolicy` enforces fail-closed non-interactive approval by default (`ask` tools refuse immediately instead of blocking on a missing TUI modal; `sandbox-auto` permits only when sandbox preflight is verified; RPC mode supports interactive `approval.respond`).
   - Print mode (`-p`) writes final markdown output to stdout and exits deterministically (`0` done, `1` error, `2` stuck, `3` denied).
   - JSON mode (`--mode json`) emits line-delimited NDJSON events (`run_start`, `text_delta`, `thinking_delta`, `tool_call`, `tool_result`, `usage`, `terminal`).
   - RPC mode (`--mode rpc`) runs a bidirectional JSON-RPC 2.0 stdio loop supporting `initialize`, `turn.submit`, `turn.steer`, `turn.cancel`, `approval.respond`, and `shutdown`.
