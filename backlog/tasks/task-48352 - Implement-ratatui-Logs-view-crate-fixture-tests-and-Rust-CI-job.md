---
id: TASK-48352
title: Implement ratatui Logs view crate, fixture tests, and Rust CI job
status: Done
assignee:
  - '@antigravity'
created_date: '2026-12-23 15:40'
updated_date: '2026-12-23 15:40'
labels:
  - architecture
  - ratatui
  - logs
  - rust
dependencies:
  - TASK-48350
  - TASK-48351
priority: medium
references:
  - backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
  - shell-rs/Cargo.toml
  - shell-rs/rust-toolchain.toml
  - shell-rs/src/contract.rs
  - shell-rs/src/protocol.rs
  - shell-rs/src/logs_view.rs
  - shell-rs/src/transport.rs
  - shell-rs/tests/logs_fixtures.rs
  - shell-rs/tests/transport_loopback.rs
  - .github/workflows/ratatui-shell.yml
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implements ADR-385 Rule 5 Step 3 for Logs and introduces the top-level Rust crate (`shell-rs/`) under ADR-385 Rule 7: a pinned `rust-toolchain.toml`, committed `Cargo.lock`, AGPLv3+-compatible crates only (`ratatui`, `serde`, `serde_json`), generated contract loading (`Tests/fixtures/protocol/shell_contract.json`), `Canvas/control_protocol.py` framed loopback transport (`ShellControlBroker`), the ratatui Logs view with client-owned scroll/focus/error-cursor state, shared JSON fixture verification against all 28 fixtures in `Tests/fixtures/protocol/logs/`, and the non-required path-filtered Linux+Windows Rust CI job.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Top-level `shell-rs/` directory pins stable Rust via `rust-toolchain.toml`, commits `Cargo.lock`, and uses only AGPLv3+-compatible dependencies (`ratatui`, `serde`, `serde_json`)
- [x] #2 `shell-rs/src/contract.rs` loads the generated `Tests/fixtures/protocol/shell_contract.json` without duplicating route ids, Logs keybindings, or `$ds-*` theme colors
- [x] #3 `shell-rs/src/protocol.rs` and `shell-rs/tests/logs_fixtures.rs` decode, validate, and round-trip all 28 committed JSON fixtures in `Tests/fixtures/protocol/logs/` (including negative controls in `logs_invalid_commands.json` and Unicode code-point filter length limits) over `Canvas/control_protocol.py` framing
- [x] #4 `shell-rs/src/logs_view.rs` renders the Logs view using `TestBackend`-verified ratatui widgets and handles generated bindings + client-local scroll/error-jump/filter focus state
- [x] #5 `shell-rs/src/transport.rs` and `shell-rs/tests/transport_loopback.rs` implement the parent-side authenticated loopback `Canvas/control_protocol.py` broker (`auth.request`/`auth.response`, one-use secret wipe, typed Logs RPCs, coalescing `logs.changed` slot)
- [x] #6 `.github/workflows/ratatui-shell.yml` runs non-required path-filtered `cargo fmt`, `cargo clippy -D warnings`, and `cargo test --locked` on both `ubuntu-latest` and `windows-latest` (including `workflow_dispatch`)
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
```text
ADR required: no
ADR path: N/A (direct implementation of accepted ADR-385 Rules 4, 5 Step 3, and 7)
Reason: Introduces the top-level Rust `shell-rs/` crate for the Logs ratatui view, shared fixture tests, loopback control broker, and non-required Rust CI workflow.
```

1. Create `shell-rs/rust-toolchain.toml` (pinning `1.100.1` + `clippy`/`rustfmt`) and `shell-rs/Cargo.toml` (`ratatui`, `serde`, `serde_json`).
2. Implement `contract.rs` (generated `shell_contract.json` loader), `protocol.rs` (single `Canvas/control_protocol.py` framing + typed Logs models), `logs_view.rs` (ratatui Logs view + generated keybinding dispatch), `transport.rs` (parent-side authenticated loopback broker with coalescing `logs.changed`), and `main.rs` (`--demo` + `-- <host cmd>` binary with RAII terminal guard).
3. Add `tests/logs_fixtures.rs` (all 28 fixtures + `shell_contract.json` + `TestBackend` UI tests) and `tests/transport_loopback.rs` (real loopback auth, RPCs, bad-secret rejection, burst coalescing).
4. Add non-required path-filtered `.github/workflows/ratatui-shell.yml` (`ubuntu-latest` + `windows-latest`, `workflow_dispatch`-safe).
5. Run `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test` (generating `Cargo.lock`), Python `Tests/CI/test_pr_workflows_dispatch_safe.py`, and `./scripts/preflight.sh`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Created `shell-rs/` (`rust-toolchain.toml` pinned to `1.100.1`, `Cargo.toml`, committed `Cargo.lock`) with AGPLv3+-compatible dependencies (`ratatui 0.30`, `serde 1`, `serde_json 1`; verified all transitive crate licenses via `cargo metadata`).
- Implemented `contract.rs`, `protocol.rs`, `logs_view.rs`, `transport.rs`, `main.rs`, `tests/logs_fixtures.rs`, and `tests/transport_loopback.rs`.
- Added `.github/workflows/ratatui-shell.yml` (non-required, path-filtered on `shell-rs/**` + `Tests/fixtures/protocol/**`, Linux + Windows matrix, `workflow_dispatch`-safe).
- Verification (branch `arch/logs-ratatui`, 2026-12-23):
  - `cargo fmt --all -- --check`: passed.
  - `cargo clippy --all-targets --locked -- -D warnings`: 0 warnings.
  - `cargo test --locked`: 7/7 passed (all 28 committed JSON fixtures in `Tests/fixtures/protocol/logs/`, `shell_contract.json`, `TestBackend` UI render + keybinding tests, loopback auth/RPC/`control.error`/coalescing burst tests).
  - `pytest -q Tests/CI/test_pr_workflows_dispatch_safe.py Tests/Architecture/test_shell_contract.py Tests/Logs/test_logs_protocol.py`: 25/25 passed.
  - `./scripts/preflight.sh` (`.venv` Python + mypy ratchet): exit 0.
<!-- SECTION:NOTES:END -->
