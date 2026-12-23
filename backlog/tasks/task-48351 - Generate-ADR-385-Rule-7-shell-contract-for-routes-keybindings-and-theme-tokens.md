---
id: TASK-48351
title: Generate ADR-385 Rule 7 shell contract for routes, keybindings, and theme tokens
status: Done
assignee: []
created_date: '2026-12-23 14:25'
updated_date: '2026-12-23 14:25'
labels:
  - architecture
  - ratatui
  - protocol
  - design-tokens
dependencies:
  - TASK-48350
priority: medium
references:
  - backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
  - scripts/check_shell_contract.py
  - Tests/fixtures/protocol/shell_contract.json
  - Tests/Architecture/test_shell_contract.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR-385 Rule 7 ("Generated, not copied") requires that route ids, key bindings, and `$ds-*` theme tokens needed by the Rust ratatui shell be generated from their authoritative Python and TCSS sources into one deterministic file that the Rust crate reads, rather than duplicated by hand.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `scripts/check_shell_contract.py` is stdlib-only and generates/verifies `Tests/fixtures/protocol/shell_contract.json` directly from `shell_destinations.py`, `app.py`, `app_command_providers.py`, `UI/Logs_Window.py`, `Utils/logs_service.py`, `Canvas/control_protocol.py`, `Logs/protocol.py`, `css/core/_variables.tcss`, and `css/Themes/themes.py`
- [x] #2 `Tests/fixtures/protocol/shell_contract.json` contains protocol versions, ordered shell destinations + shortcuts + resolved route aliases, global and Logs keybindings + footer hints + level filters, and all `$ds-*` tokens with WCAG-verified semantic colors for the default `agentic_terminal` theme
- [x] #3 `./scripts/preflight.sh` runs `scripts/check_shell_contract.py` and `Tests/Architecture/test_shell_contract.py` pins byte-for-byte reproducibility, live runtime parity with Python symbols, contrast floors, and drift detection
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
```text
ADR required: no
ADR path: N/A (direct implementation of accepted ADR-385 Rule 7)
Reason: Generates the canonical route/keybinding/theme-token JSON from existing Python and TCSS sources and guards it against drift.
```

1. Add stdlib-only generator/verifier `scripts/check_shell_contract.py` (`--write` to regenerate, default mode to verify byte-for-byte).
2. Generate `Tests/fixtures/protocol/shell_contract.json`.
3. Wire `scripts/check_shell_contract.py` into `scripts/preflight.sh`.
4. Add `Tests/Architecture/test_shell_contract.py` to cross-verify generated values against live Python imports and WCAG contrast floors.
5. Verify with targeted pytest, ruff, and `./scripts/preflight.sh`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Added stdlib-only `scripts/check_shell_contract.py` parsing routes, shortcuts, aliases, global & Logs bindings, `LEVEL_FILTERS`, protocol versions, `agentic_terminal` theme palette, and all `$ds-*` tokens from `_variables.tcss` without importing `tldw_chatbook` or Textual.
- Generated `Tests/fixtures/protocol/shell_contract.json` and wired `scripts/check_shell_contract.py` into `scripts/preflight.sh`.
- Added `Tests/Architecture/test_shell_contract.py` covering byte-for-byte reproducibility, live runtime cross-verification against `shell_destinations`, `LogsWindow`, `logs_service`, and protocol constants, WCAG AA/3:1 contrast assertions, and a tampered-file negative control.
<!-- SECTION:NOTES:END -->
