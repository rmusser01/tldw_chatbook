---
id: TASK-48351
title: Generate ADR-385 Rule 7 shell contract for routes, keybindings, and theme tokens
status: Done
assignee:
  - '@antigravity'
created_date: '2026-12-23 14:25'
updated_date: '2026-12-23 15:25'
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
  - Tests/fixtures/protocol/README.md
  - Tests/Architecture/test_shell_contract.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR-385 Rule 7 ("Generated, not copied") requires that route ids, key bindings, and `$ds-*` theme tokens needed by the Rust ratatui shell be generated from their authoritative Python and TCSS sources into one deterministic file that the Rust crate reads, rather than duplicated by hand.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `scripts/check_shell_contract.py` is stdlib-only and generates/verifies `Tests/fixtures/protocol/shell_contract.json` from `shell_destinations.py`, `app.py`, `app_command_providers.py`, `UI/Logs_Window.py`, `Utils/logs_service.py`, `Canvas/control_protocol.py`, `Logs/protocol.py`, `css/core/_variables.tcss`, and `css/Themes/themes.py` (mirroring Textual's CIE-Lab/blend/WCAG math for derived theme colors so the checker stays install-free, with bit-for-bit runtime parity pinned in pytest)
- [x] #2 `Tests/fixtures/protocol/shell_contract.json` contains protocol versions, ordered shell destinations + shortcuts + resolved route aliases, global and Logs keybindings + footer hints + level filters, and all `$ds-*` tokens with exact runtime-matched WCAG-verified semantic colors for the default `agentic_terminal` theme
- [x] #3 `./scripts/preflight.sh` and `.github/workflows/derived-artifacts.yml` run `scripts/check_shell_contract.py`, and `Tests/Architecture/test_shell_contract.py` (wired into `architecture-guards`) pins byte-for-byte reproducibility, live runtime parity with Textual and Python symbols, contrast floors, and drift detection
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
```text
ADR required: no
ADR path: N/A (direct implementation of accepted ADR-385 Rule 7)
Reason: Generates the canonical route/keybinding/theme-token JSON from existing Python and TCSS sources and guards it against drift.
```

1. Add stdlib-only generator/verifier `scripts/check_shell_contract.py` (`--write` to regenerate, default mode to verify byte-for-byte).
2. Generate `Tests/fixtures/protocol/shell_contract.json` and document conventions in `Tests/fixtures/protocol/README.md`.
3. Wire `scripts/check_shell_contract.py` into `scripts/preflight.sh`, `.github/workflows/derived-artifacts.yml`, and `Tests/CI/test_derived_artifacts_workflow.py::CHECKERS`.
4. Add `Tests/Architecture/test_shell_contract.py` (wired into `architecture-guards`) to cross-verify generated values against live Python imports and Textual's runtime `ColorSystem` + WCAG contrast floors.
5. Verify with targeted pytest, ruff, and `./scripts/preflight.sh`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Added stdlib-only `scripts/check_shell_contract.py` parsing routes, shortcuts, aliases, global & Logs bindings, `LEVEL_FILTERS`, protocol versions, `agentic_terminal` theme palette, and all 291 `$ds-*` tokens from `_variables.tcss` without importing `tldw_chatbook` or Textual.
- Trade-off: to remain stdlib-only inside the install-free `preflight` CI job, `scripts/check_shell_contract.py` mirrors Textual 8.x's CIE-Lab `lighten`, `int()`-truncating `blend`, `0.66` contrast-text tint, and `themes.py::ensure_readable_text_hues` math. `Tests/Architecture/test_shell_contract.py` builds the real `ensure_readable_text_hues(copy.deepcopy(agentic_terminal_theme)).to_color_system().generate()` at test time and asserts every `palette` and `semantic_colors` value matches bit-for-bit.
- Scope note: `shell_contract.json` ships the default `agentic_terminal` palette for build-time / startup rendering; user-selected themes at runtime will be sent over the ADR-385 Rule 4 control channel when theme switching is wired.
- Addressed Fable review round 1 on PR #4361 (C1, I1-I3, M1-M7): fixed Textual color math & boundary seed and added live runtime color parity test; wired `check_shell_contract.py` into `derived-artifacts.yml` + `CHECKERS` and `test_shell_contract.py` into `architecture-guards`; failed loudly on non-`Binding` items and unresolved `$var` references; added positional `priority`, full `TldwCli.BINDINGS` & `LogsWindow.BINDINGS` parity, `purpose`/`tooltip`/`navigation_priority`, `focus_fg`-on-`focus_bg` & `text_muted` AA contrast checks, uppercase hex normalization, `SOURCE_PATHS` deduplication, and `Tests/fixtures/protocol/README.md`.
- Verification (branch `arch/shell-contract-export`, 2026-12-23):
  - `python scripts/check_shell_contract.py --write` + `python scripts/check_shell_contract.py`: 17 destinations, 44 route aliases, 291 `$ds-*` tokens verified.
  - `ruff check --select F,E9`: passed.
  - `pytest -q Tests/Architecture/test_shell_contract.py Tests/CI/test_derived_artifacts_workflow.py`: 69 passed.
  - `./scripts/preflight.sh` (`.venv` Python + mypy ratchet): exit 0.
<!-- SECTION:NOTES:END -->
