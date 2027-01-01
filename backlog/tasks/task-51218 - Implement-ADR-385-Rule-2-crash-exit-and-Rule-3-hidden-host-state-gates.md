---
id: TASK-51218
title: Implement ADR-385 Rule 2 crash exit and Rule 3 hidden host state gates
status: Done
assignee:
  - '@antigravity'
created_date: '2026-12-28 13:45'
updated_date: '2026-12-28 13:45'
labels:
  - architecture
  - ratatui
  - lifecycle
  - console
dependencies:
  - TASK-47241
priority: high
references:
  - backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
  - tldw_chatbook/app_entry.py
  - tldw_chatbook/app_host_presentation.py
  - tldw_chatbook/app_services.py
  - tldw_chatbook/app_lifecycle.py
  - tldw_chatbook/Backup_Recovery/launcher.py
  - tldw_chatbook/Chat/console_runtime.py
  - tldw_chatbook/Chat/console_interrupt_rounds.py
  - tldw_chatbook/Widgets/Console/console_background_effect.py
  - Tests/Architecture/test_host_hidden_and_crash_gates.py
  - Tests/UI/test_hidden_routes_no_spin.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implements the host side of two ADR-385 rules. Rule 6 lists five gates before the ratatui shell may be offered; only the hidden state below (item 2) is one of them, and the crash exit is a requirement of Rule 2 itself. The other gates are not part of this task.
1. **ADR-385 Rule 2 (UI crash exit & plain traceback):** Entry points (`_run_module_main` and `main_cli_runner` in `app_entry.py`) must exit with a non-zero code after a UI crash (including when Textual catches a fatal error internally and sets `app.return_code`), and fatal crash logs must write a plain local-free traceback so secrets or messages in frame locals are never persisted to disk.
2. **ADR-385 Rule 3 ("Hidden is not on screen"):** Expose `presentation_hidden` state on `TldwCli` (`LifecycleMixin`) so while Textual presentation is hidden behind an external shell, receipts are not acknowledged as rendered, local ADR-336 decision clocks pause immediately, and notices raised via `notify()` queue without expiring unseen until the host becomes visible again.

**Not in this task:** the code that hides and shows the host. ADR-385 Rule 6 keeps the existing entry points free of shell and handoff code until the shell is opt-in, and neither the shell nor the handoff exists yet. So nothing in the application calls `set_presentation_hidden()` today, `presentation_hidden` is always False, and a user notices no change from item 2. Whoever builds the handoff must call it on both transitions; only the tests do so now.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `app_entry._run_module_main` and `app_entry.main_cli_runner` return/exit non-zero whenever `app.run()` raises an unhandled exception, `app.return_code` is non-zero, or `LifecycleMixin._handle_exception` recorded a fatal UI crash, while preserving clean exit (`0`/`None`) and `RecoveryRestart` return values
- [x] #2 Fatal crash logging in `app_entry.py` and by the app's host mixin (`app_host_presentation.py`) writes a plain traceback with zero frame local variables or exception message text
- [x] #3 `LifecycleMixin`, through its base `HostPresentationMixin`, exposes `presentation_hidden`, `set_presentation_hidden(bool)`, `pending_hidden_notices`, hidden-notice listeners, and a `notify()` override that queues notices while hidden (without starting toast timers) and flushes them in FIFO order on resume
- [x] #4 `ConsoleRuntime.acknowledge_rendered_terminal_receipts` and `acknowledge_console_transcript` skip acknowledging receipts (and preserve sync markers) while `app.presentation_hidden` is True
- [x] #5 `ConsoleInterruptRounds.refresh_decision_clocks` pauses local Textual ADR-336 decision clocks while `app.presentation_hidden` is True without disrupting independent remote `_decision_views`, and `set_presentation_hidden` refreshes clocks immediately on both transitions
- [x] #6 Unit and UI tests verify all Rule 2/3 invariants and non-spinning behavior under `batch_update()` + `presentation_hidden=True`
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
```text
ADR required: no
ADR path: N/A (direct implementation of accepted ADR-385 Rules 2, 3, and 6)
Reason: Implements the host-side crash exit / local-free traceback contract and the `presentation_hidden` state with its three named owners (receipts, decision clocks, notices).
```

1. Add `_resolve_app_exit_code` and `_format_plain_crash_traceback` to `tldw_chatbook/app_entry.py` and wire both `_run_module_main` and `main_cli_runner` to exit/return non-zero on crash and avoid loguru's local-dumping `.exception()`.
2. Add `presentation_hidden`, `set_presentation_hidden`, `pending_hidden_notices`, hidden-notice listeners, `notify()` override, and fatal crash marker + plain traceback logging to `LifecycleMixin` in `tldw_chatbook/app_lifecycle.py`.
3. Gate `ConsoleRuntime.acknowledge_rendered_terminal_receipts`, `acknowledge_console_transcript`, and `ConsoleInterruptRounds.refresh_decision_clocks` on `app.presentation_hidden`.
4. Add unit tests (`Tests/Architecture/test_host_hidden_and_crash_gates.py`) and UI held-updates spin test (`Tests/UI/test_hidden_routes_no_spin.py`).
5. Run targeted tests, architecture census guards, ruff, and `./scripts/preflight.sh`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Where the code is now** (the review rounds below moved some of it):

- `tldw_chatbook/app_services.py`: `resolve_app_exit_code`, `format_plain_traceback_without_locals`, `close_after_fatal_error` (the exit after a crash, one copy for the app and the recovery host) and `read_presentation_hidden`.
- `tldw_chatbook/app_host_presentation.py`: `HostPresentationMixin` with the hidden state, the kept notices, `set_presentation_hidden` and the crash marker. `LifecycleMixin` in `app_lifecycle.py` inherits it.
- `tldw_chatbook/app_entry.py` and `tldw_chatbook/Backup_Recovery/launcher.py`: the entry points that exit non-zero.

- Implemented Rule 2 crash exit propagation in `tldw_chatbook/app_entry.py`, with the plain traceback that prints no local variables.
- Implemented Rule 3 `presentation_hidden` state and notice retention/flush (`HostPresentationMixin`), receipt gating in `Chat/console_runtime.py` + `Widgets/Console/console_background_effect.py`, and local decision-clock gating in `Chat/console_interrupt_rounds.py` (with zero new `getattr(app, ...)` lookup census entries and zero boot residency impact).
- When the host is shown again and a kept receipt cannot be acknowledged (a refused or failed write, or a Console view that was attached again), the transcript's two sync markers are cleared, so the next poll reads the receipts again.
- Regenerated `Docs/security/production-diagnostic-inventory.json` after `--statements` review (`app_entry.py` 44→44, `app_lifecycle.py` 64→65; new error logs emit only exception class name and plain frame-local-free traceback, no user content/secrets).
- Added `Tests/Architecture/test_host_hidden_and_crash_gates.py` and `Tests/UI/test_hidden_routes_no_spin.py`.
- Verification: `ruff check --select F,E9` passed; targeted pytest (`test_host_hidden_and_crash_gates.py`, `test_hidden_routes_no_spin.py`, `test_app_extracted_patch_targets.py`, `test_console_bounded_section.py`, `test_ui_ready_module_census.py`) all passed; `./scripts/preflight.sh` exited 0 (including diagnostic inventory and mypy ratchet).
- Fable code review round 1 addressed (C1, C2, I1–I7, M1–M6): added typed `presentation_hidden` Protocol + `read_presentation_hidden` (`is True` check) in `app_services.py`; switched `_refresh_console_hidden_state` to `read_console_runtime(self)` (C1); filtered `_decision_views` to pause local Textual views while keeping only `("remote", ...)` views answerable when hidden (C2); advanced transcript sync markers while hidden and reset once on show so the 0.2s poll never redraws hidden transcripts (I1); gated `_console_screen_is_displayed`, manual-read visits, and hidden-decision raise announcements (I2); added thread-safe notice lock, live-toast capture on hide, error-preserving overflow with omitted-count summary, and re-entrancy guard (I3–I4); propagated crash exit codes + local-free `_fatal_error` in `Backup_Recovery/launcher.py` and `LifecycleMixin._fatal_error` (I5–I6); deduplicated local-free traceback formatter with `TracebackException` chain + `ExceptionGroup` support and POSIX exit-code clamping; registered `Tests/UI/test_hidden_routes_no_spin.py` in `scripts/ui_pr_gate_census.txt` (`MINIMUM_FILES = 3491`).
- Carbon code review round 2 addressed (C1–C3, I1–I2, M1–M2) after rebasing onto `origin/dev` (`51c7766b23`): moved `resolve_app_exit_code` and `format_plain_traceback_without_locals` to `app_services.py` (rank 1, eliminating the `Backup_Recovery -> app_entry` upward import + `admit_startup()` trap; verified with subprocess `ForbidApp` test + `test_layer_direction.py`); extracted `HostPresentationMixin` into `tldw_chatbook/app_host_presentation.py` so `app_lifecycle.py` (2200 <= 2202), `console_runtime.py` (7215 <= 7222), and `session.py` (7066 <= 7069) all pass `test_module_size_ratchet.py`; gated real ADR-336 retained decision clocks (`rendered_decision_ids`, `_refresh_answerable_decision`, `_approval_view_is_detached`, `ConsoleRuntime.has_answerable_view`, `remote_rounds`, project-instruction pause/project, and show-time remounts); stashed `_hidden_deferred_receipts` for direct acknowledgement + sync/wake poke on show; intercepted in-flight `_on_notify` events while hidden; added `bool` guard on `time_left` and a `call_after_refresh` spin negative control. Verified 306/306 across unit/UI/layer/size-ratchet/recovery/boot-census (`1036/1042`) + `ruff` + `./scripts/preflight.sh` exit 0.
<!-- SECTION:NOTES:END -->
