---
id: TASK-51248
title: Implement ADR-385 Gate 3 quiet start and pre-show terminal handoff
status: Done
assignee:
  - '@antigravity'
created_date: '2026-12-28 16:05'
updated_date: '2026-12-28 16:10'
labels:
  - architecture
  - ratatui
  - handoff
  - startup
dependencies:
  - TASK-51218
priority: high
references:
  - backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
  - tldw_chatbook/Utils/shell_quiet_start.py
  - tldw_chatbook/Utils/startup_logging.py
  - tldw_chatbook/Utils/terminal_utils.py
  - tldw_chatbook/Backup_Recovery/launcher.py
  - tldw_chatbook/Backup_Recovery/recovery_restart.py
  - Tests/Architecture/test_shell_quiet_start.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implements ADR-385 Rule 2 and Rule 6 Gate 3 for the Python host under a parent ratatui shell: quiet startup (`CHATBOOK_SHELL_START_LOG` owner-only redirection + `HeldConsoleStream` buffering direct `sys.__stdout__` writes while hidden), shell-probed `textual_image` capability seeding (`CHATBOOK_SHELL_TERM_*`, Q8) so `warm_up_image_protocol()` never queries the terminal while hidden, cross-platform import-time parent-shell watching (`CHATBOOK_SHELL_PID`) with terminal-first restore and bounded exit, and pre-show terminal handoff seams for `startup_unlock`, `minimal_recovery`, and `recovery_restart`. Outside shell mode every path is a zero-import no-op.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `Utils/shell_quiet_start.py` (rank 0, stdlib-only) redirects `sys.stdout`/`sys.stderr` to `CHATBOOK_SHELL_START_LOG` with owner-only `0o600` permissions on POSIX, wraps `sys.__stdout__` in `HeldConsoleStream` while `CHATBOOK_SHELL_START_HIDDEN=1`, and runs as a zero-import no-op outside shell mode
- [x] #2 `Utils/terminal_utils.py::warm_up_image_protocol()` seeds `textual_image._terminal` from `CHATBOOK_SHELL_TERM_*` before importing `textual_image.widget`, and skips terminal-querying imports when hidden and unseeded so no escape query ever reaches the shell's terminal
- [x] #3 Import-time parent shell watchdog (`CHATBOOK_SHELL_PID`) detects parent exit on POSIX and Windows before the app mounts, restores terminal modes safely, interrupts the main thread for bounded shutdown, and enforces `EXIT_SHELL_LOST` (75) after `CHATBOOK_SHELL_LOSS_EXIT_S` unless handed off via `handoff_shell_watch_to_app()`
- [x] #4 `Backup_Recovery/launcher.py` (`startup_unlock` interactive prompts and `minimal_recovery`) borrows and returns the terminal via `request_pre_show_terminal()` under shell mode without exposing credentials to the shell, and skips terminal handoff on unencrypted startup
- [x] #5 `Backup_Recovery/recovery_restart.py::restart()` delegates to a registered shell relaunch handler (exiting with `EXIT_RECOVERY_RESTART_REQUESTED` = 76) when shell-managed so the parent shell keeps process ownership, and scrubs `CHATBOOK_CANVAS_CONTROL_*` / `CHATBOOK_SHELL_*` from fallback environments
- [x] #6 Unit and subprocess tests verify all Gate 3 contracts, zero boot-budget / layer-direction regressions, and preflight passes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
```text
ADR required: no
ADR path: backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md (existing ADR)
Reason: Direct implementation of accepted ADR-385 Rule 2 and Rule 6 Gate 3 (quiet start, Q8 terminal image capability seeding, import-time parent shell watch, and pre-show unlock/recovery terminal handoff).
```

1. Create `tldw_chatbook/Utils/shell_quiet_start.py` (rank 0, stdlib-only).
2. Wire lazy opt-in activation into `tldw_chatbook/Utils/startup_logging.py::quiet_startup_stderr()`.
3. Wire shell-probed image capability seeding and hidden-unseeded skip into `tldw_chatbook/Utils/terminal_utils.py::warm_up_image_protocol()`.
4. Wrap interactive `startup_unlock` prompts and `minimal_recovery` in `tldw_chatbook/Backup_Recovery/launcher.py` with `request_pre_show_terminal()`, and wire shell-managed relaunch handoff into `tldw_chatbook/Backup_Recovery/recovery_restart.py`.
5. Add comprehensive unit and subprocess tests in `Tests/Architecture/test_shell_quiet_start.py` and verify layer direction, boot-budget census, ruff, and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Added `tldw_chatbook/Utils/shell_quiet_start.py` (rank-0 stdlib-only kernel): owner-only `0o600` `CHATBOOK_SHELL_START_LOG` stream redirection, bounded `HeldConsoleStream` proxy on `sys.__stdout__`, shell-probed `textual_image` capability seeding (`CHATBOOK_SHELL_TERM_*`), cross-platform POSIX/Windows import-time parent shell watchdog (`CHATBOOK_SHELL_PID` -> `restore_terminal_modes_safely()` -> `interrupt_main()` -> bounded `EXIT_SHELL_LOST=75`), `request_pre_show_terminal()` lease seam, and `dispatch_shell_recovery_restart()` (`EXIT_RECOVERY_RESTART_REQUESTED=76`).
- Wired zero-import-outside-shell-mode activation in `tldw_chatbook/Utils/startup_logging.py::quiet_startup_stderr()`.
- Wired shell capability seeding and hidden-unseeded query suppression in `tldw_chatbook/Utils/terminal_utils.py::warm_up_image_protocol()`.
- Wrapped interactive `startup_unlock` prompts and `minimal_recovery` in `tldw_chatbook/Backup_Recovery/launcher.py` with `request_pre_show_terminal()`, and wired shell relaunch delegation + env scrubbing into `tldw_chatbook/Backup_Recovery/recovery_restart.py`.
- Regenerated `Docs/security/production-diagnostic-inventory.json`.
- Verified: `ruff`, `307/307` tests (`test_shell_quiet_start.py`, `test_host_hidden_and_crash_gates.py`, `test_layer_direction.py`, `test_recovery_entrypoints.py`, `test_module_size_ratchet.py`), `Tests/lint/mypy_gate.py`, and `./scripts/preflight.sh` checks.
<!-- SECTION:NOTES:END -->
