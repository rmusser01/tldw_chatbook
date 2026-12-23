---
id: TASK-48440
title: Quit cleanly when the terminal window is closed
status: Done
assignee:
- '@claude'
created_date: 2026-12-23 20:05
updated_date: 2026-12-23 20:05
labels:
- lifecycle
- database
- bug
priority: medium
references:
- tldw_chatbook/Utils/app_shutdown.py
- tldw_chatbook/Utils/text_selection_crash_guard.py
- tldw_chatbook/cli.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Closing the terminal window, losing the SSH connection or killing the tmux session sends the app SIGHUP. Nothing handles it, so the process ends on the spot and no quit step runs: transactions are abandoned, the databases keep their last rows in the write-ahead logs, and a local model server started from the app keeps running and holds its port. SIGTERM takes the normal, bounded quit (TASK-19561); a closed terminal should too. ADR required: no. Reason: one more signal on an existing quit path; no contract, storage or dependency change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Closing the terminal runs the app's normal quit steps, within the same deadline as a termination signal
- [x] #2 A terminal that can no longer be written to neither blocks the quit nor turns it into a failure, also when nobody had read it for a while before it closed
- [x] #3 A hangup never cuts a quit short that is already under way, however often it is sent; a repeated termination request still does
- [x] #4 An app that was started to ignore the hangup (nohup) goes on ignoring it
- [x] #5 Child processes that rely on the terminal's hangup still end, and a forked child ends by it at once
- [x] #6 The app does not restart itself for a restore after its terminal is gone
- [x] #7 In the real app in tmux, killing the session leaves no process, no local model server and no rows in the write-ahead logs
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Measure what a closed terminal does today: how many signals, how long the process may live, what reads and writes return
2. Write failing tests: signal order, a quit under way, nohup, a forked child, the restart, and a real quit on a pseudo-terminal that is closed while nobody reads it
3. Send SIGHUP through the existing termination handler, without ever counting it as a repeated request
4. Let the terminal driver's output outlive its terminal
5. Skip the restart for a restore after a termination signal
6. Check the real app in tmux in a scratch profile, before and after
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
A hangup now takes the same bounded quit as SIGTERM.

- `Utils/app_shutdown.py`: SIGHUP goes through the existing handler. A closing window sends it twice when a shell sits in between (from the shell and from the kernel), so a hangup never counts as the repeated request that ends the process at once. While a deadline is running, the app is already quitting and a hangup does nothing. It stays ignored if it was ignored at the start (`nohup`). The fork hooks of TASK-42653 cover it too.
- `Utils/text_selection_crash_guard.py`: Textual 8.2.8's output thread ends at its first failed write, and the app then blocks for good as soon as its queue of 30 is full. After a dropped connection it is full already, so the quit never reached `on_unmount`. The POSIX driver now writes through `_TerminalOutput`, which moves the descriptor to `os.devnull` at the first EIO. A driver chosen with `TEXTUAL_DRIVER` (web mode) is left alone.
- `cli.py`: a quit that was to restart the app for a restore no longer restarts it after a termination signal. This holds for SIGTERM and SIGINT too.
- `Docs/User_Guide/console.md`: what closing the terminal does.

Checked in the real app on macOS (tmux 3.6a, scratch profile, fake model server, load about 120), 2026-12-23, base dev e476f17315:

| Terminal closed by | App ended after | Local model server | Write-ahead logs with rows |
|---|---|---|---|
| tmux `kill-session`, before this change | 0.3 s, no quit steps | kept running | 4 before, 4 after (2.8 MB) |
| tmux `kill-session` | 25 s | ended | 5 before, 0 after |
| closing it after nobody had read it for 5 s | 16 s | ended | 5 before, 0 after |
| closing it 0.3 s after Ctrl+Q | 25 s | ended | 6 before, 0 after |
| closing it while the app was still starting | 91 s and 95 s; the start itself took 94 s | not started | 5 before, 0 after |
| tmux `kill-session` of `--serve` with one open session | 13 s | not started | 4 before, 0 after |

tmux sets no deadline of its own: a program was still running 40 s after its session was killed, so the 120 s grace period fits. The times are those of an overloaded machine, where 0.2 s of processor work took 5 s.

Seven deliberately wrong versions each fail a test: a hangup counted as a repeated request, a quit under way cut short, `nohup` overruled, the forked child keeping the handler, the driver writing straight to the terminal, a failed write only swallowed, and the restart not skipped.

Limits:
- A hangup can't ask about unsaved edits as Ctrl+Q does, so they are lost, as with SIGTERM.
- The recovery-only screen (`Backup_Recovery/launcher.py`) installs no termination handler and still ends at once.
- Not checked: Linux, Terminal.app and iTerm2.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
