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
- [x] #8 The SIGCONT that Linux sends along with the hangup does not keep the process alive or cut its quit short
- [x] #9 With another profile open inside Chatbook, closing the terminal ends both by their normal quit, whether or not a shell sits in between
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

- `Utils/app_shutdown.py`: SIGHUP goes through the existing handler. A closing window can send two (its shell's and the kernel's), so a hangup never counts as the repeated request that ends the process at once. While a deadline is running, the app is already quitting and a hangup does nothing. It stays ignored if it was ignored at the start (`nohup`). The fork hooks of TASK-42653 cover it too.
- Same file: the kernel gives the hangup only to the program that owns the terminal, and its process group gets it when that program exits. A shell passes it on at once; an app that was started directly (`ssh -t host tldw-cli`) has to do that itself. It didn't, so with another profile open (`open_recovery_profile`) its quit waited for an app that had not been told, up to the deadline.
- `Utils/text_selection_crash_guard.py`: Textual 8.2.8's output thread ends at its first failed write, and the app then blocks for good as soon as its queue of 30 is full. After a dropped connection it is full already, so the quit never reached `on_unmount`. The POSIX driver now writes through `_TerminalOutput`, which moves the descriptor to `os.devnull` at the first EIO. A driver chosen with `TEXTUAL_DRIVER` (web mode) is left alone.
- Same file: the Linux kernel sends a SIGCONT along with its SIGHUP, and Textual answers it by starting its output and input threads again. In a quit, the new input thread kept the process alive until the deadline, or the failed start cut the wait for the last threads short. The driver no longer starts again once a quit was requested, unless SIGTSTP had stopped the app: its quit needs a new output thread.
- `cli.py`: a quit that was to restart the app for a restore no longer restarts it after a termination signal. This holds for SIGTERM and SIGINT too.
- `Docs/User_Guide/console.md`: what closing the terminal does.
- `backlog/docs/backup-recovery-owner-inventory.md`: rows for the terminal write and the opening of `os.devnull`. Neither writes user data.

Checked in the real app on macOS (tmux 3.6a, scratch profile, fake model server, load about 120), 2026-12-23, on dev acb876154a. The second row and the app that owns its terminal were repeated with the final code on the branch's own base, dev e476f17315, with the same result after 28 s and 24 s:

| Terminal closed by | App ended after | Local model server | Write-ahead logs with rows |
|---|---|---|---|
| tmux `kill-session`, before this change | 0.3 s, no quit steps | kept running | 4 before, 4 after (2.8 MB) |
| tmux `kill-session` | 14 s | ended | 5 before, 0 after |
| closing it after nobody had read it for 5 s | 13 s | ended | 4 before, 0 after |
| closing it 0.3 s after Ctrl+Q | 16 s | ended | 5 before, 0 after |
| tmux `kill-session`, then SIGCONT ten times a second until the end (the Linux kernel sends one with its SIGHUP) | 16 s | ended | 4 before, 0 after |
| the same without the SIGCONT rule | cut off at the deadline | kept running | 6 before, 4 after |
| closing it while another profile is open in the app, below a shell | 12 s | ended | 5 before, 0 after |
| the same with an app that owns the terminal itself | 37 s | ended | 4 before, 0 after |
| the same without passing the hangup on | cut off at the deadline | kept running | 4 before, 4 after |
| closing it 60 s into a start of about 3 minutes | 27 s | not started | 0 after |
| tmux `kill-session` of `--serve` with one open session | 13 s | not started | 4 before, 0 after |

tmux sets no deadline of its own: a program was still running 40 s after its session was killed, so the 120 s grace period fits. The times are those of an overloaded machine, where 0.2 s of processor work took 5 s. Closed 15 s into a start, before the handlers are installed, the app still ends at once; it has opened nothing by then.

Thirteen deliberately wrong versions each fail a test: a hangup counted as a repeated request, a quit under way cut short, `nohup` overruled, the forked child keeping the handler, the driver writing straight to the terminal, a failed write only swallowed, the restart for a restore not skipped, three wrong rules for SIGCONT, and a hangup passed on by nobody, by every app or before the deadline is set (the app gets a copy itself and would never stop).

Limits:
- A hangup skips what Ctrl+Q does before it quits, as SIGTERM does: the questions about unsaved edits (they are lost) and the encryption of a secret typed into an encrypted config by hand (the next Ctrl+Q does that).
- An app whose main thread is stuck in native code no longer ends when its window is closed, because Python can't run a signal handler there. SIGTERM has had the same limit since TASK-19561.
- When another profile's app ends during the quit, the terminal driver starts once more. Its threads are stopped because Textual's own shutdown comes later; no test holds that order, only the live runs with a second profile do.
- The recovery-only screen (`Backup_Recovery/launcher.py`) installs no termination handler and still ends at once.
- The app was not run on Linux, in Terminal.app or in iTerm2. What the Linux kernel does was checked with a shell script in a container (7.0.14): SIGHUP and SIGCONT arrive together, to a program that owns the terminal and to one below a shell, and writes then fail with EIO. The test sends that SIGCONT on macOS.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
