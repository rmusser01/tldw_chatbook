---
id: TASK-42653
title: "Fork children inherit the app's termination handler, so terminate() may not end Chunking's regex child"
status: Done
assignee:
- '@claude'
created_date: 2026-11-28 17:29
updated_date: '2026-11-30 21:50'
labels:
- follow-up
- shutdown
- chunking
priority: medium
references:
- tldw_chatbook/Utils/app_shutdown.py
- tldw_chatbook/Chunking/engine/strategies/ebook_chapters.py
- Tests/real_profile_guard.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while fixing TASK-42651 (round 29, 2026-11-28), which showed that a fork child inherits the parent's Python-level SIGTERM handler. That task gives the test guard's fork children the default SIGTERM back, and blocks the signals across fork.

The app has the same shape:
- `Utils/app_shutdown.py::install_termination_handlers` installs `_handle_termination_signal` for SIGTERM and SIGINT at startup (`app_entry.py`). It is a graceful shutdown on the first signal: it arms a grace timer, reads configuration and starts the app's shutdown.
- `Chunking/engine/strategies/ebook_chapters.py::_run_finditer_process` forks a child (`mp.get_context("fork")`) to run a regex with a deadline. On timeout it calls `terminate()`, then `join(1)`, then raises.

So the regex child inherits the app's handler. The regex engine checks for signals while it matches, so the handler runs promptly in the child. But fork copied the parent's shutdown state with the app and its loop registered, so the handler's graceful path queues an exit on the copied loop and returns, instead of raising `SystemExit` as it does when no app is registered. (So `terminate()` fails to end the child only while an app is registered: a child forked before `register_running_app`, during startup, raises `SystemExit` and exits with 143. The lock risk below applies either way.) It:
- counts the signal;
- arms the child's own exit watchdog (the backstop, then `[general] shutdown_grace_seconds`);
- reads configuration;
- queues `_request_app_exit` on the copied loop with `call_soon_threadsafe` (nothing runs that loop in the child, and the call writes a wake byte into the self-pipe it shares with the parent);
- logs, and returns.

So `terminate()` does not end the child. It keeps running the regex past `join(1)` until its watchdog fires, or until a second SIGTERM (multiprocessing sends daemon children one at exit) takes the handler's hard-exit path. A stdlib-only model of this (a handler that returns, then `re.match(r"(a+)+$", "a"*40 + "b")`) stayed alive after `terminate()` and `join(1)`; one that raises `SystemExit` ended at once with 143. Taking locks in the fork of a multi-threaded app is a further, untested risk: a lock another thread held at fork never releases in the child. Not reproduced in the app itself yet.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A reproduction (or a measured absence) shows whether a terminated `ebook_chapters` regex child outlives its `join(1)` with the app's handler installed
- [x] #2 If it can, fork children of the app get the default SIGTERM and SIGINT disposition, and the owning process keeps its graceful handler
- [x] #3 A test pins that a fork child of a process with the app's handlers ends by SIGTERM promptly
<!-- AC:END -->

## Implementation Plan

1. Reproduce under the fork rules (fork cap in the probe, first run under `ulimit -u <current+60>`): install the app's handlers, register an app on a running loop, run `_run_finditer_process` on a catastrophic regex, and check whether the child outlives `join(1)`.
2. If it does: `os.register_at_fork` hooks in `Utils/app_shutdown.py` give a fork child SIG_DFL for SIGTERM/SIGINT when the inherited handler is the app's, with the signals blocked from just before the fork to that reset (TASK-42651's shape); the parent keeps its handler.
3. A test in `Tests/App/test_app_shutdown.py` pins it through the real regex child; lane that file.

## Implementation Notes

Round 30 (ci stream). Reproduced, fixed and pinned.

**AC#1, reproduction** (`probe_42653.py` in the round's scratch dir; `os.fork` capped at 3 per lineage, run first under `ulimit -u` current+60, every child reaped). On dev a1e85a8fc9 with the app's handlers installed and an app registered on a running loop, `_run_finditer_process(r"(a+)+$", "a"*40 + "b", 0, 0.5)` raised after 1.51 s (0.5 + `join(1)` waiting out the whole second), and the child was still alive after the raise and 8 s later; it ended only by the probe's SIGKILL (exit code -9). With no app registered the same call raised after 0.51 s and no child was left: the handler's `SystemExit` path ends it.

**AC#2, fix.** `tldw_chatbook/Utils/app_shutdown.py` registers at-fork hooks at import. Before a fork they block SIGTERM/SIGINT where the app's handler is installed (only signals not already blocked); in the child they reset those signals to SIG_DFL and unblock, so a signal that lands during the fork is delivered by the default; in the parent they unblock. Nothing changes for a process without the app's handler. With the fix the probe raised after 0.51 s and no child was left; the parent's handler was still `_handle_termination_signal`. `Tests/Architecture/test_module_size_ratchet.py` row 554 -> 596 (the change's own lines).

**AC#3, test.** `test_a_fork_child_of_the_app_ends_by_sigterm_and_the_app_keeps_its_handler`: the real `_run_finditer_process` under installed handlers and a registered app, with the fork context's `Process` recorded; it asserts the child's exit code is `-SIGTERM` after the raise and that the parent still has the app's handler for both signals. Red with the fix reverted: `assert None == -<Signals.SIGTERM: 15>` (the child alive, killed by the test's cleanup). Green with it; the whole file 32 passed twice at `-n 2`, and with the size ratchet file 247 passed serially. `Tests/Chunking` gives 304 failed / 545 passed on both this branch and plain dev a1e85a8fc9 (`-n 2`): dev's own reds, untouched here.

**Lane.** `Tests/App/test_app_shutdown.py` was on no PR lane; it runs in `architecture-guards` after the real-profile guard file and before the bootstrap block (its one `bootstrap_profile` node mounts `TldwCli` mid-file): 32 passed in 14.8 s serially with the step's flags at load 18-24. Pin: `ARCHITECTURE_GUARD_TARGETS`.

**Review round 1 (2026-11-30).**
- The test now also asserts that after the raise the forking thread has neither SIGTERM nor SIGINT blocked (`signal.pthread_sigmask(signal.SIG_BLOCK, [])`).
- **Mutation:** with `after_in_parent` replaced by a no-op, the test fails (`{SIGINT, SIGTERM} & {SIGINT, SIGTERM}`); restored, it passes. Both runs went under `ulimit -u` (current + 60) and forked once.
- The reviewer's probe showed the fix also works when the fork comes from a worker thread (child exit code -15). The committed test covers the main thread.

