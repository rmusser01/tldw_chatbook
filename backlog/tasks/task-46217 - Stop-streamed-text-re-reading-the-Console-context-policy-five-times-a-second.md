---
id: TASK-46217
title: Stop streamed text re-reading the Console context policy five times a second
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-12 06:22'
labels:
  - console
  - performance
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
While a reply streams, every chunk moves the store's display token. The Console's context reader (context policy and effective memory, shown in the settings summary, the context forecast and the transcript's memory banner) counts that token as part of the chat's owner, so each chunk makes it stale: it hands back the no-memory fallback, re-reads on a worker and publishes the result, and each publication forces the rail and controls projection. The owner decision of 2026-10-09 (TASK-33620.15.1) limits that projection to about one a second when nothing it shows has moved; streamed text defeats it.

Measured on 2026-12-11 (dev 2ea33145bc, Windows, real app on screen, 400 words streamed in 20.4 s): 5.3 re-reads, 4.3 publications and 4.3 projections a second; the value read did not change once in about 4,900 re-reads across 12 launches; about 0.5 of the UI thread's 3.5 CPU-seconds per reply. A streamed chunk can change what the reader reads only when a message inside a memory's covered prefix is being regenerated. The owner chose this fix (option A of the run-poll study) on 2026-12-11.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 While a reply streams and only its text changes, the context reader re-reads about once a second and causes no rail and controls projection of its own
- [x] #2 While a re-read for a display-only change is pending, the reader keeps showing the value it last read for the same chat instead of the no-memory fallback
- [x] #3 A change to the chat's owner facts (a message appended, edited, completed, stopped, failed or deleted; settings, context epoch, summary, session or workspace) still gets the fallback and an immediate re-read
- [x] #4 A change that only the display token saw is never skipped: it is re-read at once unless the run poll is ticking with live work for the chat on screen; then it is re-read when the reader's one-second age limit is next due, and the tick that waited cannot be the poll's last
- [x] #5 The explicit Chat settings read keeps its exact owner fence, display token included
- [x] #6 Tests cover criteria 1 to 5; those for behaviour that changes fail without the change, and those for behaviour that must stay the same pass both ways
- [x] #7 CPU and wall-clock time per action are measured on screen before and after, with alternated arms and machine load recorded
- [x] #8 A read the display token moved under never replaces a held value it disagrees with: the held value is withdrawn and the next call re-reads; one with no held value to compare is re-read at the next call; a re-read that fails after the token moved leaves no value
- [x] #9 A value the reader withdraws is announced to the screen like one it stores, so no surface keeps showing it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. In `ConsoleContextReadSnapshot` (`UI/Console_Modules/console_spend_projection.py`), split the store's display token out of the memo's key: the memo is valid for the chat's owner facts, and remembers the display token its value was read at. The key names the messages on the chat's path instead, because ten store functions change the path with no payload change (a rolled-back append is one); those stay a changed owner. `_key` (the explicit settings fence) keeps the token.
2. `inputs()` serves the memo for the same owner. A moved display token asks for a re-read at once unless the run poll is ticking with live work for the screen's own controller and the chat on screen; then the poll's next ticks re-read it when it is due. The call that waits asks the poll (the starter the poll's other askers use), so its tick is not the last. A read pending for an earlier token does not suppress an at-once read for a later one.
3. `_warm` re-reads when the token moved or the memo is due. A read the token moved under is kept only if it agrees with the value held; one that disagrees withdraws the value, one with nothing held is due again at the next call, and a read that fails after the token moved leaves no value. `_refresh` publishes a changed owner or value, and a value withdrawn.
4. Tests in `Tests/Chat/test_console_context_presentation_reads.py` and `Tests/UI/test_console_settings_context_owner.py`; run the context-presentation, cadence and worker-census files. Two passes by a fresh reviewer.
5. Measure on screen with the probe from the run-poll study (alternated arms), then preflight and a draft PR to `dev`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**What changed.** One product file, `tldw_chatbook/UI/Console_Modules/console_spend_projection.py`, inside `ConsoleContextReadSnapshot`. The store's display token left the memo's key; the memo remembers the token its value was read at, and the key names the messages on the chat's path instead. `_key`, the explicit Chat settings fence, still includes the token.

**What a display-only change now does.** The value last read for the chat stays on screen. It is re-read at once unless the run poll is ticking with live work for the screen's own controller and the chat on screen; then it is re-read when the one-second age limit is next due (measured: 0.87 re-reads a second, down from 5.3). The call that leaves a change waiting asks the poll through `_start_console_transcript_sync_timer()`, so its tick cannot be the poll's last.

**A read that text streamed under** is kept only if it agrees with the value held. If it disagrees the value is withdrawn and the screen told; with nothing held it is shown and re-read at the next call; a re-read that fails after the token moved leaves no value. `_refresh` announces a withdrawn value, and a value restored by a read that queued behind the withdrawal.

**Decisions and trade-offs.**
- The reader asks the run poll (one more tick at most) instead of the stop path flushing a waiting change. That leaves the poll's code untouched but couples a display memo to the poll's stop decision, which ADR-231 asks to preserve. Put to the owner with the alternative (flush a waiting change from `settle_stopped_poll`); the owner chose to keep the ask on 2026-12-12.
- Stricter than before in one place (a read raced after an age expiry used to keep the held value) and looser in one (a raced first read is shown for one call interval before it is confirmed).
- The key walks the chat's path on every call: 7.9 microseconds at 64 messages, 150 at 1,000 (measured in isolation).
- Not fixed, same as before the change: a refresh cancelled before its first step, or a `schedule` that raises, leaves `pending_key` set until the key changes.

**Review.** Three passes by a fresh read-only reviewer. Fixed from them: the pending-read marker no longer saw the display token; an unbounded keep after a failed read; a transient read stored under a restored key; a withdrawn value not announced; a restored value not announced when its read was already queued.

**Verified (branch `perf/console-run-poll` on dev 87e7233194, Windows, 2026-12-12).**
- The two test files: 54 passed on the final code. On the unchanged product file 23 of the first 52 fail (the behaviour that changes) and 29 pass (the behaviour that must stay). The last two were added for the third review pass; both fail on the version before its fix and pass after.
- Seventeen affected test files (context presentation, cadence, projection reads, worker admission and census, compaction hold; 296 tests) on the final code: 289 passed, 7 failed. Five of the seven (`test_console_transcript_sync_gate.py` x2, `test_console_keystroke_work_census.py` x3) fail the same way on the unchanged file. The other two are in `test_console_compaction_hold_flow.py`: the hold card is sometimes not yet shown right after the hold. That happens at the same line with and without the change (5 of 32 runs with it, 2 of 16 without, a different case each time, on a machine 26-66% busy), did not reproduce in 12 instrumented repeats on the final code, and the card's sync does not use this reader's value. Three tests that failed once on an early version under heavier load (`test_context_snapshot_native_publication_owns_deferred_refresh[True]`, `test_unchanged_poll_ticks_skip_the_operation_but_once_a_second_in_a_run`, `test_a_finite_checked_reader_leaves_a_core_push_release_window`) pass on the final code in every later run (four each).
- `Tests/Architecture`: 57 failed, 1,551 passed with the change; the same 57 fail on the unchanged file (Windows path separators, recovery entry points and other files' ratchets).
- `ruff check tldw_chatbook --select F` clean and `Tests/lint/ruff_gate.py` exit 0 (ruff 0.16.6). `./scripts/preflight.sh`: all pass except Canvas Mermaid, which needs Python 3.12.11 (this machine has 3.12.10).
- On screen, real app, 400 words streamed over 20.4 s, old key restored by the probe on the same build, arms alternated in six launches (18 turns per arm), machine 26-66% busy with other work: UI-thread CPU per reply 4.28 to 4.03 CPU-s median without typing (12 turns each) and 6.88 to 5.62 with 40 keys typed (6 turns each); old minus new per launch +0.22, +0.85, +0.77, +0.35, -0.07, +0.26 CPU-s (lower in five of six, 7% over all turns; per-turn ranges overlap). Per second: re-reads 5.3 to 0.87, publications 3.8 to 0, rail and controls projections 3.8 to 0.88, poll ticks 5.0 both; none of about 320 re-reads changed the value. Streamed word to screen 0.36 s both; last line 1.11 and 1.05 s; key echo 34 and 32 ms; Enter to request 0.68 and 0.66 s. The first four launches ran on the version before the third review's fix, the last two on the final code, with the same counts.

**Not verified.** A quiet machine for the final code (a prototype measured 3.44 to 2.96 CPU-s on a quiet machine on 2026-12-11); the memory banner on screen during a streamed reply in a chat with a memory (tests drive it against the real store and controller); Linux and macOS; long chats on screen.

**Files.** `tldw_chatbook/UI/Console_Modules/console_spend_projection.py`, `Tests/Chat/test_console_context_presentation_reads.py`, `Tests/UI/test_console_settings_context_owner.py`. No User Guide page describes this reader, so none changed.
<!-- SECTION:NOTES:END -->
