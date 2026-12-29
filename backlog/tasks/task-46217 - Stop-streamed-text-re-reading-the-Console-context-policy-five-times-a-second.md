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
- [x] #5 Opening Chat settings keeps dev's rule that a repaint is not a new chat: its fence ignores the display token, and a read a repaint raced counts only for a Settings open that is still current
- [x] #6 Tests cover criteria 1 to 5; those for behaviour that changes fail without the change, and those for behaviour that must stay the same pass both ways
- [x] #7 CPU and wall-clock time per action are measured on screen before and after, with alternated arms and machine load recorded
- [x] #8 A read the display token moved under never replaces a held value it disagrees with: the held value is withdrawn and the next call re-reads; one with no held value to compare is refused and re-read at the next call; a re-read that fails after the token moved leaves no value
- [x] #9 A value the reader withdraws is announced to the screen like one it stores, so no surface keeps showing it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Redo on dev fa318394fb (2026-12-28; the first version, on dev 87e7233194, conflicted with dev's TASK-48907 rework of this reader).
1. In `ConsoleContextReadSnapshot` (`UI/Console_Modules/console_spend_projection.py`), split the store's display token out of the memo's key: the memo is valid for the chat's owner facts and remembers the display token its value was read at. The key names the messages on the chat's path instead, because ten store functions change the path with no payload change (a rolled-back append is one); those stay a changed owner. `_key`, and the Settings open's `chat_key` built from it, stay as on dev.
2. `inputs()` serves the memo for the same owner. A moved display token asks for a re-read at once unless the run poll is ticking with live work for the screen's own controller and the chat on screen; then the poll's next ticks re-read it when it is due. The call that waits asks the poll (the starter the poll's other askers use), so its tick is not the last. A read pending for an earlier token does not suppress an at-once read for a later one.
3. `_warm` re-reads when the token moved or the memo is due, and keeps dev's TASK-48907 rule for a read a repaint raced: a current Settings open keeps it, due again at once; a passive reader takes no new value from it. With nothing held it is refused (as on dev); one that disagrees with the value held withdraws that value; one that agrees keeps it, due again at the age limit. A read that fails after the token moved leaves no value. `_refresh` keeps dev's publish-once flag and also announces a value withdrawn, and a value restored after another read withdrew it.
4. Port the first version's tests to dev's two test files; drop the ones dev's rule contradicts. Run them on dev's reader (negative control), the affected Console files and `Tests/Architecture` against an unchanged copy of dev, ruff and preflight. A fresh reviewer.
5. Measure on screen with the run-poll study's probe (dev's key restored by the probe on the same build, arms alternated, launches gated on a quiet machine), then push to draft PR 4164.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Redo on current dev (2026-12-28).** The first version (2026-12-12, on dev 87e7233194, old head `fae26c62d2`) conflicted with dev's TASK-48907 rework of this reader (5ee1a6c928, 18e7d0f2c5, 5ff51b120f), which made opening Chat settings ignore repaints and made passive readers refuse a read a repaint raced. The owner chose to redo it on dev and to reword criterion #5 to dev's rule; the rewording was approved by the owner on 2026-12-28 (relayed by the session that started this one). Criterion #5 used to say the explicit Chat settings read keeps its exact owner fence, display token included; criterion #8's case with nothing held used to be "re-read at the next call" and is now "refused", as dev pins.

**What changed.** One product file, `tldw_chatbook/UI/Console_Modules/console_spend_projection.py`, inside `ConsoleContextReadSnapshot`. `_memo` builds the memo's key from `_key` without the store's display token, plus the messages on the chat's path; the token is kept beside the value (`display`). `_key` and the Settings open's `chat_key` are dev's, unchanged.

**What a display-only change now does.** The value last read for the chat stays on screen. It is re-read at once unless the run poll is ticking with live work for the screen's own controller and the chat on screen; then it is re-read when the one-second age limit is next due. The call that leaves a change waiting asks the poll through `_start_console_transcript_sync_timer()` (the owner chose this on 2026-12-12), so its tick cannot be the poll's last.

**A read a repaint raced (dev's TASK-48907 rule, kept).** A current Settings open keeps it, due again at once. A passive reader takes no new value from it: with nothing held it is refused, as on dev; if it disagrees with the value held, that value is withdrawn and the screen told. The one difference from dev: if it agrees with the value held, that value stays, due again at the age limit, with the memo's token left behind so a re-read stays due. Without that, a chat whose memory may apply would re-read on every poll tick while a reply streams, because its own read folds the newly streamed text and so repaints under itself. A read that fails after the token moved leaves no value. `_refresh` keeps dev's publish-once flag; it also announces a value withdrawn, and a value restored after another read withdrew it.

**ADR-231.** No conflict: the poll's interval, its poll-needed predicate, its stop sequence and the FULL-pass rules are untouched; no timer, cache, queue or lifecycle owner is added. The only link to the poll is its existing starter, which sets TASK-34789's asked flag and can postpone a stop by one tick.

**Trade-offs and known limits.**
- For about a second after a display-only change that does change the value (a regenerate inside a memory's covered prefix), the old value shows while the poll ticks; dev shows the no-memory fallback in that window. Nothing that acts reads this memo: the Settings open re-reads when the token moved, and send and memory reset read for themselves.
- Stricter than dev in one place: a read raced after the age limit used to leave the held value standing; if it disagrees, the value is now withdrawn.
- A `pending_key` left set (a refresh cancelled before its first step, or a `schedule` that raises) used to clear at the next repaint; now only an owner change clears it. Until then, while the poll ticks, a display-only change is not re-read. No trigger was found on a live screen (nothing cancels this worker group but the screen's removal), but it is not "same as before".
- The key walks the chat's path on every call: 7.9 microseconds at 64 messages, 150 at 1,000 (measured in isolation on 2026-12-12).

**Review.** One pass by a fresh read-only reviewer on the redo: nothing Critical or Important; four Minor findings. Fixed: a test that claimed more than it checked (renamed) and owner facts besides messages not pinned under a live poll (new test, five cases). Recorded above: the one-second window and the pending marker. Not covered: no test changes the value through a real store change (the withdrawal tests patch the read). The first version had three passes.

**Verified (branch `perf/console-run-poll`, commits on dev fa318394fb, Windows, 2026-12-28; machine loaded by other sessions' test runs throughout).**
- The two test files: 72 passed (32 new, 40 dev's). On dev's unchanged reader 29 of the 32 new ones fail (the behaviour that changes) and 3 pass (behaviour that must stay: a finished reply deleted, a message leaving the path, a re-read that fails only because the age limit ran out); dev's 40 pass on both.
- 23 affected Console test files: 424 passed, 22 failed with the change; unchanged dev 408 passed, 11 failed. Sixteen failed only with the change, five only on dev. Re-run four times alternating trees under the same load, the 21 failed 13 (with), 15 (dev), 5 (with) and 16 (dev) times; every one that failed with the change also failed on dev in at least one pass. They are Character browser, compaction-hold and tab-publication tests that assert right after one `pilot.pause()` or wait 10 s, and none goes through this memo.
- `Tests/Architecture` and three CI contract files: 63 failed, 1,992 passed with the change; all 63 also fail on dev (dev's copy failed 16 more, which need git history it lacks).
- `ruff check tldw_chatbook --select F` clean and `Tests/lint/ruff_gate.py` exit 0 (ruff 0.16.6). `./scripts/preflight.sh`: all pass except Canvas Mermaid (needs Python 3.12.11; this machine has 3.12.10); mypy not installed locally, and this file is not in its gate.
- On screen: see the next paragraph.

**Redo on screen (2026-12-28, head `8ae66220c8`).** Windows, real app on screen in a terminal, one 400-word reply streamed over 20.3 s per turn, dev's key restored by the probe (`oldkey` arm) on the same build, arms alternated inside each launch, each launch started only after 15 s under 30% machine CPU. Five launches ran (a sixth never found a quiet machine in two hours): three without typing, two with 40 keys typed during each reply. Machine 23-29% busy during the turns, except one launch that rose to 57% after it started. Medians, dev's key then the change:
- Enter to request sent: 0.87 s and 0.89 s (9 turns each, no typing); 0.90 s and 0.87 s with typing.
- A streamed word reaches the screen: 0.25 s behind the provider both (p95 0.37 and 0.36 s).
- Last line after the provider finished: 0.59 s and 0.58 s; 0.62 s and 0.63 s with typing.
- Key echo while a reply streams: 16 ms both (turn medians 12-32 and 9-37 ms). The first turn of each typing launch has p95 40-55 ms in both arms; later turns show p95 0.3-1.2 s in both arms, also in the first version's runs. They are not trusted: this copy of the probe's key-echo reader still scans the screen from the top, the scan that read an earlier prompt in the transcript as the composer in the layout study.
- UI-thread CPU per reply: 3.92 to 3.52 CPU-s without typing (ranges 3.27-5.98 and 2.91-5.61); 4.39 to 3.79 with typing (3.88-5.03 and 3.38-4.44); 3.52 to 3.30 in the two quietest launches alone. Launch medians, change minus dev's key: -0.52, +0.03, -0.39, -0.52 and -0.83 CPU-s, lower in four of five launches and even in one.
- Per second while a reply streams (15 turns each): context re-reads 5.45 to 0.91, publications 4.3 to 0, rail and controls projections 4.2 to 0.91, poll ticks 5.0 both. None of the roughly 280 re-reads with the change read a different value.
Only the CPU rows were expected to move; the others show nothing got slower. The figures are not comparable with the first version's absolute times (different dev, different load).

**First version on screen (2026-12-12, dev 87e7233194, machine 26-66% busy, dev's key restored by the probe on the same build, six launches with alternated arms).** UI-thread CPU per reply 4.28 to 4.03 CPU-s median without typing and 6.88 to 5.62 with 40 keys typed. Per second: re-reads 5.3 to 0.87, publications 3.8 to 0, rail and controls projections 3.8 to 0.88. Streamed word to screen 0.36 s both; last line 1.11 and 1.05 s; key echo 34 and 32 ms; Enter to request 0.68 and 0.66 s.

**Not verified.** An idle machine (the redo's launches ran at 23-29%); the memory banner on screen during a streamed reply in a chat with a memory; Linux and macOS; long chats on screen.

**Files.** `tldw_chatbook/UI/Console_Modules/console_spend_projection.py`, `Tests/Chat/test_console_context_presentation_reads.py`, `Tests/UI/test_console_settings_context_owner.py`. No User Guide page describes this reader, so none changed.
<!-- SECTION:NOTES:END -->
