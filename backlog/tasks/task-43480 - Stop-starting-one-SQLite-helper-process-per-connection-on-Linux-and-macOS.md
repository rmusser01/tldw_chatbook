---
id: TASK-43480
title: Stop starting one SQLite helper process per connection on Linux and macOS
status: Done
assignee:
  - '@claude'
created_date: '2026-11-29 21:10'
updated_date: '2026-11-29 23:10'
labels:
  - performance
  - sqlite
  - posix
dependencies:
  - TASK-40608
  - TASK-32160
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-40608 made a Console turn fast on Windows (2.3 to 2.5 s for the README question, 2.7 to 3.0 s for the approved file edit). The same journey on the owner's Linux box (Debian 13, Python 3.13.5) takes 3.3 to 3.7 s and 4.0 to 4.4 s on the merged code.

The measured cause: off Windows every new private SQLite connection starts its own helper process (`python -I -S private_sqlite_helper_entry.py`, ADR-125) for one preparation batch, waits about 27 ms for it and reaps it. One turn opens 77 to 80 connections, so it starts 77 to 80 processes. Windows prepares in-process and starts none. A measurement switch that skipped repeat launches (and with them the checks, so it cannot ship) brought Linux to 2.7 s and 3.2 s.

The helper exists because closing any descriptor of a database file in the process that holds SQLite's locks on it drops those locks (TASK-32160). That reason stands. What does not have to stand is one process per connection: on 2026-11-29 the owner chose, from a written design with three options, one helper that is reused for every ordinary preparation and keeps every check, as an amendment to ADR-125.

The owner's rules for this work: no check may be weakened or skipped; design problems are raised before large work; a performance report opens with the per-action times of both turns; nothing is claimed impossible to speed up.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 On POSIX an ordinary private SQLite connect is prepared by a helper process that is reused, so a Console turn starts a handful of helper processes instead of one per connection
- [x] #2 Every preparation still runs the whole batch (folder chain, the database and its three sidecar names, mode repair) against the files as they are at that moment; nothing is answered from memory, and a refusal reaches the caller as before
- [x] #3 No database or sidecar descriptor enters the app process; the lock-preservation regression of ADR-125 passes with the helper reused
- [x] #4 The shared helper accepts only `prepare`; source pins and TTS proofs keep one-purpose helpers and the shared helper refuses them
- [x] #5 The shared helper ends itself after 30 seconds without a request, at end-of-file or its parent's death, after any reply that is not "ok", and when it finds itself holding a descriptor between requests
- [x] #6 The app closes and reaps it when a local pause begins and at quit; while a pause lasts every connect starts its own helper as before; a forked child cannot use it and drops its copies of the pipes
- [x] #7 A helper that ended without answering, could not be started or is not reaped yet hands the connect to a one-shot helper exactly as before; a timeout or malformed reply refuses the connect; nothing ever falls back to checks inside the app
- [x] #8 Requests from several threads are served one at a time by the one helper, within each caller's own deadline
- [x] #9 Under pytest the shared helper is off unless a test turns it on, so the existing suite runs the one-shot path unchanged
- [x] #10 ADR-125 and its design record the amendment and the owner's approval
- [x] #11 Measured on Linux, three back-to-back runs before and after, with the per-action times of both turns first and what was not measured stated
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Protocol: one new closed operation, `serve_prepare`, as the first frame of the shared helper (no path, no result).
2. Helper child (`DB/private_sqlite_helper.py`): after that frame accept `prepare` repeatedly and nothing else; idle limit enforced in the child; a look at its own open descriptors after every reply.
3. Parent (`DB/private_sqlite_process.py`): `SharedPrepareHelper`, one lock for requests and reaping, retire at pause (existing `storage_admission._pause_listeners`), at interpreter exit and when sharing is not allowed, after-fork hook, backoff after a helper that ended on its own. `HelperLease.prepared` chooses shared or one-shot; `private_sqlite.prepare_in_helper` calls it (the size-pinned file gets shorter).
4. Tests with real helper processes: protocol, lifetime (helper dying, parent dying, idle limit, fork, pause, quit), several threads, faults, the ADR-125 lock regression through the seam.
5. ADR-125 amendment, design note, one lesson.
6. Preflight, draft PR against `dev`, then three before and three after runs on the owner's Linux box.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Times per action on the owner's Linux box** (Debian 13, kernel 6.12, Python 3.13.5; seconds, send to reply completed, less the journey's human waits; three runs each, alternating before, after, control; box load 0.6 to 1.0 from the runs themselves):

| | README question | approved file edit |
|---|---|---|
| Before: `dev` `3fd4756b9f` | 3.55, 3.31, 3.60 | 4.13, 3.61, 4.29 |
| After: this branch `909eea009a`, shared helper on as in the app | 2.84, 2.96, 2.78 | 3.20, 3.40, 3.17 |
| Control: this branch, shared helper pinned off | 3.70, 3.50, 3.63 | 4.12, 4.46, 4.15 |
| Windows, same journey, `9c3f984b30` (2026-11-29, for reference) | 2.53, 2.28, 2.49 | 3.00, 2.92, 2.66 |

Helper processes started by the end of each turn: after, 1 shared and 0 one-shot in all three runs; control, 144 to 160 by the README reply and 262 to 269 by the edit reply. The second "before" run was the fastest of its three on both turns; nothing about it was different that I can see.

Not measured: macOS; Python 3.12 on Linux; a quiet box against a loaded one; anything outside this one journey.

**Approach.** The owner chose option 1A from a written design note (three options) on 2026-11-29. One helper per app process answers every ordinary `prepare`; each request runs the whole batch; the helper keeps nothing between requests. ADR-125 carries the amendment and what the owner accepted.

**What was built.**
- `DB/private_sqlite_protocol.py`: `serve_prepare`, the shared helper's closed first frame.
- `DB/private_sqlite_helper.py`: shared mode (repeated `prepare`, nothing else), the 30 s idle limit in the child, the descriptor look after every reply.
- `DB/private_sqlite_process.py`: `SharedPrepareHelper` and `HelperLease.prepared`. One lock for requests and reaping; retire at a local pause, at exit and when sharing is not allowed; after-fork hook; a 30 s backoff after a helper that ended on its own or could not start.
- `DB/private_sqlite.py`: `prepare_in_helper` calls `HelperLease.prepared` (two lines shorter; ratchet 4,041 to 4,039).
- `Tests/DB/test_private_sqlite_shared_helper.py`: 45 cases when measured, 53 after the review.

**Decisions.**
- Any reply that is not "ok" ends the helper, including an ordinary refusal such as a missing database. In the journey that never happened (one helper per run). If a workload refuses often, each refusal costs one helper start, which is what every connect cost before.
- A helper that ends without answering hands the call to a one-shot helper instead of refusing it: nothing was decided, and a fresh process then decides it as before. A timeout or malformed reply still refuses.
- The shared helper is not charged to the four transient slots. Each envelope on `dev` launches at most one child of its own besides preparations, so at most seven helpers are alive with it and eight without it.
- Off under pytest unless pinned on. The journey pins it on, which is the app's default.
- Two details the owner was asked and did not answer were taken as proposed: the 30 s idle limit and off-under-pytest.

**Evidence.**
- Linux box, PR head: the new file 45 passed; with the four older helper files 222 passed, 6 failed. The same 6 fail on the base tree there (177 passed, 6 failed): four `test_real_source_pin_rechecks_bound_authority_and_closes` cases, `test_isolated_entry_skips_all_package_initializers` and `test_copy_borrows_one_two_slot_envelope_for_sequential_preparations`. They are that box's, not this change's; I did not look into why.
- Windows (where this was written): the new file 6 passed, 39 skipped as POSIX only; the size ratchet passes; ruff 0.16.6 clean; preflight 12 of 13 (the Mermaid asset check fails on this machine on unchanged `dev` too).
- The journey passed 11 of 11 runs on the box (2 untimed, 9 timed).
- Logs: the session's shared notes folder, `task-43480-linux-runs/` (job scripts, their output, the progress files). The journey test and its trace are local measurement files and are not in the tree.

**Review before the pull request was marked ready (2026-11-29).** One independent reviewer read the change; it found no path on which a preparation succeeds without the whole batch having run in a helper for that request. What it did find, and what was done:
- The shared path did not repeat the one-shot path's look for bytes after a reply, and a reply carried nothing that tied it to its request. Fixed: the look is there, and every `prepare` to the shared helper carries a number the reply must repeat (`sequence`, on `prepare` and its reply only); the helper refuses a `prepare` without one.
- `usable()` was read before the lock, so a call that was waiting when a pause began could start a helper during the pause. Fixed: read again under the lock.
- An attempt that the shared helper handed back got a second five-second phase. Fixed: the attempt and its fallback share one.
- Where a helper cannot list its descriptors, the look between requests was silently off. Fixed: such a helper refuses the opening frame, so there is no shared helper there.
- A helper that survives a kill signal was signalled again on every connect (found on my own second read). Fixed: a connect only looks; `retire` signals.
- Timing-sensitive tests were loosened (one budget per case, longer idle limits, no exact descriptor count), one weak test now proves the shared helper gave the refusal, and three statements in ADR-125 were corrected (a forked child is refused every helper, as before; seven helpers is the ordinary case and nine is possible while a helper survives a kill; a queued connect can time out without its check having run).
- Not done: a test of a real connect in a forked child (the refusal there is the older `HelperAdmission` rule, tested in `test_private_sqlite_process.py`).

The test file now has 53 cases (8 run on Windows, 45 are POSIX only). While this was in review `dev` merged TASK-33620.15.55 (PR 3686: `posix_spawn` launch on macOS, the entry closes what it inherited); the shared helper's launch makes the same choice and two of the 53 cases pin its launch arguments. The Linux box ran the 45 it had at `909eea009a`; the review's changes have run only in CI.

**Left for the owner.**
- Option 2b (fewer connects by sharing one connection across a chain of owned calls) and option 3 (control-record reuse on POSIX) are untouched. After this change a Linux turn is about 0.3 to 0.5 s above Windows.
- Turning the shared helper on for the whole test suite, which could shorten Linux CI, is a separate step: every failure it found would have to be found through CI.
<!-- SECTION:NOTES:END -->
