---
id: TASK-43480
title: Stop starting one SQLite helper process per connection on Linux and macOS
status: In Progress
assignee:
  - '@claude'
created_date: '2026-11-29 21:10'
updated_date: '2026-11-29 21:10'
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
- [ ] #1 On POSIX an ordinary private SQLite connect is prepared by a helper process that is reused, so a Console turn starts a handful of helper processes instead of one per connection
- [ ] #2 Every preparation still runs the whole batch (folder chain, the database and its three sidecar names, mode repair) against the files as they are at that moment; nothing is answered from memory, and a refusal reaches the caller as before
- [ ] #3 No database or sidecar descriptor enters the app process; the lock-preservation regression of ADR-125 passes with the helper reused
- [ ] #4 The shared helper accepts only `prepare`; source pins and TTS proofs keep one-purpose helpers and the shared helper refuses them
- [ ] #5 The shared helper ends itself after 30 seconds without a request, at end-of-file or its parent's death, after any reply that is not "ok", and when it finds itself holding a descriptor between requests
- [ ] #6 The app closes and reaps it when a local pause begins and at quit; while a pause lasts every connect starts its own helper as before; a forked child cannot use it and drops its copies of the pipes
- [ ] #7 A helper that ended without answering, could not be started or is not reaped yet hands the connect to a one-shot helper exactly as before; a timeout or malformed reply refuses the connect; nothing ever falls back to checks inside the app
- [ ] #8 Requests from several threads are served one at a time by the one helper, within each caller's own deadline
- [ ] #9 Under pytest the shared helper is off unless a test turns it on, so the existing suite runs the one-shot path unchanged
- [ ] #10 ADR-125 and its design record the amendment and the owner's approval
- [ ] #11 Measured on Linux, three back-to-back runs before and after, with the per-action times of both turns first and what was not measured stated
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
