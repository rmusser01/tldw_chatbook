---
id: TASK-45924
title: SQLite source pin lifetime tests target an in-process pin path that moved into a helper process
status: To Do
assignee: []
created_date: '2026-12-11 18:37'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - testing
dependencies: []
priority: medium
references:
  - Tests/DB/test_sqlite_source_pin_lifetime.py
  - tldw_chatbook/DB/private_sqlite.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/DB/test_sqlite_source_pin_lifetime.py` has failed since the day it landed: b5251e9a6e (2026-09-16) added it, and 36 of its 37 nodes failed at that commit. No CI lane runs it, so nobody noticed until the 2026-12-11 unlaned sweep (TASK-45923, B).

Nine days before the file landed, 61a49de2e0 (2026-09-07) moved the POSIX source pin into a helper process. `_pin_sqlite_source` now requires `reservation=` and `deadline=`, and returns early on every non-Windows platform. The tests still drive the in-process pin. They fail three ways: `TypeError` (missing `reservation`/`deadline`), `capture_sqlite_source_changed`, and `assert removed`.

So the lifetime guarantees the file was written to prove (original resources kept on a pin failure, maintenance excluded, preflight retired on a missing source, a mismatched capture refused before preflight) have never been proven against the pin path that ships.

There may also be dead product code. The in-process fd branch after the non-Windows return is guarded by `private_paths._posix_guards_available()`, which is false on Windows (`_NOFOLLOW == 0`), so the branch looks unreachable everywhere.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each lifetime guarantee the file names is proven against the shipped helper-process pin path, or retired with the reason it no longer applies recorded in the notes
- [ ] #2 The in-process fd branch of `_pin_sqlite_source` is either shown reachable on a supported platform by a test, or removed
- [ ] #3 The file passes alone and in a Tests/DB directory run at -n 4, and each rewritten proof has a negative control
- [ ] #4 Lane entries for the file are proposed
<!-- AC:END -->
