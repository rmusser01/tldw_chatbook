---
id: TASK-48534
title: Keep a mobile rollback inside its read allowance for long folder paths
status: Done
assignee: []
created_date: 2026-12-24 19:00
updated_date: 2026-12-24 19:00
labels:
- backup
- mobile
priority: medium
references:
- tldw_chatbook/Backup_Recovery/capture_service.py
- tldw_chatbook/Backup_Recovery/mobile_builtin_preservation.py
- Tests/Backup_Recovery/test_mobile_safety_geometry.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A mobile rollback has a fixed read allowance of 16 MiB for its private checks (ADR-244), and most charges grow with the length of the folder paths. When it runs out, the rollback stops with `mobile_trace_input_limit`.

TASK-48504 removed two charges that were too high. The margin is still thin. `test_genuine_covering_unprefixed_multiroot_source` was measured from a pytest folder of about 100 characters, after the first of those fixes:

- `_mobile_stage_names`: 16,818,087 bytes, 0.2% over the 16,777,216 available. `_capture_names` prices every registered folder again for each captured path (5.1 million).
- Three calls of `_mobile_safety_members` on one allowance: 17,277,175 bytes, 3% over. Reading the journal records takes about a third.

From a folder about 20 characters shorter the allowance is enough. The default pytest folder on macOS is about as long as the failing one, so the test can fail there. A profile with long paths or more registered folders can meet the same limit.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The geometry test passes from the default pytest folder on macOS
- [x] #2 The price of a captured path no longer grows with the number of registered folders, or the reason to keep it is written down
- [x] #3 A user whose rollback still meets the limit gets a message that names the cause
- [x] #4 A profile at a folder path of about 220 characters can be rolled back, and the mobile start-up check accepts it afterwards
- [x] #5 An oversized path or path list is still refused
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce on current dev with a long pytest folder; record which line spends each allowance.
2. Compare the charges with the memory Python really uses for the same path work.
3. Price a parent walk by what the parents hold, and charge repeated, already dropped work once.
4. Prove it with a failing test first, then the full mobile tests at long paths.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Who can hit it.** Only someone who undoes a mobile-history merge from its saved copy. An ordinary Replace has no 16 MiB allowance. After that rollback, `serve` runs the 64 MiB start-up check, and a refusal there blocks the mobile console but not the desktop app. Path length is not the only cause: the price also grew with the number of files a rollback writes. A 77-character path with 200 files spent 10.5 MB in each of the three safety checks that share one allowance. More registered folders added cost in `_capture_names`, not in the safety checks.

**Cause.** `path_cost` charged a path's whole text once per folder level, although each parent is a shorter string that is dropped at once. For a 180-character path the charge was 44,352 bytes, and comparing two such paths really used 4,124. The same journal was also charged on every re-read, and each hashed file paid for its own buffer.

**Fix.** The 16 MiB and 64 MiB bounds are unchanged.

- `parents_cost` prices a parent walk by the width of each parent. A test checks that the price stays above the memory a held walk really uses.
- Each registered root is priced once per capture. The path resolution itself is still repeated.
- `_TraceReadBudget.reusing(work)` lets repeated work run inside the largest price it already paid. It is used for journal re-reads, the hash buffer, decoded JSON that is dropped, and the schema check of each restored database.
- The refusal message now names the two usual causes.

**Measured on the real rollback tests, with the real limits.**

| Profile folder | Before | After |
| --- | --- | --- |
| 130 characters (geometry test) | Refused in the rollback preview | Passes |
| 221 characters | Not run on `dev` | Passes. Every 16 MiB allowance ends with at least 2.2 MB free, the start-up check with 7.9 MB of 64 MiB |

One safety check with 200 written files went from 10.5 to 3.3 MB at 77 characters, and from 38.6 to 7.4 MB at 183 characters.

**Existing tests changed.** `test_mobile_capture_names_budget.py` asserted the old price as a lower bound. `test_mobile_safety_distinct_writes.py`, `test_mobile_digest_buffer.py` and `test_mobile_empty_history.py` had cases that already failed on `dev` (a stale call index, and two test doubles without the current method arguments).

**Tests.** The mobile recovery test files pass, apart from five cases that fail the same way on `dev`: one in `test_capture_service.py` (TASK-48474), two in `test_archive_hash_buffer.py`, one in `test_mobile_content_settings.py` (TASK-48754) and one in `test_preserved_absent_scope.py` (TASK-48535). The Mac was overloaded, so some cases passed only when rerun with longer wall-clock limits in a scratch copy. No memory limit was changed for those reruns.

**Not fixed.** The 64 MiB start-up check still grows with the size of the restored journal, so a much larger profile can still be refused there.
<!-- SECTION:NOTES:END -->
