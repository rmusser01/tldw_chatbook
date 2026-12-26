---
id: TASK-48782
title: Parse the log of an earlier Replace once per backup
status: Done
assignee:
- '@claude'
created_date: 2026-12-24 22:51
updated_date: 2026-12-25 04:57
labels:
- backup
- recovery
- performance
priority: medium
references:
- tldw_chatbook/Backup_Recovery/journal.py
- tldw_chatbook/Backup_Recovery/capture_service.py
- tldw_chatbook/MCP/recovery_activation.py
- tldw_chatbook/Evals/recovery.py
dependencies:
- TASK-40310
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After a completed Replace restore, every later backup of that profile is much slower. Found while checking PR 4353 with real backups, on dev 3be33fae3c at load about 90: a profile with five earlier Replaces (two logs of 880 and 537 records) took 2391 s for one backup, 267 s of that computing. A new profile took 258 s and 24 s.

A backup looks for its sources in five passes: one in the review and four while it is made. To check what the last Replace restored, every pass opens that Replace's log seven times: six times for MCP (`recovery_activation._installed_items`) and once for the retained evaluation definitions (`Evals/recovery.py`). TASK-40310 lets one `Journal` object reuse what it already parsed, but each of these readers makes a new object, so every record was parsed 35 times per backup.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The review of a backup parses each unchanged record of an earlier Replace at most once, and so does making the backup
- [x] #2 Every record file is still opened and checked on every read, and a changed, retyped, reordered or truncated record is still refused, also when another reader of the same backup parsed the log before
- [x] #3 The time of the same backup before and after is recorded, with the load
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Count how often one backup parses each record of an earlier Replace, and name every reader that opens the log
2. Write the test that counts it, against a real Replace, and see it fail on dev
3. Let the journals opened during one review, or during one backup, share the parsed records; keep opening, checking and comparing every file on every read
4. Run TASK-40310's tamper cases again with a second journal that starts from shared records
5. Time the same backup of the same profile before and after, and check whether the app's start reads the log too
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The review of a backup, and making the backup, now each parse the log of an earlier Replace once.

- `Backup_Recovery/journal.py`: journals opened inside `share_parsed_records()` keep the members they last read, and the events those parsed to, in one dictionary keyed by the journal's folder instead of one per object. As in TASK-40310, every read opens and checks every record file, compares its JSON text with the last read and parses again from the first one that differs.
- `Backup_Recovery/capture_service.py`: `preview_capture` and `capture` run inside it. The shared records are dropped when the call returns.
- `Docs/Architecture/backup-recovery.md`: how often a backup discovers its sources, and what the passes share.

A record is still parsed twice per backup, once in the review and once while the backup is made. These are two steps of the user, on different threads, with any amount of time in between. Keeping the records from one to the other would hold about 37 MB for a log of 601 records for as long as the app runs.

Measured on 2026-12-24 on macOS (18 cores), one profile with 130 skills and a completed Replace with a log of 1,051 records. Same data and same options each time; plain dev 24e8f0bbff against the same code with this change. The machine was busy with other work: wall-clock times swing with the load, CPU times much less. The load peaked at 187 during the dev run.

| Code | Load, start / end | Review, wall / CPU | Making the backup, wall / CPU | Times each record was parsed |
|---|---|---|---|---|
| dev | 98 / 131 | 446.6 s / 65.8 s | 3822.0 s / 317.1 s | 7 + 28 |
| this change | 98 / 88 | 101.5 s / 14.4 s | 296.1 s / 35.1 s | 1 + 1 |
| this change, second run | 131 / 166 | 300.7 s / 20.3 s | 676.6 s / 45.1 s | 1 + 1 |
| dev, same data but never replaced | 85 / 84 | 19.2 s / 2.5 s | 77.2 s / 10.5 s | no log |

In the real app (tmux, same scratch profile, load 87 to 97) a backup from the Backup & Restore screen was published 287 s after Create backup, and the screen said "Archive verified".

The app's start reads this log once, not repeatedly: `config.py` asks for the installation's client id, which looks up the last Replace. With this log that is 9.0 s of the start's 18.2 s of CPU. This change leaves it as it is. One parse is slow because `_validate` validates the `prepared` record again for every move record: 1,308 times for this log. In a trial, validating it once took a parse from 7.6 s to 0.7 s of CPU with the same result, which would also help the start.

Tests:

- `test_capture_service.py::test_one_backup_parses_each_replace_record_once` counts the parses of a real backup after a real Replace. On dev it finds 7 in the review and 28 while the backup is made.
- TASK-40310's tamper test in `test_publication_crashes.py` now runs each case twice: with journals that start from their own records, and with journals that start from shared ones. The shared cases fail when nothing is shared, and when the comparison is weakened to positions, to file names or to decoded values.

Code review (2026-12-24) led to three changes:

- The comparison took an emoji and the same emoji written as two lone surrogates for equal, because escaped JSON text is the same for both. A strict parse refuses the second, so a record changed that way was accepted while a journal or a backup reused its last read. This was so since TASK-40310. The text is now compared unescaped, and the tamper test has a "respelled" case that failed before.
- The shared cases also passed with sharing switched off. They now check that something was shared.
- The new tests were in a file that no pull request or nightly job runs. They moved to the two files above, which the nightly backup job runs whole.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
