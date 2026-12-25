---
id: TASK-48861
title: Validate the prepared record once when a Replace log is read
status: Done
assignee:
- '@claude'
created_date: 2026-12-25 00:18
updated_date: 2026-12-25 22:55
labels:
- backup
- recovery
- performance
priority: medium
references:
- tldw_chatbook/Backup_Recovery/journal.py
dependencies:
- TASK-40310
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Reading the log of a completed Replace restore takes about ten times longer than it needs to. Nearly every record that follows the log's `prepared` record is checked against it, and each of these checks validates that unchanged record again: 1,308 times for a log of 1,051 records. The cost grows with the length of the log times the size of its `prepared` record.

The app reads this log at every start, because `config.py` asks for the installation's client id, which looks up the last Replace. A user who has replaced a large profile waits for it each time. Backups read it too. Found while measuring TASK-48782.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reading a Replace log validates its `prepared` record once, however many records follow it
- [x] #2 A log that was refused before is still refused with the same error, and an accepted log gives the same records
- [x] #3 A `prepared` record that changes between two reads is validated again, also by a reader that has already read the log
- [x] #4 The time of one parse and of the app's start is recorded before and after, with the load
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Write a test that counts how often one read validates the `prepared` record, and see it fail on dev
2. Validate it once per parse and hand the result to every check that needs it; keep nothing after the parse
3. Compare the old and the new parser on the real logs that the restore tests leave behind and on damaged copies of them
4. Run the journal, tamper, rollback and recovery tests
5. Time one parse and the app's start before and after
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
One parse of a Replace log now validates the `prepared` record once and hands the result to every check that needs it.

- `Backup_Recovery/journal.py`: `_extend_records`, the one loop behind every parse, keeps the validated record together with its evidence and passes `_validate` a function that returns it. `_validate` uses that function instead of validating again, and hands the record on to `_validate_reverse_evidence`. Callers that check a single record pass nothing and get the old behaviour.
- The checks and their errors are unchanged. `_validate` looks at the order of records before their content, so a second `prepared` record is refused before its content is looked at.

The validated record is not kept on the event or on the journal. Tests copy events and then change their evidence, and a log can change between two reads; a kept object would go stale in both cases. `test_a_changed_prepared_record_is_not_remembered` fails when the journal keeps it from one read to the next, and `test_one_read_validates_the_prepared_record_once` fails when the event keeps it.

Appending a record is unchanged: `Journal._append` still validates the `prepared` record for the new record.

Code review (2026-12-25) led to three changes:

- The function that returns the validated record ignored the evidence it was given. That was right only because of a check about 800 lines away. It now compares the evidence, so a later mistake in one of the checks cannot get the wrong record unnoticed.
- The count test left out the folder records, of which a restore writes two for each folder. It covers them now.
- The tests were in a file that no nightly job runs. They are now in `test_publication_crashes.py`, which the nightly backup job runs whole.

Measured on 2026-12-25 on macOS (18 cores) with the final version, on a profile with 130 skills and a completed Replace with a log of 1,051 records. Runs with dev's code and with this change took turns. The machine was busy with other work: wall-clock times swing with the load, CPU times much less.

One parse of that log:

| Code | Load | CPU | Validations of the `prepared` record |
|---|---|---|---|
| dev | 64 to 69 | 7.8 s, 8.2 s, 8.9 s | 1,308 |
| this change | 66 to 72 | 0.71 s, 0.74 s, 0.76 s | 1 |

The app's start, headless, until its first screen had settled and it was closed again:

| Code | Load, first / last reading | Wall | CPU | of which reading the log (CPU) |
|---|---|---|---|---|
| dev | 68 / 62 | 90.6 s | 23.1 s | 8.9 s |
| this change | 62 / 62 | 43.3 s | 12.6 s | 1.2 s |
| dev | 59 / 59 | 77.5 s | 23.7 s | 9.3 s |
| this change | 61 / 64 | 45.5 s | 12.4 s | 1.3 s |

The runs before the code review, on 2026-12-24 at load 77 to 109, gave the same picture: 6.3 s and 6.7 s of CPU against 0.56 s to 0.59 s for one parse, and 18.3 s and 18.7 s against 10.7 s to 11.5 s for a start. One of those starts needed 2.2 s for the log, twice as long as the others. The runs above did not repeat that.

Same result as before: the old and the new parser gave the same records or the same error in 21,021 comparisons, on 529 logs that the restore tests left behind and on damaged copies of them (a changed, dropped, swapped or repeated record, with a valid hash chain). The logs hold every record type of an ordinary restore, including the credential rollback ones. The final version gave no difference in another 4,079 comparisons, on 453 logs from new test runs.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
