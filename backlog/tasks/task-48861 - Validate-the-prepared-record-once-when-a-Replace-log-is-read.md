---
id: TASK-48861
title: Validate the prepared record once when a Replace log is read
status: Done
assignee:
- '@claude'
created_date: 2026-12-25 00:18
updated_date: 2026-12-25 01:53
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
Reading the log of a completed Replace restore takes about ten times longer than it needs to. Every record that follows the log's `prepared` record is checked against it, and nearly each of those checks validates that unchanged record again: 1,308 times for a log of 1,051 records. The cost grows with the length of the log times the size of its `prepared` record.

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

- `Backup_Recovery/journal.py`: `_extend_records`, the one loop behind every parse, keeps the validated record in a local list and passes `_validate` a function that returns it. `_validate` and `_validate_reverse_evidence` use that function instead of validating again. Callers that check a single record pass nothing and get the old behaviour.
- The checks and their errors are unchanged. `_validate` looks at the order of records before their content, so a second `prepared` record is refused before the shared one could be used for it.

The validated record is not kept on the event or on the journal. Tests copy events and then change their evidence, and a log can change between two reads; a kept object would go stale in both cases. `test_a_changed_prepared_record_is_not_remembered` fails when the object is kept from one read to the next.

Appending a record is unchanged: `Journal._append` still validates the `prepared` record for the new record.

Measured on 2026-12-24 on macOS (18 cores), on a profile with 130 skills and a completed Replace with a log of 1,051 records. The machine was busy with other work: wall-clock times swing with the load, CPU times much less.

One parse, on that log and on the first 801 records of a second one, from a Replace on a profile built the same way:

| Log | Code | Load | CPU | Validations of the `prepared` record |
|---|---|---|---|---|
| 1,051 records | dev | 92 to 101 | 6.3 s, 6.7 s | 1,308 |
| 1,051 records | this change | 93 to 95 | 0.56 s to 0.59 s | not counted |
| 801 records | dev | 86 to 213 | 5.4 s to 5.5 s | 1,059 |
| 801 records | this change | 84 to 200 | 0.51 s to 0.63 s | 1 |

The app's start, headless, until its first screen had settled and it was closed again:

| Code | Load, start / end | Wall | CPU | of which reading the log |
|---|---|---|---|---|
| dev | 87 / 89 | 91.0 s | 18.3 s | 8.0 s |
| dev | 92 / 97 | 103.7 s | 18.7 s | 8.2 s |
| this change, with one validation more | 89 / 92 | 59.2 s | 11.5 s | 1.1 s |
| this change, with one validation more | 97 / 95 | 58.4 s | 11.4 s | 1.1 s |
| this change | 77 / 109 | 121.1 s | 10.7 s | 2.2 s |

The two rows "with one validation more" are an earlier version of this change; one validation of this record costs about 5 ms. Preflight and a test run started during the last row, which is why its wall-clock time is long.

Same result as before: the old and the new parser gave the same records or the same error in 21,021 comparisons, on 529 logs that the restore tests left behind and on damaged copies of them (a changed, dropped, swapped or repeated record, with a valid hash chain). The logs hold every record type of an ordinary restore, including the credential rollback ones.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
