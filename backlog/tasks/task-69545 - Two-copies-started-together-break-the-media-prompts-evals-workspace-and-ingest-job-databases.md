---
id: TASK-69545
title: >-
  Two copies started together break the media, prompts, evals, workspace and
  ingest job databases
status: Done
assignee:
- '@claude'
created_date: '2026-12-31 14:30'
labels:
- bug
- database
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When two copies of Chatbook start at the same moment and a database is new, or has to be upgraded after an app update, both build it. The slower copy fails and starts without that store: no media library, no prompts. Worse, it can leave a wrong version in the file, and then no later start opens that database again. On an upgrade this hits a media library that already has content.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Copies that build a new media, prompts, evals, workspace or ingest job database at the same moment all open it (the collision on creating the file itself is TASK-68377)
- [x] #2 Copies that upgrade an older media, prompts, evals or workspace database at the same moment all open it
- [x] #3 After such a start the file is the same as after a single start, and the next start opens it
- [x] #4 The stored schema text of a new and of an upgraded database does not change, so existing backups and restores keep working
- [x] #5 A failed upgrade step still leaves the database at the version before that step
- [x] #6 It is recorded whether the agent runs database has the same fault
<!-- AC:END -->

## Implementation Plan

1. Measure each store with real processes, on new files and on older versions, and look at the file afterwards too.
2. Write a test that lets a rival build the whole store at every moment the database is not locked, and see it fail for every store.
3. Read the version again under the write lock in every step, and run each step's script inside that transaction.
4. Repeat the measurements and compare the stored schema text with `dev`.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** Each of the five stores read its schema version first and took the write lock afterwards, so the slower copy repeated steps that the other had finished. Several steps also used `executescript`, which commits first and gives the lock away. In Media, Prompts and Library ingest jobs the late step could put an old version back into the file: Prompts, for example, then held the versions 1 and 2 beside a finished schema, and every later start stopped at "duplicate column name".

**Fix.** Every step takes the lock with `BEGIN IMMEDIATE` and reads the version again. Scripts run one statement at a time inside that transaction.

- Media: the migration loop holds the transaction for each step; the search tables of version 1 are created inside it.
- Prompts: each step looks again. Version 1 no longer creates the search tables, because the end of the start-up does that on every start anyway.
- Evals: the version is read again under the lock when the file is behind.
- Workspace: one function now says which steps a file still needs. It replaces two copies of a long chain, and the steps up to version 10 ask it again under the lock. The later steps already did this in their own way.
- Library ingest jobs: its `transaction()` now takes the write lock at once.
- All five wait up to 5 seconds when the switch to WAL meets another copy; SQLite's own busy timeout does not cover that switch (`base_db.switch_to_wal`).

A lock per store was chosen over the config lock that TASK-68377 uses for Watchlists, because it also covers upgrades and every other place that opens these files.

**Real-process trials** (four processes on one file, starts that failed)

| Store | New file, before | Files no later start could open | New file, after |
| --- | --- | --- | --- |
| Media | 218 of 264 | 20 of 66 | 0 of 184 |
| Prompts | 422 of 424 | 104 of 106 | 0 of 156 |
| Evals | 160 of 496 | 0 | 0 of 268 |
| Workspace | 114 of 152 | 0 | 0 of 76 |
| Library ingest jobs | 250 of 332 | 12 of 83 | 0 of 152 |

The numbers after the fix come from a tree that also had the TASK-66273 and TASK-68377 branches. TASK-68377 fixes a separate, older collision: when both copies create the database *file* itself, the slower one stops with `FileExistsError` before any schema work. On this branch alone that is left: 1 of 496 starts for Prompts and 4 of 636 for Media, all with that error. That copy starts without the store; the file stays sound and the next start opens it.

Upgrades from older versions failed in 0 of 1120 starts after the fix. Before it, Media could be damaged when it was upgraded from version 1, 5, 6, 7 or 8 (from version 7: 12 of 23 files). Prompts upgrades from version 1, 3 or 5 failed but left the file sound.

**Agent runs (AC #6).** `AgentRuns_DB` needs no change. An operating system lease lets one process at a time open it for writing; the other gets "busy" and the file stays sound.

**Two real windows** opened together on a new profile (with the TASK-66273 and TASK-68377 branches): before, both windows had no prompts, one had no media library, the Library said "Some Library sources are unavailable", and a later single start still had no prompts. After, both windows open Media and Prompts, a later single start does too, and the log has no database error.

**Schema text.** 22 databases (new, and upgraded from each older version) have the same stored text as on `dev`.

**Tests.** `Tests/DB/test_two_starts_build_one_store.py` lets a rival build the whole store at every moment the file is not locked. All 12 of these cases fail on the old code. Two more check that Media and Prompts refuse a file that a newer app version upgraded in the meantime; a local code review found that gap. Taking away one guard at a time is noticed in 28 of 34 cases; in the other six the step can run twice and leave the same schema.

**Wider tests.** 681 test files that name these stores or use them ran on this branch (about 22,500 tests), and every failure was compared with `dev`. One came from this change: `Tests/DB/test_held_connections.py` expected a plain `BEGIN` from the ingest job store and now expects `BEGIN IMMEDIATE`. The others also fail on `dev`, pass when repeated, or fail only because of the local test folder.

**Not covered.** Files that are already damaged are not repaired. Nothing was run on Windows.
<!-- SECTION:NOTES:END -->
