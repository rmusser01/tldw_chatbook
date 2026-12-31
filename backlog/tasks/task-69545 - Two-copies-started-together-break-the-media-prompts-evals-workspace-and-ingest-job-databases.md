---
id: TASK-69545
title: >-
  Two copies started together break the media, prompts, evals, workspace and
  ingest job databases
status: In Progress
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
- [ ] #1 Copies that create the media, prompts, evals, workspace or ingest job database at the same moment all open it
- [ ] #2 Copies that upgrade an older media, prompts, evals or workspace database at the same moment all open it
- [ ] #3 After such a start the file is the same as after a single start, and the next start opens it
- [ ] #4 The stored schema text of a new and of an upgraded database does not change, so existing backups and restores keep working
- [ ] #5 A failed upgrade step still leaves the database at the version before that step
- [ ] #6 It is recorded whether the agent runs database has the same fault
<!-- AC:END -->

## Implementation Plan

1. Measure each store with real processes, on new files and on older versions, and look at the file afterwards too.
2. Write a test that lets a rival build the whole store at every moment the database is not locked, and see it fail for every store.
3. Read the version again under the write lock in every step, and run each step's script inside that transaction.
4. Repeat the measurements and compare the stored schema text with `dev`.
