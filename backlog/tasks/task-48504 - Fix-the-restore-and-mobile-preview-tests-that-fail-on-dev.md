---
id: TASK-48504
title: Fix the restore and mobile-preview tests that fail on dev
status: In Progress
assignee:
- '@claude'
created_date: 2026-12-24 17:00
updated_date: 2026-12-24 17:00
labels:
- backup
- mobile
- tests
priority: high
references:
- tldw_chatbook/Agents/recovery.py
- tldw_chatbook/Backup_Recovery/capture_service.py
- Tests/Backup_Recovery
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A set of backup, restore and mobile-history tests fails on a clean checkout of `dev`. They run only in the nightly CI or not at all, so merges did not show it. Each one needs a decision: the test is out of date, or the app is wrong. ADR required: no. Reason: two bug fixes inside existing behaviour (ADR-244), the rest is tests.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The mobile-history preview accepts a source folder that is not named after the user
- [ ] #2 A mobile rollback pays the same read price per registered folder as an ordinary capture
- [ ] #3 Every listed test passes with `umask 077`, or has a written cause and a backlog task
- [ ] #4 No assertion is loosened without a stated reason
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce each listed failure on current `dev`
2. Find the commit or limit behind each one and decide test or app
3. Fix, then rerun with and without PR 4355, which changes the validation time limit
<!-- SECTION:PLAN:END -->
