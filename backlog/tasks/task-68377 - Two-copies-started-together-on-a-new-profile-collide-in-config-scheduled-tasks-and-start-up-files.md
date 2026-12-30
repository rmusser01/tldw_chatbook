---
id: TASK-68377
title: >-
  Two copies started together on a new profile collide in config, scheduled
  tasks and start-up files
status: In Progress
assignee:
- '@claude'
created_date: '2026-12-30 18:15'
labels:
- bug
- config
- scheduling
- mcp
priority: high
dependencies:
- TASK-66273
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-66273 let two copies of Chatbook that start at the same moment on a new profile get past the recovery control folder. They still collide later in the same start: one copy exits with "File exists: config.toml", with "duplicate column name" from the scheduled tasks database, or with "raw_entry_identity_changed". A later single start always works, so nothing is damaged, but the person sees one of two windows die on the first start.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 When two copies find no config file, one writes it and the other takes that file; neither exits, and neither can read a half-written file
- [ ] #2 Two copies that create or migrate the scheduled tasks database at once both finish, and the database holds exactly one version row, the newest
- [ ] #3 Two copies that find no runtime policy file or no server target file at once both start
- [ ] #4 A database file that another copy created a moment earlier is opened, not refused
- [ ] #5 A start on a profile that has these files takes no new lock and does no new write
- [ ] #6 It is recorded, with measurements, which other databases created at start-up check their version outside the write transaction
<!-- AC:END -->

## Implementation Plan

1. Reproduce each collision with real processes on new scratch profiles and find its cause before changing anything.
2. Measure the other start-up databases the same way.
3. Write tests that put a rival between the look and the write, and see them fail on the old code.
4. Fix each place at its look: take the lock first, then look.
5. Repeat the real-process trials on the fixed code.
