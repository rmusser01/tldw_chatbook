---
id: TASK-44941
title: Run-log writer checks a path before it creates or writes it
status: To Do
assignee: []
created_date: '2026-12-03 21:00'
labels:
  - agents
  - run-log
  - security
priority: low
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`RunLogWriter._bind_under_scope` (`Agents/run_log.py`) checks the base directory and then the run directory with `is_symlink()` and `is_within()`, and only after each check calls `mkdir` and writes `.gitignore` and the segment files by path. Something that can write in the root can swap in a link between a check and the action that follows it, and the writer then creates or writes through the link. The check exists precisely to "never create or write anything through a link", so the gap undoes its purpose. The gap predates TASK-44900, and applies to every run-log root: the tool sandbox, bound workspace folders and the Raw CLI directory.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The writer creates and opens its directories and files relative to a directory it already holds open, refusing links at every step (for example `dir_fd` with `O_NOFOLLOW`/`O_DIRECTORY`)
- [ ] #2 A link swapped in between the containment check and the write is never followed, and the writer goes inactive instead
- [ ] #3 A test that replaces the base or run directory with a link at that moment shows nothing written outside the root
<!-- AC:END -->
