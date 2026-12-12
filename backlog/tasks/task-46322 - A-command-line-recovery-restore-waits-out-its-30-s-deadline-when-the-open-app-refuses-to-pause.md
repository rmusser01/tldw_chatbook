---
id: TASK-46322
title: A command-line recovery restore waits out its 30 s deadline when the open app refuses to pause
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - backup-recovery
  - bug
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When the app is open and refuses to pause, for example because the Console holds an unsaved draft or a speech model is in use, `monitor_app` records the refusal on the app object (`Backup_Recovery/runtime_maintenance.py:771-775` on origin/dev 87e7233194). Nothing outside that process can read it. A maintenance request from another process waits until its own deadline and then fails as a timeout, without the reason.

The cross-process caller on dev is `tldw-cli recovery restore` (`Backup_Recovery/launcher.py`; the subcommands are inspect, extract, restore, recover, profiles and copies). Its maintenance waits are 30 s (`replacement.py:1298`, `isolated_restore.py:146`).

PR #4126 (TASK-43700) hands the refusal to a waiting Backup through an in-process registry. Its "Not covered" list says this for "a CLI Backup". Correction: dev has no command-line Backup; the affected command is the CLI restore. This is from reading the code; it was not run.

Source: local review of PR #4126 (TASK-43700), 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A CLI restore started while the open app refuses to pause fails promptly, well under its 30 s deadline
- [ ] #2 It shows the app's reason, or at least that the open app refused and why the user must act there
- [ ] #3 The reason crosses the process boundary without user content in it (no draft text, only the kind of work and where)
- [ ] #4 A two-process test (app refusing, CLI restore waiting) fails on dev and passes with the fix
<!-- AC:END -->
