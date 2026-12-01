---
id: TASK-43700
title: >-
  Backup: an unsaved draft fails Backup as 'could not pause background work in
  time' instead of asking to save or discard
status: To Do
assignee: []
created_date: '2026-11-30 13:24'
labels:
  - backup
  - console
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found live during TASK-33621.110.1 review (2026-11-29), and present on dev. A Backup or Restore started while the Console composer holds any text, including text dictation just inserted, never asks the user to save or discard it. It waits out the whole pause deadline and then fails with the generic "The application could not pause background work in time. Review the recovery status, let active work finish, then retry." The user is told nothing about the draft, so the obvious retry fails the same way.

The refusal is computed and then dropped: `settle_producers` raises `needs_user_save_discard` (`Backup_Recovery/runtime_maintenance.py` ~311/583), and `monitor_app` stores it in `app._backup_maintenance_error` (~755-759), but no production code reads that attribute. The capturer's own admission wait times out instead, `issue_code` maps that to `admission_timeout` (`recovery_service.py` ~413) and the view shows its copy (~196). The recovery-restart path already pre-checks and says "Save or discard unsaved work..." (`app_lifecycle.py` ~126-128); Backup and Restore have no equivalent.

The same unread attribute carries one more actionable refusal once TASK-33621.110.1 lands: `speech_model_in_use`, whose holder-named reason is in `resident_speech_models.refusal` (e.g. "A meeting is still transcribing; run Backup after it ends.").

The monitor records that reason next to the code, in `app._backup_maintenance_detail`.

One caveat for that reader: when a hands-free voice child is never confirmed gone, its parent keeps the model lease for the life of the process, and the holder keeps reporting "Hands-free voice is running; run Backup after it ends." even though hands-free has ended. Do not show that text in that state; it needs its own copy (restart Chatbook to release the model).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A Backup or Restore started with unsaved editor content names the unsaved work and asks the user to save or discard it, without first waiting out the pause deadline
- [ ] #2 With the draft saved or cleared, the same Backup completes and verifies
- [ ] #3 A genuine background-work timeout keeps today's "could not pause background work in time" copy
- [ ] #4 A Backup refused because a resident speech model is in use shows that holder's reason instead of the timeout copy, except for a hands-free child that was never confirmed gone, which gets its own restart copy rather than "Hands-free voice is running"
- [ ] #5 A test drives a real Console composer draft through Backup and asserts the save-or-discard outcome
<!-- AC:END -->
