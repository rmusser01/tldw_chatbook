---
id: TASK-46323
title: Backup keeps saying hands-free voice is running after a failed speech-model lease release
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - backup-recovery
  - speech
  - bug
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When hands-free voice ends, `ConsoleVoiceProcess._settle_speech_model_lease` (`Chat/console_voice_process.py:1213-1222` on origin/dev 87e7233194) releases the managed speech-model lease. If `lease.close()` raises, it returns and keeps the lease held for the life of the process, so Backup fails closed. From then on every Backup is refused, and `release_idle_managed_speech_model` (line 1198-1211) gives the reason `HANDS_FREE_SPEECH_MODEL_IN_USE`, "Hands-free voice is running; run Backup after it ends." (line 39). Hands-free has already ended, so that advice cannot work: only a restart frees the model.

On dev the reason is not yet shown (Backup shows the timeout copy; TASK-43700). PR #4126 (TASK-43700) shows it, and adds restart copy for the other stranded case, a child never confirmed gone. Its "Not covered" list keeps "running" for a failed `close()`.

Source: local review of PR #4126 (TASK-43700), 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 After hands-free ends with a lease whose release failed, Backup's reason says what will free the model (a restart, or a release that is retried and succeeds), never that hands-free is running
- [ ] #2 A live hands-free session still gets "Hands-free voice is running"
- [ ] #3 A test with a lease whose `close()` raises fails on dev and passes with the fix
<!-- AC:END -->
