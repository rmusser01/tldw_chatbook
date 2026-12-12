---
id: TASK-46321
title: A Backup retried within a second of a refused one is never attempted and waits out its 60 s deadline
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
The app's maintenance monitor (`Backup_Recovery/runtime_maintenance.monitor_app`, line 727+ on origin/dev 87e7233194) polls once a second (`MAINTENANCE_PROBE_INTERVAL_SECONDS = 1.0`, line 689) for a pause request. When it refuses one, for example because the Console composer holds unsaved text, it sets `refused = True` (line 775). It clears that latch only on a poll that finds no request at all (line 745-747). While latched it skips every request (line 748-749).

So if a second Backup starts before the monitor has polled once with no request (that is, within about a second of the first one ending), the monitor never tries it. The user may have saved the draft in between, but the new Backup waits its full maintenance deadline (`capture_service.py:269`, 60 s) and then fails as "could not pause background work in time".

On dev a refused Backup already waits 60 s (TASK-43700), so a retry that quick is unlikely. PR #4126 (TASK-43700) makes the first attempt fail at once with the reason, which invites exactly this quick save-and-retry. Its "Not covered" list names this window.

Source: local review of PR #4126 (TASK-43700), 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A Backup started right after a refused one is attempted: it completes if the refusal's cause is gone, and is refused again with the reason if not
- [ ] #2 A Backup whose request is still the same refused one is still not retried in a loop (no repeated pause and resume cycles)
- [ ] #3 A test that starts a second request within the probe interval of a refused one fails on dev and passes with the fix
<!-- AC:END -->
