---
id: TASK-47540
title: Subscriptions and scheduled-task databases stop the app start when their storage is refused
status: To Do
assignee: []
created_date: '2026-12-17 14:55'
labels:
  - bug
  - backup
  - startup
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the #4262 review (TASK-47119, 2026-12-17, dev d7cbd948e2). On a restored (bound) profile whose `[database] subscriptions_db_path` or `scheduled_tasks_db_path` points outside the restored folders, `TldwCli()` fails in its constructor with `RecoveryRequired('storage_scope_not_enrolled')`: `_wire_watchlists_and_notifications_services` builds `SubscriptionsDB` (`app_service_wiring.py` ~2611) and `ScheduledTasksDB` (~2711) with no guard, and `app_entry.py` constructs the app outside any handler. Every launch then dies with a traceback before any UI, and the only way back is editing config.toml by hand. The workspaces DB and the notifications DB already degrade at the same point.

TASK-47119 refuses such a path when it is written through the app. A value that arrives another way (a hand edit, a config from an older build) still stops the start.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With either path outside a bound profile's restored folders, the app starts and the rest of the app works; watchlists or schedules are unavailable, not silently backed by a store that loses what the user creates.
- [ ] #2 The user is told which feature is unavailable and how to get it back.
- [ ] #3 A child-process start test with a negative control pins each of the two keys.
<!-- AC:END -->
