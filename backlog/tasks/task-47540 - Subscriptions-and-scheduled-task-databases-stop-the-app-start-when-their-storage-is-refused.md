---
id: TASK-47540
title: Subscriptions and scheduled-task databases stop the app start when their storage is refused
status: To Do
assignee: []
created_date: '2026-12-17 14:55'
updated_date: '2026-12-17 20:48'
labels:
  - bug
  - backup
  - startup
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the #4262 review (TASK-47119, 2026-12-17, dev d7cbd948e2). On a restored (bound) profile whose `[database] subscriptions_db_path` or `scheduled_tasks_db_path` cannot be opened at start, `TldwCli()` fails in its constructor: `_wire_watchlists_and_notifications_services` builds `SubscriptionsDB` (`app_service_wiring.py` ~2611) and `ScheduledTasksDB` (~2711) with no guard, and `app_entry.py` constructs the app outside any handler. Two refusals are known:
- `RecoveryRequired('storage_scope_not_enrolled')`: the path is outside the restored folders.
- `PrivatePathError` (`unsafe_parent`): the path is inside them, but its folder does not exist (`missing_parent` for subscriptions, `missing_directory` for scheduled tasks). Found by the round-2 review probe; it comes from the private-SQLite parent check and probably predates TASK-47119.

Every launch then dies with a traceback before any UI. This is a total lockout, hence priority high. There is no way back inside the app, and editing config.toml by hand does not help: any byte change to a Replace-bound profile's config stops every start (`replacement_identity_unverified`, TASK-47121), and a hand-edited isolated profile stops opening from Restored profiles. The workspaces DB and the notifications DB already degrade at the same point.

TASK-47119 refuses an outside, relative or non-path value written through the app. It does not check that the folder exists; its copy asks for a folder that already exists. A value saved by an older build, or an inside path whose folder is missing, still stops the start.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With either path refused at start (outside a bound profile's restored folders, `storage_scope_not_enrolled`, or inside them with a missing folder, `unsafe_parent`), the app starts and the rest of the app works; watchlists or schedules are unavailable, not silently backed by a store that loses what the user creates.
- [ ] #2 The user is told which feature is unavailable and how to get it back.
- [ ] #3 A child-process start test with a negative control pins each of the two keys, for both refusals (`storage_scope_not_enrolled` and `unsafe_parent`).
<!-- AC:END -->
