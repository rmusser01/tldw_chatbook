---
id: TASK-47122
title: A restored profile's store outside its binding fails to open with no message
status: To Do
assignee: []
created_date: '2026-12-14 07:49'
updated_date: '2026-12-17 20:48'
labels:
  - backup-recovery
  - ux
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-47119. On a profile restored from a backup (a bound profile), Settings ▸ Storage and the other config writers can still save a managed location outside the folders the restore covered. TASK-47119 kept that write, because the start completes and there is an in-app way back: setting the path back and restarting restores the owner. But nothing tells the user that this is what happened.

Evidence (TASK-47119 probe, 2026-12-14): child-process headless app starts (`TldwCli` with `run_test`) with an isolated HOME, XDG dirs and `TLDW_CONFIG_PATH`, the profile bound to its config file and user dir.
- With `[database] chachanotes_db_path` outside the binding:
  - the app reached ChatScreen;
  - `app.chachanotes_db` and `app.notes_service` were None;
  - the log carried `RecoveryRequired` / `storage_scope_not_enrolled` from the DB layer;
  - no `App.notify` call was made, recorded by wrapping `TldwCli.notify`, through the boot worker gate's drain plus 2 s.
- `media_db_path` behaved the same way.
- The model cache dir and Chatterbox voice dir owners raise `RecoveryRequired('storage_scope_not_enrolled')` only when used.

A user sees notes, chats or media missing with no reason and no pointer to Settings ▸ Storage. The User Guide now explains it (Settings ▸ Data & Privacy ▸ Storage), but the app does not.

Worth weighing with the message: refusing such a write before it is saved, as TASK-47104 does for the data folder, rests on the same startup-contract line ("No config edit silently remaps storage") and would prevent the silent break rather than explain it. A message is still needed for a path changed outside the app.

Update (TASK-47119 review round 1, 2026-12-17): the app's writers now refuse a `[database]` path outside a bound profile's binding before it is saved, so for databases this task covers only a path saved by an older build. (Editing a restored profile's config.toml by hand is not a way in: a Replace-bound profile then refuses every start, TASK-47121, and an isolated one stops opening from Restored profiles.) Two of those, `subscriptions_db_path` and `scheduled_tasks_db_path`, stop the start instead of degrading; that is TASK-47540. The model cache and TTS voice folders still save outside and degrade only their owner, as described above.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 When a store or owner is refused at start because its configured path is outside a restored profile's folders, the user is told what happened and what to do (set the path back in Settings ▸ Storage, or the named setting, then restart)
- [ ] #2 A child-process headless start test, with the path outside a bound profile's binding, pins the message, with a negative control
- [ ] #3 An ordinary (unbound) profile's store failures keep their current messages
<!-- AC:END -->
