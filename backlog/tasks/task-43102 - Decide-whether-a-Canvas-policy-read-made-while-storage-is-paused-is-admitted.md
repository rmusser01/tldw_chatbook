---
id: TASK-43102
title: Decide whether a Canvas policy read made while storage is paused is admitted
status: To Do
assignee: []
created_date: '2026-11-29 10:24'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - backup-recovery
  - canvas
  - tests
dependencies: []
priority: medium
references:
  - Tests/Backup_Recovery/test_canvas_policy_maintenance.py
  - tldw_chatbook/config.py
  - tldw_chatbook/Canvas/config_policy.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Five nodes of `Tests/Backup_Recovery/test_canvas_policy_maintenance.py` fail on dev (seen at ad116fca2a, 2026-11-29, alone and at `-n 4`):
- `test_canvas_policy_preserves_enabled_state_across_native_backup_pause[resume]`, `[explicit]`, `[external]` and `[dispose]`: "paused native config read was admitted";
- `test_native_backup_preserves_existing_canvas_consumers[before_hook]`: with storage paused before the Canvas close hook runs, the runtime still reports Canvas as enabled.

Since 5e56aac410 (2026-09-19, TASK-32804.1) a warm config read is served from the cache without the storage admission handshake. A Canvas policy read made while storage is paused is therefore admitted, if the config cache is warm. These nodes (b5251e9a6e, 2026-09-16) pin the opposite: that such a read is refused with `storage_locally_paused` and that Canvas then reads as not enabled until the pause ends, without being latched off. With only that bypass disabled, all 12 nodes of the file pass, and so do the 10 of `test_canvas_policy_worker.py` (TASK-41033).

Nobody has decided it. 5e56aac410 argues that the handshake protects the file and cache build, not a cached read, and does not mention a pause. TASK-32804.1 and ADR-126 do not settle the paused case for a config read.

The two options:
- **Keep the warm read.** A policy read during a pause answers from the cache. The cached value is the one in effect before the pause, and the Canvas close hook already stops polling during a coordinated pause. The tests then pin what a paused read returns instead of that it is refused. Canvas stays available when a pause starts before the close hook has run (the `before_hook` node).
- **Make the Canvas policy read honour the pause.** Canvas effects stop as soon as storage is paused, as the tests say. The policy read pays an admission check again, or a cheaper pause check, on its own path only.

The file is on no pull-request lane.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The decision is recorded, with its reason, in the task notes or an ADR
- [ ] #2 Every node of Tests/Backup_Recovery/test_canvas_policy_maintenance.py passes at `-n 4` and states the decided behaviour; a changed product behaviour is shown red first
- [ ] #3 What a Canvas policy read returns while storage is paused, with a warm and with a cold config cache, is covered by a test
- [ ] #4 A warm config read outside a pause stays as cheap as it is now
- [ ] #5 The nodes run on a pull-request lane, or the task notes say why not
<!-- AC:END -->
