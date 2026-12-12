---
id: TASK-43102
title: Decide whether a Canvas policy read made while storage is paused is admitted
status: In Progress
assignee:
  - '@codex'
created_date: '2026-11-29 10:24'
updated_date: '2026-12-10 19:21'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - backup-recovery
  - canvas
  - tests
dependencies: []
references:
  - Tests/Backup_Recovery/test_canvas_policy_maintenance.py
  - tldw_chatbook/config.py
  - tldw_chatbook/Canvas/config_policy.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Five nodes of `Tests/Backup_Recovery/test_canvas_policy_maintenance.py` fail on dev (seen at ad116fca2a, 2026-11-29, alone and at `-n 4`):
- `test_canvas_policy_preserves_enabled_state_across_native_backup_pause[resume]`, `[explicit]`, `[external]` and `[dispose]`: "paused native config read was admitted";
- `test_native_backup_preserves_existing_canvas_consumers[before_hook]`: with storage paused before the Canvas close hook runs, the runtime still reports Canvas as enabled.

Since 5e56aac410 (2026-09-19, TASK-32804.1) a warm config read is served from the cache without the storage admission handshake. A Canvas policy read made while storage is paused is therefore admitted, if the config cache is warm. These nodes (b5251e9a6e, 2026-09-16) pin the opposite: that such a read is refused with `storage_locally_paused` and that Canvas then reads as not enabled until the pause ends, without being latched off. With only that bypass disabled, all 12 nodes of the file pass, and so do the 10 of `test_canvas_policy_worker.py` (TASK-41033).

The refusal was chosen: TASK-32562's record, added by the commit that added these tests, calls the reviewed correction "distinguish only exact temporary native pause as unavailable (deny effects, no permanent disable)" and says "Preserve existing uncoordinated read-error/native-pause fail-closed tests". 5e56aac410 changed that three days later with no recorded decision about it: it argues that the handshake protects the file and cache build, not a cached read, and does not mention a pause. TASK-32804.1 and ADR-126 do not settle the paused case for a config read. The open question is whether to keep that change.

During a coordinated pause Canvas effects are still denied, because `_canvas_enabled` returns False once the close hook runs. With only the direct-read assertion relaxed, the four `[resume|explicit|external|dispose]` nodes pass. What differs today is the window before the close hook runs (the `before_hook` node) and what a direct config read answers.

The two options:
- **Keep the warm read.** A policy read during a pause answers from the cache, with the value in effect before the pause. The tests then pin what a paused read returns instead of that it is refused. This reverses the correction TASK-32562 recorded: Canvas effects stay available when a pause starts before the close hook has run.
- **Make the Canvas policy read honour the pause.** This restores the recorded behaviour: effects are denied in that window too. The policy read pays an admission check again, or a cheaper pause check, on its own path only.

The file is on no pull-request lane.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The decision is recorded, with its reason, in the task notes or an ADR
- [x] #2 Every node of Tests/Backup_Recovery/test_canvas_policy_maintenance.py passes at `-n 4` and states the decided behaviour; a changed product behaviour is shown red first
- [x] #3 What a Canvas policy read returns while storage is paused, with a warm and with a cold config cache, is covered by a test
- [x] #4 A warm config read outside the Canvas policy path stays as cheap as it is now
- [x] #5 The nodes run on a pull-request lane, or the task notes say why not
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Restore the recorded TASK-32562 contract for the Canvas execution policy only: a native storage pause denies Canvas effects until resume and does not latch a disable. Preserve the ordinary warm config cache. 2. Verify the current unmodified failures, both warm and cold Canvas reads, before-hook consumers, resume, and the independent warm ordinary-config read. Check the exact startup and stock polling paths. 3. Run the whole maintenance suite with four workers plus the cross-cutting canvas order, worker, and settings controls. Record the required lane that selects each case. ADR required: no new ADR. ADR paths: backlog/decisions/126-complete-local-backup-and-recovery.md and backlog/decisions/121-local-versioned-canvas-artifacts-and-browser-sandbox.md. Reason: restore the previously reviewed execution gate while preserving configuration caching and existing ownership.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Restore the Canvas-specific decision recorded in TASK-32562. While the process holds an active local storage pause, a Canvas execution read raises the exact storage_locally_paused error. Runtime callers temporarily deny effects, preserve the existing graph and recover on resume. The public lock-free local_pause_active predicate catches the interval before the Canvas close hook runs. Generic warm config reads retain their existing cache. A foreign backup request that is waiting for the app's startup lease cannot begin capture. During that interval a warm observation may complete, while a real cold config operation goes through native admission. The existing off-loop maintenance poll observes the foreign request and owns the transition to local pause. Real effect admission is unchanged. Existing ADR-126 and ADR-121 apply.

On dev with the original product, 5 of 12 maintenance cases failed (resume, explicit, external, dispose and before_hook). All 12 passed at -n 4 with the correction (10.71 s), and the complete 10-case worker file passed serially (39.74 s), including nonblocking polling on each busy config lock. All 15 config-order cases passed, including explicit warm and cold cache refusal and ordinary warm config access during the same pause. The three generic warm-cache guards passed. The 11 view-binding cases passed on the combined PR tree (20.12 s), including its two original pause failures. Removing only the corrected reader's local pause check broke the real bind and materialize assertions again.

On an enrolled native profile, a warm ordinary read and a warm Canvas read each performed zero opens, path stats, config locks and native gate probes. A real request held behind the startup lease left the warm observer available, rejected a cold operation and could not enter capture. Canceling the request restored normal reads. A synchronous probe of that native request cost about 2 ms per read. A full participant cost about 15 ms. Rechecking either on every warm render would duplicate the existing off-loop poll.

PR #3995's actual dev smoke selector (combined tree 9460e1434e, 25 targets) runs all 15 config-order cases and three stock poll test families. The 12 maintenance cases and 11 view-binding cases fall outside this PR's bounded selection and were separately run in full. No lane rule changed. The task remains In Progress pending hosted verification.
<!-- SECTION:NOTES:END -->
