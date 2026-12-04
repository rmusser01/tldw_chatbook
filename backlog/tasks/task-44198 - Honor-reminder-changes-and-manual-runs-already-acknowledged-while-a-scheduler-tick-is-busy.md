---
id: TASK-44198
title: Honor reminder changes and manual runs already acknowledged while a scheduler
  tick is busy
status: Done
created_date: 2026-12-02 17:06
priority: high
references:
- tldw_chatbook/Scheduling/scheduler/loop.py
- tldw_chatbook/Scheduling/scheduler/queue.py
- tldw_chatbook/Scheduling/services/scheduling_service.py
- tldw_chatbook/Scheduling/scheduler/handlers/reminder_handler.py
- tldw_chatbook/Scheduling/db/scheduled_tasks_db.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:57
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding SCH-01 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Two local one-time reminders come due in one tick. The first handler is still running when the user disables, deletes, postpones, edits or manually runs the second reminder. The old notification still reaches the inbox after an acknowledged disable/delete/edit. Postponing the one-time reminder immediately consumes tomorrow's saved reminder, marks it complete and removes its next run. Run now can deliver the same occurrence twice.

Reached through Schedules workbench → SchedulingService.update_reminder/delete_reminder/run_reminder_now → SchedulerLoop.tick plus ReminderHandler → native NotificationDispatchService. Affected code is SchedulerLoop._dispatch_due/_still_armable (loop.py:766,795,833,857) and SchedulerLoop.run_reminder_now (line 1256).

Evidence (measured). schedule-stale-probe.py exercises two actual file-backed SQLite stores, production SchedulerLoop, public SchedulingService and native ReminderHandler/NotificationDispatchService. Four interleavings each acknowledged the mutation and delivered the original second reminder. Postpone changed (enabled, tomorrow) into (disabled, no next run, completed). The manual run control produced two inbox entries and two durable run rows for the same second reminder. Unedited control produced one. _dispatch_due pops a batch, _still_armable re-reads only owner/transfer and returns true for a missing row. An on_queue_changed reload cannot revoke entries already popped from that batch.

Smallest improvement. Use the existing pre-dispatch DB re-read to drop reminders that no longer exist, are disabled, or belong to a different scheduled slot. Dispatch the current row when an edit retained that slot. Keep the manual disabled-reminder override and current transfer fences. Small-to-medium change at the scheduler admission boundary.

Related work. Completed TASK-18938 AC6 promises no duplicate delivery of a manually run pending occurrence. The captured-due-batch case regresses that guarantee. TASK-23101 only covers disabled row presentation, TASK-37032 serializes form saves and ADR-112 transfer checks cover owner changes. Searched live, Done, archive and drafts for _still_armable, due list/snapshot, paused/disabled/deleted reminder, postponed, manual run and double firing. No open owner covers stale batch delivery.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With the first of two due reminders held, disabling or deleting the second through SchedulingService produces zero second-reminder ledger entries and inbox notifications.
- [x] #2 Postponing the second one-time reminder keeps the new future next_run_at and enabled state without firing early. Editing its title or body while retaining the slot delivers the updated content once.
- [x] #3 Run now after the due batch is captured delivers one notification and one run ledger row for that occurrence. Existing manual-on-disabled and server-ownership cases still pass.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Reproduce edits, deletion and a manual run after a due batch is selected. Revalidate the scheduled occurrence and serialize manual admission per reminder.

ADR required: no
ADR path: N/A
Reason: Enforce the existing scheduling ownership, occurrence and notification contracts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
A scheduled tick re-reads the occurrence, enabled flag and live reminder payload immediately before admission. Two due reminders were interleaved with acknowledged disable, delete, postpone, manual run and content edit through SchedulingService. Only eligible current deliveries produced an inbox row and run. Rechecking the stored occurrence covers the manual-run case without an extra cross-handler lock.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
