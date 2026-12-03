---
id: TASK-44199
title: Keep scheduled reminder inbox writes off the UI event loop
status: Done
created_date: 2026-12-02 17:06
priority: medium
references:
- tldw_chatbook/Scheduling/scheduler/handlers/reminder_handler.py
- tldw_chatbook/Notifications/notification_dispatch_service.py
- tldw_chatbook/Notifications/client_notifications_db.py
- tldw_chatbook/app_service_wiring.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:57
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding SCH-02 on 23b402e74f47f5f5377f5829dd376da8396a945c.

A local scheduled reminder fires while another connection holds an inbox write transaction. A slow database or profile admission can also delay the synchronous store call. The event loop cannot handle UI timers, keys or other callbacks until the notification write settles. The normal async handler awaits no worker for the canonical store.

Reached through AppServiceWiring creates the native ReminderHandler (app_service_wiring.py:2746) → SchedulerLoop.dispatch_reminder → ReminderHandler.handle → NotificationDispatchService.dispatch → ClientNotificationsDB.insert_notification. Affected code is ReminderHandler.handle (reminder_handler.py:31), NotificationDispatchService.dispatch (notification_dispatch_service.py:44,59).

Evidence (measured). schedule-inbox-probe.py used actual file-backed ClientNotificationsDB, native NotificationDispatchService/ReminderHandler and a simultaneous normal 300 ms SQLite writer transaction in a separate thread. The 20 ms loop callback ran after 377.79 and 378.02 ms; unlocked control 21.03 ms (11.67 ms handler). Each case persisted exactly one notification. This is a controlled contention experiment; production contention frequency and keyboard latency were not measured.

Smallest improvement. Move the canonical file-backed settings/read and inbox write into the existing finite-worker pattern and marshal transient notification delivery back to the UI thread. Preserve dispatch policy, in-memory store thread affinity, failure handling, single-write behavior and teardown admission. Medium change across the reminder and dispatch seam.

Related work. Searched live, completed, archived and draft backlog for NotificationDispatchService, reminder_handler, notification dispatch/inbox blocking, SQLite and event-loop latency. Completed TASK-36931 offloads inbox screen list/read/dismiss; TASK-31507 isolates heartbeat and emergency-stop I/O; TASK-33620.15.24 covers storage admission before scheduler dispatch. TASK-33283 concerns SchedulingService/SyncEngine and pane refreshes, not producer-side ReminderHandler delivery.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 During deliberate write contention in the real file-backed inbox, a separate event-loop callback fires before releasing the lock. The reminder persists exactly once after the writer releases it.
- [x] #2 Transient notification callbacks execute on the app event-loop thread; category gating, disabled persistence and the in-memory fallback retain their existing behavior.
- [x] #3 A shutdown or cancelled waiter does not leak a worker-owned SQLite handle or duplicate the delivered reminder.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Observe the execution thread for the native reminder inbox insert. Preserve completion, exceptions and cancellation semantics while moving durable I/O off the event loop.

ADR required: no
ADR path: N/A
Reason: Enforce the existing scheduling ownership, occurrence and notification contracts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Durable file-backed inbox settings and writes use a finite worker; toasts run on the asyncio thread and the worker closes its own connection. Real SQLite lock contention admitted a separate loop callback. Repeated cancellation drains the writer, delivers once and releases that handle. In-memory dispatch retains its original thread.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
