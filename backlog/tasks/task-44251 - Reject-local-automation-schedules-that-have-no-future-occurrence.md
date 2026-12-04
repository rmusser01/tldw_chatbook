---
id: TASK-44251
title: Reject local automation schedules that have no future occurrence
status: Done
created_date: 2026-12-02 17:18
priority: medium
references:
- tldw_chatbook/Scheduling/automation_preview.py
- tldw_chatbook/Scheduling/schedule_compute.py
- tldw_chatbook/Scheduling/services/scheduling_service.py
- tldw_chatbook/Scheduling/db/scheduled_tasks_db.py
- tldw_chatbook/UI/Screens/scheduling/forms/automation_definition_form.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:57
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding SCH-03 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Create a local one-time automation dated yesterday or a recurring automation using a syntactically valid cron for February 31 (0 9 31 2 *). Both pass the current form precheck. Preview says “Valid.” and Save reports success. The definition is stored as configured, has no next run and is never armed. The user can leave expecting a scheduled answer that will never arrive.

Reached through Schedules → New automation → local Preview/Save → SchedulingService → ScheduledTasksDB → PriorityQueue.load. Affected code is preview_automation_definition (automation_preview.py:216,220), SchedulingService.save_definition/:2575 and _definition_db_fields_from_preview/:2938, AutomationDefinitionForm._render_preview/:939.

Evidence (measured). schedule-never-arms.py ran the actual public preview/save service, file-backed ScheduledTasksDB and native PriorityQueue. A past timestamp and parseable February 31 cron each returned preview valid, [] next occurrences, zero warnings, save saved, stored next_run_at NULL, configured, queue absent. February 29 cron returned upcoming leap-day runs and armed; tomorrow's one-time control was stored and armed. UI forms validate parseability/croniter.is_valid at automation_definition_form.py:860,877, then explicitly render “Valid.” for an empty valid preview at :939.

Smallest improvement. When creating a local scheduled automation, use the existing computed next occurrence to show a field-specific problem and prevent an acknowledged create with no runnable slot. Apply the same check when a user changes its scheduled time. Keep legitimately completed one-time definitions and online server-owned preview contracts intact. Small validation/presentation change.

Related work. Searched tasks (including Done), archive and drafts for no future/next run, valid empty preview, impossible cron, past time, no occurrence and automation validation. TASK-31711/31800 change displayed past examples. TASK-33641.4 covers an already-fired reminder’s next-run label. TASK-1212 covers absence of handlers. None owns successful creation of an unarmable local automation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Local Preview and Save for a past one-time value or a February 31 cron identify the time or cron field, keep the draft available for correction and create no configured row.
- [x] #2 A future one-time value and a rare but valid February 29 cron both present the real next occurrence and remain armable after reopening the database.
- [x] #3 Existing completed one-time automations can still be viewed; the local validation does not discard the original row when a schedule edit is rejected.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Reject unarmable local schedule drafts at the shared preview/save boundary while retaining viewability of completed runs and support for rare leap dates.

ADR required: no
ADR path: N/A
Reason: Enforce the existing scheduling ownership, occurrence and notification contracts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Local preview and save address a past one-time value or a February 31 cron at the relevant field and write no row. Future single occurrences and leap-day schedules arm after a native DB reopen. A rejected edit preserved a consumed one-time row and it remained listed. Existing server-facing contracts were retained.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
