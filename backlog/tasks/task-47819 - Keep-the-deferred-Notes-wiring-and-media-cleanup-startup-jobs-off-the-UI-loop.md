---
id: TASK-47819
title: Keep the deferred Notes wiring and media cleanup startup jobs off the UI loop
status: To Do
assignee: []
created_date: '2026-12-20 04:15'
updated_date: '2026-12-20 04:15'
labels:
  - performance
  - startup
  - follow-up
dependencies:
  - TASK-47818
references:
  - tldw_chatbook/Notes/agent_lessons.py
  - tldw_chatbook/app_service_wiring.py
  - tldw_chatbook/app_lifecycle.py
  - tldw_chatbook/app_startup.py
  - Tests/Performance/test_app_startup_performance.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two jobs that the App schedules 5 s after start hold the UI loop. The compact-setup gates were the only CI signal
that caught them. TASK-47818 moved those gates' measured window away from the jobs, because the gates test ownership,
not startup. So nothing now notices when these jobs stall the loop:

- **Notes wiring.** `_deferred_wire_notes_sync_services` runs `_wire_notes_sync_services` on the UI loop. That
  reaches `initialize_agent_lessons_folder`, which opens `db.transaction(immediate=True)`
  (`Notes/agent_lessons.py:281`). IMMEDIATE waits on the busy timeout. TASK-47818 saw a 901 ms step there with 24 ms
  of CPU, on a loaded machine.
- **Media cleanup.** The startup timer points straight at the async `perform_media_cleanup`
  (`app_lifecycle.py`, `schedule_media_cleanup`). Textual runs a timer's callback on the App's message pump, so that
  pump awaits the whole pass, including its thread work, and every App message waits with it, typed keys included.
  TASK-47818 saw one pass take 1,678 ms. This is the pattern TASK-47318 fixed for the DB-size update
  (`test_startup_db_size_update_leaves_the_app_message_pump_free`).

TASK-45832 tried moving the agent-lessons seed onto a worker and dropped it for its costs. A fresh connection's close
runs `wal_checkpoint(TRUNCATE)`, which TASK-34100.16.1 ties to SQLITE_BUSY_SNAPSHOT, and the server-mode seed stayed
on the loop. Any fix here has to keep those protections.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each job's UI-loop and App-pump hold is measured on an ordinary start in a private profile, both idle and with a concurrent writer, with at least 5 runs per condition
- [ ] #2 Neither job holds the UI loop or the App message pump for longer than 100 ms, or the task records with numbers why one must, and the owner accepts it
- [ ] #3 The seed keeps its write-lock ordering and busy-timeout behaviour, and adds no checkpoint-on-close hazard (TASK-34100.16.1)
- [ ] #4 A test holds each job's slow part and shows App messages still run meanwhile, and it fails against the code before the fix
<!-- AC:END -->
