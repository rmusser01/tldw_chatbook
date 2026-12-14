---
id: TASK-47377
title: Run the periodic DB-size update off the App message pump
status: In Progress
assignee: []
created_date: '2026-12-14T17:55:00Z'
labels:
  - performance
  - responsiveness
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Every 120 s the DB-size telemetry runs through `lambda: app.call_later(update_db_sizes)`. Textual awaits a `call_later` callback on the App's message pump, so each tick holds every App message, typed keys included, for as long as the update's stat thread takes to finish. TASK-47318 moved the start-up update off the pump, where that thread took 0.3-2.0 s, and left the periodic one as a follow-up because it had only been read, not measured. This task measures whether a tick delays keys in a running app, idle and while a reply streams, and moves it off the pump only if it does, keeping every backup protection the update carries.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A private-profile measurement shows, per periodic tick, how long the App message pump is held and how long keys typed during the tick wait, idle and while a reply streams, before and after any change
- [ ] #2 If a tick delays keys, the tick no longer runs the update on the App message pump, and the update's maintenance admission, accounting and shielded stat worker are unchanged
- [ ] #3 At most one DB-size update runs at a time, as when the message pump serialized them
- [ ] #4 Shutdown cancels an update a tick started, together with the app's other deferred startup tasks
- [ ] #5 A test that fails before the change pins it, and the timer census still finds the tick's real callback
- [ ] #6 The findings open with wall-clock time per action before and after, and list what was not verified
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read the TASK-47318 notes and the timer census that pins the tick's shim.
2. Extend the TASK-47318 harness: a stand-in provider streaming a long reply, keys typed through several ticks, and a probe that times each key's wait on the App pump and each tick's hold.
3. Measure PR 4213's head (the tick still on the pump), idle and streaming, at least 5 runs per condition.
4. If the tick delays keys, point the interval at the tracked task TASK-47318 added, keep one update at a time, and pin it with a test that is red before the change.
5. Re-measure with the same harness and write the findings, per-action times first.
<!-- SECTION:PLAN:END -->
