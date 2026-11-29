---
id: TASK-43080
title: >-
  Console trace: refuse INSERT OR REPLACE over an existing surface node or
  segment
status: To Do
assignee: []
created_date: '2026-11-29 07:39'
labels:
  - console
  - trace
  - database
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The ChaChaNotes v90 replacement lineage trigger (TASK-42130) decides lineage from each node's stored segment and sequence. That rests on write-time guards: one node per segment sequence, each node's predecessor checked at insert, and nodes and segments that never change (console_trace_surface_nodes_no_update, console_trace_segments_no_update) and are deleted only through the GC-authorized delete triggers. INSERT OR REPLACE and REPLACE INTO bypass both kinds of guard: the conflicting row is deleted and a new one inserted, and SQLite fires no delete trigger for a REPLACE while recursive_triggers is off (confirmed 2026-11-28 on a two-trigger table: UPDATE and DELETE were refused, both REPLACE forms succeeded). No product code issues REPLACE on a console_trace_* table today, so nothing is broken, but the immutability that the lineage trigger, the reader and trace GC rely on holds only by that convention. The same gap bypasses the GC delete authorization, which predates TASK-42130.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 An INSERT that would replace an existing surface node, by node_id or by (segment_id, sequence), is refused whatever its conflict clause
- [ ] #2 An INSERT that would replace an existing trace segment by segment_id is refused whatever its conflict clause
- [ ] #3 Ordinary inserts, trace GC deletes and the replacement lineage refusals behave as before, shown by the existing trace and refusal tests
- [ ] #4 The guard ships as a ChaChaNotes migration with the trigger census, recovery catalog and restore sandbox updated
<!-- AC:END -->

## Identity

Filed 2026-11-29 from the TASK-42130 review (finding M3). The backlog CLI offered TASK-42981; a sweep of every ref's task paths and every worktree found a maximum of 43020; a re-check before commit found 43046, so this task takes 43080.
