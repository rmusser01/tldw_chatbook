---
id: TASK-44287
title: Limit the number of pending conversations in a Character Bench run
status: Done
created_date: 2026-12-02 17:22
priority: medium
references:
- tldw_chatbook/Evals/character_probe/runner.py
- tldw_chatbook/Evals/character_probe/models.py
- tldw_chatbook/UI/Evals/character_bench_editor.py
- tldw_chatbook/UI/Screens/evals_screen.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:51
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding EXT-01 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Start a benchmark with many cards, probes, targets or samples per cell and a small concurrency setting. The editor accepts any positive sample count. Startup allocates a tuple, coroutine, asyncio task and semaphore waiter per grid cell before the first provider result. The UI pays for all queued cells up front even when only one model request may run.

Reached through EvalsScreen._run_character_bench_worker loads the saved grid, then awaits the runner on the Textual event loop.. Affected code is CharacterProbeRunner.run.

Evidence (measured). An isolated call through the native runner and real EvalsDB target with one blocked local fake provider, concurrency 1, observed 100 pending child tasks for 100 cells and 4,000 for 4,000 cells. Cancelling at the first call spent exactly one provider call in each case. Source constructs the whole Cartesian jobs list at lines 217–223 and feeds every job to asyncio.gather at line 253.

Smallest improvement. Use a lazy, indexed grid and a fixed worker window, preserving the existing ordered output and cancelled-cell evidence. Medium effort confined to the runner and its contract tests.

Related work. Searched all tasks, archive and drafts for CharacterProbeRunner, samples_per_cell, character/probe concurrency, queued cells, fan-out and grid limits. TASK-707 covers Word Bench per-row request concurrency. TASK-902 and TASK-32904 govern the separate classic orchestrator. No existing task covers materializing the live Character Bench grid.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With concurrency 1 and 4,000 cells, the number of live conversation tasks stays bounded independently of grid size at the first provider call.
- [x] #2 Multiple targets and samples return the same cell order, seed offsets, per-cell progress and completed/partial/cancelled records as today.
- [x] #3 Cancelling before a worker takes another cell makes no further provider calls and leaves no pending worker tasks.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Drive a blocked 4,000-cell grid through the real runner and replace per-cell task admission with a bounded ordered worker pool. Verify progress, seeds, cancellation and persisted result records.

ADR required: no
ADR path: N/A
Reason: Preserve the existing Character Bench runner and database contract.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
A shared lazy cell iterator feeds at most the configured number of workers. Results retain grid order, cancellation records and progress. The blocked 4,000-cell regression observed 4,001 extra live tasks on dev and at most three with this change, made one provider call, delivered 4,000 progress callbacks and drained every worker. All runner contracts passed. A separate source-token guard also fails on unchanged dev because a storage docstring names the forbidden client.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
