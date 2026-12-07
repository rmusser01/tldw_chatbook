---
id: TASK-44289
title: Read a directory skill off the UI event loop when starting a Skill Eval
status: Done
created_date: 2026-12-02 17:22
priority: medium
references:
- tldw_chatbook/UI/Screens/evals_screen.py
- tldw_chatbook/Evals/skill_eval/subject.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:15
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding EXT-03 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Launch any depth of Skill Eval against a local skill directory with many bundle files or slow storage. Before the first provider call, reading SKILL.md, sorting the recursive walk and statting all entries block redraws, input and cancellation on the main event loop.

Reached through Both Skill Eval Run handlers start the async Textual worker at evals_screen.py:2125 and 2184. Its directory branch immediately calls subject_from_directory at line 2703.. Affected code is EvalsScreen._run_skill_eval_worker and subject_from_directory.

Evidence (measured). Native directory snapshot of 8,000 empty bundle files took 163.6 ms. A 10 ms loop heartbeat landed at 163.7 ms, versus 10.6 ms on the empty control and 10.7 ms when that same native snapshot ran off-loop. No model or external service was used. The filesystem walk lives in subject.py:133–140.

Smallest improvement. Await the existing directory snapshot via asyncio.to_thread from the async Evals worker, retaining its current exception, cancellation and provenance behavior. Small change plus focused responsiveness coverage.

Related work. Searched tasks, archive and drafts for subject_from_directory, skill-eval directory scan, event-loop blocking, offloading and worker/persistence terms. Done TASK-32883 handles the empty subject picker. TASK-17964 and TASK-35590 cover project/Console skill discovery outside Skill Eval.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A blocked directory enumeration leaves the Textual event loop able to service a heartbeat and cancellation before model work.
- [x] #2 A completed directory snapshot yields the same ordered file list, subject digest and validation messages.
- [x] #3 Cancelling during the snapshot spends no provider calls and does not publish a run for the abandoned launch.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Run directory snapshot work off the UI loop, and verify cancellation before provider dispatch and stable snapshot content.

ADR required: no
ADR path: N/A
Reason: Preserve existing evaluation, storage and UI contracts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Moved directory snapshotting to a worker thread and recheck cancellation before creating the run or starting a provider. The blocked snapshot test observes the event loop, cancels the live launch, and verifies zero runs and provider dispatches. The six targeted test files passed (79 cases). The repository Ruff ratchet passed. No new ADR.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
