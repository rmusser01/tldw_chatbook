---
id: TASK-44288
title: Keep eligible Skill Eval targets visible beyond newer unsupported model rows
status: Done
created_date: 2026-12-02 17:22
priority: medium
references:
- tldw_chatbook/UI/Evals/evals_state.py
- tldw_chatbook/UI/Screens/evals_screen.py
- tldw_chatbook/UI/Evals/skill_eval_panel.py
- tldw_chatbook/DB/Evals_DB.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:15
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding EXT-02 on 23b402e74f47f5f5377f5829dd376da8396a945c.

An eligible evaluation model is older than 200 newer rows whose providers have no chat dispatcher. Both pickers report that no models are configured and the existing target cannot be selected or pass the screen's target validation.

Reached through EvalsScreen builds the generator and judge options through skill_eval_targets at lines 2379 and 3532, and validates the selected target IDs against the same result at line 2404.. Affected code is EvalsViewModel.skill_eval_targets.

Evidence (measured). In a real EvalsDB with one llama_cpp target and 199 newer local_transformers rows, the view model showed the target. After creating one more unsupported row, the DB still returned the target directly and the native picker read returned zero. EvalsViewModel filters after list_models(limit=200) at evals_state.py:160; EvalsDB.list_models applies created_at descending and LIMIT before returning at Evals_DB.py:1637. The empty prompt is in skill_eval_panel.py:47.

Smallest improvement. Filter by the normalized registered providers before applying the picker limit, or page until the required eligible rows are available. Look up saved target IDs directly during validation. Small change in the model read side and regression tests.

Related work. Searched active, archived and draft tasks for skill_eval_targets, list_models(limit=200), target pagination, off-page/older models and Evals picker limits. Done TASK-32832 added eligibility filtering, TASK-32884 teaches users with an actually empty registry, and TASK-1612 raised the separate llama-only model list limit. None covers filtering after the first page.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With one dispatchable target older than 200 unsupported targets, it remains selectable for both roles and a saved selection validates.
- [x] #2 Titles and order for the newest eligible models remain consistent; a database with no eligible model still displays the existing guidance.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Verify eligible models remain reachable behind unsupported records and keep both selectors ordered.

ADR required: no
ADR path: N/A
Reason: Preserve existing evaluation, storage and UI contracts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Selected dispatchable providers in SQLite before the 200-row cap. A valid older model stays available for both selectors with 201 newer unsupported rows. The six targeted test files passed (79 cases). The repository Ruff ratchet passed. No new ADR.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
