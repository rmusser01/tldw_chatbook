---
id: TASK-37330
title: Restore Research Runs artifact loading through the real scope contract
status: Done
created_date: 2026-10-29 00:56
labels:
- research
- bug
- service-contract
priority: medium
references:
- tldw_chatbook/UI/Research_Modules/research_controller.py
- tldw_chatbook/Research_Interop/research_scope_service.py
assignee:
- '@codex'
updated_date: 2026-11-24 16:36
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Allow Research Runs to display its persisted artifacts through the real scope service. The current controller-service boundary rejects the artifact request before its content can render, while permissive service doubles do not detect the incompatibility.

**Evidence:** During mounted TASK-37267 fixture setup on baseline `8fbc9d2e1d91c31654742736f652d173b07b3ea9`, the real Local bundle method chain reached artifact loading and raised `TypeError` before the timer assertion. This is retained as an invalid timer probe, not evidence that refresh failed. Source inspection confirms the controller's positional request conflicts with the real scope's keyword-only contract; blame predates this branch. A real Load Bundle button journey has not yet been qualified for this separate defect. Receipts and qualifications belong to the [implementation QA](../../Docs/superpowers/qa/2026-10-28-textual-followups-implementation.md).

**Existing owners:** [TASK-16483](<task-16483 - Readable-bundle-and-artifact-inspection-in-the-Research-window.md>) delivered readable/default artifact presentation using a permissive fake-service auto-load test. [TASK-21127](<task-21127 - Research runs - per-op leaked connects and loop-side periodic reads-writes while a run is active.md>) owns executor/connection behavior. [TASK-19300](<task-19300 - Make-research-runs-durable-resumable-jobs.md>) owns durable execution and reopening from the separate Artifacts destination. [TASK-37267](<task-37267 - Keep-Research-Runs-refresh-tied-to-its-current-source-and-selection.md>) owns timer/source publication and deliberately leaves this call contract unchanged. Research Studio output work is a distinct surface under ADR-322. No discovered task version or ref/worktree implementation owns this specific correction at the recorded snapshot.

**ADR assessment:** New ADR expected: no; ADR path: N/A. Existing [ADR-033](../decisions/033-application-session-state-ownership.md), [ADR-315](../decisions/315-local-research-execution-engine.md) and [ADR-322](../decisions/322-research-workspace-authority-and-screen-boundaries.md) retain the window/controller/service boundaries. Correct the caller to the existing contract; do not introduce a second artifact store, change the service API, or broaden into execution durability or Workspace outputs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Loading a real Local run's bundle through the mounted Runs action displays its actual default report artifact without a calling-convention error or source change.
- [x] #2 Choosing a specific persisted artifact displays the correct selected run/artifact content through the real scope boundary.
- [x] #3 Targeted contract and mounted tests expose incompatible controller-service calls; permissive doubles cannot mask a mismatch with the real scope API.
- [x] #4 Missing/unavailable artifact behavior and service executor ownership retain their established outcomes; no server fallback or storage/durability change is introduced.
- [x] #5 Loaded bundle and artifact text, including the artifact name in the status line, renders literally: bracketed words (a claim's `[supported]` status, the `[truncated]` marker, link text) stay visible, and an unmatched closing tag such as `[/x]` neither raises nor leaves a previous artifact on screen.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/322-research-workspace-authority-and-screen-boundaries.md
Reason: Restore the controller call to the existing Runs scope contract. The scope and executor continue to own artifact reads.

1. Confirm on origin/dev that `ResearchController.get_artifact` passes `run_id`/`artifact_name` positionally to the keyword-only `ResearchScopeService.get_artifact` (TypeError on every artifact load).
2. Add regression tests that fail on dev: a contract test checking every controller call against an autospec of the real scope service; a controller test over the real scope plus a real SQLite `LocalResearchService`; a mounted ResearchScreen test pressing Load Bundle and Load Artifact.
3. Pass the arguments by keyword in the controller (no service API change).
4. Make the permissive test doubles keyword-only like the real API, and route the TASK-37267 payload helper through the fixed controller.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Fixed: `ResearchController.get_artifact` (tldw_chatbook/UI/Research_Modules/research_controller.py) now calls the scope with `run_id=`/`artifact_name=` keywords, matching `ResearchScopeService.get_artifact`'s keyword-only contract. The scope service, storage and executor paths are unchanged.

Tests:
- New `Tests/UI/test_research_artifact_scope_contract.py`: every controller method is called against `create_autospec(ResearchScopeService, instance=True)`, so a double more permissive than the real API cannot hide a mismatch (AC3); the controller loads `report.md`/`notes.md` for the right runs and `None` for a missing name through the real scope and a real SQLite `LocalResearchService` (AC2, AC4); a mounted `ResearchScreen` selects a Local run, presses Load Bundle (default `report.md` paints, source stays local), then Load Artifact for `notes.md` (that run's content only) and a missing name (`current_artifact` None) (AC1, AC2, AC4).
- `Tests/UI/test_research_screen.py`: `FakeResearchScopeService.get_artifact` and the auto-load test's replacement are now keyword-only like the real API (the positional fake is what hid this defect).
- `Tests/UI/test_research_run_refresh_publication.py`: `_payload` loads the artifact through the controller instead of working around this defect.

Evidence (Windows, private-profile runner, base origin/dev 647f3e6484): the new file with dev's controller: 3 failed, 9 passed (`TypeError: ResearchScopeService.get_artifact() takes 1 positional argument but 3 positional arguments ...`, plus the autospec `too many positional arguments`); with the fix: 12 passed. The new file plus `test_research_screen.py`, `test_research_run_refresh_publication.py` and `Tests/Research/test_research_scope_service.py` with `-n 2`: 84 passed, 3 failed; the 3 (`test_research_window_engine_start_builds_engine_from_app_service`, `test_window_engine_start_passes_paper_fn_only_when_toggle_on`, `test_window_engine_start_passes_configured_pipeline_params`) fail the same way on unchanged dev here (engine-start wiring, unrelated). `Tests/Architecture/test_module_size_ratchet.py` 215 passed; ruff gate passed.
- CI follow-up (2026-12-11): the PR's light-tier smoke ran `Tests/UI/test_research_screen.py` (edited here): 3 failed, the same 3 on dev's own code. `_start_local_engine` reads the engine params through the guarded config readers; under the per-test config redirect that read fails closed with `RecoveryRequired: raw_source_selection_changed` (the cause PR #4134, TASK-45970, open, fixes for the Watchlists files), the window logs "Research engine params unavailable" and never builds the engine. The three engine-start tests now carry `@pytest.mark.bootstrap_profile` (per node, as TASK-32873 did). Locally with `run_private.py`, the PR's three test files: 63 passed.
- Scope correction: Server artifact loads raised the same `TypeError` (the scope's keyword-only boundary fails before it picks a backend) and are restored too. The scope forwards `(run_id, artifact_name)` positionally to `ServerResearchService.get_artifact(session_id, artifact_name)`, which fits, but no test here drives the real `ServerResearchService`.
- Review follow-up (2026-12-11), AC5: with the `TypeError` gone, real report and claims text reaches `#research-artifact-detail` for the first time, and that Static parsed it as Textual markup. Every `[word]` vanished (a claim's `[supported]`/`[unverified]` status, link text, the `[truncated]` marker), and an unmatched `[/x]` raised inside `update()`; `_render_artifact_detail` swallows that, so the previous artifact stayed on screen under "Loaded research artifact X.". `#research-artifact-detail` and `#research-bundle-detail` (which shows the run query) are now `markup=False` (CLAUDE.md markup rule). New mounted `test_mounted_bundle_and_artifact_text_renders_literally` loads a run whose query is `Is [draft] text kept?`, whose report holds link text and runs past the 8000-character cap, plus `claims.json`, then `notes.md`, then `closing.md` (`a [/x] b`), and asserts each renders literally and the last replaces the notes. On the branch without the change it fails at the bundle query (`Query: Is  text kept?`); with only the bundle fix it fails at the report's link text. New `test_every_public_controller_call_is_in_the_contract_table` enumerates `ResearchController`'s public async methods against the hand-kept `_CONTROLLER_CALLS` (plus `stream_run_events`, tested separately), so a method added later fails until it is listed. The engine-start comment now cites PR #4134 (TASK-45970, open) instead of treating TASK-45970 as merged.
- Evidence (2026-12-12, private-profile runner): the contract file 14 passed; it, `test_research_screen.py`, `test_research_run_refresh_publication.py` and `Tests/Research/test_research_scope_service.py` with `-n 2`: 89 passed. Size ratchet 215 passed; ruff gate passed; `scripts/check_markup_interpolation.py` OK.
- Review pass 2 (2026-12-12): `#research-status` is markup-on too, and "Loaded research artifact {name}." was newly reachable (the TypeError fired before it). A `[word]` in an artifact name vanished; an unmatched `[/x]` raised inside `Static.update`, `set_status_line` swallowed it, and the old status stayed painted while `status_message` changed. `#research-status` is now `markup=False`; no `_set_status` message uses intended markup (the one bracketed message, "Check [SearchSettings] in your config.", is literal and now shows the section name). The mounted markup test now loads `stale [/x].md` and `odd [x].md` and asserts the PAINTED status. Without the change it fails: the painted status stays "Loaded research artifact closing.md." after `stale [/x].md`, and an earlier probe name, `odd [x] [/x].md`, painted as `odd  .md`. With it, the contract file: 14 passed; `check_markup_interpolation.py` OK; ruff gate passed.
- TASK-21511 continuation: mounted SQLite regression `test_runs_loads_default_and_explicit_artifacts_from_sqlite` added and `_payload` updated to load through `window.load_selected_run_bundle()`. ADR-322 continues to govern the boundary.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
