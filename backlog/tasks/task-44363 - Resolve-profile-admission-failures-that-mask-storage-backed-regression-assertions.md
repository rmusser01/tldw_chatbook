---
id: TASK-44363
title: Resolve profile admission failures that mask storage-backed regression assertions
status: Done
created_date: 2026-12-02 17:32
priority: low
references:
- Tests/Audio/test_meeting_owner.py
- Tests/Evals/test_eval_orchestrator_db_path.py
- Tests/Persona_Buddy/test_persona_buddy_config_projection.py
- Tests/TTS/test_kokoro_backend_profile_paths.py
- Tests/TTS/test_speech_tts_settings_ownership_hardening.py
- Tests/Video_Generation/test_config_projection.py
- Tests/LLM_Management/test_snapshot_settings.py
- tldw_chatbook/Backup_Recovery/bootstrap.py
- tldw_chatbook/LLM_Management/snapshot_settings.py
assignee:
- '@codex'
updated_date: 2026-12-02 21:57
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding QA-09 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Run the targeted profile-redirecting cases on an already admitted disposable profile. The cases can stop at source-selection or outstanding-resource admission before they verify meeting names, Evals paths, voice settings, video config, or preference persistence.

Reached through Targeted repository regression → production owner in the named files. Affected code is Private profile selection and storage-backed regression fixtures.

Evidence (requiring investigation). The measured sample still reported raw_source_selection_changed and raw_resources_not_retired after applying a collection-time marker. For the snapshot keep-count case, the existing test returned False after redirecting TLDW_CONFIG_PATH, while saving and reopening 37 through the normal owner succeeded in a fresh single-profile process. Separate mounted controls passed with an appropriately selected profile.

Smallest improvement. Choose one representative from each refusal class, run in an interpreter where its fixture path is selected before the first import, then repeat with its existing redirection. Repair only proven harness failures; record any failure remaining under identical profile ownership separately.

Related work. Regression follow-up to completed TASK-33370. Open TASK-35339 concerns the specific shared Internal_Prompts scratch_config fixture; these residual cases invoke separate per-test redirects or resource ownership. The Image Gen demo node is separately measured in MED-05.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each named test reaches its domain assertion under an admitted disposable profile, or records an independently reproduced production cause.
- [x] #2 Both refusal classes and the snapshot preference round-trip have an unchanged-domain control and preserve the actual recovery checks.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Reproduce both admission refusals in the named tests, select each child profile before import, and exercise the unchanged storage assertions including a real preference reload.

ADR required: no
ADR path: N/A
Reason: Preserve the existing production recovery boundary and isolate test ownership.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
All nine originally failing nodes now select their private profile before imports and exercise their real storage assertions. The unchanged fallback reads, Kokoro rollback, privacy, projection and legacy-data checks pass; the snapshot count 37 was also read from persisted TOML. Both original refusal classes remain enforced by the unmodified recovery code. Eighteen checks passed including the native-contention and late retarget controls.
The affected-contract workflow selects whole modules. Updated their remaining Meeting, Evals, snapshot preference, Persona Buddy, Kokoro and Speech settings cases to use admitted configuration and real isolated storage. The manager comparison starts each chosen profile in its own process. Existing rollback, validation and privacy assertions run against their original owners. All seven selected files passed together, 187 tests.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
