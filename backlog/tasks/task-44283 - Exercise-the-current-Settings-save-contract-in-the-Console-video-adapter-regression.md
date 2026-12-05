---
id: TASK-44283
title: Exercise the current Settings save contract in the Console video adapter regression
status: Done
created_date: 2026-12-02 17:20
priority: low
references:
- Tests/Chat/test_console_generate_video.py
- tldw_chatbook/UI/Screens/settings_screen.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:53
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding QA-01 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Run the named repository test against the audited dev revision in a disposable checkout. The test exits before checking that the newly saved adapter is available to Console.

Reached through Console video regression test → Settings save worker. Affected code is test_successful_settings_save_rebuilds_adapter_and_console_uses_same_instance and SettingsScreen._settings_save_video_gen_worker.

Evidence (measured). The targeted node raises TypeError for missing submitted. The actual Settings action passes draft_values, warnings and submitted at settings_screen.py:10026; the test manually calls __wrapped__ with two payload arguments.

Smallest improvement. Use the real save entry point or pass the submitted snapshot from the same builder as the real action.

Related work. A search for the node, save worker and stale submitted argument found no matching open task.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A settings change reaches the rebuilt adapter from a Console video call.
- [x] #2 The regression test fails when Console retains the pre-save adapter and passes with the live save contract.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Drive the current Settings save event in the Console video regression and mutation-check the adapter refresh.

ADR required: no
ADR path: N/A
Reason: Repair regression fixtures while preserving production behavior and the existing ownership contracts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The real save worker receives its submitted SettingsDraft and the Console uses the rebuilt registry. Removing the reset failed the adapter identity assertion.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
