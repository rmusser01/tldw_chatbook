---
id: TASK-44323
title: Test guided audio.cpp binary paths against the active argv launch contract
status: Done
created_date: 2026-12-02 17:26
priority: low
references:
- Tests/TTS/test_audio_cpp_guided_launch.py
- tldw_chatbook/TTS/audio_cpp_guided_launch.py
- tldw_chatbook/Utils/path_validation.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:58
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding QA-07 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Run the named repository test against the audited dev revision in a disposable checkout. A production-supported executable filename fails a test that expects the earlier path contract.

Reached through Speech Lab guided-audio launcher regression → validated regular executable → argv-based process creation. Affected code is test_binary_validation_applies_shared_arbitrary_path_security_rules, _validate_binary and validate_path_simple.

Evidence (measured). The focused test created an ordinary executable with punctuation in its name. The validator returned that exact path. validate_path_simple documents the opt-in shell check and the native supervisor uses create_subprocess_exec.

Smallest improvement. Update the regression to exercise the supported argv path and retain checks for genuinely invalid inputs.

Related work. Searched the exact node and guided binary validation tasks. The result is a test contract failure; the probe never executed the fixture.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A valid executable filename containing permitted punctuation is carried as one argument.
- [x] #2 Missing or unusable executables are still rejected; no shell parsing is introduced.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Test-only correction against the current runtime ownership and executable argv contracts.
1. Run the failing tests and inspect the current controller and launcher seam.
2. Exercise retry/clear through the factory and valid or unusable executable paths through argv.
3. Verify adjacent tests and document red/green evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
An executable file with punctuation and spaces now runs through the real default argv-based launcher and reports its exact config argument. Missing paths, directories, and regular files without execute permission still fail validation. All 28 guided-launch tests and eight targeted guided/dictation cases passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
