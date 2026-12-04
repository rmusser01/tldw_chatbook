---
id: TASK-38731
title: Optional-deps tests disagree with pyproject's extras
status: Done
created_date: 2026-11-04 02:52
labels:
- follow-up
- tests
- packaging
priority: low
references:
- Tests/Utils/test_optional_deps.py
- pyproject.toml
assignee:
- '@codex'
updated_date: 2026-12-02 21:46
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev d204ddce70 (2026-11-03), `Tests/Utils/test_optional_deps.py::test_optional_feature_metadata_covers_pyproject_extras` and `::test_subscriptions_extra_declares_beautifulsoup_dependency` fail when run alone. Either the optional-feature metadata or pyproject.toml's extras have drifted.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both tests pass on dev, with whichever side drifted brought back in line
- [x] #2 The task notes record which extras or features changed
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Reconcile the existing optional-feature contract tests with the package extras and verify both discovery and the reduced-dependency process.

ADR required: no
ADR path: N/A
Reason: Align installation tooling with the existing package metadata.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The ONNX Meetings engine and BeautifulSoup were promoted to base dependencies. Removed the obsolete diarization_onnx extra and its unusable recovery command. Tests now assert the core ONNX requirements and the core BeautifulSoup contract from ADR-360. The remaining optional feature registry matches every declared extra.
Updated the selected Meeting owner tests to use the admitted test profile. Two real display-name overrides use isolated admitted profiles. The voiceprint check uses log source names to identify audio messages. All 134 Meeting owner cases and 45 optional-dependency and Higgs installer tests passed together.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
