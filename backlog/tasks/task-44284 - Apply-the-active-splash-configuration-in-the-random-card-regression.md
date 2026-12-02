---
id: TASK-44284
title: Apply the active splash configuration in the random-card regression
status: Done
created_date: 2026-12-02 17:20
priority: low
references:
- Tests/Utils/test_startup_polish_regressions.py
- tldw_chatbook/Widgets/splash_screen.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:53
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding QA-02 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Run the named repository test against the audited dev revision in a disposable checkout. The test samples the default registry and fails before proving the configured missing-card fallback.

Reached through Startup polish tests → SplashScreen constructor → active-card filtering. Affected code is test_random_splash_selection_skips_missing_active_card_definitions and SplashScreen.load config.

Evidence (measured). The test stub provides values only for individual key requests. The production loader reads a whole splash_screen section and applies defaults to an empty section. The recorded choice contained the default registry pool.

Smallest improvement. Supply the section using the active reader contract and assert the observed admissible choices.

Related work. Searched the exact test, effect selection and configuration reader. The card rendering tasks cover a different behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The regression feeds one missing and one valid preset through the actual configuration shape.
- [x] #2 Only the valid configured preset reaches random choice; a disabled fallback would fail the test.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Exercise whole-section splash settings and prove the active-card filter and fallback assertions.

ADR required: no
ADR path: N/A
Reason: Repair regression fixtures while preserving production behavior and the existing ownership contracts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The test supplies the whole splash section. Disabling the known-card filter put the missing card back in the recorded random pool and failed the assertion.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
