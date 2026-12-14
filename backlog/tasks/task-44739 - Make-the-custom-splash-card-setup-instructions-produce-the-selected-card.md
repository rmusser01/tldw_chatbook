---
id: TASK-44739
title: Make the custom splash-card setup instructions produce the selected card
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:53'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'Helper_Scripts/Examples/custom_splash_cards/README.md:16'
  - 'tldw_chatbook/app.py:2385'
  - 'tldw_chatbook/Widgets/splash_screen.py:194'
  - 'tldw_chatbook/Widgets/splash_screen.py:336'
  - 'tldw_chatbook/UI/Splash_Screens/card_definitions.py:7'
  - 'Tests/Widgets/test_splash_animation_playback.py:45'
documentation:
  - Docs/Development/codebase-audit.md
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit splash-discovery (P3).

The guide asks users to copy a TOML card to the per-user splash_cards directory and select its name. With a valid uniquely named static card in each documented isolated config location, the normal SplashScreen constructor accepted the name but logged it was missing and returned the built-in default. Both explicit selection and the random pool consult the built-in dictionary.

Document and test an actually supported custom-card registration route, or implement the advertised file discovery through the existing card lookup owner.

Related work and boundaries

TASK-44564 and PR #3894 fix the Python animation example and registration instructions. The changed guide still tells users to copy TOML files. The separately filed TOML parsing issue also occurs before any runtime selection.

Evidence locations

- Helper_Scripts/Examples/custom_splash_cards/README.md:16
- tldw_chatbook/app.py:2385
- tldw_chatbook/Widgets/splash_screen.py:194
- tldw_chatbook/Widgets/splash_screen.py:336
- tldw_chatbook/UI/Splash_Screens/card_definitions.py:7
- Tests/Widgets/test_splash_animation_playback.py:45
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Following the published custom-card instructions on an isolated profile displays the unique content of a valid static example through the startup SplashScreen.
- [x] #2 The documented selection modes match what the runtime can actually discover. A built-in card and an unknown card still follow their intended paths.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through Helper_Scripts/Examples/custom_splash_cards/README.md and add or run the focused regression before modifying production code.
2. Document and test an actually supported custom-card registration route, or implement the advertised file discovery through the existing card lookup owner.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: The documented selection modes match what the runtime can actually discover. A built-in card and an unknown card still follow their intended paths.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 64 custom splash and configuration tests passed. Every shipped TOML example parsed, and explicit and random selection both rendered the custom content in a mounted startup widget. [Implementation PR #3947](https://github.com/rmusser01/tldw_chatbook/pull/3947).

On December 12, 2026, verified the fix delivered by [#4002](https://github.com/rmusser01/tldw_chatbook/pull/4002) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Widgets/test_custom_splash_card_files.py`, `Tests/Widgets/test_splash_screen_config_read.py`. The existing plan applies. Closing this record changes no architecture.
<!-- SECTION:NOTES:END -->
