---
id: TASK-44564
title: The custom splash-effect example imports a removed module and its guide points
  to the wrong directory
status: Done
created_date: 2026-12-02 18:24
priority: low
references:
- Helper_Scripts/Examples/custom_splash_cards/custom_animation_effect.py
- tldw_chatbook/Utils/splash_animations.py
- tldw_chatbook/UI/Splash_Screens/base_effect.py
- Docs/Architecture/app-shell.md
- AGENTS.md
assignee:
- '@codex'
updated_date: 2026-12-02 19:38
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding SX-08 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

Use the directory named in the app-shell architecture guide or import the actual example under Helper_Scripts/Examples/custom_splash_cards. The guide’s examples/custom_splash_cards path is absent, and the supplied Python example fails before either effect class is defined. Users cannot start customizing the published example directly.

Reached through A developer following the app-shell custom splash card instructions looks up the example directory and imports the supplied FireEffect/RainbowWaveEffect sample into a custom card.. Affected code is custom_animation_effect.py:9 module import and custom cards guidance in Docs/Architecture/app-shell.md:162.

Evidence (measured). systems-legacy-contracts.py ran the actual sample file and observed ModuleNotFoundError for splash_animations. The qualified historical Utils.splash_animations exports only two bracket constants. The live BaseEffect and registration decorator are defined under UI/Splash_Screens/base_effect.py. Git’s file inventory confirms the tracked examples live under Helper_Scripts/Examples/custom_splash_cards.

Smallest improvement. Use the current effect base and registration seam in the sample, and point the two developer guides at the tracked examples directory.

Related work. TASK-333 is Done and its AC #8 explicitly claimed the custom-card directory was corrected; the current guides again show the absent path. That closed documentation task did not cover the executable example’s removed import. TASK-27015 concerns formatter scope.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both documentation paths resolve to the tracked example and a developer can import the supplied effect classes in the supported Chatbook environment.
- [x] #2 An offline smoke test instantiates a supplied custom effect and obtains a frame through the documented registration path.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: N/A. This restores the established splash effect/plugin contracts. Import the documented custom effect sample through the current registry, run its three example classes at two sizes and fix the developer navigation to the tracked examples.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Both developer guide paths now resolve to the tracked source example. Importing the module registers all three sample classes with the production effect registry; the smoke test obtains visible frames at 60×18 and 80×24. The expanded execution exposed and fixed a missing random import in ParticleEffect as well. Ruff and whitespace checks passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
