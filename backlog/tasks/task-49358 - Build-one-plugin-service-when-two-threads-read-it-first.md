---
id: TASK-49358
title: Build one plugin service when two threads read it first
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 23:35'
labels:
  - bug
  - plugins
dependencies: []
references:
  - tldw_chatbook/app_skill_wiring.py
  - tldw_chatbook/Skills_Interop/local_skills_service.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The app builds its plugin service the first time something reads it. When two threads read it first at the same time, each could build one, and the app and its skills service could then keep different services for the rest of the run. Only one service can own the plugin store: after unlocking one, the other keeps an empty catalog and reports `plugin_owner_busy`, so Console sends would go without the user's plugins even after an unlock. Two threads released together built two services in 375 of 1000 trials. It has not been seen in the running app.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Two threads that read the plugin service first at the same time, one through the app and one through the skills service, get the same service, and only one is built
- [x] #2 The service is still built only on first use, and building it opens no plugin store and starts no worker
- [x] #3 Console Send preparation still recognises the factory the app registered
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Add a test that holds the first build open until the second reader arrives, and see it fail.
2. Build under a lock created with the other skill wiring slots, as the Buddy controller does.
3. Check whether the source facade built on top of the service has the same race.
4. Run the affected tests and preflight.

ADR required: no
Reason: applies the lock pattern of `_build_persona_buddy_controller` to another lazy service.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`_build_plugin_service` in `tldw_chatbook/app_skill_wiring.py` now checks and builds under a lock that `_wire_skill_inputs` creates with the other skill slots. Every path to the service goes through this function, including the factory registered in `_local_skills_callbacks`, so `LocalSkillsService.plugin_service` needs no lock of its own: racing readers there store the same object.

`plugin_source_service` and `plugin_operations` have the same check-then-set shape but were left unchanged. They are read only from coroutines and handlers on the UI loop, with no `await` between the check and the set.

The new test in `Tests/Plugins/test_plugin_context.py` holds the first build open until a second one starts. It failed on the old code with two services built and passes now. It also checks that nothing is written to the profile folder, no worker starts, and the registered factory is still the one the skills service holds. The existing factory test's stand-in app gained the lock.
<!-- SECTION:NOTES:END -->
