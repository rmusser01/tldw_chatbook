---
id: TASK-49260
title: Opening Installed after a Remote model install ends the app
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 18:20'
labels:
  - bug
  - lab
  - models
  - ui
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After a model from Lab > Models > Remote finishes installing, pressing **Open Installed** can end the app with `NoMatches: No nodes match 'SelectOverlay' on Select(id='remote-variant-sort')`. Found on 2026-12-24 while reviewing PR 4347, which did not cause it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After a Remote install, opening Installed or any other Models pane for the first time does not end the app
- [x] #2 A finished install shown in a rebuilt or newly opened Remote pane does not end the app
- [x] #3 Open Installed and Configure and use are still offered in each of those cases
- [x] #4 A test through the real Models screen fails without the fix for each case
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce on plain dev and find which user actions re-run the hydration.
2. Pin each hydrate path through the real `LLMScreen`, holding the race window open, and see each fail.
3. Use the existing `PruneSafeSelect` (TASK-1960, TASK-41502, TASK-45810) for the pane's only `Select`.
4. Run the Models and prune-safe tests, the size ratchets and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Two small changes. The screen leaves a Remote view alone when it already shows the finished install, and the pane's only `Select` (the sort choice) is now a `PruneSafeSelect`, which does not raise when it is removed before it has composed.

- **Trigger.** The first time any Models pane opens, the window posts `DeferredViewsMounted`, and the screen then re-applied a finished Remote install to the mounted Remote view. **Open Installed** is the usual way there; choosing any not yet opened pane in the rail took the same path. On plain dev (4588596edd) Open Installed crashed in every run (3 of 3) with no timing help. The report named a remount of the pane, but nothing in the app recomposes this screen today. So a rebuilt screen, and an outcome kept because no Remote view is mounted, are reached only by tests.
- **Cause.** `restore_install_context` mounts new detail rows, then `finish_install` calls `refresh(recompose=True)`. That recompose can prune the new `Select` after it is registered and before it composes. It then gets no children, and stock `Select._on_mount` raises. This is the race of TASK-1960, TASK-41502 and TASK-45810.
- **Second crash, found in review.** When another pane opened while that recompose had the view empty, hydration ran again and `restore_install_context` raised `NoMatches '#remote-model-results'`. The guard in `_hydrate_remote_completed_presentation` stops this, and the needless rebuild behind the reported crash. A new Remote view still goes through both calls, so it needs the `PruneSafeSelect` too.
- **Both hydrate paths** build the same `Select`, so that change covers them. The decline path cannot hit it: both rebuilds happen in one call, so the first rows are removed before their `Select` is registered.
- **Test.** `test_a_finished_remote_install_is_shown_again_without_crashing` in `Tests/UI/test_llm_screen_lab_adoption.py` drives the real screen and view for Open Installed, a rebuilt screen, and an outcome kept while no Remote view exists. The last two hold the race window open and hydrate again while the view is empty. Without the guard all three fail; without `PruneSafeSelect` the last two fail with the reported message.
- **Verified** on dev 4588596edd: the Remote and hydration tests in that file, `test_model_remote_view.py` and `test_model_remote_recommended.py` (85), `test_prune_safe_select.py` and the size ratchets pass, as does preflight. Six tests in `test_llm_deferred_views.py` fail the same way on plain dev on this Mac (`raw_source_selection_changed`). Not checked with a real download.
<!-- SECTION:NOTES:END -->
