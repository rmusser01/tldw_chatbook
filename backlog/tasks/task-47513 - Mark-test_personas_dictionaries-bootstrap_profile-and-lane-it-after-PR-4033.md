---
id: TASK-47513
title: Mark test_personas_dictionaries bootstrap_profile and lane it after PR 4033
status: To Do
assignee: []
created_date: '2026-12-14 17:40'
labels:
  - ci
  - tests
  - personas
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in TASK-47123's review (round 1). `Tests/UI/test_personas_dictionaries.py` is red on its own and runs in no PR lane: CI-like (`RUN_NO_CONFIG_PATH=1`, `-n 4`) it gives 70 failed / 10 passed, every failure a call-phase `RecoveryRequired: raw_source_selection_changed` (70 FAILED, no "ERROR at setup of") (its Roleplay mounts read config under the per-test `TLDW_CONFIG_PATH` redirect, as TASK-45970 and TASK-47109 round 2 found for other files). The same 70 ids fail on the base product files (TASK-47109's head plus TASK-47123's behaviour-neutral extraction), so TASK-47123 did not cause it. The file is not in `scripts/ui_pr_gate_census.txt`, and no test in it selects a config of its own. `Tests/UI/test_personas_workbench.py`'s `stub_characters` fixture imports `patch_character_paging` from it, and TASK-47123's book-delete tests import `FakeDictScopeService` and `make_dict_record` from it.

The fix is one line, at the module top: `pytestmark = pytest.mark.asyncio` (line 33) becomes `pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]`. With it all 80 tests passed in the TASK-47123 reviewer's temporary check.

Why it was not fixed in TASK-47123: open PR #4033 (`fix/roleplay-ux-audit-20261206`, another actor; do not touch it) changes exactly that line to the same value, plus assertions and two new test classes in the file, so an edit here would collide at the module top. Draft PR #4149 (`codex/roleplay-usability-20261211`) adds a class-level `bootstrap_profile` on `TestDictionarySettings` and reformats `stub_characters`, but does not touch the module top. Land this after #4033 (if #4033 merges, the marker is already there and only the lane remains; if it closes, add the line here). Then admit the file to the UI PR gate census, whole if its serial time is under the 30 s local convention, otherwise by nodes, raise `MINIMUM_FILES` by the entries added, and run `Tests/CI`.

Update 2026-12-23: TASK-48415 added the marker line (same text as PR 4033). The CI-like whole-file run in AC #1 and the CI lane remain.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Tests/UI/test_personas_dictionaries.py passes whole in CI-like mode (RUN_NO_CONFIG_PATH=1, -n 4)
- [ ] #2 The file runs in a PR lane through the UI PR gate census, with the floor raised to match
<!-- AC:END -->
