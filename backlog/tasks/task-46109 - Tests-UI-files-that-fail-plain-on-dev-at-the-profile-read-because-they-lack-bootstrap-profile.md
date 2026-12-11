---
id: TASK-46109
title: 'Tests/UI files that fail plain on dev at the profile read because they lack bootstrap_profile'
status: To Do
assignee: []
created_date: '2026-12-10 23:00'
labels:
  - tests
dependencies: []
references:
  - Tests/UI/test_audio_cpp_model_library_handoff.py
  - Tests/UI/test_research_sources_screen.py
  - Tests/UI/test_workbench_pane_focus.py
  - Tests/UI/test_personas_character_world_books_screen.py
  - Tests/UI/test_personas_library_scale.py
  - scripts/ui_pr_gate_census.txt
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Some Tests/UI files fail when run plain on dev with RecoveryRequired raw_source_selection_changed because they have no bootstrap_profile marker. No lane runs those nodes, so their reds stay invisible until a PR touches the file and the light tier runs it whole. TASK-44962's burn-down run saw two of them:
- test_audio_cpp_model_library_handoff.py: 76 of its 124 tests fail. It has no file-level marker; its two per-test markers (~2154, ~4041) are on the only nodes scripts/ui_pr_gate_census.txt gates.
- test_research_sources_screen.py (24 tests).
- test_workbench_pane_focus.py: 6 of its 10 tests fail. It has no marker and is not in scripts/ui_pr_gate_census.txt. The same 6 fail on dev ad87944714, de1e1eca1b and 4d35801ee9, as seen in #3981's restack checks of 2026-12-11. B3 (TASK-33910.5) changed one of those tests' F6 assertions (personas-library-rows), and that assertion has never run plain.
- test_personas_character_world_books_screen.py: 7 of its 9 tests fail, with RecoveryRequired at the profile read.
- test_personas_library_scale.py: 4 of its 10 tests fail, with RecoveryRequired at the profile read and one `None == (None, None)` assert.
Both fail the same way on dev 4d35801ee9 and on B3's head 101509dc77, as seen in the 2026-12-11 restack of the B3 follow-up chain. Neither is in the census.

TASK-36381 (Done) repaired the same class for the Settings provider and discovery files. TASK-32908 (open) is the umbrella for Tests/UI not gating PRs. Several open per-file tasks already own other files that fail at the profile read; TASK-46101 owns test_destination_shells.py. It exists on dev today; the burn-down fixes none of these files except test_destination_shells.py (TASK-46101). Found during the B3 follow-up burn-down (Roleplay frame B3, TASK-33910.5; ledger .worktrees/.b3-fu/ledger.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A sweep lists, with the count, every Tests/UI file that fails when run plain on dev at the profile read and that no open task names
- [ ] #2 The sweep names each file it left out and the open task that owns it (for example TASK-35781, TASK-36014, TASK-37100, TASK-37141, TASK-33628.22, TASK-43322, TASK-39120, TASK-40638, TASK-46101)
- [ ] #3 Each file on the sweep's list carries the marker its tests need and passes whole the light tier's way, or its remaining reds are filed
<!-- AC:END -->
