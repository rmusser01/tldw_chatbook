---
id: TASK-47877
title: Trim first-run setup for a first build
status: Done
created_date: 2026-12-19 21:21
labels:
- first-run
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Quick setup has no Tools step and the Summary buries the tool gates path (first_run_setup_state.py:1323-1330); the Model step shows a saved-model-list note mid-setup (Chat/provider_catalog.py:101-105); a keyless profile still gets a full 'Nothing to protect' Protect step (deliberate stable step count, TASK-21148); the opener says 'chat, notes, documents' only; 'Skip setup' vs 'Exit setup' differ.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Quick setup lets a user turn on workspace file tools or says in one line how, without a five-level path
- [x] #2 The saved-model-list note is behind a disclosure
- [x] #3 A keyless Protect step reads as skipped without breaking the stable step count
- [x] #4 The opener mentions building; skip/exit wording is consistent
- [x] #5 Pinned copy/step-order tests are updated deliberately
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Failing tests per AC (Quick Summary file-tools box, model-list disclosure, keyless Protect reads skipped, opener names building, one "Exit setup" label), then rewrite the pins they move.
2. AC#1: a compact Summary checkbox shown on the Quick track while Full agent tools is off; ticked, `commit` saves `[tools] full_agent_tools_enabled = true` via `build_tools_commit` (the Full track keeps its Tools step).
3. AC#2: the Model step's listed-pick note moves from the subtitle into a collapsed `Collapsible` shown only when a listing was offered.
4. AC#3: the Protect step stays in the count (TASK-21148); env-only and no-key states title "Nothing to protect — step skipped" and say Next goes on.
5. AC#4: WELCOME_PITCH names building; the first step's cancel reads "Exit setup" like every other step (tooltip and confirmation still say it stops showing at launch). FirstRunSetupWizard.py edits are net-zero (at budget).
6. Docs: First_Run_Setup.md and getting-started.md.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

Five copy/layout trims for someone whose first goal is building.
- AC#1 (`UI/Wizards/first_run_summary_step.py`): on the Quick track, while Full agent tools is off, the Summary shows one compact box, "Let chat work with files in your workspace folders (Full agent tools)"; ticked, `commit` saves `[tools] full_agent_tools_enabled = true` through `wizard_state.build_tools_commit` before the model-list consent. The Full track keeps its Tools step (box hidden); already on, it is hidden too.
- AC#2 (`UI/Wizards/first_run_model_discovery.py`): the listed-pick note left the "Models for X." subtitle for a collapsed **Saved model list** `Collapsible`, shown only when a listing was offered (same precedent as the Provider step's "Don't have a local server yet?"). Post-rebase fix: the disclosure sat ahead of the model list, so the step opened focused on its title (Quick walk: arrow keys no longer picked a model) and, while hidden, the step-entry fallback focused its title inside a display:none parent (both `Tests/Wizards/test_first_run_focus_walk.py` walks red); it now comes after the typed-model field, yielded by `first_run_model_notes.model_notes` (model step stays at its pinned 979 lines).
- AC#3 (`UI/Wizards/first_run_protect_state.py`): env-only and no-key states title "Nothing to protect — step skipped" and end "Press Next to go on."; the step stays in the count (TASK-21148), so tracker numbers never shift.
- AC#4: `WELCOME_PITCH` names building in project folders; Welcome's cancel, Esc hint, and confirmation now read "Exit setup" like every later step (its tooltip and confirmation still say it stops setup showing at launch). `FirstRunSetupWizard.py` edits are line-for-line (3271, at budget).
- AC#5, pins rewritten on purpose: `test_welcome_exit_paths_state_their_consequences`, `test_model_step_says_a_listed_pick_is_not_added_to_the_saved_model_list` (note now in the disclosure), `Tests/UI/test_first_run_wizard_live_contract.py::test_wizard_navigation_visible_at_80x24` ("Exit setup"), `Tests/Wizards/test_first_run_protect_step_states.py::test_skip_setup_offers_exit_without_saving_when_completion_cannot_save` (confirm label).
- New tests: `Tests/Wizards/test_first_run_setup_wizard.py::test_quick_summary_turns_on_workspace_file_tools_in_one_tick[quick|full|already-on]`, `Tests/Wizards/test_first_run_protect_state.py::test_a_profile_with_no_saved_key_reads_the_step_as_skipped[keyless|env-only]`.
- Docs: `Docs/User_Guide/First_Run_Setup.md` (Quick setup, Model note, Protect states, Exit setup wording), `Docs/User_Guide/getting-started.md`.
- `Tests/Wizards/test_first_run_setup_wizard.py::test_mounted_model_owner_timeout_fences_late_result_and_keeps_manual_retry` fails when run alone on base sources too (3/3 at f8f53b7bbd, `setup-model-option-0` where a status line is expected); it passed inside the full-file xdist runs.
- Review r1: the Quick Summary box understated its switch; it now reads `FULL_AGENT_TOOLS_TITLE` with `FULL_AGENT_TOOLS_BLURB` under it (`#setup-summary-file-tools-blurb`, shown with the box), the Full track's copy. First_Run_Setup.md updated.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
