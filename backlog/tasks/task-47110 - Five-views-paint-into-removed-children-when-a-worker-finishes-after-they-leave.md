---
id: TASK-47110
title: Five views paint into removed children when a worker finishes after they leave
status: Done
assignee:
  - '@claude'
created_date: '2026-12-14 05:50'
labels:
  - ui
  - bug
  - textual
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-47106's survey found five non-fatal sites of the removal-window bug. Each is a worker with `exit_on_error=False`, so the `NoMatches` is logged rather than ending the app. Each guard is `is_mounted` or a currency check that is not removal-aware. Line numbers are from the TASK-47106 branch (base dbac09a11f).
- **MCP recovery review.** `UI/MCP_Modules/mcp_workbench.py` `_record_mcp_recovery_review` (3449) checks `_mcp_recovery_current` (3312) after `local_external_catalog`, then calls `query_one(MCPInspector)` (3521).
- **Speech playground audio.cpp lifecycle.** `UI/Speech/speech_playground_pane.py` `_run_audio_cpp_lifecycle` (2164) guards with `is_mounted` only (2200) before its lookups at 2231 (via `speech_synthesis_mixin.py:201`) and 2284.
- **Studio TTS settings save.** `UI/Speech/speech_settings_pane.py` `save_preferences` (1296): `_set_busy(False)` in the `finally` (1329) reaches `query_one` (1278) past an `is_mounted`-only guard (1270), on the Unmount cancel as well; then 1346.
- **Project index binding card.** `Widgets/Settings_Widgets/project_index_binding_card.py` nested `run` in `_launch` (497/487): a token and `is_mounted` check at 569, then lookups at 299 (via `_keyword_inputs()`, 597), 304 and 650. `on_unmount` bumps `_visit` too late.
- **First-run provider discovery.** `UI/Wizards/first_run_provider_step.py` `_discover_selected_provider` (1183): `_owns_selected_discovery` (1154) is not removal-aware; the lookup is at `first_run_provider_detection.py:638` via 1265.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 For each site, a real-path test removes the view while its worker is pending and fails on dev
- [x] #2 After the fix each site paints nothing and logs no error once its view is leaving, and no guard skips persisting a result
<!-- AC:END -->

## Implementation Plan

1. Tests first, one per site, each driving the real worker and holding the view inside its removal window with `Tests/UI/removal_window.hold_exit`: MCP recovery review (Tests/UI/test_mcp_workbench.py), audio.cpp lifecycle (Tests/UI/test_speech_playground_pane_lifecycle.py), Studio save/revert/reset in the window and on the Unmount cancel (Tests/UI/test_studio_tts_preferences.py), binding card action (Tests/UI/test_workspace_project_index_settings.py), provider discovery (Tests/Wizards/test_first_run_setup_wizard.py). Show each red on the unfixed code.
2. Guard UI work only, with Textual's removal state (`_pruning`/`_closing`), after any persisted write:
   - MCP: `_mcp_recovery_current` becomes removal-aware (the approval is written before any check).
   - Playground: the post-lifecycle `is_mounted` guard also checks removal.
   - Studio: `_set_busy`, `_set_status`, `_restore_focus` skip a leaving pane; save/reset still hand the persisted snapshot to the owning window (posted to the parent, since the pane's own queue is closed); revert (a read) paints nothing.
   - Binding card: the post-await token guard also checks removal.
   - Wizard: record models on the step and wizard first, then paint through a helper that skips a leaving step; the helper moves the UI tail into first_run_provider_check.py so first_run_provider_step.py stays under its size pin.
3. Size ratchets, ruff, ruff gate, preflight, Tests/Architecture; file any out-of-scope finding as TASK-47125/47126.

## Implementation Notes

Each guard now uses Textual's removal state (`_pruning`/`_closing`), set at `remove()` and never reset, instead of `is_mounted`, which in Textual 8.2.8 never returns to False. Guards sit after every persisted write and skip only UI work.

- **MCP** (`mcp_workbench.py`): `_mcp_recovery_current` is removal-aware, which covers the record worker's checks, its toasts and `_prepare`. `approve_recovery_review` runs before any check. `_confirm` cannot run once the hub is closing, because the dialog callback goes through the hub's queue. The line count is unchanged at 7012.
- **Speech playground** (`speech_playground_pane.py`): the app-owned lifecycle worker returns before any repaint once the pane is leaving. The service operation has already run.
- **Studio TTS** (`speech_settings_pane.py`): the new `_leaving(saved=None)` helper guards `_set_busy`, `_set_status` and `_restore_focus`. That covers the `finally` on the Unmount cancel and the error branches of save, revert and reset. Save and reset still hand the stored snapshot to the owning window: the pane's own `post_message` returns False while it closes, so the message goes to the parent and bubbles up. Revert only reads, so it just returns.
- **Project index card** (`project_index_binding_card.py`): the post-action token guard also checks removal. The action has already run in its thread.
- **First-run provider check**: the step records its models on itself and on the wizard and sets the discovery state. It then calls `_paint_selected_discovery` in `first_run_provider_check.py`, which skips a leaving step. That paint tail moved out of `first_run_provider_step.py`, which went from 1691 to 1674 lines, so its row in `Tests/Architecture/test_module_size_ratchet.py` was lowered to 1674.

Tests. Each one holds the view inside its removal window with `Tests/UI/removal_window.hold_exit`, or lets Unmount run, while the real worker is pending:
- `Tests/UI/test_mcp_workbench.py::test_recovery_review_finishing_while_the_hub_leaves_records_and_paints_nothing`
- `Tests/UI/test_speech_playground_pane_lifecycle.py::test_lifecycle_finishing_while_the_pane_leaves_paints_nothing`
- `Tests/UI/test_studio_tts_preferences.py::test_store_call_finishing_while_the_pane_leaves_paints_nothing`: save, revert and reset, each in the removal window and after unmount. It asserts the window publish.
- `Tests/UI/test_workspace_project_index_settings.py::test_action_finishing_while_the_card_leaves_paints_nothing`: a real enable lands.
- `Tests/Wizards/test_first_run_setup_wizard.py::test_provider_discovery_finishing_while_the_step_leaves_records_only`: the models reach the wizard.

Evidence (run.sh scratch profile, 2026-12-14, branch arch/bl-five-views-removal on c44b958915):
- Red on base product code, final tests: 10/10 failed with the intended `NoMatches` (`MCPInspector`, `#tts-text-input`, `#studio-tts-save-btn` ×6, `.project-index-prefixes`, `#setup-provider-detected`). The worker ended ERROR where SUCCESS or CANCELLED was expected.
- Green: 10 passed, run twice (`-p no:randomly`, then default order).
- Sweep over the MCP, Speech, Studio, project-index, first-run UI files and `Tests/Wizards`: 2899 passed, 99 failed. All 99 fail identically with the product change reverted; they are pre-existing and filed as TASK-47126 (85 are `RecoveryRequired raw_source_selection_changed`).
- `test_speech_playground_pane_lifecycle.py` run whole: 110 failed / 34 passed, all pre-existing. 107 stop in `compose` on the same admission error, and 3 time out the same way at base. The new node patches `_cli_setting` to stay off that loader and passes.
- `Tests/Architecture`: 1611 passed, 1 failed (`test_app_string_lookup_census[UI]`, 1311 vs pin 1310, identical at base).
- Module size ratchet run serially: 215 passed.
- ruff `--select F` on the touched files: clean. `Tests/lint/ruff_gate.py`: exit 0. `scripts/preflight.sh`: all checks passed.

Filed: TASK-47125 (the card's `_confirm_semantic` is a fatal sibling, default `exit_on_error`) and TASK-47126 (the pre-existing worktree reds above). Lesson: `backlog/docs/lessons-textual.md` corrects the claim that `is_mounted` flips to False on detach.
