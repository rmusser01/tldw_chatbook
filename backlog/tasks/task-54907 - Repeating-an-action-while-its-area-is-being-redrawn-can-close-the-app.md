---
id: TASK-54907
title: Repeating an action while its area is being redrawn can close the app
status: Done
assignee:
  - '@claude'
created_date: '2026-12-28 19:00'
labels:
  - ui
  - console
  - mcp
  - settings
  - bug
dependencies:
  - task-48547
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Several screens redraw an area in a background worker that a repeated action restarts. If the restart lands while the old widgets are being removed, it also stops those widgets, and in the worst case the whole app closes without a message. TASK-48547 fixed this in the Speech settings, and TASK-54431 fixes it on Home. A scan found about 20 more places with the same shape. This task checks each of them and fixes the ones a user can hit.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every place the scan found has a verdict: whether the redraw can be interrupted, and what the user then sees
- [x] #2 Closing the MCP Test Tool panel twice in quick succession closes the panel and keeps the app open
- [x] #3 Opening Mix-ins, or moving through them, twice in quick succession shows the Mix-ins once
- [x] #4 Changing the Petdex or Buddy preview twice in quick succession shows the last choice
- [x] #5 Scanning a second audio.cpp package, or changing the setup source, while the first scan is redrawing keeps the Speech settings on screen
- [x] #6 Each fix has a deterministic test that fails without it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Measure what a cancelled removal does, for flat widgets and for widgets with children.
2. For each candidate, find what restarts its worker and what the removed widgets contain; check with the real widgets.
3. Write a failing test for each reachable place, then shield the whole replacement (removal and mount).
4. Run the affected tests, preflight and the Ruff gate.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Six of the 20 places could close the app. All six are fixed.

**What a cancelled removal does (Textual 8.2.8).** `remove_children()` waits for the message pumps of the removed widgets, and the App's own message loop waits for the same pumps. Cancelling the worker cancels them.

- If a removed widget still waits for children of its own, the App's loop ends with it: the app closes.
- If all removed widgets are flat, nothing breaks. The restarted worker redraws the area. It stays blank only if the worker was cancelled without a successor.

So a place needs a fix when its worker can be cancelled during the removal and either the removed widgets have children, or no new worker follows.

**Verdicts** (line numbers of `dev` at 097186b3c3)

| Place | Can the worker be cancelled during the removal? | What the user sees | Result |
|---|---|---|---|
| `mcp_inspector.py:3093` | Yes: a second Close press that arrives after the removal began | The app closes | Fixed |
| `console_prompts_modal.py:397`, `:411` | Yes: any second press in Mix-ins (page, search, open) | The app closes | Fixed, with `_mount_mode`, which the same worker runs |
| `buddy_character_review.py:362` | Yes: changing the preview state or mode | The app closes | Fixed |
| `petdex_import_review.py:475` | Yes: changing the preview state | The app closes | Fixed |
| `speech_tts_settings_panel.py:5796` | Yes: a second scan, or a changed mode or setup source | The app closes | Fixed |
| `mcp_servers_mode.py:866` | Yes: a resize, or Connect and Cancel | Nothing: flat buttons, and a new pass redraws them | No change |
| `briefing_choices.py:96`, `:123` | Yes: More, Previous, a choice | Nothing: flat rows, redrawn or left behind by navigation | No change |
| `console_character_picker_modal.py:282` | Yes: typing in the search field | Nothing: flat rows, redrawn | No change |
| `console_conversation_action_menu.py:314` | Yes: a page press or Escape | Nothing: flat buttons, redrawn | No change |
| `console_workspace_action_menu.py:246` | Yes: a page press or Escape | Nothing: flat buttons, redrawn | No change |
| `console_scope_picker_modal.py:573` | Yes: typing in the tag filter | Nothing: flat buttons, redrawn | No change |
| `backup_restore_screen.py:2204`, `:2390`, `:2458` | No: one start per operation, recorded before the redraw | Nothing | No change |
| `buddy_character_review.py:288`, `:289`, `:335` | No: `_busy` ignores a second Prepare | Nothing | No change |
| `workspace_create_modal.py:638` | No: `_committed` blocks a second submit until the redraw ends | Nothing | No change |

Closing a dialog or leaving a screen is harmless in all of them: Textual cancels the workers only after the children have left.

One path stays theoretical. The MCP Connect/Cancel pass also refreshes the inspector's tool details, which hold nested widgets while the Test Tool panel is open. It removes them only if the selected tool disappeared or its permissions changed between two quick presses.

**The fix.** `replace_children` in `UI/Navigation/surface_swap_guard.py` removes and mounts as one shielded step, using the existing `finish_removal`. The old step now runs on beside the new one, so it asks `is_current` after the removal and mounts nothing if a newer step has started. Where the redraw is more than one removal and one mount, the whole redraw goes through `finish_removal` instead. In Mix-ins, an action from a view that is already being replaced is now ignored.

**Evidence.** `Tests/UI/test_replacement_survives_restart.py` holds a nested child in its exit, repeats the user's action and expects the second result on a running app. Without the fixes, all 7 of its screen tests fail with `CancelledError` from the App's loop.

The two size budgets rise by exactly the lines added here (`mcp_inspector.py` 4173 to 4177, `speech_tts_settings_panel.py` 6085 to 6091).
<!-- SECTION:NOTES:END -->
