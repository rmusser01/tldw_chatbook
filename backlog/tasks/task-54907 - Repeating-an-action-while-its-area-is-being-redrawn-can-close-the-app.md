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
- [x] #3 Opening Mix-ins or a saved Prompt twice, paging Mix-ins twice, or inspecting two Mix-ins in quick succession shows the last choice once, and Back then returns to Browse
- [x] #4 Changing the Petdex or Buddy preview twice in quick succession shows the last choice
- [x] #5 Scanning a second audio.cpp package, or changing the setup source, while the first scan is redrawing keeps the Speech settings on screen
- [x] #6 Changing the MCP mode twice while the Test Tool panel is open closes the panel and keeps the app open
- [x] #7 Pressing Back while Improve is redrawing returns to Browse and keeps the app open
- [x] #8 Each fix has a deterministic test that fails without it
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
Six of the 20 places could close the app. So could four more that the scan did not list but that use the same workers. All ten are fixed.

**What a cancelled removal does (Textual 8.2.8).** `remove_children()` waits for the message pumps of the removed widgets, and the App's own message loop waits for the same pumps. Cancelling the worker cancels them.

- If a removed widget still waits for children of its own, the App's loop ends with it: the app closes.
- If all removed widgets are flat, nothing breaks. The restarted worker redraws the area. It stays blank only if the worker was cancelled without a successor.

So a place needs a fix when its worker can be cancelled during the removal and either the removed widgets have children, or no new worker follows.

**Verdicts** (line numbers of `dev` at 097186b3c3)

| Place | Can the worker be cancelled during the removal? | What the user sees | Result |
|---|---|---|---|
| `mcp_inspector.py:3093` | Yes: a second Close press that arrives after the removal began | The app closes | Fixed |
| `console_prompts_modal.py:397`, `:411` | Yes: a second press on search, Previous or Next in Mix-ins | The app closes | Fixed |
| `buddy_character_review.py:362` | Yes: changing the preview state or mode | The app closes | Fixed |
| `petdex_import_review.py:475` | Yes: changing the preview state | The app closes | Fixed |
| `speech_tts_settings_panel.py:5796` | Yes: a second scan, or a changed mode or setup source | The app closes | Fixed |
| `mcp_servers_mode.py:866` | Yes: a resize, or Connect and Cancel | Nothing: flat buttons, and a new pass redraws them | No change |
| `briefing_choices.py:96`, `:123` | Yes: More, Previous, a choice | Nothing: flat rows, redrawn or left behind by navigation | No change |
| `console_character_picker_modal.py:282` | Yes: typing in the search field | Nothing: flat rows, redrawn | No change |
| `console_conversation_action_menu.py:314` | Yes: a page press or Escape | Nothing: flat buttons, redrawn | No change |
| `console_workspace_action_menu.py:246` | Yes: a page press or Escape | Nothing: flat buttons, redrawn | No change |
| `console_scope_picker_modal.py:573` | Yes: typing in the tag filter | Nothing: flat buttons, redrawn | No change |
| `backup_restore_screen.py:2204`, `:2390`, `:2458` | `:2204`, `:2390` no: one start per operation, recorded before the redraw. `:2458` yes: a new review result | Nothing: flat widgets, and the new worker redraws them | No change |
| `buddy_character_review.py:288`, `:289`, `:335` | No: `_busy` ignores a second Prepare | Nothing | No change |
| `workspace_create_modal.py:638` | No: `_committed` blocks a second submit until the redraw ends | Nothing | No change |

Places in the same workers that the scan missed (the first was found while fixing, the others by the code review):

| Place | Can the worker be cancelled during the removal? | What the user sees | Result |
|---|---|---|---|
| `console_prompts_modal.py`, `_mount_mode` | Yes: a second press on Mix-ins or a saved Prompt in Browse, or Back while Improve redraws after its provider could not be resolved | The app closes | Fixed |
| `console_prompts_modal.py`, `_mount_recipe_editor` | Yes: choosing a saved Recipe twice | The app closes | Fixed |
| `console_prompt_mixins_view.py`, `show_editor` | Yes: any Mix-ins press while the previous editor is leaving | The app closes | Fixed |
| `mcp_inspector.py`, `show_tool` | Yes: changing the MCP mode twice while the Test Tool panel is open | The app closes | Fixed |

Closing a dialog or leaving a screen is harmless in all of them: Textual cancels the workers only after the children have left.

**The fix.** `replace_children` in `UI/Navigation/surface_swap_guard.py` removes and mounts as one shielded step, using the existing `finish_removal`. The old step now runs on beside the new one, so it asks `is_current` after the removal and mounts nothing if a newer step has started. Where the redraw is more than one removal and one mount, the whole redraw goes through `finish_removal` instead. A press from a Browse or Mix-ins view that is already being replaced is ignored. Without that, a double press would survive but leave the same mode on the Back stack twice. The Prompt and compatibility views now mount all their widgets in one call, so a newer mode removes all of them or none.

Two things the tests turned up on the way:

- Pressing Inspect while the previous mix-in editor was leaving read a field that was already gone, which also closed the app. The view now has one `editor` property that skips an editor that is leaving or not ready, and every reader uses it. Save does nothing during that time. Preview replaces the running Inspect, as before, so the editor area can stay empty until Inspect is pressed again; no text is lost.
- The shield ends a package scan's repaint a few loop turns later. By then the new drop-downs have announced the values they already had, and the panel took that for a change and cancelled the scan before it could show "Added…". It now cancels only when the value differs. Restore defaults and a restored draft had relied on that announcement to stop a running scan, so they now stop it themselves.

**Evidence.** `Tests/UI/test_replacement_survives_restart.py` holds a nested child in its exit, repeats the user's action and expects the right result on a running app. On `dev` at 097186b3c3, 14 of its 17 tests fail: 11 with the `CancelledError` that ends the app, one because Inspect reads the missing field, two because a scan for a replaced draft still reports. With the fix all 17 pass. The other three passed on `dev` too: one tests the new helper, two guard against regressions the review found in earlier versions of this fix.

In the real app on a scratch profile (235x60), two presses on Mix-ins at six gaps from 0 to 0.2 s opened it once and one Back returned to Browse; two presses on Close in the Test Tool panel closed it at all six gaps.

The two size budgets rise by exactly the lines added here (`mcp_inspector.py` 4173 to 4177, `speech_tts_settings_panel.py` 6085 to 6097).
<!-- SECTION:NOTES:END -->
