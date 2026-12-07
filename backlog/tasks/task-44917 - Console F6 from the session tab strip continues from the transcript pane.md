---
id: TASK-44917
title: Console F6 from the session tab strip continues from the transcript pane
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-03 18:30'
updated_date: '2026-12-03 18:30'
labels:
  - console
  - keyboard
  - accessibility
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In the Console, pressing F6 while focus is on the session tab strip (the strip itself, a session tab, or its New tab button) restarts the pane cycle at the context rail, and Shift+F6 restarts it at the composer. The strip sits in the transcript's Tab region, so a keyboard user expects F6 to move on from the transcript pane as it does from the transcript itself. Found while repairing stale Console tests in TASK-43647 (draft PR 3976), whose rewritten Tab walk deliberately avoids pressing F6 from the strip because of this gap.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 F6 from any focusable stop in the session tab strip lands where F6 from the transcript lands
- [x] #2 Shift+F6 from any focusable stop in the session tab strip lands where Shift+F6 from the transcript lands
- [x] #3 A mounted regression test covers both keys and fails on the code before the fix
- [x] #4 The Console user guide's F6 description says how focus on the tab strip is treated
- [x] #5 chat_screen.py stays within its size-ratchet budget
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce in a mounted test: measure F6/Shift+F6 landings from the transcript, then press each key from every focusable stop inside #console-native-tab-strip and compare.
2. Map the strip's region to the transcript pane in CONSOLE_FOCUS_PANE_FOR_WIDGET, without growing chat_screen.py.
3. Update the F6 row of Docs/User_Guide/console.md.
4. Run the focus-related Console test files and ./scripts/preflight.sh.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Cause confirmed: `_console_workbench_focus_id_for_widget` walks the focused widget's ancestors for an F6 pane root or a `CONSOLE_FOCUS_PANE_FOR_WIDGET` entry. The strip lives in `#console-transcript-region` (title, strip, task cards, activity notice, then `#console-transcript-surface`), and neither it nor any ancestor was mapped, so the lookup returned None and `WorkbenchFocusRegistry` treated focus as outside every pane: F6 went to the first visible pane, Shift+F6 to the last.

Fix: one entry, `"console-transcript-region": "console-transcript-surface"`, the same pairing `CONSOLE_TAB_REGIONS` already declares for that region. The pane roots are still checked first on each ancestor, so focus inside `#console-transcript-surface` is unchanged; everything else in the region (the strip and its tabs, New tab button, task cards, notice) now counts as the transcript pane. The comment above the map was shortened by one line so chat_screen.py stays at its 24,652-line budget.

Side effect, intended: callers that ask "is focus inside a Console pane" now say yes for a tab. `_restore_console_workbench_focus` keeps focus on a visible tab instead of moving it, and `arm_arrival_focus` does not open an arrival-key window for it.

Test: `test_console_f6_from_session_tab_strip_advances_from_transcript_pane` (Tests/UI/test_console_workbench_contract.py) measures both keys' landings from `#console-native-transcript`, then presses each from every focusable widget inside the strip (the strip, the session tab, New tab). On dev 6d60c2b7b1 without the fix it failed: from a tab, F6 landed on `console-terminal-open` (context rail) instead of `console-inspector-rail-handle`, and Shift+F6 on the composer instead of the context rail. With the fix it passes.

Regression check, base dev chat_screen.py vs the fix, `-n 4`: the 13 focus-related Console files (tab scope, pane focus, inspector keyboard route, arrival keys, context-rail keyboard, key ownership, focus help, compact inspector, edge rail geometry, composer collapse, MCP approval, run controls, and the TASK-43647 Tab walk) gave 54 failures on base and 56 with the fix in one pass under heavy machine load. The difference was two `test_console_arrival_focus_keys.py` nodes. Two interleaved base/fix pairs of that file plus `test_workbench_pane_focus.py` were identical: arrival keys 16/16 on both, and the same 6 pane-focus nodes failing on both with `RecoveryRequired: raw_source_selection_changed`. The other shared failures are that same environment error, from mounted tests without `bootstrap_profile`.

Verified 2026-12-03 on branch claude/console-f6-tab-strip from dev 6d60c2b7b1, Windows, private test profile.
<!-- SECTION:NOTES:END -->
