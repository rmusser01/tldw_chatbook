---
id: TASK-48977
title: Repair the Console rail colour tests that no regular CI lane names
status: Done
assignee:
  - '@claude'
created_date: '2026-12-24 22:10'
labels:
  - tests
  - console
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Six tests in `Tests/UI/test_console_rail_color_grammar.py` fail on plain `dev`. No regular CI lane names the file, so nobody saw it go stale. The light PR check does run it when a PR changes `test_console_rail_reconciliation.py`, which it imports from, so an unrelated PR (4408) failed its required check.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every test in the file passes on its own, with no assertion dropped
- [x] #2 The rule-order test fails if a run-marker rule is moved after the selected rule
- [x] #3 The tests that push state into a live Console pass with a real Console refresh at every pause
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Find why each of the six fails on plain dev.
2. Fix the test file only; the app behaviour they check is unchanged.
3. Force a late Console refresh on the tests that push state, and break the stylesheet order to prove the order test can fail.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Only the test file changed; the app behaviour it checks was right all along.

**Why the six failed on plain dev (7c141bbab4).**
- Five lacked the `bootstrap_profile` marker. They import the app inside the test, and reading the config under the per-test profile raises `RecoveryRequired: raw_source_selection_changed`.
- One of those five also passed `agent_fleet_section_state`, which `ConsoleLeftRail` no longer takes (TASK-31450).
- The rule-order test looked for the row rules in `_agentic_terminal.tcss`. TASK-24451 moved them to `features/_console.tcss`.

**Changes.**
- Added the marker to the file and dropped the retired argument.
- The rule-order test now reads the same sheets as its neighbours, the source and the generated one the app loads, so it runs once for each (63 tests, was 62).
- Two tests push a hand-built state into a live Console, the race described in TASK-42148. They now hold that state in the screen's builder.

**Evidence** (macOS, scratch profile).
- Whole file: 6 failed, 56 passed on plain dev; 63 passed after.
- With a real Console refresh at every pause, `test_selected_conversation_line_is_marked_active_only_with_a_summary` failed without the hold (`line never showed 'Loose chat'`) and passes with it. The focus test passed both ways; it is held because it pushes state the same way.
- Moving any one of the run-marker rules after the selected rule fails the rule-order test, on both sheets.

The file is still in no regular PR lane. The light PR check runs it when the file itself changes, or when `test_console_agent_tool_row_css.py` or `test_console_rail_reconciliation.py` does. Its other imports have too many dependents, so the check samples those and skips this file. The release check for `main` runs all of `Tests/UI`.

The retired-argument error is also criterion 4 of TASK-31900. That stays open, because it asks for a green run of a second file too.
<!-- SECTION:NOTES:END -->
