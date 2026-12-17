---
id: TASK-47537
title: Chunking Lab render replaces JSON edits whose Changed is not handled yet
status: Done
assignee: []
created_date: '2026-12-17 14:10'
labels:
  - bug
  - chunking
  - ui
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found on #4258's second lane run (UI Fast Lane (16), run 50060118751, 2026-12-17). `test_completed_preview_and_invalid_json_survive_reopen` failed with `assert '{"chunking":...d": "words"}}' == '{"broken":'`: the JSON the user had typed was lost, and the saved draft kept the old recipe.

The JSON editor's Changed handler reads the editor's text when it runs, not when the edit happened. A render that started earlier (here, the one the completed preview triggered) can finish in between: it reloads the old draft into the editor, and the handler then queues the old draft as the user's edit. The sample editor already guards this with a revision count (`SampleTextArea`); the JSON editor did not.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 JSON typed into the Lab's editor survives a render that finishes before the editor's change is handled.
- [x] #2 A test holds the change in the queue, runs a render, and fails on the old code with the CI assertion.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The JSON editor now counts every accepted Changed when it is posted, the sample editor's pattern; since review round 1 both use one `RevisionTextArea`. `EditorRegion.Edited` carries that count for JSON edits, the screen records it when it handles one, and the render only presents the draft while the counts match. Once the edit is handled, the edit's own render shows it. `present()` reloads inside `prevent(TextArea.Changed)`, and Textual's `Widget.check_message_enabled` drops prevented messages, so a render's reload does not raise the count (checked in Textual 8 source; a post-present reset was tried and removed as a no-op).

Evidence:
- `test_status_preparation_preserves_unhandled_json_input` (`Tests/UI/test_chunking_lab_edit_publication.py`) holds the editor region's queue, loads `{"broken":`, and runs `_refresh_session()`. Old code: 3/3 failed with the CI assertion. Fixed: 3/3 passed.
- The CI node under load (temporary 24x parametrized copy, `-n 12`, 10 CPU burners): old code failed 1 of 144 (same assertion), so the race is rare and the stress count alone proves little; the fixed code passed 144/144.
- All Lab UI files plus `Tests/Chunking/test_lab_state.py` and `test_lab_recovery.py`: 202 passed (`-n 4`, CI-like).
- The new test is laned (UI PR gate census tail, floor 3303 + 1 = 3304). Preflight, `Tests/Architecture` serially (1616 passed) and `Tests/CI` (2469 passed) are green.

Review round 1 (fresh reviewer, 2026-12-17): diagnosis and fix confirmed (the prevented reload is never counted: `Widget.check_message_enabled`; a mutation that counts failed posts turns 9 Lab tests red). Findings:
- Important: the test passed with the screen's revision sync deleted, which freezes every later `present()`. It now also asserts the max-size control is disabled after the broken JSON lands, which only `present()` does; red under that mutation, green 3/3 on the fix.
- Nit: the JSON class copied `SampleTextArea` line for line; both editors now use one `RevisionTextArea` (`sample_region.py`, attribute `revision`).
- Minor, pre-existing: navigation drops an edit still bubbling to the screen (`_leaving` is set before the drain), every field: TASK-47541.
- Nit, no action: Textual's prevent stack is shared across tasks, so a prevent held across an await in another task could drop a Changed while counting it; no Lab code does that, and the next keystroke would heal it.

Review round 2 (same reviewer, at 0f146cce80): clean in code and tests. Each mutation was red: sync deleted, guard deleted (the CI string), counting failed posts (9 red), and the sample-read recheck deleted. 103/103 Lab UI tests passed twice. It also found that `Docs/Architecture/rag.md` still named `SampleTextArea` and said JSON input was not covered; that is fixed. TASK-47541's wording is tightened: the drop happens only while `confirm_navigation` runs, the probe saw the in-memory session, and the field coverage comes from reading the code.

Not fixed here: the Lab's `Input` and `Select` fields carry their value in the message, so a render in the same window only resets the visible value until the edit lands; typing again in that window can still drop a keystroke (TASK-47538).
<!-- SECTION:NOTES:END -->
