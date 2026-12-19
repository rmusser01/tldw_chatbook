---
id: TASK-47817
title: Bring chat_screen.py back under its size ratchet after PR 4288
status: Done
assignee:
  - '@claude'
created_date: '2026-12-19 17:55'
updated_date: '2026-12-19 18:25'
labels:
  - architecture
  - dev-red
  - console
dependencies: []
references:
  - Tests/Architecture/test_screen_size_ratchet.py
  - Tests/Architecture/test_console_realtime_controller_boundary.py
  - Tests/Architecture/test_console_review_selection_controller_boundary.py
  - tldw_chatbook/UI/Screens/chat_screen.py
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR #4288 (TASK-47790) merged into dev at `347ab20d08`. It added 20 lines to `tldw_chatbook/UI/Screens/chat_screen.py`:
the Stop handler's real-work check, the transcript gate's original-attempt and image-view inputs, the image view
revision bump and a detached-viewport guard. The PR was measured on a base where the file had room. The merge queue
rebased it onto a dev where the file was already exactly at its 24,690-line budget. The file now has 24,710 lines, and
three Architecture tests are red on dev and in the Architecture lane of every queued PR:

- `test_screen_size_ratchet.py::test_screen_does_not_grow_past_its_budget[tldw_chatbook/UI/Screens/chat_screen.py]`
- `test_console_realtime_controller_boundary.py::test_chat_screen_remains_within_the_reviewed_projection_ceiling`
- `test_console_review_selection_controller_boundary.py::test_chat_screen_remains_within_reviewed_projection_without_ratchet_raise`

All three compare the file's total lines and `ChatScreen`'s method count against the screen ratchet's row. The fix
moves #4288's added logic into the collaborator modules it already uses, without raising any budget and without
changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The three tests pass, with `chat_screen.py` at or under 24,690 lines and 745 methods, and no budget or ceiling raised
- [x] #2 Console Stop warns, stops and returns in exactly the cases it did on dev `347ab20d08`, and the transcript gate reopens on exactly the inputs it did
- [x] #3 Each moved decision has a test that fails when the moved logic is broken
- [x] #4 `Tests/Architecture` has no failure that dev does not also have, and the preimport payload stays at or under 427,830 LOC
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read what the two projection tests measure: total lines and direct method count against the screen ratchet's
   `ChatScreen` row, the same as the ratchet itself.
2. Move the Stop decision (`has_stoppable_work` read before `stop_active_run()`, warn unless both) into one function
   beside `has_stoppable_work` in `Chat/console_pre_provider_stop.py`, which the handler already imports lazily.
3. Move the transcript gate's message-owned inputs (the armed row-scoped delete and the original-attempt previews) into
   a module-level function in `UI/Console_Modules/message.py`, which `chat_screen.py` already imports at module level.
   Keep the getattr defaults, so the gate tests' partial `_message` doubles still gate.
4. Tests: assert the new Stop function's answer in the stop-work contract cases; add a store-quiet delete-arm case and
   a truth-table case to the gate tests; show each red under a mutation of the moved logic, and show the delete-arm
   case green against dev's inline code.
5. Lower the ratchet row, and its pinned copy, to the measurement.
6. Verify: whole `Tests/Architecture` on head and dev, the light tier of the diff, the payload budget, ruff, the
   censuses and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`chat_screen.py` goes from 24,710 to 24,678 lines, and `ChatScreen` stays at 745 methods. #4288's two decisions moved
into the modules that already own their state, and no budget was raised. The ratchet row stays at 24,690, so the file
has 12 lines of headroom. Open PRs that grow `chat_screen.py`: #4240 (+6), #3839 (+6), #4051 (+4), #3610 (+1) and
draft #4149 (+25). At a row of 24,678 each would fail its size check after a queue rebase; even at 24,690 the four
non-draft PRs add +17, so whichever lands last must re-check the row (the light tier skips it). #3610 also rewrites
the Stop decision and must be ported onto `stop_for_user`. A lowering commit was written and dropped by the coordinator
for that reason; the row comes down with the next decomposition wave, as its comment says.

**What moved.**
- The Stop handler's decision is now `Chat/console_pre_provider_stop.py::stop_for_user(controller, session_id)`,
  beside `has_stoppable_work`. It returns `(stopped, nothing_to_stop)`. It still reads the work before
  `stop_active_run()` changes state, and with no controller it returns `(False, True)`. The handler still warns,
  returns or syncs from those two values exactly as before, and it still imports the module lazily.
- The transcript gate's message-owned inputs (the armed row-scoped delete and the View original attempt previews) are
  now `UI/Console_Modules/message.py::transcript_gate_inputs(host)`, a module-level function next to the message
  controller. `chat_screen.py` already imports that module. It is a function, not a method, so it keeps the getattr
  defaults that let the gate tests' partial `_message` doubles gate. A missing `_message` still gives a fresh
  `object()`, which never gates. Before the move it never gated either, through the delete arm alone. The image view
  revision is owned by the image controller, so it stays one inline read.

**Evidence.**
- The delete-arm case in `test_console_transcript_sync_gate.py` passes against dev's inline gate code (10 passed with
  dev's `chat_screen.py` swapped in), so the move keeps the gate's behaviour.
- Mutations, each restored afterwards:
  - dropping the pending-id match turns the truth-table case red;
  - dropping the arm revision turns the delete-arm case red at re-arm;
  - stopping before reading the work turns `library_search` and `streaming_row` red;
  - warning on `not stopped` alone turns the two attributed-read cases red.
- The three dispatched tests: red on dev (3 failed), green here.
- `Tests/Architecture`, serial, `RUN_NO_CONFIG_PATH=1`:
  - head: 1640 passed, 5 skipped, 0 failed;
  - dev `347ab20d08`: 3 failed (exactly these three), 1637 passed.
- The preimport payload measures 427,829 LOC and 557 modules, the same as dev, against the 427,830 pin. Both tests in
  the file pass.
- The light tier of the final diff (12 targets in 10 files, one process per file, `--timeout=180`) passed: 229 passed,
  plus 2497 passed and 3 skipped in the CI-contract run (review r1's run; the fixer's dropped head selected 16 in 14).
- The Console Stop, delete and original-attempt UI tests (`-k "stop or Stop or original or delete"` over five files):
  33 passed.
- Preflight (python3.12), `ruff --select F`, `ruff_gate.py`, the UI gate census and the markup census pass.

**Files:**
- `tldw_chatbook/UI/Screens/chat_screen.py`
- `tldw_chatbook/UI/Console_Modules/message.py`
- `tldw_chatbook/Chat/console_pre_provider_stop.py`
- `Tests/UI/test_console_transcript_sync_gate.py`
- `Tests/Chat/test_console_stop_work_contract.py`
- Review r1 (READY, 4 Minor) found the docstring on `transcript_gate_inputs` overstated what the controller initializes,
  two Stop cases still asserting `stop_active_run()` directly, an incomplete collision list, and stale light-tier
  numbers; all four are fixed in the follow-up commit.
<!-- SECTION:NOTES:END -->
