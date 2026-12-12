---
id: TASK-46191
title: Two UI tests red in the 2026-12-12 nightly race a queued press or miss a status-chip double
status: Done
assignee: []
created_date: '2026-12-12 17:07'
labels:
  - dev-red
  - ui
  - flaky-test
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two Tests/UI reds that block an honest nightly:
- Nightly 48959954247 (dev 87e7233194), UI Fast Lane shard 3: `test_personas_expression_generate.py::test_generate_all_restores_missing_canonical_asset_and_direction` failed at `assert candidate._cancelled`. The test presses Cancel and then pauses a fixed 0.05 s before checking. It passes serially.
- `test_console_citation_sources.py::test_zero_only_count_cache_does_not_refresh_unchanged_transcript` is red on dev with `'types.SimpleNamespace' object has no attribute 'sync_held_slots'`. The transcript double predates the held-slot status chip.
- The dev smoke on #4109 (run 48999648378) then failed `Tests/Architecture/test_backup_owner_inventory.py::test_every_persistence_source_symbol_has_reviewed_owner_row`: 1aea221be9 (#4079) moved `capture_candidate`'s `open` into `_capture_candidate_text`, and the owner inventory still named the old symbol. Every PR whose smoke selects that test is red on it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The Personas cancel checks wait for the cancel itself, bounded, instead of a fixed pause
- [x] #2 The citation test's double answers the status-chip call the product now makes, and the test passes on dev
- [x] #3 The backup owner inventory names the symbol that now holds the moved `open`, and the census test passes on dev
<!-- AC:END -->

## Implementation Plan

1. Replace the fixed pause after each Cancel press with a bounded wait on the candidate's cancel flag.
2. Add the missing method to the citation test's query_one double, citing the commit that added the call.
3. Run both files.
4. Re-pin the owner-inventory row the #4079 rename left stale and run its census test.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- **Personas:** both copies of the press/pause/assert pattern (the nightly's node and its sibling at the same shape) now wait up to 5 s for `candidate._cancelled` before joining the workers.
- **Citation:** the double gains `sync_held_slots=Mock()`. `project_held_tool_slots` calls it on `#console-status-chips` since 6b35171de6 (TASK-41307), and the test's `query_one` answers every selector with the transcript double.
- **Same race, four more sites:** the PR's smoke run then failed `test_expression_generate_button_posts_message_with_correct_state` (`assert 0 == 1` after one `pilot.pause()` behind a press; it passed serially). The file's four press, single pause, count-the-message asserts now wait through a bounded `_until` helper.
- **Owner inventory:** the `open` still reads one candidate file in the same worker, so the row keeps its `unsupported | miscellaneous` classification under the new symbol, in sorted position. Tests/Architecture/test_backup_owner_inventory.py: 76 passed serially.
- **Runs:** before the fix, the Personas node passed 3 of 3 serially and failed only under CI load; the citation node failed 3 of 3 serially on dev. With both fixes on dev cc43a46197, the two files gave 169 passed at -n 4, with no EPERM, before and after the `_until` change; the smoke selection (6 files) gave 261 passed and that 1 failure before it.
<!-- SECTION:NOTES:END -->
