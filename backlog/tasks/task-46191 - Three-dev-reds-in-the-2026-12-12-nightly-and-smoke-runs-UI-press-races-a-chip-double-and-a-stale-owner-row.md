---
id: TASK-46191
title: Three dev reds in the 2026-12-12 nightly and smoke runs (UI press races, a chip double, a stale owner row)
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
Three reds on dev that block an honest nightly and fail other PRs' dev smoke:
- **Personas UI press races.** In nightly 48959954247 (dev 87e7233194), UI Fast Lane shard 3, `test_personas_expression_generate.py::test_generate_all_restores_missing_canonical_asset_and_direction` failed at `assert candidate._cancelled`. The test had paused a fixed 0.05 s behind a queued Cancel press; it passes serially. The same file asserts on a pressed button's posted message after a single `pilot.pause()` in several places, and one of them, `test_expression_generate_button_posts_message_with_correct_state`, failed this fix's own smoke run under load.
- **Citation stand-in.** `test_console_citation_sources.py::test_zero_only_count_cache_does_not_refresh_unchanged_transcript` fails on dev 3 of 3 with `'types.SimpleNamespace' object has no attribute 'sync_held_slots'`. Its transcript double predates the held-slot status chip.
- **Stale owner row.** `Tests/Architecture/test_backup_owner_inventory.py::test_every_persistence_source_symbol_has_reviewed_owner_row` fails on dev: 1aea221be9 (#4079) moved `capture_candidate`'s `open` into `_capture_candidate_text`, and the owner inventory still names the old symbol. Every PR whose smoke selects that test is red on it, #4109 among them (run 48999648378).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The Personas cancel checks wait, bounded, for the cancel itself instead of a fixed pause
- [x] #2 Every Personas test that asserts on a pressed button's posted message waits, bounded, for it, and still detects a duplicate message
- [x] #3 With this change, the citation test's double answers the status-chip call the product makes, and the test passes on dev
- [x] #4 With this change, the backup owner inventory names the symbol that now holds the moved `open`, and the census test passes on dev
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Replace each fixed pause after a Personas press with a bounded wait on the state the test asserts, failing with what it waited for.
2. Settle once after each wait before counting, so a duplicate message still fails the count.
3. Add the missing method to the citation test's double, citing the commit that added the call.
4. Re-pin the owner-inventory row that the #4079 rename left stale, and run its census test.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Personas**
- A new `_until(predicate, what)` helper waits up to 5 s and raises `AssertionError` naming `what` on timeout. It never returns silently at its bound, which was the TASK-34100.8.1 trap.
- It replaces the fixed pause or single yield at:
  - the two Cancel checks;
  - the five "press, then count the posted message" sites (row buttons at each width, avatar, per-state expression, generate-all and style pick);
  - the eager-tasks generate test, which now waits for the provider request before joining workers;
  - the first-clear Cancel test, which now waits for the running operation's event to be set before releasing the create.
- After each count wait, one `pilot.pause()` lets a late duplicate land before the `== 1` / `== before + 1` assert.

**Citation:** the double gains `sync_held_slots=Mock()`. `project_held_tool_slots` calls it on `#console-status-chips` since 6b35171de6 (TASK-41307), and the test's `query_one` answers every selector with the transcript double. With that line removed, the node fails with the `AttributeError` again.

**Owner inventory:** the worker has exactly one `os.open`, now in `_capture_candidate_text`; before #4079 it sat in `capture_candidate`. So the row keeps its count of 1 and its `unsupported | miscellaneous` classification under the new symbol, in sorted position.

**Runs (dev cc43a46197, macOS, scratch-profile runner)**
- Before the fixes, the nightly's Personas node passed 3 of 3 serially, and the citation node failed 3 of 3 on dev.
- This PR's first smoke selection (6 files): 261 passed, 1 failed, the per-state press race (green serially).
- Personas and citation files at -n 4: 169 passed after each round, including after the review round.
- Owner inventory test, serial: 76 passed.
- An independent local review checked the three files together: 245 passed.

**Review round:**
- The local review found one more press-then-count site (the row buttons at each width) and two more single-yield sites (eager-tasks generate, first-clear Cancel). All are converted.
- It also noted that waiting for `len >= 1` returns on the first arrival, hence the settle before counting.
- This file's title and description now cover all three reds.
<!-- SECTION:NOTES:END -->
