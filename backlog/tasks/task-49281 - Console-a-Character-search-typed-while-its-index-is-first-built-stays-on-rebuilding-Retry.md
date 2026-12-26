---
id: TASK-49281
title: >-
  Console: a Character search typed while its index is first built stays on
  "rebuilding · Retry"
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 21:20'
labels:
  - console
  - left-rail
  - bug
dependencies:
  - TASK-49221
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On a profile whose Keyword index was never built, typing a word in the Character section's search ends on "Character chat search is rebuilding · Retry" and stays there after the index is ready, until the user presses Retry or chat data changes.

Seen in the running app on 2026-12-25. The first keystroke builds the index, but a newer keystroke has replaced it by then, so its result is dropped. The later keystrokes, including the last, finish while the build still runs and are told it is in progress. Nothing searches again when the build ends. Reproduced on a real SQLite file with 60 chats.

The Ctrl+K switcher has the same race: entering Character chats starts the build, and a query typed meanwhile stays on "Keyword search rebuilding".
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The last typed query shows its results once the index build it overlapped finishes, without pressing Retry
- [x] #2 A query typed or cleared while an older search waits for the build wins: the older one reads nothing and publishes nothing
- [x] #3 A cancelled search lets the next one proceed, and only after its own database work has ended
- [x] #4 A passive background check still never starts an index build, and nothing polls for the build to end
- [x] #5 The Ctrl+K switcher's Character chats search also shows the last query's results when typed during the first index build
- [x] #6 While a Ctrl+K search waits for the build, including after Enter, the dialog can still be closed and typed in
- [x] #7 Choosing a character during the build still ends on the open search's results
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Add failing tests on real SQLite that hold the first index build open: the rail's last query, a replaced or cleared waiting query, a cancelled search, and the mounted Ctrl+K switcher.
2. Run typed searches one at a time in the shared controller, and drop a search that was replaced while it waited.
3. Run the Character suites and preflight, and confirm in the running app on a scratch profile.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Typed Character searches now do their database work one at a time, so the last one waits for the index build instead of being told that it is running.

- `UI/Console_Modules/character_context.py`: one `asyncio.Lock` around `search()` (the rail) and `keyword_page()` (Ctrl+K), the two typed entry points that can start a build. The scope is captured after taking the lock, so a long wait cannot make it stale, and `search()` returns if it was replaced or cleared meanwhile. Every existing generation and scope check stays.
- On a file database a cancelled read returns only after its thread has ended, so a cancelled build still holds the lock until the build is over. Ctrl+K cancels its previous query on each new one, so this is what makes the lock work there.
- Passive checks do not take the lock and still use `maintain_keyword_index`, which never builds. Nothing polls.
- `Widgets/Console/console_session_switcher_modal.py`: in Character chats, Enter on a pending query and opening on a query run in a worker. Awaited in the message handler, the wait would hold Escape, Cancel and typing until the build ended. Enter tries again when an Active list update replaced its refresh, and is dropped when the user types, changes mode or page, or closes the dialog.
- With the opening search in a worker, the query box's own first Changed event arrived before any results were painted and searched the same text again. `_query_changed` skips text whose search has already started. The shared dialog test apps now wait for the opening search, as `push_screen` used to.
- Choosing a character drops the running search and reloads the panel. That reload never builds, so it could only offer "Retry". `invalidate_scope` now remembers the query it interrupted, and `_read_until_scope_holds` runs that typed search again after its read, then reads once more for changes it missed. This also covers a character whose greeting is saved to the chat, which makes the running build fail as out of date.
- While it waits, the section shows "Searching local character chats…". The User Guide says so.

Not covered: a build held by another process, or by Roleplay's own service, still ends on Retry. A search that waited behind such a build is not rerun.

Verified on 2026-12-26 on PR #4438's head 2d593d3a57. The new tests hold a real SQLite index build open. The ones added after code review (Enter and opening during the build, a list update during that Enter, a scope that moves during the wait, choosing a character) fail without their fix and pass now. In the running app, on c97686003e, before the list-update and saved-greeting fixes (scratch profile, 600 character chats):

- "lantern" typed in Ctrl+K during the build, then Enter and Escape: the dialog closed in 0.4 seconds with 256 of 600 chats indexed.
- The same with Enter alone: the matching chat opened 6 seconds later, when the build had finished.

The first version was compared with its base on 2026-12-25, on 63bd975dd8, an earlier version of PR #4438 (150 character chats, both builds side by side):

- Rail, "lantern" typed on a never-built index, then again with the index removed: the base ended on "rebuilding · Retry" in 4 of 4 rounds with the index ready. With the fix no round did, and the results appeared in 1 to 2 seconds.
- Ctrl+K, index removed before each round: the base stayed on "Keyword search rebuilding" in 1 of 3 rounds, the fix in none. In the third round of each run the typed word did not stay in the box, so that round shows nothing about results.
- Eight Console tests failed the same way on that base: the seven in `test_character_navigation_screen_reuse.py` (`raw_source_selection_changed`, run without the other Library tests) and `test_history_reuse_preserves_exact_saved_identity[native-prefix]`.

On the final code, 206 tests pass in the six files that cover the dialog and the Character search: `test_console_character_context.py`, `test_console_character_switcher.py`, `test_console_character_switcher_geometry.py`, `test_console_switcher_row_staging.py`, `test_close_under_quit_question.py` and `test_console_projection_render_idempotence.py`.

Failures seen on 2026-12-26 that also happen on 2d593d3a57, without this change:

- `test_actual_full_reuses_successful_character_display`, and `test_opening_after_a_collapsed_refresh_shows_its_chats_without_refreshing`.
- `test_console_character_activation_presentation.py`: `test_prepared_character_switcher_yields_to_due_timer_before_dismissal[True]` and several cases of `test_installed_activation_rejects_stale_or_failed_owner_and_preserves_visit`, with `DuplicateIds` for `console-transcript-empty-state`.
- `test_switcher_reuse_decisions.py`: seven tests, whose stand-ins lack `_screen` and `persisted_conversation_id`.
- `test_library_inspection_admission.py`: every test stops in setup with `raw_source_selection_changed`. With the `bootstrap_profile` marker added for a scratch run, 24 of 44 pass, and the 20 cases of `test_switcher_waits_for_real_library_admission_and_cancellation` fail because its app lacks `_run_admitted_screen_navigation`. That is the test edited here, so its edit is not confirmed by a passing run.
<!-- SECTION:NOTES:END -->
