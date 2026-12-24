---
id: TASK-47868
title: Give each new chat a distinguishable title
status: Done
created_date: 2026-12-19 21:17
updated_date: '2026-12-19 22:30'
labels:
- console
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Six chats in the rail all read 'Build me a Pac-Man game I …' with nothing to tell them apart. Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Chats started from the same text are distinguishable in the rail and tab strip (e.g. a disambiguator or a generated title)
- [x] #2 Regression test covers repeated first messages
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace the cause and record file:line here first (done, see Implementation Notes).
2. Auto-title: a new `Chat/console_session_titles.py::distinct_console_session_title(store, draft)` derives the title as before. If an open session or a saved chat already uses that title (casefolded), it appends the first free " (N)", shortening the body so the title stays within the 30-character auto-title cap. Saved chats are found with the existing FTS `search_conversations_by_title`, best effort. Both controller call sites switch to it with zero net lines.
3. Display: the rail's single-line clipper (`conversation_title_cells`) and the tab clipper (`ConsoleSessionSurface._display_title`) keep a trailing " (N)" visible when they shorten a title. The shared pattern is `CONSOLE_TITLE_ORDINAL_RE` in console_chat_models.
4. Tests (red first): three repeated first messages give three distinct titles; a saved chat's title counts and a DB failure is tolerated; both clippers keep the ordinal.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause, traced before any change:
- `derive_console_session_title` (tldw_chatbook/Chat/console_chat_models.py:953-975) builds the auto-title from the first message text alone: whitespace collapsed, cut to `CONSOLE_AUTO_TITLE_MAX_LENGTH` = 30 (console_chat_models.py:896). Both callers rename a default "Chat N" session with that value and never compare it with titles already in use: the durable first-send staged title (tldw_chatbook/Chat/console_chat_controller.py:10700-10707) and `_maybe_auto_title_session` (console_chat_controller.py:14896-14908). Six chats started with "Build me a Pac-Man game I …" therefore got six identical titles.
- The rail and the tab strip also end-truncate: the compact rail row via `conversation_title_cells` (tldw_chatbook/Widgets/Console/conversation_row_presentation.py:6-20, called at console_workspace_context.py:2698, about 27 cells in the walkthrough), and tabs via `ConsoleSessionSurface._display_title` (tldw_chatbook/Widgets/Console/console_session_surface.py:553-583, 19 characters; its docstring records accepting identical labels for a shared prefix). So any disambiguator placed at the end of a title would be clipped.

Fix:
- New `tldw_chatbook/Chat/console_session_titles.py::distinct_console_session_title(store, draft)` derives the title as before. If an open session or a saved chat already uses it (casefolded), it appends the first free " (N)" and shortens the body so the title stays within 30 characters. Saved chats come from the existing FTS `search_conversations_by_title`, queried with the title's words minus the cut-off last word so earlier "(N)" variants match too. Best effort: a DB error leaves only open tabs counted. Both controller call sites import it lazily, so the new module stays out of the UI-ready module census (Tests/Performance/test_ui_ready_module_census.py). console_chat_controller.py grows by 1 line and stays within its size budget (29252 of 29253).
- `CONSOLE_TITLE_ORDINAL_RE` (console_chat_models.py) is shared by the rail's `conversation_title_cells` and the tab's `_display_title`, which now keep the trailing " (N)" when they shorten a title ("Build me a Pac-Man ga… (2)"). Too narrow for the ordinal means plain truncation.
- Tests (red first): Tests/Chat/test_console_chat_controller.py::test_repeated_first_messages_get_distinct_titles and ::test_a_saved_chat_with_the_same_title_also_counts; Tests/UI/test_console_conversation_row_wrap.py::test_shortened_titles_keep_a_repeat_ordinal_in_rail_and_tab.
- Docs: sessions-tabs-workspaces.md (Tab strip paragraph).
- Diagnostic inventory: the new module adds one TASK-492 call, `logger.debug("Saved chat titles unavailable for auto-title: exception_type={}", type(error).__name__)`. It logs only the exception type, because the DB re-raises its own exception, and an FTS error can quote fragments of the first message. Docs/security/production-diagnostic-inventory.json was regenerated after reading that row.
- Base comparison: the 5 Tests/UI/test_console_tab_strip_budget.py reds (RecoveryRequired in the scratch profile, plus the empty tab render that follows) fail identically at base f8f53b7bbd.
Review fixes (2026-12-20):
- Race: the durable title was computed at preparation (console_chat_controller.py ~10700) but staged at acceptance, so two first sends in flight could take one title. The controller now passes `staged_title=None` for a default-titled durable first send. `_controller_accept_durable_turn` (console_native_commit.py) derives the title just before `stage_durable_turn_identity`, with no await in between. Titles that in-flight first sends have staged count as taken (`preparation_for_session` and `staged_durable_turn_identity_for`). Non-durable sends query once, in `_maybe_auto_title_session`; the double query is gone. The controller shrinks by 8 lines.
- Saved titles: the FTS search (relevance-capped at 100 rows, archived chats skipped, punctuation such as "Pac-Man" tokenised) is replaced by parameterized exact-title queries through `db.execute_query(..., redact_params=True)`: `SELECT title FROM conversations WHERE deleted = 0 AND title IN (?, …)`, one batch of 100 candidates at a time. Matching is now exact (case-sensitive) rather than casefolded.
- Logging: ChaChaNotes_DB.search_conversations_by_title logged the search term (the first message's words) at error level. It now logs the exception type only. The diagnostic inventory was regenerated after reading the changed statements.
- Doc vs code: the rail kept the " (N)" only while 2 cells were left for the words. `conversation_title_cells` now keeps it down to the bare "(2)" (a 3-cell row) and drops it only when the row is narrower than the number. sessions-tabs-workspaces.md says exactly that and now mentions archived chats.
- Tests: the saved-title test now runs on real in-memory SQLite (archived chat, Pac-Man punctuation, 121 repeats); also ::test_a_title_reserved_by_a_first_send_in_flight_counts, ::test_a_durable_first_send_takes_its_title_at_acceptance, and the narrow-row table in test_console_conversation_row_wrap.py. All but the acceptance-wiring test fail at 1a73363bf1.
Round 3 review fixes (2026-12-20):
- The exact-title query is a full scan (28-167 ms per batch at 50k rows) and ran on the UI loop at acceptance. Decision: no index, since that needs a schema bump and a plan pin. `look_up_title` runs the saved-title read in `asyncio.to_thread` at submit (controller), for both durable and non-durable first sends. `pick_title` then picks synchronously against the open and in-flight titles. For a durable send that pick happens in `_controller_accept_durable_turn`, in the same step as `stage_durable_turn_identity`, so no await separates choosing and staging. The lookup fetches enough candidates to cover every open and in-flight title. A blocking redo remains only if more than that many were staged meanwhile (marked `ponytail:`). The query is `SELECT DISTINCT`.
- Tests: Tests/Chat/test_console_chat_controller.py::test_first_send_titles_read_saved_chats_off_the_loop_and_stay_distinct (red first: the query ran on the loop thread; two concurrent first sends get "hello (2)" and "hello (3)"). The durable acceptance test now uses a SQLite file, because each worker thread opens its own connection and a `:memory:` DB is per-connection.
- The worker thread's DB connection is released through `retire_finite_worker_connection` once the lookup finishes. Before this, 16 controller tests failed their `registered_connection_count() == 2` check after `end_app_runtime`: the leftover connection outlived the app runtime.
Round 4 review fixes (2026-12-20):
- Saved titles are read at submit and compared at acceptance, so tab A committing "hello" and closing in between left tab B's read blind to it. Every title `pick_title` returns is now kept in a per-store set that never shrinks, and the set counts as taken. The set is attached to the store from `console_session_titles`, because `console_chat_store.py` is at its line budget. The lookup now stops at the first batch with a candidate free of saved and taken titles. Before, it stopped on a count of taken titles, and that count would grow with the set.
- A failing `await` in `look_up_title` (for example, a shut-down executor) refused the send. `look_up_title` now catches the exception, logs only its type and returns None, so the chat keeps its own title. The guard is in `look_up_title`, its only caller being the controller, which is at its line budget.
- Tests (red first): test_console_chat_controller.py::test_a_title_a_closed_tab_committed_after_the_saved_read_still_counts, ::test_a_failed_title_lookup_keeps_the_send_and_its_title.
- Diagnostic inventory regenerated after review: one added `logger.debug` in `look_up_title`, which interpolates only the exception type (no draft text, path or secret).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
