---
id: TASK-49221
title: >-
  Console: a background refresh of the Character section closes the user's open
  search
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 17:20'
labels:
  - console
  - left-rail
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Console left rail's Character section reloads itself whenever saved character chats change, about once a second while a reply runs. If the user has a finished search open at that moment, the reload drops both the query and its results: the section jumps back to the browse list and the typed text disappears. The navigation design says a search ends only when the user clears it or presses Escape.

Found on 2026-12-25 while fixing Console tests for PR #4403. Reproduced at controller level on dev 62681d74ca: refresh, search "needle" (8 rows), change the data revision, run the scope check; the query is '' with 0 rows.

A second defect wipes the query even when it is kept: every render rebuilds and refocuses the search box with its whole text selected, so the next key typed after a refresh replaces the query. TASK-38010 tracks the same behaviour for the Workspaces box.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An open Character search keeps its query through a background refresh, and its results reflect the refreshed data
- [x] #2 Results read at an older data revision are never published under a newer one, so activation's revision check still applies to every visible row
- [x] #3 Clearing the search after a background refresh restores the disclosure, focus and scroll position from before the search
- [x] #4 The search box keeps its text and keyboard focus through a background refresh, and the next key typed extends the query instead of replacing it
- [x] #5 A display check that finds changed data while a search is open still opens one database handle
- [x] #6 A background refresh with a search open never starts a full index build or reconcile; it re-reads only the chats that changed and stamps the indexed rows with the new revision
- [x] #7 A search that fails during a refresh keeps the refreshed character list and offers its own Retry
- [x] #8 A search costs one full-text lookup, not one per indexed chat, so rerunning it stays cheap on a large library
- [x] #9 Groups read at an older revision are reloaded, and are not actionable as newer ones, after a search over moved data
- [x] #10 Focus moves to the search box when the focused result disappears, and Escape clears a box holding only spaces
- [x] #11 Switching character while the panel is reading reloads it for the new character, without another action
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Add failing tests: controller level (query, rows, revision, browse restore, index rebuilding), mounted widget (text, focus, next key), and real SQLite through the one-handle display check.
2. Rerun the open query inside the reload's own fenced read and publish its rows together with the groups, in both reload routes. Do not carry the old rows over: activation admits a row by the exact published revision.
3. Stop the rebuilt search box from selecting its text on focus.
4. Run the Character suites and preflight, and confirm in the running app.
5. Fix what the code review of PR #4438 found (AC #6 to #10), each with a test.
6. Fix the missed reload that failed this PR's CI (AC #11), with a test for each route into it.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A reload now reruns the open query and publishes its rows together with the groups, so the query survives and the results match the refreshed data.

- `UI/Console_Modules/character_context.py`: `_open_search_sync` reruns the query under the reload's own scope fingerprint. The one-handle batch (`_read_recent_scope_sync`) runs it on the handle it already holds; the original route in `refresh()` runs it before its final scope check, with the query captured on the UI loop. Both publish through `_publish_recent_groups`, which replaces a second copy of that code in `refresh()`. `search()` and the reload share `_search_changes` for the row bound and the index messages. Every reader the rerun uses is in the qualified reader registry, and the batch rechecks it around each one.
- `DB/character_conversation_search.py`: new `maintain_keyword_index`, used by the rerun in place of `ensure_keyword_index`. A check with a search open can therefore write: one projection per changed chat, plus a revision stamp on every indexed row, so the cost grows with the library. With no usable index it shows the existing Retry message, and Retry does the full build.
- The same file: both search statements now use `CROSS JOIN`, so the full-text matches drive the query. Without statistics SQLite ran one MATCH per indexed chat. That was measured with SQLite 3.49; which plan SQLite picks without the pin varies by version (3.40 to 3.53 checked), and with the pin all five versions checked read the matches first, so the plan test asserts only the pinned plan. On 3,000 chats a common word went from 5.0 s to 45 ms and a rare one from 1.4 s to 1 ms, with the same rows in the same order. This was slow before this task, but the rerun would have repeated it on every change.
- `search()` no longer stamps the new scope onto groups it did not reload, and clearing returns to the groups' own revision. Clearing also opens a live group when the remembered one has gone.
- Rerunning was chosen over keeping the old rows: activation compares the published revision exactly, so old rows under the new revision would pass a check they should fail.
- `Widgets/Console/console_character_context.py`: the rebuilt search box no longer selects its text on focus, and it is rebuilt from the text as typed, because the controller's query is trimmed ("lantern " plus a refresh plus "x" gave "lanternx").
- Opening a chat from the results also reloads, so the search now stays open there too. The navigation design ends a search only on clear or Escape. The User Guide says so.
- A character, chat or database switch during a read discarded that read and left the reload to the next check, but the screen had already dropped the request for that check because a read was running. The panel then kept the old character until something else asked. `_read_until_scope_holds` reads again when the scope moved, for a passive check and for a return to Console. It compares those three values only: a read discarded for another reason, such as a settings change, still waits for the next Console sync, and so does a switch made while a search is running. This bug predates the task; it is fixed here because `test_character_header_names_only_the_current_character` hit it twice in this PR's CI.

Measured on a loaded Mac with 3,000 chats, one changing before each check: applying it to the index took 73 ms (median; 217 ms at most) and the search 26 ms (126 ms at most). A second connection writing throughout waited 5.8 ms (median) and 193 ms at worst.

Verified on 2026-12-25 against dev 62681d74ca. The new controller, widget and real-SQLite tests fail on dev code and pass with the fix. In the running app (scratch profile, local fake model streaming a reply), a chat added while "lantern" was open closed the search on dev; with the fix the new chat joined the results, the next key extended the query, and Escape restored the list.

Not clean on a loaded Mac, on dev as well as here: `test_console_character_context_geometry.py` (its pushed state is replaced by the next background check; all sizes pass with that check held off), `test_start_keeps_exact_profile_through_picker_fetch` and `test_opening_after_a_collapsed_refresh_shows_its_chats_without_refreshing` (run side by side, dev and this branch failed the same rounds).

`test_production_avatar_repaint_never_overwrites_identity_variants` failed the same way, once in this PR's CI: it pushes a made-up scope, and a background check that lands before the assert rightly restores the real one. With that check forced it fails on dev, before the reload fix and after it; with it held off it passes on all three. The test now holds the check.

Left alone: the box is still rebuilt on every render, so a caret in the middle of the text moves to the end.
<!-- SECTION:NOTES:END -->
