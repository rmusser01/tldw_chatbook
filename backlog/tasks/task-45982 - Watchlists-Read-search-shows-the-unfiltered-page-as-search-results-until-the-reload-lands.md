---
id: TASK-45982
title: Watchlists Read search shows the unfiltered page as search results until the reload lands
status: Done
assignee: []
created_date: '2026-12-12 07:13'
labels:
  - bug
  - watchlists
  - ui
updated_date: '2026-12-12 17:37'
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`WatchlistsCollectionsScreen._supersede_items_query_intent` parks the old rows and calls `_push_items_pager_state()`, but leaves `_items_search_results_authoritative` as it was. When a search term is typed, the pane is re-seeded with the previous page's authority, so the unfiltered page, including rows the term excludes, is presented as the search result until the debounced reload commits. Found under TASK-45973: a Linux probe read `auth=True` with the unfiltered rows 0.06 s after typing. `Tests/UI/test_watchlists_content_pane.py::test_j_skips_items_hidden_by_a_filter_and_does_not_mark_them_read` holds the reload back and is red on this until it is fixed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Between typing a search term and the reload's commit, the Read pane never presents the previous unfiltered rows as search results
- [x] #2 A test that reads the pane before the reload commits fails without the fix
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace how a typed term reaches the Read pane (`ArticleListPane.on_input_changed` -> `ItemsFilterChanged` -> `handle_items_filter_changed` -> `_supersede_items_query_intent` -> `_push_items_pager_state`) and list every writer of the screen's and the pane's search authority.
2. Write a test that holds the debounced reload's fetch and reads the pane before the commit; confirm it fails on dev.
3. Drop the screen's authority where the term changes. Give every other writer that can re-grant stale authority its own test that fails without its fix: the presentation rollbacks in round 1; after the independent review, paging commits, same-term edits and the keystroke-to-handler window.
4. Cross-check `arch/bl-wlui-rest`'s j-skip test, then run the changed file, the dev smoke selection, the `Tests/Watchlists` lane, lint and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Typing a search term in Read never presents rows the term did not match as that term's results. That holds while the debounced reload is pending, after a superseded presentation rolls back, and when the old query's pages are paged after a failed search.

- Cause: authority (`_items_search_results_authoritative` on the screen, `search_results_authoritative` on `ArticleListPane`, which then skips its client-side filter) was re-granted to rows answering an older term by four writers:
  - `handle_items_filter_changed` stored the new term but left the screen's authority True, and every later pager push (`_supersede_items_query_intent`, the debounced reload's start) copied it onto the pane.
  - `_publish_items_rows`' rollback restored the authority it had read before its await, after the term had changed.
  - The same rollback, run between a keystroke (the pane drops authority at once) and the screen handling its `ItemsFilterChanged`, restored authority from the screen's not-yet-updated flag.
  - After a failed search reload, the old query's snapshot stays committed under the new term, and `_present_cached_items_page` and `_load_next_items_page` set authority True on every page turn.
- Fix (`tldw_chatbook/UI/Screens/watchlists_collections_screen.py`):
  - `e62853b9d0`: the filter handler drops the screen's authority when the term changes. The three rollback sites share one `rollback()` that restores authority only while the screen still grants it.
  - `dbc98131c8` (review finding 3): the handler decides that the term changed on the query's normalised term (`_normalize_items_search`, now also used by `_items_page_key`). Before, a whitespace- or case-only edit dropped the authority of rows that still answer the query and re-ran it. Such an edit now re-queries nothing and pushes the screen's authority back to the pane, which dropped it on the keystroke.
  - `2e4573a046` (findings 4 and 7): the rollback also requires the pane's live authority, so the reset made on a keystroke survives. The dead first assignment of `prior_authority` is gone.
  - `efbc25f7ab` (finding 1): cached-page and continuation publishes grant authority only when the snapshot's search matches the current term (`_snapshot_answers_search`), both while the rows mount (`_publish_items_rows(..., authoritative=...)`) and at commit. `7bc8133c52` reads it once, before the continuation loop: continuations keep the snapshot's query, and reading it inside the loop added a B023 finding that failed the ruff ratchet.
  - Status, refresh and scope changes keep authority, because the parked rows still answer the same term. `test_refresh_preserves_search_authority_until_transactional_outcome` pins that and passes.
- Tests, all in `Tests/Watchlists/test_watchlists_pagination.py` (it runs whole in the `Tests/Watchlists` PR lane; `arch/bl-wlui-rest` does not touch it). Each failed without its fix:

  | Test | Red without its fix |
  |---|---|
  | `test_typed_search_never_presents_the_unfiltered_page_as_its_results` | dev 87e7233194: pane authority `True is False` |
  | `test_superseded_presentation_rollback_keeps_a_typed_search_filtering` | handler fix only: the same assertion |
  | `test_a_whitespace_or_case_only_search_edit_keeps_the_committed_results` | head 78824d3d3c: "the query did not change" (`_items_page_loading` was True) |
  | `test_a_rollback_before_the_keystrokes_filter_message_keeps_the_pane_reset` | head 78824d3d3c: "the rollback must keep the pane's reset for the typed term" |
  | `test_paging_after_a_failed_search_reload_keeps_the_typed_term_filtering[next, previous]` | head 78824d3d3c: screen authority `True is False`, both cases |

  - Each review fix was also reverted alone on the final tree, one run each. Every test above went red at its own assertion, and the file was restored (sha256 checked).
  - The keystroke-rollback test forces its order: it cancels the refresh and delivers the keystroke to `on_input_changed` with no await between them. It asserts the screen's authority was still True when the rollback ran, so the window it pins was open.
- TASK-45973 cross-check: `arch/bl-wlui-rest`'s `Tests/UI/test_watchlists_content_pane.py` (head 69699e0c05) was put into this worktree temporarily. The whole file passed with the round-2 fix (61 passed), `test_j_skips_items_hidden_by_a_filter_and_does_not_mark_them_read` included. In round 1 that node failed with dev's screen at "the search filter must hide 'Hide me' from the displayed sequence", the TASK-45982 assertion. It was restored with `git checkout`; sha256 matched and `git status` was clean.
- Runs (macOS, via the scratch-profile runner, `-n 4` unless noted). Every log was checked for `PermissionError` and `private_sqlite_helper_unavailable`; a run with either was re-run and not counted:
  - `Tests/Watchlists/test_watchlists_pagination.py`: 57 passed.
  - Dev smoke selection (`tier_policy.select_changes`, light tier, 9 targets): 114 passed; its two `Tests/Architecture` files, serially: 16 passed.
  - `Tests/Watchlists` lane, CI flags: 1010 passed and 7 failed, on a loaded machine (8 min 37 s against round 1's 4 min 17 s). Four failures were environmental: three `private_sqlite_helper_unavailable`, and one `PermissionError` import. The other three were Sources pane tests, which this change does not touch (`IndexError`, `NoMatches` for `#sources-table`, and a create-form assertion). Re-run serially, 6 of the 7 passed. The three Sources pane nodes then passed in 3 of 3 serial runs.
  - Each review commit's own tests passed (serially) before it was committed. The nine Read-reload nodes then passed in 3 of 3 separate runs.
  - `Tests/UI/test_watchlists_content_pane.py` as on dev (round 1): 28 failed, 33 passed, all `RecoveryRequired: raw_source_selection_changed` before any Read code runs, and the same 28 ids fail with dev's screen. That is the bootstrap-profile gap TASK-45970 fixes on `arch/bl-wlui-rest`.
  - Round 1 also ran three Read UI files with the `bootstrap_profile` marker added by a scratch plugin. Their failures flip on dev's screen too: single-pause tree-scope tests, an Overview wait, and a status-filter test whose setup can pick a row from the old page. A probe showed none of this change's code runs in them, and `arch/bl-wlui-rest`'s rewritten scope tests passed 12 of 12 node-runs on the fix.
  - `ruff check --select F` on both files: clean. `ruff format --diff`: only the screen's four pre-existing hunks remain. `Tests/lint/ruff_gate.py`: RATCHET OK (1065 findings, all at or under baseline). `scripts/preflight.sh`: no single run escaped the EPERM refusals, so every check is counted from a run in which it read cleanly. The last run passed every check except the production diagnostic inventory, which hit EPERM; run on its own, that check then passed. The textual worker contract still reports "354 post-await DOM lookup(s) in 149 function(s), none new", the same count as round 1.
- Not done: a live TUI check. The repo's `/verify` recipe runs the app against the real `~/.config/tldw_cli` profile, which this work may not touch. The mounted tests type into the real search `Input` on the real screen.
<!-- SECTION:NOTES:END -->
