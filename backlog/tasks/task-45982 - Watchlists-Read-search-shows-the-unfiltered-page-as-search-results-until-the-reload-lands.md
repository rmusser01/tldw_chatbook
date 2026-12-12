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
updated_date: '2026-12-12 18:50'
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
5. After the re-review: check how both backend search modes match before choosing what counts as one term, and move this branch's Read helpers out of the screen so the branch adds no net lines to it.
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
  - `dbc98131c8` (review finding 3): the handler decides that the term changed on the query's normalised term (`_normalize_items_search`, now also used by `_items_page_key`). Before, a whitespace- or case-only edit dropped the authority of rows that still answer the query and re-ran it. Such an edit now re-queries nothing and re-pushes the screen's authority, which the pane dropped on the keystroke. The push copies the screen's flag, so it is False while a search reload is pending or has failed.
  - `87fc57d0a7` (re-review): that normaliser casefolded, which merged spellings the backend keeps apart. A stdlib SQLite probe with this FTS table's shape showed 'STRASSE' and 'straße' match different rows in both FTS5 (default tokenizer: case folded, `ß` not) and the LIKE fallback (ASCII case only), and 'ÉLAN' and 'élan' differ under LIKE. The normaliser now strips edge whitespace and lowercases ASCII only, the folding both modes share. `_items_page_key` and paging authority use it, so the same-key dedupe no longer joins a run for the other spelling either.
  - `2e4573a046` (findings 4 and 7): the rollback also requires the pane's live authority, so the reset made on a keystroke survives. The dead first assignment of `prior_authority` is gone.
  - `efbc25f7ab` (finding 1): cached-page and continuation publishes grant authority only when the snapshot's search matches the current term (`_snapshot_answers_search`), both while the rows mount (`_publish_items_rows(..., authoritative=...)`) and at commit. `7bc8133c52` reads it once, before the continuation loop: continuations keep the snapshot's query, and reading it inside the loop added a B023 finding that failed the ruff ratchet.
  - `3e67f698ec` (screen size): the screen is over its module size budget on dev, and this branch had added 85 net lines to it. `_normalize_items_status_filter`, `_normalize_items_search`, `_published_page_rows`, `_ItemStatusIntent` and `_snapshot_answers_search` (now a function of the snapshot and the typed term) moved unchanged into `UI/Watchlists_Modules/reader_items.py`. They keep their names and the screen imports them back. The moved bodies are AST-equal to the originals apart from docstring indentation and that one parameter, and none of them logs, so the diagnostic inventory is unchanged. After the third review's fixes the screen is 14,366 lines against dev's 14,385, 19 under. `test_module_does_not_grow_past_its_budget` still fails on it at budget 14,311, as on dev. `a300bebe5d` corrects the moved module's docstrings: the screen is still over budget, and the normaliser leaves some equivalent edits (inner whitespace runs, word order) as new queries.
  - Status, refresh and scope changes keep authority, because the parked rows still answer the same term. `test_refresh_preserves_search_authority_until_transactional_outcome` pins that and passes.
- Tests, all in `Tests/Watchlists/test_watchlists_pagination.py` (it runs whole in the `Tests/Watchlists` PR lane; `arch/bl-wlui-rest` does not touch it). Each failed without its fix:

  | Test | Red without its fix |
  |---|---|
  | `test_typed_search_never_presents_the_unfiltered_page_as_its_results` | dev 87e7233194: pane authority `True is False` |
  | `test_superseded_presentation_rollback_keeps_a_typed_search_filtering` | handler fix only: the same assertion |
  | `test_a_whitespace_or_case_only_search_edit_keeps_the_committed_results` | head 78824d3d3c: "the query did not change" (`_items_page_loading` was True) |
  | `test_a_rollback_before_the_keystrokes_filter_message_keeps_the_pane_reset` | head 78824d3d3c: "the rollback must keep the pane's reset for the typed term" |
  | `test_paging_after_a_failed_search_reload_keeps_the_typed_term_filtering[next, previous]` | head 78824d3d3c: screen authority `True is False`, both cases |
  | `test_a_non_ascii_case_edit_is_a_new_query[STRASSE-straße, ÉLAN-élan]` | head fcbddf9f11: "a different query re-fetches", both cases |

  - Each review fix was also reverted alone on the final tree, one run each. Every test above went red at its own assertion, and the file was restored (sha256 checked).
  - The keystroke-rollback test forces its order: it cancels the refresh and delivers the keystroke to `on_input_changed` with no await between them. It asserts the screen's authority was still True when the rollback ran, so the window it pins was open.
- TASK-45973 cross-check: `arch/bl-wlui-rest`'s `Tests/UI/test_watchlists_content_pane.py` (head 69699e0c05) was put into this worktree temporarily. The whole file passed with the round-2 fix (61 passed), `test_j_skips_items_hidden_by_a_filter_and_does_not_mark_them_read` included. In round 1 that node failed with dev's screen at "the search filter must hide 'Hide me' from the displayed sequence", the TASK-45982 assertion. It was restored with `git checkout`; sha256 matched and `git status` was clean.
- Runs on the final tree (`a300bebe5d`; macOS, via the scratch-profile runner, `-n 4` unless noted). Every log was checked for `PermissionError`, `private_sqlite_helper_unavailable`, open-file exhaustion and refused reads; a run with any was re-run and not counted. The lane and the move's UI comparison ran on `3e67f698ec`; the code changes after it are confined to `_replace_items_snapshot`'s cancel handler and join loop:
  - `Tests/Watchlists/test_watchlists_pagination.py`: 61 passed.
  - Dev smoke selection (`tier_policy.select_changes`, light tier, the same 9 targets): 118 passed; its two `Tests/Architecture` files, serially: 16 passed.
  - `Tests/Watchlists` lane, CI flags: 1018 passed, 1 failed. The failure, `test_sources_pane_renders_table_and_toolbar` (`NoMatches` for `#sources-filter-editor`), is in Sources pane code this change does not touch; alone it passed 3 of 3 on this tree and 3 of 3 with dev's screen. The round-2 lane run had three similar Sources pane load failures, which also passed on re-run.
  - The move, checked against the pre-move commit and dev: `test_watchlists_read_status.py`, `test_watchlists_item_actions.py`, `test_watchlists_items_status_filter.py`, `test_watchlists_reader_responsiveness.py` and `test_watchlists_content_pane.py`, with the `bootstrap_profile` marker added by a scratch plugin: 106 passed, 3 failed. Each of the three was then run 3 times on the moved tree, on the pre-move screen and on dev's screen. `test_mark_unread_refuses_to_overwrite_an_item_ingested_by_the_real_gesture` failed in all 9 runs: its precondition that the cached dict is stale after Ingest no longer holds, on dev too. dev's own version of `test_j_skips_items_hidden_by_a_filter_and_does_not_mark_them_read` and `test_the_open_item_survives_a_reload_under_a_narrow_filter` flip on all three. The move adds no failure.
  - `Tests/Architecture/test_module_size_ratchet.py`, the screen's rows and the guard-size row, serially: `test_module_does_not_grow_past_its_budget` fails at 14,366 against budget 14,311 (dev: 14,385); the slack and guard-size rows pass.
  - Each review commit's own tests passed (serially) before it was committed; the thirteen Read-reload nodes pass on the final tree.
  - `Tests/UI/test_watchlists_content_pane.py` as on dev (round 1): 28 failed, 33 passed, all `RecoveryRequired: raw_source_selection_changed` before any Read code runs, and the same 28 ids fail with dev's screen. That is the bootstrap-profile gap TASK-45970 fixes on `arch/bl-wlui-rest`.
  - Round 1 also ran three Read UI files with the `bootstrap_profile` marker added by a scratch plugin. Their failures flip on dev's screen too: single-pause tree-scope tests, an Overview wait, and a status-filter test whose setup can pick a row from the old page. A probe showed none of this change's code runs in them, and `arch/bl-wlui-rest`'s rewritten scope tests passed 12 of 12 node-runs on the fix.
  - `ruff check --select F` on the screen, `reader_items.py` and the test file: clean. `ruff format --diff`: `reader_items.py` and the test file are formatted; the screen's three remaining hunks are dev's own (dev has four; the fourth moved out with `_published_page_rows`). `Tests/lint/ruff_gate.py`: RATCHET OK (1065 findings, all at or under baseline). `scripts/preflight.sh`: all derived-artifact checks passed, in a run with no refused reads (the earlier tries in that round were refused reads and are not counted).
- Not done: a live TUI check. The repo's `/verify` recipe runs the app against the real `~/.config/tldw_cli` profile, which this work may not touch. The mounted tests type into the real search `Input` on the real screen.

**Pre-import budget (after PR #4167 opened).** The moved helpers first went to a new module, `UI/Watchlists_Modules/reader_items.py`. That pushed `Tests/Performance/test_screen_preimport_payload_budget.py::test_preimport_pass_payload_stays_within_budget` to 560 tldw modules against its limit of 559 (dev was exactly at the limit). The helpers now live, still AST-identical, at the end of `reader_item_snapshot.py`, which the screen already loads, and `reader_items.py` is gone. The screen is 14,364 lines against dev's 14,385. Runs: the pre-import budget test 2 passed; `test_watchlists_pagination.py` 61 passed; the dev smoke selection (6 test files) 278 passed; its two Architecture files 16 passed serially.
<!-- SECTION:NOTES:END -->
