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
updated_date: '2026-12-12 09:04'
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

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Typing a search term in Read no longer presents the previous page as that term's results while the debounced reload is pending.

- Cause: two writers put the old page's search authority back on the pane after the term changed, and `ArticleListPane._filtered_items` skips its client-side filter while it is set.
  - `handle_items_filter_changed` stored the new term and superseded the query but left `_items_search_results_authoritative` True. Every pager push after that (`_supersede_items_query_intent`, then the debounced reload's own start) copied True onto the pane, undoing the pane's own reset in `on_input_changed`.
  - `_publish_items_rows` rolled a superseded presentation back to the committed rows with the authority it had read before its await. A refresh still mounting its rows when a term was typed came back unfiltered, as that term's results, until the reload landed.
- Fix (`e62853b9d03bc904d5f7e3b37f46503b7466b32d`, `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`):
  - The filter handler drops the screen's authority when the term changes. It is the only place the term changes while rows stay parked: `__init__` and Server Read recovery reset authority themselves. A status-only change, a refresh or a scope change keeps it, because the parked rows still answer the same term; `test_refresh_preserves_search_authority_until_transactional_outcome` pins that and still passes.
  - The three rollback sites now share one `rollback()` helper, which restores authority only while the screen still grants it (`prior_authority and self._items_search_results_authoritative`).
- Tests, in `Tests/Watchlists/test_watchlists_pagination.py` (it runs whole in the `Tests/Watchlists` PR lane, and `arch/bl-wlui-rest` does not touch it):
  - `test_typed_search_never_presents_the_unfiltered_page_as_its_results` types a term with the reload's fetch held and reads the pane after the reload has started but before it commits: authority must be False and only the matching row displayed. It then releases the fetch and checks authority comes back with the committed page.
  - `test_superseded_presentation_rollback_keeps_a_typed_search_filtering` holds a refresh inside `apply_page_items`, types a term (the search debounce is stretched so only the term supersedes the refresh), releases it, and checks the rolled-back page is filtered. It then lets the search reload commit.
  - Red on dev 87e7233194 (no fix): both failed at `assert pane.search_results_authoritative is False` (`assert True is False`); log 3 failed, 1 passed, together with the TASK-45984 test below. With only the handler change: the first passed and the rollback test still failed at the same line (2 failed, 2 passed). With both changes: both pass, and the four new nodes passed in 5 of 5 separate runs.
- TASK-45973 cross-check: `arch/bl-wlui-rest`'s `Tests/UI/test_watchlists_content_pane.py` (branch head 69699e0c05) was put into this worktree temporarily.
  - `test_j_skips_items_hidden_by_a_filter_and_does_not_mark_them_read`: 1 passed with this fix. With dev's screen in its place it failed at "the search filter must hide 'Hide me' from the displayed sequence", the TASK-45982 assertion.
  - The whole branch file with this fix: 61 passed.
  - Both files were restored with `git checkout`; sha256 matched the pre-run values and `git status` was clean.
- Runs (macOS, via the scratch-profile runner, `-n 4` unless noted). Every log was checked for `PermissionError` and `private_sqlite_helper_unavailable`; one serial comparison run had a `PermissionError` and is not counted:
  - `Tests/Watchlists/test_watchlists_pagination.py`: 52 passed.
  - `Tests/UI/test_watchlists_content_pane.py` as on dev: 28 failed, 33 passed. All 28 fail with `RecoveryRequired: raw_source_selection_changed` before reaching Read code, with `TLDW_CONFIG_PATH` set or unset, and the same 28 ids fail with dev's screen. This is the bootstrap-profile gap TASK-45970 fixes on `arch/bl-wlui-rest`, not this change.
  - Dev smoke selection (`tier_policy.select_changes`, light tier, 9 targets): 109 passed; its two `Tests/Architecture` files serially: 16 passed.
  - `Tests/Watchlists` lane, CI flags: 1012 passed (4 min 17 s).
  - The three UI files that drive Read reloads directly (`test_watchlists_items_status_filter.py`, `test_watchlists_reader_responsiveness.py`, `test_watchlists_destination_shell.py`): 97 failed, 38 passed, every failure `RecoveryRequired`, and the same 97 ids fail on dev's screen. With the `bootstrap_profile` marker added at collection by a scratch `-p` plugin (what TASK-45970 does in-file on `arch/bl-wlui-rest`): 127 passed and 8 failed on this fix; 124 passed and 11 failed on dev's screen.
    - The failing sets differ run to run on both versions. They are four tests that read the committed tree scope after one `pilot.pause()`, an Overview first-run wait, and a status-filter test whose setup can pick a row from the old page. Repeating those 5 nodes: 11 failed of 35 node-runs on this fix and 5 of 40 on dev's screen.
    - A temporary probe at the dedupe check and the reload's `finally` saw 32 reloads in four runs, none with a same-key entry in flight and none returning False; none of these tests changes the search term. Neither change runs in them.
    - `arch/bl-wlui-rest` (TASK-45973) rewrites the four scope tests to wait for the committed scope. Its versions passed 3 of 3 runs (12 of 12 node-runs) on this fix. Test file and screen were restored after every swap (sha256 checked, clean status).
  - `ruff check --select F` on both changed files: clean. `ruff format --diff`: the test file's one hunk was mine and is applied; the screen's four remaining hunks predate this change. `Tests/lint/ruff_gate.py`: RATCHET OK (1065 findings, all at or under baseline). `scripts/preflight.sh`: all derived-artifact checks passed.
- Not done: a live TUI check. The repo's `/verify` recipe runs the app against the real `~/.config/tldw_cli` profile, which this work was not allowed to touch. The mounted tests above type into the real search `Input` on the real screen.
<!-- SECTION:NOTES:END -->
