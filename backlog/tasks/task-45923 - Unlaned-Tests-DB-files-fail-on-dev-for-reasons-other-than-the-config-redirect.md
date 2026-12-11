---
id: TASK-45923
title: Unlaned Tests/DB files fail on dev for reasons other than the config redirect
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-11 17:49'
updated_date: '2026-12-11 18:26'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - testing
dependencies: []
priority: high
references:
  - Tests/DB/test_chachanotes_console_project_context_migration.py
  - Tests/DB/test_chachanotes_console_thinking_migration.py
  - Tests/DB/test_core_sqlite_owner_privacy.py
  - Tests/DB/test_subscriptions_db.py
  - Tests/DB/test_subscriptions_db_agent_read_only.py
  - Tests/DB/test_progress_wake_schema.py
  - Tests/DB/test_chachanotes_sync_log_retention_migration.py
  - Tests/DB/test_agent_runs_db.py
  - Tests/DB/test_agent_worktree_recovery.py
  - Tests/DB/goal_restart_child.py
  - Tests/DB/test_chachanotes_research_quick_note_proof_migration.py
  - Tests/DB/test_chachanotes_citation_provenance_migration.py
  - Tests/DB/test_chachanotes_console_library_policy_migration.py
  - Tests/DB/test_chat_image_db_compatibility.py
  - Tests/DB/test_private_sqlite_lock_preservation.py
  - Tests/DB/test_search_conversations_fts.py
  - Tests/DB/test_sql_debug_logging.py
  - Tests/DB/test_workflow_evidence_retention.py
  - Tests/DB/test_sqlite_source_pin_lifetime.py
  - Tests/DB/test_private_sqlite.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the 2026-12-11 sweep of unlaned test directories (sweep2, 141 red ids in Tests/DB on dev). Most Tests/DB files are on no pull-request lane, so nothing caught them going red. TASK-45911 owns the reds whose signature is the per-test config redirect (`RecoveryRequired(... raw_source_selection_changed ...)`), and TASK-45921 owns the three hard-delete nodes in test_chachanotes_message_exchanges.py and test_chachanotes_sync_log_retention.py. This task covers the rest: each red is either a test that a later commit moved the contract under, or a product change that broke an invariant the test pins. Every red needs its cause commit, a fix on the wrong side, and evidence that the fixed test still fails when the thing it pins breaks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each listed node passes alone and in a Tests/DB directory run
- [x] #2 Each fix names the commit that moved the contract and which side (test or product) was wrong
- [x] #3 Each fix group has a negative control: a temporary edit that turns the fixed test red, then a revert
- [x] #4 Reds with a different cause, and product bugs, are filed or fixed and never hidden
- [ ] #5 Lane entries for the fixed files are proposed
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Re-measure Tests/DB at -n 4 on this branch's base (dev 967ed291ad) and group the reds by error signature.
2. Bisect each group with a hand-written loop over first-parent commits, run through run.sh in a separate detached worktree (no git bisect run), descending into a merged branch when the first bad commit is a merge.
3. Re-pin a test to the shipped product when a later commit moved the contract on purpose; fix the product minimally when it broke an invariant the test rightly pins.
4. Run one negative control per fix group: a temporary product or test edit, a red run, a byte-for-byte restore.
5. Verify: each node alone with -p no:xdist, Tests/DB at -n 4 twice, Tests/Architecture serially against base, preflight, ruff F and the ruff gate.
6. Record reds that need their own task, and propose lane entries.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Base dev 967ed291ad, Tests/DB at `-n 4`: 103 failed and 1 error. Of the failures, 64 were stale tests; this branch re-pins them and changes no product code. The other 39 failures and the error are not fixed here:
- 36 nodes in a file that was red from the day it landed (B below);
- the three TASK-45921 hard-delete nodes, left alone;
- the error, a teardown error from `Tests/conftest.py`, which this task may not edit (C below).

Each cause was confirmed by running the nodes at the named commit and at its parent in a detached base worktree, green at the parent and red at the commit, unless the row says otherwise. When the first bad first-parent commit was a merge, the loop was re-run inside the merged branch.

| Node(s) | Cause (commit) | Wrong side | Fix |
|---|---|---|---|
| `test_chachanotes_console_project_context_migration.py`, the 28 nodes built on `_minimal_v41_partial_database` | d617cbfb13 (2026-08-28, #2190): the v41->v42 log line reads `self._db_diagnostic_ref`, which `__init__` sets; the fixture's `object.__new__` stand-in never did. 98119ff5d0: 33 passed; d617cbfb13: 28 failed. | test | The stand-in sets `_db_diagnostic_ref = "memory"`. |
| `test_chachanotes_console_thinking_migration.py`, 6 nodes | c78f641adf (2026-08-30, semantic trace ledger). Its v57 guard refuses the raw `UPDATE messages` the tests seeded with. It also made soft-delete tombstones keep their semantic bytes on purpose (`Docs/Development/console-semantic-mutation-inventory.md`; spec 2026-08-28 line 210). 872a325483: green; c78f641adf: red. | test | Seeds go through `_seed_raw_message_column`, an authorized write for exactly one message and column, as `Tests/Chat/test_console_thinking_persistence.py` does. The three tombstone tests assert `deleted = 1`, the bytes captured before the delete, and no live read. Their sync-payload privacy assertions are unchanged. |
| `test_core_sqlite_owner_privacy.py`, 5 `rag_indexing` nodes | cbb39dd767 (2026-10-12, TASK-33132): RAG_Indexing_DB opens through `SQLiteStoreKernel`, whose opener calls `connect_private_sqlite`, so the old module attribute no longer exists. f7a3d44714: 10 passed; cbb39dd767: 5 failed. | test | The case patches the seam in `store_kernel`. |
| `test_subscriptions_db.py`, 3 nodes; `test_subscriptions_db_agent_read_only.py`, 1 node | cd65558bc9 (2026-10-12, Dreams URL provenance) made v3 current. The tests used 3 as the unknown future version and pinned `[(2,)]`. Parent: 7 passed; commit: 4 failed. | test | The future version is `_CURRENT_SCHEMA_VERSION + 1`; the read-only pin is `_CURRENT_SCHEMA_VERSION`. |
| `test_progress_wake_schema.py`, 3 nodes | 7bc9bd4398 (2026-10-11, schema24 goal ledger) extended the linear chain past 23. Parent: 4 passed; commit: 3 failed (`24 == 23`). | test | The test asserts that the upgrade lands at `AgentRunsDB._CURRENT_SCHEMA_VERSION`. |
| `test_chachanotes_sync_log_retention_migration.py`, 3 nodes | c78f641adf. Today's `soft_delete_message` and `update_message` go through the semantic coordinator and the graph epoch, which are v56 tables a genuine v44 database lacks. Same red/green pair as above. | test | `_write_message_as_v44` edits or soft-deletes with the statement the v44 writer ran. The v44 triggers still write the intents this step purges. |
| `test_agent_runs_db.py`: `test_real_v18_definition_rows_upgrade_reopen_and_remain_unchanged`, `test_v18_upgrade_is_guarded_when_definition_cap_column_already_exists`, `test_v20_routing_upgrade_preserves_wall_caps_worktrees_and_owner_data`; `test_agent_worktree_recovery.py::test_runtime_reopen_migrates_v19_and_preserves_definition_cap` | 175ea27008 (2026-11-01, workflow admission, landed by merge e10ce63fe8 of #3480 on 2026-11-11). The workflow steps re-run when their version rows are missing, and the admission step creates `workflow_task_claims` without IF NOT EXISTS. The fixtures deleted the version rows but kept the tables, a state no real database has. 5e6f8e57e9: pass; 175ea27008: fail (`table workflow_task_claims already exists`). | test | The rewinds call `_drop_later_history` from `test_automatic_work_migration.py`, the helper f87a1c4a15 used to repair the laned fixtures with this same cause. |
| `test_goal_restart_process.py`, 2 nodes | Not a dev regression. Since the file was added (09c38664b4, 2026-10-11), the child's temp guard has compared an unresolved `TMPDIR` (`/var/...`) with the resolved `tmp_path` (`/private/var/...`). It passed only because default basetemp names contain "pytest"; a basetemp named otherwise, such as run.sh's `arch-bt-<label>`, exposes it. | test (guard) | Both sides are resolved, and `tempfile.gettempdir()` is used, so an unset TMPDIR no longer raises KeyError. The guard still rejects a config path outside the temp root. |
| `test_chachanotes_research_quick_note_proof_migration.py`, 2 nodes | 38b2704b36 (2026-08-30, Agent Lessons, #2250): `add_keyword` writes `keywords.sync_id`, a v58 column, so the patched-v42 seed broke. 229ae7d78f: 7 passed; 38b2704b36: 2 failed. Two later changes also hit these nodes: 2bf446152d (2026-09-11) added `note_links`, which note writers need, and 256ac9ca9f (2026-10-01, ADR-208) deleted the decorative `chachanotes_v42_to_v43_research_quick_note_proofs.sql` twin that the parity test read. | test | The seed uses `chachanotes_db_at_version(..., 42)` (which supplies `note_links`) and inserts keywords with the v42 columns. Per ADR-208 the parity test asserts that the twin is absent and that the inline constant, the only executed source, is non-empty. The rollback half is unchanged. |
| `test_chachanotes_citation_provenance_migration.py::test_schema_has_every_unique_and_partial_index` | a102776f0d (2026-09-10, landed by merge 1f3184655b of #2504) wired voice trace provenance in as v71->v72, adding two lookup indexes that are plan-pinned in `scripts/index_plan_pin_census.tsv`. f7df03d5e8: pass; a102776f0d: fail. | test | Adds both indexes to `UNIQUE_INDEX_CONTRACT`, citing that commit. |
| `test_chachanotes_console_library_policy_migration.py`, 1 node | 7970fbcada (2026-11-01, prompt mix-ins) appends `console_dispatch_checkpoints.mixin_snapshot_schema_version`. Parent: pass; commit: fail. | test | The column is added to the exact contract. |
| `test_chat_image_db_compatibility.py::TestDatabaseMigrationCompatibility::test_backward_compatibility` | b4e6570dde (2026-09-02, #2312) closes the transaction's cursor on exit. 66edc71091: pass; b4e6570dde: fail. | test | Rows are fetched inside the `with` block. |
| `test_private_sqlite_lock_preservation.py`, 1 node | bd1a4258ea (2026-10-10) retired the `settings.bulk_backup` owner. Parent: pass; commit: fail with "Unknown SQLite owner". | test | Uses `tts.profile_migration_backup`, which has the same private, read-only targets and centralized backup. |
| `test_search_conversations_fts.py::TestListLibraryConversationsPage::test_exact_total_and_stable_recency_order` | dd8d60c9e8 (2026-10-18, archived chat recovery) added `archived_at` to Library conversation items. | test | The key is added to the expected set. |
| `test_sql_debug_logging.py::test_add_message_debug_log_redacts_sensitive_insert_params` | c78f641adf: `add_message`'s INSERT moved off `execute_query` into the semantic coordinator, which logs no SQL, so the INSERT log line the test looked for is gone. Pre-c78f641adf, `add_message` called `execute_query(..., redact_params=True)`. Same red/green pair as above. | test | The test still requires the capture to be non-vacuous: `add_message`'s own DEBUG output must be captured. It now checks that no DEBUG line carries the body, sender or client id, and that any INSERT line that comes back redacts its parameters. |
| `test_workflow_evidence_retention.py::test_actual_historical_catalog_near_bound_payloads_upgrade_without_rewriting[25]` | Red from the day it landed. The file was added at 7ab7264ba6 (2026-11-01) on the #3480 branch, where both params failed to build their catalog. 6125fbc5b8 (2026-11-08) then renumbered the workflow steps up by one (`agent_runs_v24_to_v25_workflow_runs.sql` became `v25_to_v26`), so a v25 catalog predates every workflow table, and the test fails with `unknown_workflow`. It landed red on dev at e10ce63fe8. The parent of 6125fbc5b8 (a807633c35) does not import (NameError), so no green/red pair exists at that commit; the renames in its diff are the evidence. | test | The parametrization is `[26, 27]`: the first workflow catalog and the admission catalog, which is what `[25, 26]` meant when it was written. |

**Negative controls.** Each was a temporary edit, then a run of the fixed nodes, then a byte-for-byte restore. After all of them, `git diff` hashed the same as before.

| Group | Edit | Result |
|---|---|---|
| project context | Drop the `_table_check_references_console_project_context` clause from the v41->v42 shape check | 11 of 33 red ("DID NOT RAISE") |
| thinking | Inside `soft_delete_message`, an authorized `UPDATE ... SET thinking_blocks_json = NULL` after the tombstone | red at the retained-bytes assertion. An unauthorized clearing is refused by the v57 guard instead. |
| rag_indexing seam | `store_kernel` opener passes `check_same_thread=True` | 2 of 10 red |
| subscriptions | Version guard accepts `{1, 2, 3, 4}` | the 3 future-version nodes red |
| progress wake | Step 31 no longer records its version | 4 of 4 red |
| v44 retention | The step's one-off `messages` purge gets `WHERE 0 AND ...` | 2 of 7 red, the backlog-purge and rewind nodes |
| agent runs | The v19 `max_wall_seconds` column gets `DEFAULT 1.0` (runtime and .sql) | the real-v18-rows node red |
| research quick note | The keyword purge matches any length | the near-prefix node red |
| citation | The legacy-message index covers `(legacy_message_id, trace_id)` | red |
| library policy | `mixin_snapshot_schema_version` is TEXT | red |
| chat image (test edit) | Fetch after the `with` block again | red |
| lock preservation (test edit) | Owner back to `settings.bulk_backup` | red |
| search | Drop `archived_at` from `_library_conversation_item` | red |
| sql debug | `add_message`'s DEBUG line includes the body | red |
| workflow evidence | Step 28 rewrites `workflow_plan_revisions.payload_hash` | `[26]` and `[27]` red |
| goal restart guard | The guard statement alone, with the config path under `$HOME` and then under the temp root | rejected, then accepted |

**Filed or fixed beyond the re-pins:**

- **B. `test_sqlite_source_pin_lifetime.py`, 36 of 37 nodes, red from the day it landed. Filed as TASK-45924.**
  - The file was added by b5251e9a6e (2026-09-16), and at that commit 36 failed and 1 passed.
  - Nine days earlier, 61a49de2e0 (2026-09-07) had moved the POSIX source pin into a helper process: `_pin_sqlite_source` now requires `reservation=` and `deadline=` and returns early on every non-Windows platform. The test drives the in-process path, patching `_open_artifact_fd`, native allocation and `_native_close` in the parent, and that path is no longer reached.
  - The failures are of three kinds: `TypeError: missing 'reservation' and 'deadline'`, `capture_sqlite_source_changed`, and `assert removed`.
  - The in-process fd branch after the non-Windows return also looks unreachable. It is guarded by `private_paths._posix_guards_available()`, which is false on Windows (`_NOFOLLOW == 0`).
  - The follow-up should rewrite these lifetime proofs against the helper seam or retire them, and settle that branch.
- **C. `test_private_sqlite.py` teardown ERRORs, order-dependent: 1 in the base run, 38 in sweep2. Fixed on this branch.**
  - a91a9645c4 (2026-11-20, TASK-42018) added `_clear_bootstrap_console_receipts` to the `isolate_test_environment` teardown. It calls the global `sqlite3.connect`.
  - pytest tears the function's `monkeypatch` down after that finalizer, so a test that replaced `sqlite3.connect` with a forbidding stub (23 sites in this file) still has the stub in place during teardown. The error fires only once an earlier test in the same worker has left a bootstrap ChaChaNotes file.
  - Each node passes alone, and the file alone passes: 356 passed, 2 skipped.
  - **Proof**, from a temporary probe file, since deleted, that leaves the bootstrap file:
    - With `test_restore_rejects_same_source_and_destination_before_open` and `test_wrong_owner_main_database_blocks_raw_connect`: 3 passed, 2 errors (`Failed: raw SQLite connection opened` at teardown).
    - With a probe test that leaves `sqlite3.connect` patched: ERROR at teardown. The same patch scoped with `monkeypatch.context()`: clean.
  - **Fix.** `Tests/conftest.py` binds the real `sqlite3.connect` once at import (`_REAL_SQLITE_CONNECT`), and `_clear_bootstrap_console_receipts` uses it. Tests/DB at `-n 4` afterwards: 39 failed / 3568 passed / 44 skipped / **0 errors** (544 s, under the machine's heavy load). The 39 are B's 36 and TASK-45921's 3.

**Verification (2026-12-11, base dev 967ed291ad).**
- Each of the 65 fixed node ids, 64 plus the new `[27]`, passes alone with `-p no:xdist`.
- Tests/DB at `-n 4`:
  - base: 103 failed / 3504 passed / 44 skipped / 1 error (489 s).
  - head, run 1: 39 failed / 3568 passed / 44 skipped / 25 errors (292 s).
  - head, run 2: 39 failed / 3568 passed / 44 skipped / 24 errors (290 s).
  - The 39 failures are the same ids in both head runs: 36 from B and the 3 TASK-45921 nodes.
  - Every error is a C teardown error in `test_private_sqlite.py`. Their number depends on test order (sweep2 saw 38).
  - None of the 64 fixed nodes failed in either run.
- Tests/Architecture, run serially with `-p no:xdist --timeout=2400`:
  - base: 1 failed / 1608 passed / 5 skipped.
  - head: 1 failed / 1608 passed / 5 skipped.
  - It is the same failure on both, `test_backup_owner_inventory.py::test_every_persistence_source_symbol_has_reviewed_owner_row`, which was already red on dev.
- `ruff check --select F` on the touched files passes, and `Tests/lint/ruff_gate.py` exits 0. `ruff format --check` flags only `test_agent_worktree_recovery.py` and `test_private_sqlite_lock_preservation.py`, which were already unformatted on base with the same hunks.
- `scripts/preflight.sh`, run through run.sh with python3.12, passes: "all derived-artifact checks passed".

**AC #1** is open for B's 36 nodes only, which TASK-45924 owns. **AC #4:** B is filed as TASK-45924, and C is fixed here. **AC #5 (lanes).** This task edits no workflow file. Proposed lane entries:
- the 18 test files this branch touches, in a bootstrap-profile step of the DB lane, with `goal_restart_child.py` going with `test_goal_restart_process.py`;
- or, better, Tests/DB as its own job, once B and C are fixed.

The directory took about 290 s locally at `-n 4`.

Files: the 18 `Tests/DB` files this task's references list first. `test_sqlite_source_pin_lifetime.py` (B) is unchanged. C's fix is in `Tests/conftest.py`, and `test_private_sqlite.py` is unchanged.
<!-- SECTION:NOTES:END -->
