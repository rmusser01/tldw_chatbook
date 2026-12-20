---
id: TASK-47900
title: Keep agent run logs out of the user's project folder
status: Done
assignee:
  - '@claude'
created_date: 2026-12-19 21:29
labels:
- agents
- workspaces
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Once the folder became writable, the app created .agent-runs/ inside the user's project folder (Agents/run_log.py:33-35, TASK-1270 sandbox fallback). It gitignores itself but is clutter in a user's folder. Check the original reasons first.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Run logs live in the app's data directory by default, or the reason they must live in the folder is recorded in an ADR and surfaced to the user
- [x] #2 Existing run-log reading keeps working (migration if needed)
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace why the log went into the folder: the run-memory design spec §3.3 ("a user-visible artifact they can open, diff, and keep") and TASK-1270, which dotted it so sub-agents cannot read it through `grep_files`/`glob_files` once TASK-850 let those tools search folders. No ADR recorded it.
2. Find every place that picks the log root. `run_log.resolve_log_root` (AgentService and the Console's non-native path) and `native_source_storage._AgentSources.prepare` (the Console's native path) both prefer `roots[1]`, a bound folder. Make both use `roots[0]`, the app-owned sandbox or chat scratch. Leave `bind()`'s unconditional dotting alone.
3. Keep logs older versions left in folders readable without moving them: `legacy_log_roots()` returns the bound folders, `resolve_existing_log_dir` searches them after the log root, and `search_run_log scope="conversation"` admits them, only for runs it cannot find under the log root.
4. TDD: pin the new root (writer and resolver), a folder that stays untouched with old logs in it, and a legacy log found by the reader and by an end-to-end cross-run search. Re-point the pre-existing tests whose premise was the folder root.
5. Record the decision as ADR-417, amend spec §3.3, and say where logs live in the user guide.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
New run logs no longer land in a bound folder. `resolve_log_root` and the Console's native source selection both return `roots[0]` of `allowed_file_roots`. That is `<user data>/tool_sandbox/.agent-runs/` outside the Console, and the chat's private scratch in the Console, which is what an unbound chat already used. No new profile path was added, and the backup owner and census are unchanged.

Why the log was in the folder: the run-memory spec §3.3 wanted a user-visible artifact. TASK-1270's guarantee (sub-agents cannot read the parent's log through `grep_files`/`glob_files`) still holds: `bind()` still dots the directory, and the log now sits only under the sandbox or scratch root. Old trees in a folder are no longer renamed, so every file-tool family excludes the exact run-log trees at the top of each root it works in (`agent-runs/`, `.agent-runs/`, the configured `run_log_dir_name` and its dotted form; `run_log_exclusion_paths`). Built-in tools get them in `_exclusion_aware_context` for the sandbox root and each admitted folder (`current_folder_binding_exclusions` stays the user's own exclusions, as its tests pin); `fs_*` and the virtual CLI through `WorkspaceToolExecutor._call_context` for every local root, the chat's scratch included (the `fs_*` tools allow hidden paths, ADR-300); `fs_search_index` through its live floor. A first version hid the undotted name from `grep_files`/`glob_files` only; re-review showed `read_file`, `list_directory` (`include_hidden`) and the `fs_*` tools could still read both trees. The run-log readers read the trees directly and never go through those exclusions. Accepted limits (exact paths, no tree scan, ADR-174): a parent folder bound later, overlapping bindings, and a name configured earlier; ADR-417 and the User Guide record them. The decision is ADR-417 (new; no earlier ADR recorded the folder choice), with a dated amendment at the top of spec §3.3 and a README row.

History search: `history_execution(service, writer_root)` yields the resolved log root plus the current writer's own root (a Console chat's scratch, via `console_writer_source(writer).root` or the writer's explicit root) and admits both. Review found the first version searched only the global root, so in a folder-bound Console chat run 2 reported run 1 as not located and the old-folder step ran on every search.

Old logs: nothing in a folder is written, renamed or deleted. Only for a run still missing does the search open `legacy_history_execution(service, writer)`, which calls `legacy_log_roots(writer)`: the Console chat's own admitted folders (read roots), read through `_AgentSources.legacy_log_roots` with the chat's own registry and run-workspace scope, under `operation_owned_connection` so the registry handle is retired (the TASK-46524 lease cause). Any other writer gets `()`; the app's active Workspace and its default registry are never read. `resolve_existing_log_dir(..., extra_roots=...)` searches those roots after the log root and never looks in folders on its own. The old-folder step is best effort: a refused admission or any error leaves the run reported as not located. The Console's View full log reads through a process-local locator that records the new root, so it needs no fallback.

Trade-offs, recorded in ADR-417:
- In a folder-bound Console chat, logs now end with the chat's scratch, as an unbound chat's always did.
- TASK-1270's undotted-to-dotted rename now runs only under the log root, so a folder whose last agent run predates 2026-07-28 keeps an undotted `agent-runs/`, excluded from the file tools. The user guide says those folders are safe to delete. A user's own top-level directory with a run-log name is excluded too.
- Per-folder keying was skipped: run ids are UUIDs and every reader resolves by run id.

Tests: new `test_real_resolve_log_root_never_picks_a_bound_workspace_folder` (rewritten from `..._prefers_workspace_over_sandbox`), `test_bind_with_a_writable_folder_bound_leaves_the_folder_untouched`, `test_finds_a_log_left_in_a_bound_folder_before_the_move`, and `test_older_run_logged_in_a_bound_folder_before_the_move_is_still_found`. Review round, each watched failing on the previous head for the stated reason: `test_console_chats_second_run_finds_the_first_runs_scratch_log` (Console-shaped writers on the real scratch manager, no log-root patch; was "could not be located"), `test_builtin_file_tools_cannot_read_a_run_log_tree_in_a_bound_folder` and `test_fs_tools_cannot_read_a_run_log_tree_in_their_root` (each × `agent-runs`, `.agent-runs`, and a configured name in both forms; the first also checks the run-log reader still finds the log), `test_search_never_returns_a_run_log_tree_at_the_root` (`fs_search_index`), all 10 cases red on the previous head, `test_a_refused_old_folder_lookup_leaves_the_search_running` (was "Cross-run search failed"), `test_legacy_log_roots_are_only_this_chats_admitted_folders` (real registry and SQLite: only the chat's admitted folder, never another Workspace's or an unadmitted one, no handle left open, app registry never opened), a `history_missing` route of `test_saved_history_is_admitted_at_its_real_read_boundary` that runs the real old-folder step (for its non-Console writer it finds no folders and must not open the app registry) and then needs profile maintenance to drain (was `AdmissionTimeout`), and `test_search_takes_a_console_writers_root_from_its_source` (the real `bind_writer` and `console_writer_source` path; a mismatched source fails closed). That last one covers a branch the previous head already had, so it passed there; it fails with the Console branch of `_writer_log_root` removed. Pre-existing pins whose premise was the folder root were re-pointed at the sandbox, with their security assertions kept: 2 in `test_run_log_writer.py`, 2 in `test_run_log_sandbox_isolation.py`, the Console resolution test and the 3 migration tests in `test_run_log_workspace_isolation.py`, the native-root pin in `Tests/Chat/test_console_agent_storage_sources.py`, and `Tests/Chat/test_console_ordinary_tree_widening.py::test_goal_turn_keeps_a_read_scope_on_the_run_log_root`. Now that the log is in the scratch, a goal turn drops the other folder entirely; two stale comments in `Chat/console_ordinary_tree.py` were updated to match. That last file has 6 cases (none-1/2, logging_disabled-1, workspace-1, workspace_distinct_registry-1, unrelated-2) that fail identically on base `f8f53b7bbd` in this environment, before the pin is reached.

Diagnostic inventory: `run_log.py` gained one debug call (`run log: legacy roots unavailable category={}` with the exception class name only; no user content, secret, path or URL), reviewed with `--statements` and the pin regenerated.

Second re-review: the code-review source scope (capture and reviewer `source_query`) now excludes the run-log trees as root-relative `subtree` entries (`run_log_exclusions`), so a run log committed before July 2026 never reaches a review. The project index service wraps its fence and reader so every live authority carries them: builds, `fs_search_index`, Local Files search and `answer_files` revalidation all drop an old log, including one indexed before the change (the `fs_search_index` floor hunk in `local_tool_provider.py` was reverted as redundant). The local and workflow preflights add the run-log paths, so no approval card is shown for a target the executor refuses; the workflow `_path_context` now takes the resolved root from its callers, because one (`_source_manifest`) passes a binding with no `root`. `run_log_exclusion_paths` now checks each name on its own and skips a name whose entry is a link (a loop no longer drops the other names; a link to the root or a sibling no longer hides it), and `run_log_dir_names` keeps the configured name exactly as written (`..logs`). New tests, all watched failing first: `test_committed_run_log_tree_never_reaches_a_reviewer`, `test_local_files_search_drops_a_run_log_indexed_before_the_change`, `test_preflights_refuse_a_run_log_target_before_any_approval_card`, `test_run_log_names_include_the_configured_name_as_written` and `test_a_run_log_name_that_is_a_link_is_never_excluded` (loop, root, sibling). The nested `src/<name>/` positive control is back in the family tests, and `fs_search_index` is also checked under a configured name.

Third review: `run_log_dir_names` no longer strips dots. It returns the default pair, the configured name as written, and the dotted form only of an undotted configured name, so `run_log_dir_name = ".logs"` leaves a user's own `logs/` visible. The index service snapshots the run-log exclusions (`_run_logs`) while any write job runs, so a mid-build config change no longer fails the job's `exclusions` comparison and interrupts it. Tests: `test_run_log_names_are_the_default_pair_and_the_configured_name` (replacing the old name test), `test_a_dotted_configured_name_leaves_the_undotted_folder_visible`, and `test_a_run_log_name_changed_mid_build_does_not_stop_the_job` (was `Interrupted` on the previous head), each watched failing first.

Files: `Agents/run_log.py`, `Agents/native_source_storage.py`, `Agents/activation.py`, `Agents/agent_run_tools.py`, `Agents/local_tool_provider.py`, `Agents/code_review_source.py`, `Agents/workflow_task_scope.py`, `Workspaces/project_index/service.py`, `Tools/workspace_file_roots.py`, `Tools/file_operation_tools.py`, `Tools/workspace_tool_executor.py`, `Chat/console_ordinary_tree.py` (comments), ADR-417 and the decisions README, the spec, `Docs/User_Guide/console/agent-runs-and-tools.md`, and the tests above.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
