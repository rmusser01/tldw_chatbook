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
5. Record the decision as ADR-408, amend spec §3.3, and say where logs live in the user guide.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
New run logs no longer land in a bound folder. `resolve_log_root` and the Console's native source selection both return `roots[0]` of `allowed_file_roots`. That is `<user data>/tool_sandbox/.agent-runs/` outside the Console, and the chat's private scratch in the Console, which is what an unbound chat already used. No new profile path was added, and the backup owner and census are unchanged.

Why the log was in the folder: the run-memory spec §3.3 wanted a user-visible artifact. TASK-1270's guarantee (sub-agents cannot read the parent's log through `grep_files`/`glob_files`) still holds: `bind()` still dots the directory, and the log now sits only under the sandbox or scratch root. The decision is ADR-408 (new; no earlier ADR recorded the folder choice), with a dated amendment at the top of spec §3.3 and a README row.

Old logs: nothing in a folder is written, renamed or deleted. `legacy_log_roots()` returns the bound folders (read roots). `resolve_existing_log_dir(..., legacy_roots=...)` searches them after the log root. `search_run_log scope="conversation"` opens the new `legacy_history_execution` (which admits those folders) only when a run's log is missing from the log root, so an ordinary search never enumerates folders. An eager first version opened the workspace registry on every search and left a profile lease held; `test_saved_history_is_admitted_at_its_real_read_boundary[history]` caught it. The Console's View full log reads through a process-local locator that records the new root, so it needs no fallback.

Trade-offs, recorded in ADR-408:
- In a folder-bound Console chat, logs now end with the chat's scratch, as an unbound chat's always did.
- TASK-1270's undotted-to-dotted rename now runs only under the log root, so a folder whose last agent run predates 2026-07-28 keeps an undotted `agent-runs/`. The user guide says those folders are safe to delete.
- Per-folder keying was skipped: run ids are UUIDs and every reader resolves by run id.

Tests: new `test_real_resolve_log_root_never_picks_a_bound_workspace_folder` (rewritten from `..._prefers_workspace_over_sandbox`), `test_bind_with_a_writable_folder_bound_leaves_the_folder_untouched`, `test_finds_a_log_left_in_a_bound_folder_before_the_move`, `test_legacy_log_roots_are_the_bound_folders_not_the_sandbox`, and `test_older_run_logged_in_a_bound_folder_before_the_move_is_still_found`. A negative control (legacy roots not passed) turned the last one red. Pre-existing pins whose premise was the folder root were re-pointed at the sandbox, with their security assertions kept: 2 in `test_run_log_writer.py`, 2 in `test_run_log_sandbox_isolation.py`, the Console resolution test and the 3 migration tests in `test_run_log_workspace_isolation.py`, the native-root pin in `Tests/Chat/test_console_agent_storage_sources.py`, and `Tests/Chat/test_console_ordinary_tree_widening.py::test_goal_turn_keeps_a_read_scope_on_the_run_log_root`. Now that the log is in the scratch, a goal turn drops the other folder entirely; two stale comments in `Chat/console_ordinary_tree.py` were updated to match. That last file has 6 cases (none-1/2, logging_disabled-1, workspace-1, workspace_distinct_registry-1, unrelated-2) that fail identically on base `f8f53b7bbd` in this environment, before the pin is reached.

Diagnostic inventory: `run_log.py` gained one debug call (`run log: legacy roots unavailable category={}` with the exception class name only; no user content, secret, path or URL), reviewed with `--statements` and the pin regenerated.

Files: `Agents/run_log.py`, `Agents/native_source_storage.py`, `Agents/activation.py`, `Agents/agent_run_tools.py`, `Chat/console_ordinary_tree.py` (comments), ADR-408 and the decisions README, the spec, `Docs/User_Guide/console/agent-runs-and-tools.md`, and the tests above.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
