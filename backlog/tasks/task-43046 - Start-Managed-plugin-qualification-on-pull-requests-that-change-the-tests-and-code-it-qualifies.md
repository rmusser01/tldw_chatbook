---
id: TASK-43046
title: >-
  Start Managed plugin qualification on pull requests that change the tests and
  code it qualifies
status: Done
assignee:
  - '@claude'
created_date: '2026-11-29T07:40:00Z'
labels:
  - ci
  - windows
  - plugins
  - tool-packs
dependencies: []
references:
  - .github/workflows/plugin-qualification.yml
  - Tests/CI/test_plugin_qualification_workflow.py
  - Tests/Performance/test_app_startup_performance.py
  - tldw_chatbook/Tool_Packs/receipt_store.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
"Managed plugin qualification" (`.github/workflows/plugin-qualification.yml`) is the only pull-request workflow that runs its test list on Windows and macOS. Its `pull_request.paths` filter listed plugin, hooks and backup files only. Three files in its pytest list were outside it (`Tests/Performance/test_app_startup_performance.py`, `Tests/DB/test_private_sqlite_inventory.py`, `Tests/Agents/test_run_hooks.py`), and so was the code behind their platform-specific assertions. PR #3711 (merged 2026-11-22) changed `tldw_chatbook/Tool_Packs/receipt_store.py`, which made Tool Pack composition succeed on Windows, and never ran the workflow. The startup test's Windows leg then stayed red for six days on unrelated PRs (TASK-43010). PR #3822 fixes that test but cannot run the workflow either: its own CI was checked with a `workflow_dispatch` run. The filter should start the workflow when the tests it runs, or the code behind their platform assertions, change, and a test should keep it that way.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A pull request that changes any test file in the workflow's pytest list, or its `-p` plugin module, starts the workflow
- [x] #2 A pull request that changes a `Tests` module the workflow's own steps import starts the workflow
- [x] #3 A pull request that changes `tldw_chatbook/Tool_Packs/`, `tldw_chatbook/DB/private_sqlite.py` or `tldw_chatbook/Agents/run_hooks.py` starts the workflow
- [x] #4 A CI test fails, naming the file, when a test file in the pytest list or a step-imported `Tests` module is not covered by `paths:`; the test is shown to fail on the old filter
- [x] #5 The filter stays narrow: `tldw_chatbook/app.py` and the shared Chat/MCP/DB modules do not start it, and the workflow comment says why
- [x] #6 This PR's own `pull_request` run starts the workflow, and the `Tests/CI` pins pass
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. List the workflow's pytest files and the product code each one exercises (imports, child-process module names, `os.name`/`sys.platform` branches).
2. Add to `paths:` the uncovered listed tests, the `Tests` modules the steps import, and the code behind the three foreign tests' platform assertions; record in a comment what stays out and why.
3. In `Tests/CI/test_plugin_qualification_workflow.py`, add guards that derive the pytest list and step imports from the workflow and match them against `paths:` with GitHub's `*`/`**` rules. Pin the platform code in a table, plus a negative control. Check that the guards fail on dev's filter.
4. Run `Tests/CI`, the keyring census and `scripts/preflight.sh`, then open a PR into dev and confirm its run starts the workflow.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Mapping.** The job hands pytest 22 test files plus the `-p Tests.Plugins.platform_support` plugin. Nineteen were already covered by `Tests/Plugins/**` and `Tests/Agents/test_hooks_v2_*.py`. The other three, and the code each exercises (AST imports, module names inside child-process code strings, `os.name`/`sys.platform` branches):
- `Tests/Performance/test_app_startup_performance.py`: app startup through `app.py`/`app_service_wiring.py`, plus deferred citation, TTS and STTS paths. Its only platform-specific assertion is the Windows branch of `test_tool_pack_implementation_imports_only_in_deferred_worker`. That branch checks the result of `ToolPackService.compose`, which builds `ToolPackReceiptStore`; `receipt_store.py` holds the `os.name == "nt"` barrier #3711 changed. The test also imports all seven Tool_Packs implementation modules in the deferred worker.
- `Tests/DB/test_private_sqlite_inventory.py`: `DB/private_sqlite.py` (its subject; five `os.name` checks), and an `rglob` census of every production `.py` file.
- `Tests/Agents/test_run_hooks.py`: `Agents/run_hooks.py` (its subject; `sys.platform == "win32"` launch branches), which `test_hooks_v2_execution.py` also imports.

**Paths added (9).**
- The three tests above. #3822 edits the first and could not start the workflow.
- `Tests/windows_private_fixture_runner.py`, `Tests/network_guard.py`, `Tests/real_profile_guard.py`: both Python steps import them before pytest starts (`user_fixture_default_owner` on Windows). They import no other `Tests` module.
- `tldw_chatbook/Tool_Packs/**`, `tldw_chatbook/DB/private_sqlite.py`, `tldw_chatbook/Agents/run_hooks.py`: the code behind the three tests' platform assertions. No other pull-request workflow runs these tests on Windows or macOS. The only other macOS PR job (`derived-artifacts.yml`, "Managed plugin recovery UI") runs two `Tests/UI/test_plugins_browse.py` nodes, and `test.yml` no longer takes `pull_request`.

**Left out on purpose.**
- `app.py` and `app_service_wiring.py`. The Tool Pack composition in `app_service_wiring.py` has no platform branch; its one `os.name` check builds the Terminal backend. Since 2026-10-16 they changed in 27 and 11 of dev's 613 first-parent commits.
- The Chat, MCP, DB and Skills modules the plugin tests also import (shared with Console), and the production tree the SQLite census scans. Listing those would start this three-OS job on most PRs.
- Transitive test helpers. The listed tests' imports pull in 59 more test files, 46 of them outside the filter, up to seven imports deep into the Console tests. TASK-40132's precedent listed only one test's direct helpers. The guard does not follow imports.
- Cost: since 2026-10-16 the old filter matched 38 of dev's first-parent commits; the new paths add 18.

**Guard** (`Tests/CI/test_plugin_qualification_workflow.py`, pure YAML/AST, no product import):
- `_glob_regex` follows GitHub's `*` (one segment) and `**` rules, with its own unit test. A second test refuses `?`, `+`, `[]` and `!` in the filter, which GitHub reads differently.
- Every `.py` file in the qualify step's `sys.argv`, and each `-p` module, must exist and match `paths:`; the message names what is missing.
- Every `Tests` module imported by a `shell: python` step must exist and match.
- `_PLATFORM_CODE_BEHIND` pins `receipt_store.py`, `private_sqlite.py` and `run_hooks.py` to their tests. A negative control checks that `app.py` does not match the real filter.
- The existing loopback test now uses the shared helpers; its behaviour is unchanged.

**Verified** on 2026-11-29 on Windows 10, Python 3.12.10, private test profile, dev 6e69d986b7:
- Negative control: with dev's workflow file, the three guards fail, naming exactly the three tests, the three harness modules and `receipt_store.py`. The two glob tests pass.
- The pin file plus `test_pr_workflows_dispatch_safe.py`: 10 passed.
- `Tests/CI -n 4`: 2,010 passed, 22 skipped, 61 failed, none from this change. 53 are in `test_tiered_ci.py`, and the same 53 ids fail with dev's copies of both changed files (Windows only on a checkout without TASK-42689). 8 were in `test_canvas_mermaid_asset_checker.py`, caused by stale CRLF copies of three `Canvas/static` files: this worktree was first checked out on `main`. With those restored, one is left, the symlink-privilege node that fails only on this machine.
- `Tests/test_keyring_isolation.py`: 96 passed.
- ruff 0.16.6 `check` and `format --check`: clean.
- `scripts/preflight.sh`: 12 of 13 checks pass. "Canvas Mermaid generated assets" needs Python 3.12.11 exactly and this machine has 3.12.10; nothing under Canvas changed.
- Linux and macOS: not run locally; see the PR's own run.

**CI on PR #3823** (head 13b371bde4, the first push):
- Its `pull_request` event started "Managed plugin qualification" (run 46239855675). ubuntu-latest and macos-latest passed. windows-latest failed only `test_tool_pack_implementation_imports_only_in_deferred_worker` (1 failed, 326 passed, 511 skipped): the stale Windows test that TASK-43010 (#3822) fixes. The new paths made this workflow run the test, which is what this task set out to do.
- PR Fast Lane ran `Tests/CI/test_plugin_qualification_workflow.py`: 6 passed (job 141276679607).
- The required check failed through UI Fast Lane (23): `Tests/UI/test_console_inspector_navigation.py::test_persistent_malformed_owner_drains_recovery_with_outer_fallback` timed out. That is a flake in an unrelated Console test, which also failed on another branch the day before. TASK-43140 fixes it in this PR as a separate commit.

**Merge queue.** No open PR into dev touches this workflow or its test; #3579, #3475 and #3246 do, but they target `main`. If dev changes `plugin-qualification.yml` before this lands, the queue evicts the PR (`evict-workflow-file`); rebase it by hand.
<!-- SECTION:NOTES:END -->
