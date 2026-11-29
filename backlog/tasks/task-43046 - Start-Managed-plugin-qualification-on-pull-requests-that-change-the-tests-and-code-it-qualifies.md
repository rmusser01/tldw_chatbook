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
"Managed plugin qualification" (`.github/workflows/plugin-qualification.yml`) runs its pytest list on ubuntu, macOS and Windows. No other pull-request lane runs the three non-plugin tests in that list on Windows or macOS. Its `pull_request.paths` filter listed plugin, hooks and backup files only. Three files in its pytest list were outside it (`Tests/Performance/test_app_startup_performance.py`, `Tests/DB/test_private_sqlite_inventory.py`, `Tests/Agents/test_run_hooks.py`), and so was the code behind their platform-specific assertions. PR #3711 (merged 2026-11-22) changed `tldw_chatbook/Tool_Packs/receipt_store.py`, which made Tool Pack composition succeed on Windows, and never ran the workflow. The startup test's Windows leg then stayed red for six days on unrelated PRs (TASK-43010). PR #3822 fixes that test but cannot run the workflow either: its own CI was checked with a `workflow_dispatch` run. The filter should start the workflow when the tests it runs, the files pytest loads for them, or the code behind their platform assertions change, and a test should keep it that way.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A pull request that changes any test file in the workflow's pytest list, or its `-p` plugin module, starts the workflow
- [x] #2 A pull request that changes a `Tests` module the workflow's own steps import starts the workflow
- [x] #3 A pull request that changes `tldw_chatbook/Tool_Packs/`, `tldw_chatbook/DB/private_sqlite.py` or `tldw_chatbook/Agents/run_hooks.py` starts the workflow
- [x] #4 A CI test fails, naming the file, when a test file in the pytest list or a step-imported `Tests` module is not covered by `paths:`; the test is shown to fail on the old filter
- [x] #5 The filter stays narrow: `tldw_chatbook/app.py` and the shared Chat/MCP/DB modules do not start it, and the workflow comment says why
- [x] #6 This PR's own `pull_request` run starts the workflow, and the `Tests/CI` pins pass
- [x] #7 A pull request that changes a `conftest.py` pytest loads for a listed test, `pyproject.toml`, or the platform modules the three tests reach Windows through (`Utils/platform_files.py`, `Utils/windows_files.py`, `Utils/file_durability.py`) starts the workflow, and a CI test fails, naming the file, when one is not covered
- [x] #8 The guard fails on a pytest argument it cannot check (a directory, or any option outside the job's allowlist, in every spelling), and counts a node id as its file
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. List the workflow's pytest files and the product code each one exercises (imports, child-process module names, `os.name`/`sys.platform` branches).
2. Add to `paths:` the uncovered listed tests, the `Tests` modules the steps import, and the code behind the three foreign tests' platform assertions; record in a comment what stays out and why.
3. In `Tests/CI/test_plugin_qualification_workflow.py`, add guards that derive the pytest list and step imports from the workflow and match them against `paths:` with GitHub's `*`/`**` rules. Pin the platform code in a table, plus a negative control. Check that the guards fail on dev's filter.
4. Run `Tests/CI`, the keyring census and `scripts/preflight.sh`, then open a PR into dev and confirm its run starts the workflow.
5. After the stand-in review of 13b371bde4: add the conftest chain, `pyproject.toml` and the platform modules under the receipt store, private_sqlite and run_hooks. Make the argv parser fail closed. Model `**/` as zero or more directories, collect every miss, and widen the negative control. Correct the claims and counts in the description, notes and PR.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Mapping.** The job hands pytest 22 test files plus the `-p Tests.Plugins.platform_support` plugin. Nineteen were already covered by `Tests/Plugins/**` and `Tests/Agents/test_hooks_v2_*.py`. The other three, and the code each exercises (AST imports, module names inside child-process code strings, `os.name`/`sys.platform` branches):
- `Tests/Performance/test_app_startup_performance.py`: app startup through `app.py`/`app_service_wiring.py`, plus deferred citation, TTS and STTS paths. Its only platform-specific assertion is the Windows branch of `test_tool_pack_implementation_imports_only_in_deferred_worker`. That branch checks the result of `ToolPackService.compose`, which builds `ToolPackReceiptStore`; `receipt_store.py` holds the `os.name == "nt"` barrier #3711 changed. That barrier (`_fsync_directory`) imports `Utils/file_durability.py` and `Utils/platform_files.py` lazily, and `platform_files` loads `Utils/windows_files.py` when `os.name == "nt"`. The test also imports all seven Tool_Packs implementation modules in the deferred worker.
- `Tests/DB/test_private_sqlite_inventory.py`: `DB/private_sqlite.py` (its subject; five `os.name` checks; imports `platform_files.os`), and an `rglob` census of every production `.py` file.
- `Tests/Agents/test_run_hooks.py`: `Agents/run_hooks.py` (its subject; `sys.platform == "win32"` launch branches; imports `platform_files`), which `test_hooks_v2_execution.py` also imports.

**Paths added (16).**
- The three tests above. #3822 edits the first and could not start the workflow.
- `Tests/conftest.py`, `Tests/Agents/conftest.py`, `Tests/Performance/conftest.py`: pytest loads them for the listed tests (`Tests/Plugins/conftest.py` was already covered). `Tests/conftest.py` holds the private-path setup the Windows leg runs under.
- `Tests/windows_private_fixture_runner.py`, `Tests/network_guard.py`, `Tests/real_profile_guard.py`. The "Create private execution profile" step imports `windows_private_fixture_runner` (`user_fixture_default_owner`), and the qualify step imports all three, before pytest starts. "Record exact execution identity" imports none. They import no other `Tests` module.
- `pyproject.toml`: the install step's `pip install -e ".[dev]"` and the pytest configuration.
- `tldw_chatbook/Tool_Packs/**`, `tldw_chatbook/DB/private_sqlite.py`, `tldw_chatbook/Agents/run_hooks.py`, `tldw_chatbook/Utils/platform_files.py`, `tldw_chatbook/Utils/windows_files.py`, `tldw_chatbook/Utils/file_durability.py`: the code behind the three tests' platform assertions. No other pull-request lane runs these three tests on Windows or macOS. `derived-artifacts.yml` runs the SQLite inventory in two jobs on `CI_TEST_RUNNER` or ubuntu. Other PR workflows have Windows or macOS jobs (for example `task-2062-1-gguf-import-evidence.yml`, `eval-recovery-regressions.yml`, `voice-aec-wheels.yml`), but they run other tests. `tool-recovery.yml` lists `windows_files.py` but runs on ubuntu only.

**Left out on purpose.**
- `app.py` and `app_service_wiring.py`. The Tool Pack composition in `app_service_wiring.py` has no platform branch; its one `os.name` check builds the Terminal backend.
- The Chat, MCP, DB and Skills modules the plugin tests also import (shared with Console), and the production tree the SQLite census scans. Listing those would start this three-OS job on most PRs. The guard checks five of them: `app.py`, `app_service_wiring.py`, `MCP/permission_store.py`, `DB/ChaChaNotes_DB.py`, `Chat/Chat_Functions.py`.
- Transitive test helpers. The listed tests' imports pull in 59 more test files, 46 of them outside the filter, up to seven imports deep into the Console tests. TASK-40132's precedent listed only one test's direct helpers. The guard does not follow imports, and it does not follow the conftests' own imports.

**Cost** (dev's 614 first-parent commits from 2026-10-17T00:00-07:00 through ad116fca2a; counted with the guard's matcher; a date-only `--since` takes the current time of day):
- The old filter matched 38 commits, this filter matches 72.
- The first PR head added 18. The review's additions add 16 more: `Tests/conftest.py` 13, `pyproject.toml` 3, the platform modules 1 (`windows_files.py`), and the two subdirectory conftests 0. Some commits count under more than one.
- Left out: against this filter, `app.py` would add 12 and `app_service_wiring.py` 6 (21 and 8 against the old filter; 17 and 7 against the first head's, which an earlier version of this note and the workflow comment quoted).
- An earlier count gave "since 2026-10-16, 613 commits"; that window is 623 commits, and these numbers are for 2026-10-17.

**Guard** (`Tests/CI/test_plugin_qualification_workflow.py`, pure YAML/AST, no product import):
- `_glob_regex` follows GitHub's `*` (one segment) and `**` rules. A whole-segment `**/` also matches zero directories. It has its own unit test. A second test refuses `?`, `+`, `[]`, `!` and backslash escapes in the filter, which GitHub reads differently.
- `_argv_inputs` fails closed:
  - A node id counts as its file, and `-p NAME` and `-pNAME` count as the plugin's file (`-p no:...` is skipped).
  - Only the options the job uses are allowed (`-q`, `-ra`, `--junitxml=`). Every other option is refused in every spelling: `-c`, `--config-file`, `--rootdir=`, `--confcutdir`, `--pyargs`, and `-o` or `--override-ini` (whose `addopts=` can add a collection path).
  - Every other argument that is not a `.py` file is refused: a directory, or a refused option's separate value.
  - A first version allowed any option and skipped a separate value for five of them. Review pass 2 showed that `--rootdir=...`, `-c...` and `-o addopts=...` then passed silently. No current argv entry was affected.
- Every file in the qualify step's argv, and each `-p` module, must exist and match `paths:`. So must every `conftest.py` from each such file's directory up to the repository root, and every `Tests` module a `shell: python` step imports. Each failure message names what is missing.
- No step may install anything but `pip install -e ".[dev]"`, and `pyproject.toml` must match:
  - The workflow must have only `jobs.qualify`, which every guard reads, and no top-level `defaults` or `env`. The job's keys and its `env` are pinned whole (`_JOB_ENV`), so no `defaults`, `services`, `container` or `PIP_*` variable can be added.
  - Every non-Python step is pinned whole except `name` and `if` (`_NON_PYTHON_STEPS`): `run`, `uses`, `with`, `env`, `shell` and `working-directory`. upload-artifact is pinned by `uses` alone: its `with:` lists the files to upload after the tests, and cannot change what the job installs or runs.
  - A `shell: python` step may have only `name`, `shell` and `run`, and may import only `_PYTHON_STEP_IMPORTS`. It may not use a process-starting or code-by-name attribute or from-imported name (`system`, `popen`, `exec*`, `spawn*`, `run_path`, `run_module`, `import_module`, `eval`, `compile`, `__import__` and others), or the names `exec`, `eval`, `compile`, `__import__`, `getattr` and `__builtins__`. It may contain no string starting with `PYTEST_`, and it may `runpy.run_module` only `pytest`.
  - This catches ordinary spellings, not a determined author. Accepted as visible in review: a `sys.modules` lookup, `importlib.__import__`, attribute chains into product modules, `entry_points().load()`, and `.pth`/`PYTHONPATH` writes that run at a later interpreter start.
  - History:
    - A first version looked only for the literal `pip install`.
    - A second matched package-manager names by regex; review pass 3 found spellings it missed (`micromamba`, `uvx`, `rye`, `pixi`, `setup.py develop`, `easy_install`, `python -m Pip`).
    - A third pinned only `run` and `uses`, and checked only `jobs.qualify`. Review pass 4 got `env: PIP_CONSTRAINT`, `working-directory`, a second job, `os.environ['PYTEST_ADDOPTS']` set after the env was cleared, and `from os import system` past it.
  - Upkeep: 4 of dev's 9 edits of this workflow after its creation (26d4641397) would have tripped one of these pins. Replayed by comparing each commit's pinned surfaces with its parent's; review pass 5 found the same four.
    - c453370112 changed `_JOB_ENV` (it added `PLUGIN_COLLECTION_ARTIFACT`).
    - 0867321194 added the import `Tests.windows_private_fixture_runner`.
    - 6535e98925 added the imports `Tests`, `keyring`, `tldw_chatbook` and `tldw_chatbook.config`.
    - ee2d1a8c5e changed a non-Python step (the longpaths step).
    - The other five changed paths, comments or the argv. An earlier version of this line said 3, from a replay that counted the imports present at each commit rather than the ones each commit added. Of the 10 commits, 2 changed the argv.
- No `PYTEST_*` variable may be named in the workflow, job or step `env`, or in the qualify step's `allowed` tuple. `PYTEST_ADDOPTS` and `PYTEST_PLUGINS` can add paths and plugins the argv guard never sees.
- `_PLATFORM_CODE_BEHIND` pins `receipt_store.py`, `private_sqlite.py`, `run_hooks.py` and the three Utils modules to their tests, and the test lists every miss. `_LEFT_OUT` is the negative control: the five modules above must exist and must not match the real filter.
- The existing loopback test now uses the shared helpers; its behaviour is unchanged.

**Verified, first head** (13b371bde4) on 2026-11-29: Windows 10, Python 3.12.10, private test profile, dev 6e69d986b7. The PR's base was ad116fca2a, one backlog-only merge later.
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

**Review** (local stand-in for Qodo, pass 1 on 13b371bde4: 0 Critical, 3 Important, 8 Minor). Every finding was fixed:
- Important: the platform modules under the receipt store, the conftest chain, and the argv parser that kept only `.py` arguments (AC #7, #8).
- Minor:
  - The false "only pull-request workflow on Windows and macOS" claim, here and in the first commit's message.
  - The count window (2026-10-17, not 2026-10-16).
  - Which step imports which harness module.
  - The platform guard stopped at its first miss.
  - `**/` did not match zero directories, and backslashes were not refused.
  - One negative control for the shared modules, now five.
  - The dev commit of the local run.
  - `pyproject.toml`.

**Verified, review fixes** on 2026-11-29: Windows 10, Python 3.12.10, private test profile, on dev 3b7af8cd64.
- The pin file plus `test_pr_workflows_dispatch_safe.py`: 15 passed.
- Negative controls (`Tests/CI/test_plugin_qualification_workflow.py`, loopback test deselected):
  - Dev's workflow file: 5 failed, naming the three tests, the three harness modules, the three conftests, `pyproject.toml`, and the six platform files.
  - The first head's workflow file: 3 failed, naming the three conftests, `pyproject.toml`, and the three Utils modules.
  - This workflow with `Tests/Tool_Packs/test_receipt_store.py::test_x` and `Tests/Tool_Packs` injected into the argv: 2 failed. The directory was refused, and the node id's file was reported as uncovered.

**Review pass 2** (on 29a8eef384: 0 Critical, 0 Important, 5 Minor; all 11 pass-1 findings closed). Every finding was fixed:
- The left-out costs were counted against the first head's filter.
- The argv parser allowed any option.
- The install check was literal.
- TASK-43140's lower bound was loose.
- The lessons entry overstated the other branch's red.

Left for the owner:
- bundling TASK-43140 into this PR;
- marking this task Done before the fix head's CI finishes;
- `Tests/private_profile.py`, which `Tests/conftest.py` re-exports and which would add 1 run.

**Verified, pass-2 fixes** on 2026-11-29, same machine, on dev 3b7af8cd64:
- The pin file plus `test_pr_workflows_dispatch_safe.py`: 15 passed.
- The argv unit test refuses `--rootdir=`, `-c...`, `--config-file=`, `--confcutdir=`, `--pyargs`, `-o addopts=...` and `--override-ini=addopts=...`.
- Negative controls: with `-o addopts=Tests/Tool_Packs`, `--rootdir=Tests/Plugins` and a second `pip3 install -r requirements-extra.txt` step injected into this workflow, the argv and install guards fail (2 failed). Dev's workflow file still fails 5 guards and the first head's 3.

**Review pass 3** (on 113188ed43: 0 Critical, 0 Important, 1 Minor; pass-2 findings closed). The Minor was the installer regex's missed spellings, fixed as above. The reviewer's optional `PYTEST_ADDOPTS`/`PYTEST_PLUGINS` check is in as well.

**Verified, pass-3 fixes** on 2026-11-29, same machine, on dev 3b7af8cd64:
- The pin file plus `test_pr_workflows_dispatch_safe.py`: 17 passed.
- Negative controls, each injected alone into this workflow, each failing exactly the guard named:
  - a `micromamba install` step, `python -m Pip install`, and a `python setup.py develop` step: the install guard;
  - `import subprocess` plus `subprocess.run(['uvx', ...])` in a Python step: the install guard;
  - `PYTEST_ADDOPTS` in `allowed`, and `PYTEST_PLUGINS` in the job env: the environment guard.
- Dev's workflow file fails 5 guards, and the first head's fails 3.

**Review pass 4** (on c0f266c4bb: 0 Critical, 0 Important, 4 Minor; pass-3 Minor closed). All four were fixed as above:
- the whole step mapping and the job's keys and env pinned;
- a single job;
- no `PYTEST_` string in a Python step;
- from-imported names, `getattr` and `__builtins__` refused.

**Verified, pass-4 fixes** on 2026-11-29, same machine, on dev 3b7af8cd64:
- The pin file plus `test_pr_workflows_dispatch_safe.py`: 18 passed, with the workflow checked out with CRLF line endings.
- Negative controls, each injected alone, each failing exactly one guard. The install guard caught:
  - `env: PIP_CONSTRAINT` and `working-directory: .` on the install step;
  - a setup-python `cache-dependency-path`;
  - workflow-level and job-level `defaults`;
  - `PIP_CONSTRAINT` in the job env;
  - `os.environ['PYTEST_ADDOPTS'] = ...` after `real_profile_guard.install()`;
  - `from os import system`.
- The single-job guard caught a second `extra:` job on windows-latest running `pip install -r requirements-extra.txt && pytest Tests/Tool_Packs`.
- Dev's workflow file still fails 5 guards, and the first head's 3.

**Review pass 5** (on 350d2a4979: 0 Critical, 0 Important, 2 Minor; pass-4 findings closed). Both were fixed:
- The upkeep line above was wrong.
- The upload-artifact step's whole `with:` was pinned, so adding an artifact path failed the install guard with the wrong message. That is a routine edit: c453370112 made one.

**Verified, pass-5 fixes** on 2026-11-29, same machine, on dev 3b7af8cd64:
- The pin file plus `test_pr_workflows_dispatch_safe.py`: 18 passed.
- Adding `extra-diagnostics.json` to the upload list: 17 passed (loopback deselected).
- These injections still fail exactly one guard each: step `env: PIP_CONSTRAINT`, setup-python `cache-dependency-path`, job env `PIP_CONSTRAINT`, and a second job.

**Merge queue.** No open PR into dev touches this workflow or its test; #3579, #3475 and #3246 do, but they target `main`. If dev changes `plugin-qualification.yml` before this lands, the queue evicts the PR (`evict-workflow-file`); rebase it by hand.
<!-- SECTION:NOTES:END -->
