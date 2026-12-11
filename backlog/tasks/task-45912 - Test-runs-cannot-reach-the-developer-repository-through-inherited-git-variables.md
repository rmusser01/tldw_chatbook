---
id: TASK-45912
title: Test runs cannot reach the developer repository through inherited git variables
status: Done
assignee:
  - '@claude'
created_date: '2026-12-11 09:18'
updated_date: '2026-12-11 12:22'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - testing
dependencies: []
priority: medium
references:
  - Tests/conftest.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On 2026-12-11 a `git bisect run` that ran `Tests/Agents/test_project_instruction_path_targets.py` from a linked worktree turned the developer's shared repository bare. Git exports `GIT_DIR` to the bisect script. The test's `git init -q <tmp>` honours `GIT_DIR` over its path argument and wrote `core.bare = true` into the common `.git/config`. Every worktree and the main checkout then failed with "this operation must be run in a work tree" until the setting was restored by hand. Git hooks and `!` aliases export the same variables, and many tests shell out to git (`git init`, `git commit`, `git push` into temporary repositories).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A test session started with git's repository variables (GIT_DIR, GIT_WORK_TREE, GIT_INDEX_FILE and the others git exports) set runs every test's git commands against the test's own temporary repositories
- [x] #2 A test proves that a `git init` inside the test session cannot modify the repository named by an inherited GIT_DIR, and fails without the fix
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the hazard in a scratch repository: GIT_DIR pointing at a linked worktree's gitdir makes `git init <other>` write `core.bare = true` into the common config.
2. Drop git's repository variables (`git rev-parse --local-env-vars`, plus GIT_NAMESPACE) at Tests/conftest.py import, before anything else runs; xdist workers inherit the scrubbed environment and re-import the conftest.
3. Add Tests/CI/test_git_repository_env_isolation.py: a control proving the hazard is real on this git, then a child pytest session (no xdist and -n 2) started with the variables pointing at a throwaway repository under tmp_path, whose child test runs `git init` and `git commit`; the throwaway config must be byte-identical afterwards.
4. Negative control: remove the scrub, show the test red, restore.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`Tests/conftest.py` now drops git's repository variables at import, before anything else in it runs: the list `git rev-parse --local-env-vars` prints (GIT_DIR, GIT_WORK_TREE, GIT_INDEX_FILE, GIT_COMMON_DIR, GIT_OBJECT_DIRECTORY, GIT_ALTERNATE_OBJECT_DIRECTORIES, GIT_PREFIX, GIT_CONFIG, GIT_CONFIG_PARAMETERS, GIT_CONFIG_COUNT, GIT_IMPLICIT_WORK_TREE, GIT_GRAFT_FILE, GIT_NO_REPLACE_OBJECTS, GIT_REPLACE_REF_BASE, GIT_SHALLOW_FILE, GIT_INTERNAL_SUPER_PREFIX), plus GIT_NAMESPACE. Tests that need one of them still set it with `monkeypatch.setenv` (Tests/CI/test_tiered_ci.py, Tests/Plugins/test_git_acquisition.py, Tests/Workspaces/test_git_workspace_detection.py, test_change_tracking.py), which runs later and is unaffected.

**Reproduction.** In a scratch repository with a linked worktree, `GIT_DIR=<main>/.git/worktrees/<name> git init -q <other>` wrote `bare = true` into `<main>/.git/config` (git 2.39.5). With GIT_WORK_TREE, GIT_INDEX_FILE, GIT_COMMON_DIR and GIT_OBJECT_DIRECTORY set as well, it wrote `worktree = <linked>` into the same shared config instead. With GIT_DIR pointing at a plain `.git`, the re-init left the bytes alone, so the test uses the linked-worktree shape the incident had.

**xdist.** The controller loads Tests/conftest.py as an initial conftest before it spawns workers, so workers start from the scrubbed environment, and each worker imports the conftest again. The test proves both: it runs the child session with `-p no:xdist` and with `-n 2`.

**Test** (`Tests/CI/test_git_repository_env_isolation.py`, child `Tests/CI/git_env_child_session.py`, which only that test collects by path):
- `test_an_inherited_git_dir_rewrites_its_repository_without_the_conftest`: the control. The same variables, used by a plain `git init` outside pytest, do rewrite the throwaway config, so the main test's setup can detect the damage.
- `test_a_session_with_inherited_git_variables_leaves_their_repository_alone[no-xdist|xdist]`: a child pytest session starts with GIT_DIR, GIT_WORK_TREE, GIT_INDEX_FILE, GIT_COMMON_DIR, GIT_OBJECT_DIRECTORY and GIT_PREFIX naming a throwaway repository under tmp_path; its test runs `git init`, `git commit` and `git rev-parse` in its own tmp_path repository. The throwaway config must be byte-identical afterwards. Nothing points at the real repository.

**Negative control.** With the scrub's `os.environ.pop` replaced by `pass`, both legs fail: `AssertionError: the child session rewrote the repository` (the throwaway shared config gained `worktree = <linked>`), and the child test itself failed with `FileNotFoundError: <tmp>/repo/.git`, because its `git init` went to the inherited GIT_DIR. Restored: 3 passed (the control, no-xdist, xdist; 1.8 s and 3.1 s for the child sessions, load 10.8).

Tests/CI is a whole-directory target of the PR fast lane, so the new test is laned without a workflow edit.
<!-- SECTION:NOTES:END -->
