---
id: TASK-45912
title: Test runs cannot reach the developer repository through inherited git variables
status: To Do
assignee: []
created_date: '2026-12-11 09:18'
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
- [ ] #1 A test session started with git's repository variables (GIT_DIR, GIT_WORK_TREE, GIT_INDEX_FILE and the others git exports) set runs every test's git commands against the test's own temporary repositories
- [ ] #2 A test proves that a `git init` inside the test session cannot modify the repository named by an inherited GIT_DIR, and fails without the fix
<!-- AC:END -->
