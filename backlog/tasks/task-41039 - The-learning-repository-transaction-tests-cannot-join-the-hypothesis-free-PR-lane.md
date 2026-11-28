---
id: TASK-41039
title: "The learning-repository transaction tests cannot join the hypothesis-free PR lane"
status: In Progress
assignee:
- '@claude'
created_date: 2026-11-15 02:03
updated_date: 2026-11-28 20:24
labels:
- follow-up
- architecture-review-2026-10-25
- tests
- ci
- study
priority: medium
references:
- Tests/ChaChaNotesDB/test_study_functionality.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-36949.2 added `Tests/ChaChaNotesDB/test_study_functionality.py::TestLearningRepositoryTransactions` (6 tests, passing on dev ecad404bd4 (2026-11-15)). They pin that learning writes stay inside one transaction and roll back together, the guard that matters once learning data lives in its own repository.

The Phase 3 lane batch meant to run them in the `pr-fast-lane-arch` job. That job installs only `-e . pytest pytest-asyncio pytest-timeout packaging aiohttp-jinja2`. The module imports `hypothesis` at top level (`:19-20`, for its other property-based tests), so in that job the whole file fails at collection; the coordinator reproduced this in a venv with only the job's install line (2026-11-15). The transaction tests therefore run on no PR lane, and a rollback regression would reach dev unseen.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 TestLearningRepositoryTransactions collects and passes in a venv with only the pr-fast-lane-arch install set
- [ ] #2 The six tests run on a PR lane; the lane entry is listed for the coordinator if a workflow edit is needed
<!-- AC:END -->

## Implementation Plan

1. Reproduce at dev cf788f548e in a scratch venv built from exactly the pr-fast-lane-arch install set (`pyproject.toml` dependencies plus `pytest pytest-asyncio pytest-timeout packaging aiohttp-jinja2`; no hypothesis, pytest 9.2.0).
2. Move `TestLearningRepositoryTransactions` unchanged into a new hypothesis-free module, `Tests/ChaChaNotesDB/test_learning_repository_transactions.py`. Give it its own `client_id`, `db_path` and `db_instance` fixtures (copied from the old module, built on the root conftest's `chachanotes_template_db`), and drop imports the old module no longer uses.
3. Show the six tests collect and pass in the lane venv, and pass in the repo venv. Check the old module still passes.
4. Workflow edits are the coordinator's: report the new file as the lane entry. `Tests/ChaChaNotesDB` keeps the bootstrap profile, so the entry goes after the sandboxed targets.

## Implementation Notes

- `TestLearningRepositoryTransactions` moved unchanged into a new hypothesis-free module, `Tests/ChaChaNotesDB/test_learning_repository_transactions.py`. The module has its own `client_id`, `db_path` and `db_instance` fixtures, built on the root conftest's `chachanotes_template_db`. `test_study_functionality.py` keeps its property tests and drops the four imports only the class used (`contextlib`, `gc`, `weakref`, `CharactersRAGDBError`). A module beat a conftest split: the lane gets a whole-file target, and no generically named fixtures leak into the other 30-odd modules in the directory.
- Evidence uses a scratch venv built from exactly the pr-fast-lane-arch install set: the `pyproject.toml` dependencies plus `pytest pytest-asyncio pytest-timeout packaging aiohttp-jinja2`. It has no hypothesis and runs pytest 9.2.0, as CI does.
  - Red at dev cf788f548e: `test_study_functionality.py::TestLearningRepositoryTransactions` gave 1 error at collection (`ModuleNotFoundError: No module named 'hypothesis'`).
  - Green: the new module gave 6 passed in 2.4 s (`--timeout=180 --tb=short`, as the lane runs it).
  - Repo venv: both modules together gave 66 passed, the same 66 as `test_study_functionality.py` alone at base, so no test was lost.
- AC#2 is not met yet. The lane entry needs a workflow edit, and only the coordinator's lane PR can make it. That PR must add `Tests/ChaChaNotesDB/test_learning_repository_transactions.py` to two places in step: the `pr-fast-lane-arch` targets in `.github/workflows/derived-artifacts.yml`, and `ARCH_REVIEW_TARGETS` in `Tests/CI/test_ci_queue_pressure_contract.py`, which pins that list. `Tests/ChaChaNotesDB` keeps the bootstrap profile by directory, so the entry belongs after the job's sandboxed targets, among the bootstrap-profile tail. The task stays In Progress until then.
- Files: `Tests/ChaChaNotesDB/test_learning_repository_transactions.py` (new), `Tests/ChaChaNotesDB/test_study_functionality.py`.

