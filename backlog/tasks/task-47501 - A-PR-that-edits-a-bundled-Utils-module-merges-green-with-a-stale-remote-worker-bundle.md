---
id: TASK-47501
title: A PR that edits a bundled Utils module merges green with a stale remote worker bundle
status: To Do
assignee: []
created_date: '2026-12-14 12:45'
labels:
  - ci
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tools/build_remote_worker_bundle.py` copies the top-level code of every module in `BUNDLE_MODULES` into the committed `Tools/remote_worker_bundle.py`. Three of those modules live under `tldw_chatbook/Utils/`: `path_validation`, `filesystem_identity` and `sensitive_paths`. The only CI step that runs `python -m tldw_chatbook.Tools.build_remote_worker_bundle --check` is in `.github/workflows/tool-recovery.yml`. That workflow's `pull_request` `paths:` filter lists `tldw_chatbook/Tools/**` but, among the Utils files, only `tldw_chatbook/Utils/windows_files.py`. The required "CI preflight" job in `.github/workflows/derived-artifacts.yml` (its derived-artifact steps are listed one by one) has no bundle check, and neither does `scripts/preflight.sh`. So a PR that edits one of the three bundled Utils modules without regenerating merges green with a stale bundle. The next PR that touches `tldw_chatbook/Tools/**`, or the nightly, then goes red on `Tests/Tools/test_remote_worker_bundle.py::test_bundle_rebuild_matches_committed_artifact`, far from the cause.

Incident: TASK-47109's commit 69e5a1a311 moved a helper into `Utils/path_validation.py`. `--check` exited 1 and the drift test failed at that branch's head, yet that PR's light job selected no `Tests/Tools` target and `tool-recovery.yml` did not trigger. A reviewer caught it by hand (TASK-47109 review r3). It is the trap in `backlog/docs/lessons-testing-evidence.md`, "A generated file goes stale silently unless its check is in the comparison (TASK-40608)".

Suggested fix (to decide in this task): add a `python -m tldw_chatbook.Tools.build_remote_worker_bundle --check` step to the CI preflight job (the bundle is a derived artifact) and to `scripts/preflight.sh`, and/or add the three bundled Utils paths to `tool-recovery.yml`'s `paths:` filter. The bundle has a size row (`Tests/Architecture/test_module_size_ratchet.py`), so a legitimate regeneration that grows it still needs its own decision.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A PR that changes a bundled Utils module without regenerating Tools/remote_worker_bundle.py fails a required check
- [ ] #2 ./scripts/preflight.sh reports the bundle drift locally, naming the regenerate command
<!-- AC:END -->
