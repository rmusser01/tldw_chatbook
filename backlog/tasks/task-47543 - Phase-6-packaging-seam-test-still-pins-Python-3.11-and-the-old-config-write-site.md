---
id: TASK-47543
title: Phase 6 packaging seam test still pins Python 3.11 and the old config write site
status: Done
assignee:
  - '@claude'
created_date: '2026-12-17 20:27'
updated_date: '2026-12-17 20:27'
labels:
  - testing
  - dev-red
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_product_maturity_phase6_packaging_data_safety.py::test_phase6_packaging_config_and_data_safety_source_seams_are_present` is red on dev. It was found 2026-12-17 in TASK-47119's gate set and reproduced on dev b5f8f43cd6. No PR lane runs it (only the nightly whole-tree run, which can stop at its time ceiling), so nothing caught it.

Two of its source checks went stale:
- It expects `requires-python == ">=3.11"`, but `pyproject.toml` moved to `">=3.12"` on 2026-09-09 (c451647680).
- It looks for `atomic_private_write_text(` and `application_owned_directory=application_directory` in `_write_raw_cli_config_unlocked`. TASK-34100.4 moved that write into `_commit_serialized_cli_config_unlocked`, a commit helper the raw writer calls.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test passes on dev and still checks each seam where it now lives: the Python floor, the raw writer's call to the commit helper, and the helper's private atomic write into the application-owned directory.
<!-- AC:END -->

## Implementation Plan

1. Reproduce the red on dev.
2. Point each stale check at the current source.
3. Rerun the file.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- The Python floor is now `>=3.12`.
- The write seam is checked in two steps: the raw writer prepares `application_directory` with `_prepare_config_parent` and passes it to `_commit_serialized_cli_config_unlocked(config_path, serialized, application_directory)`, and that helper calls `atomic_private_write_text(` with `application_owned_directory=application_directory`.
- Review (#4270): the first version pinned only the helper call, so a raw writer passing `None` for the directory passed; the forwarding is now pinned. The helper's docstring also names its third caller, `insert_absent_cli_config_bool` (no line added; `config.py` stays at 9,262 lines against its 9,263 row).
- On dev b5f8f43cd6 the test fails on the 3.11 assertion. With only that fixed, it fails on the moved write. With both fixed it passes (1 passed, CI-like, `RUN_NO_CONFIG_PATH=1`).
- Files changed: `Tests/UI/test_product_maturity_phase6_packaging_data_safety.py`, and a docstring in `tldw_chatbook/config.py`.
<!-- SECTION:NOTES:END -->
