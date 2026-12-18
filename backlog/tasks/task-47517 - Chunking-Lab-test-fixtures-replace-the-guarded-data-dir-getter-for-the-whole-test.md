---
id: TASK-47517
title: Chunking Lab test fixtures replace the guarded data-dir getter for the whole test
status: To Do
assignee: []
created_date: '2026-12-15 04:03'
labels:
  - testing
  - chunking
  - ui
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in TASK-47516's review round 1 (2026-12-15, branch `arch/bl-chunking-lab-reds`). The `lab_app` fixtures in `Tests/UI/test_chunking_lab_screen.py` and `Tests/UI/test_chunking_lab_recovery_flow.py` keep each test's Lab store under `tmp_path` by replacing `tldw_chatbook.config.get_user_data_dir` after the app is built (TASK-47511). The replacement stays for the whole test. While it is in place, every module-level import of the guarded getter refuses with `RecoveryRequired("config_source_not_installed")`, because the guard checks that the getter is still the installed attribute.

Nothing in the Lab tests' own paths reaches such an import. The app's deferred startup work does, when it runs inside a test. A `RecoveryRequired.__init__` recorder over the four files laned by TASK-47511/47516 (101 nodes, CI-like, -n 4, load 29-38) saw exactly one refusal. It was in `test_complete_workflow_viewports[size1]`: `app_collections_wiring._deferred_wire_collections_capture_services` -> `_wire_collections_capture_services` -> `_source_wiring.get_user_data_dir()`. The product's own `except` swallowed it and logged "Local Collections capture service unavailable during app wiring". No assertion depends on Collections, so the tests pass, but the refusal is real and depends on timing.

The Lab looks up `config.get_user_data_dir` lazily (`app_lifecycle.get_chunking_lab_coordinator`), and that lookup is the only seam a test can use to move its store today. TASK-47516 scoped the same patch to the Lab's load in one crit8 test (`monkeypatch.context()`). That does not fit these fixtures, whose tests re-acquire the coordinator throughout. Fixing it needs one of two things: a test seam for the Lab's profile directory, which is a product change, or a move of these suites to the host-app pattern the sibling Lab files use (`ConsolidatedCSSApp` hosting `ChunkingLabScreen(owner_app)`, so the owner app's startup work never runs).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The Lab UI suites keep each test's Lab store out of the shared profile without replacing a guarded config function while app background work can run
- [ ] #2 A RecoveryRequired recorder over those suites, CI-like under load, records no refusal
<!-- AC:END -->
