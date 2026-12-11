---
id: TASK-45917
title: Unlaned Canvas browser tests red on terminal evidence, route escape, served assets and restart
status: To Do
assignee: []
created_date: '2026-12-11 12:27'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
dependencies:
  - TASK-45911
priority: medium
references:
  - Tests/Canvas/browser/test_canvas_served_flow.py
  - Tests/Canvas/browser/test_canvas_live_repair.py
  - Tests/Canvas/browser/test_canvas_native_flow.py
  - Tests/Canvas/browser/test_canvas_process_restart.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-45911 (sweep of unlaned test directories, dev 2bb0e6277d, 2026-12-11). These files are on no pull-request lane, so nothing caught them; the config-redirect red (raw_source_selection_changed) hid some of them until TASK-45911 removed it. Each reproduces alone.
- test_canvas_served_flow.py (12): test_actual_child_control_refusal_keeps_terminal_usable[snapshot|old-version|absent-broker] and test_actual_chatbook_console_finalizes_canvas_create_and_update[4 params] fail with 'terminal evidence missing ... CHATBOOK_CANVAS_CREATED'; test_canonical_adversarial_corpus_stays_in_served_product_route and test_mounted_production_authority_renders_and_settles_submit[False|True|failed] fail with 'browser traffic escaped trusted Canvas route: request'; test_served_shell_assets_are_declared_for_wheel_and_source_archive misses static/qrcodegen.js and static/mobile/*.
- test_canvas_live_repair.py::test_actual_child_failed_preview_repairs_only_confirmed_unsent_draft: the served terminal never shows 'Composer' within 45 s.
- test_canvas_native_flow.py::test_native_console_create_publication_automatically_opens_browser: 'create publication did not invoke native opener'.
- test_canvas_process_restart.py::test_owned_parent_and_all_children_restart_revokes_exact_durable_v2: 'owned process acknowledgement absent: state.json'.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each red node has a named cause, with the commit that changed the behaviour, and the task notes say whether the product or the test is wrong
- [ ] #2 Every listed node passes; a product defect is fixed red first with a negative control, and a test re-pin keeps the property the test was written for
- [ ] #3 The files run on a pull-request lane, or the task notes say why not
<!-- AC:END -->
