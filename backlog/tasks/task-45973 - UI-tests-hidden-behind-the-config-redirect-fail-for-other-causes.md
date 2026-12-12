---
id: TASK-45973
title: UI tests hidden behind the config redirect fail for other causes
status: In Progress
assignee: []
created_date: '2026-12-12 01:45'
labels:
  - testing
  - follow-up
  - architecture-review-2026-10-25
dependencies: []
priority: high
references:
  - backlog/tasks/task-45970 - Watchlists-UI-tests-fail-on-the-config-redirect-and-bootstrap-creation-under-load.md
  - Tests/UI/test_watchlists_destination_shell.py
  - Tests/UI/test_destination_shells.py
---

## Description

TASK-45970 found that 23 Tests/UI files fail on the config redirect (`raw_source_selection_changed`). A module `bootstrap_profile` marker clears it. Eleven files were green with the marker and shipped with TASK-45970.

The other 12 still fail with the marker, for different causes, so their markers were held back. The pull-request smoke runs a PR's own changed test files, so a marker-only change would turn the PR red. Each file's marker ships together with its fixes. The full 23-file change is commit 8b69ae2111 on the local branch `arch/bl-watchlists-ui-redirect`. The node list below is from TASK-45970's notes (base dev 647f3e6484, serial re-runs on macOS).

The 12 files:
- test_destination_headers
- test_destination_shells
- test_product_maturity_phase1_empty_setup_states
- test_product_maturity_phase1_visual_audit
- test_product_maturity_phase6_focus_visual_sweep
- test_watchlists_content_pane
- test_watchlists_create_form_destination
- test_watchlists_destination_shell
- test_watchlists_select_option_overlays
- test_watchlists_source_create_form
- test_watchlists_source_row_click_selects
- test_console_watchlists_mounted_uat

The redirect had hidden 33 different-cause reds:
- **destination_shells:**
  - action buttons without outcome tooltips (library, schedules, settings);
  - Library service-failure recovery copy changed;
  - `#external-models-view` never appears;
  - Workflows copy and ids changed;
  - a teardown ExceptionGroup in the meetings wrapper mount.
- **phase1_visual_audit and phase6:** 6 terminal-size nodes never reach the `workflows` body.
- **content_pane:**
  - `j` does not skip filtered items;
  - the mark-unread guard says the reader cache is no longer stale.
- **create_form_destination:** the ignore-selectors block is present for feed types.
- **destination_shell (10):**
  - scope and tree selection (`'all' == 'watchlist'`, `10 <= 1`);
  - gated Check now / Re-run never reach the controller;
  - the Subscriptions alias navigation context;
  - the first-run copy reload;
  - the bracket-toggle items load.
- **select_option_overlays:** the backend select has no visible focus cue.
- **source_create_form:** four nodes assert `#sources-create-frequency` is absent. The pane now keeps the field and hides it (`sources_pane.py:522`).
- **source_row_click_selects:** Check now does not act on the clicked source.

Five more were already red for another cause before the redirect:
- destination_headers `test_folded_screens_box_owning_destination_in_nav`;
- three phase1_visual_audit CSS and selector nodes;
- one phase6 selector node.

The two private-profile nodes:
- **Mounted UAT:** it fails in its child with `AttributeError: '_ScriptedWatchlistsGateway' object has no attribute 'cached_context_window'`. The fake is in `Tests/QA/test_console_watchlists_workflow_uat.py`. With that method added, Linux then fails with `mounted Console loop did not settle: stage=5`.
- **empty_setup_states clean-run node:** it failed 2 of 4 runs on Linux because `#console-setup-modal-action` was not displayed.


One QA node, moved here from TASK-45911: `Tests/QA/test_console_watchlists_workflow_uat.py::test_no_preset_briefings_use_first_run_persisted_defaults_everywhere`.
- It re-points `TLDW_CONFIG_PATH` with a bare setenv, so it fails with the redirect signature.
- TASK-45911 tried `select_config_source` and still got `config_source_not_installed`: some module kept the replaced source.
- It belongs here because any change to that file makes the PR smoke also run the mounted UAT (an importer of its `_ScriptedWatchlistsGateway`).

## Acceptance Criteria
- [ ] Each listed node is traced to its cause, either test drift (the product changed on purpose) or a product defect, with the evidence named
- [ ] Test drift is re-pinned to the shipped behaviour, and product defects are fixed or filed, with no assertion weakened
- [ ] The QA briefing-defaults node passes with its config selected through a supported seam
- [ ] All 12 files keep the bootstrap profile (module marker, or `@private_profile_test` for writer nodes) and pass on macOS and in a Linux run with no different-cause red left
- [ ] The files green afterwards are proposed for the UI pull-request lane

## Implementation Plan

1. Start from the marker-only change (8b69ae2111, staged on `arch/bl-wlui-rest` at b93081dca2) and list every red node in the 12 files, the QA file and the mounted UAT, with serial macOS re-runs to separate load and read-denial noise from real reds.
2. For each node, find the commit that changed the behaviour it pins (`git log -S` on the selector, copy or API; product code read end to end). Drift is re-pinned to the shipped behaviour, citing the commit next to the change; nothing is skipped or xfailed, and no assertion is loosened.
3. Product defects that need a product decision are filed as TASK-45975..45979 and their nodes are left red, each with the reason recorded here.
4. QA briefing node: find which modules kept the collection-time config source, and select the test's config with `select_config_source`, binding those modules' namespaces; add `cached_context_window` to `_ScriptedWatchlistsGateway`.
5. Mounted UAT: find why the Linux run stalled at stage 5 and fix it through the product's own seams.
6. Verify: every changed file twice at -n 4 on macOS plus serial re-runs of failures, a Linux run (CI image, no network, read-only tree), one negative control per kind of fix, the PR smoke selection from `tier_policy`, preflight, and ruff.
