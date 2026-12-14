---
id: TASK-45975
title: Destination buttons added without outcome tooltips
status: To Do
assignee: []
created_date: '2026-12-12 03:25'
labels:
  - ux
  - follow-up
  - architecture-review-2026-10-25
dependencies: []
priority: medium
references:
  - backlog/tasks/task-45973 - UI-tests-hidden-behind-the-config-redirect-fail-for-other-causes.md
  - Tests/UI/test_destination_shells.py
---

## Description

Found by TASK-45973 (2026-12-12, base dev 2ea33145bc). `Tests/UI/test_destination_shells.py::test_destination_action_buttons_explain_their_outcome` audits every Button on a destination for an outcome tooltip. The config redirect hid it; with the bootstrap profile restored it is red for three destinations, because buttons were added later without a tooltip:

- **library:** `library-artifacts-share-manage`, `library-artifacts-share-stop` (b63a77a6b3, 2026-09-19, Library sharing adapter).
- **schedules:** `scheduling-chip-all`, `-active`, `-paused`, `-completed` (48d01048ae, #2354); `scheduling-detail-runs-on-cancel`, `-retry`, `scheduling-automation-pause-resume`, `scheduling-automation-detail-runs-on-cancel`, `-retry` (8b6e7501d6, #2371); `scheduling-automation-run-now` (b7f8efde73, #2389); `scheduling-automation-duplicate` (a4ef89a30c, #2472).
- **settings:** `settings-open-plugins` (177a2936c7, Plugins browser), `settings-single-pane-back` (39d9833944, TASK-38953), `settings-manual-sync-run` (introduced in f1c71bb5c8; no tooltip today).

Each needs outcome copy, a product wording decision, so TASK-45973 filed it rather than writing copy for three destinations in a test-repair change. The three parametrized nodes stay red until then.

## Acceptance Criteria
- [ ] Every listed button carries a tooltip that says what pressing it does (runtime values escaped per the TASK-1513 convention)
- [ ] `test_destination_action_buttons_explain_their_outcome[library]`, `[schedules]` and `[settings]` pass
