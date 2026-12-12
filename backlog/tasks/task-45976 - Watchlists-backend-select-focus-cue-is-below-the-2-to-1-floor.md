---
id: TASK-45976
title: Watchlists backend select focus cue is below the 2:1 floor
status: To Do
assignee: []
created_date: '2026-12-12 03:25'
labels:
  - ux
  - accessibility
  - follow-up
  - architecture-review-2026-10-25
dependencies: []
priority: medium
references:
  - backlog/tasks/task-45973 - UI-tests-hidden-behind-the-config-redirect-fail-for-other-causes.md
  - Tests/UI/test_watchlists_select_option_overlays.py
  - tldw_chatbook/css/core/_variables.tcss
---

## Description

Found by TASK-45973 (2026-12-12, base dev 2ea33145bc). `Tests/UI/test_watchlists_select_option_overlays.py::test_a_borderless_compact_select_has_a_visible_focus_cue[#watchlists-backend-select]` measures the colour the compositor paints on the borderless compact backend Select at rest and focused. It reads rest `#1e1e1e`, focused `#0c4673`: 1.70:1, below the test's 2.0:1 floor (the floor sits between the ~1.1:1 invisible-focus failure TASK-345 recorded and the ~3:1 the focus token was set to).

The focused colour comes from `$ds-focus-bg`, which task-31264 (1a1b5c19e0, 2026-09-04, polarity-aware ds tokens) re-pointed to `$block-cursor-blurred-background`. The same test passes for `#items-status-select`. Choosing the focus colour is a theme decision, so TASK-45973 filed it; the node stays red until then.

## Acceptance Criteria
- [ ] A focused `#watchlists-backend-select` paints at least 2.0:1 against its rest colour under the default theme
- [ ] The parametrized focus-cue test passes for both Selects without lowering `MIN_FOCUS_CONTRAST`
