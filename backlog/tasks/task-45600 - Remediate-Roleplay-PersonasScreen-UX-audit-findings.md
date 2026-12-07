---
id: TASK-45600
title: "Remediate Roleplay PersonasScreen UX audit findings"
status: Done
assignee:
  - '@antigravity'
created_date: '2026-12-06 21:56'
updated_date: '2026-12-07 00:34'
priority: high
labels:
  - roleplay
  - personas
  - ux
  - accessibility
  - epic
dependencies: []
documentation:
  - Docs/QA/roleplay-ux-review-2026-12-06.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Track and remediate all 35 findings (RP-01 through RP-35) from the 2026-12-06 independent HCI & UX audit of the Roleplay destination (PersonasScreen) and all subscreens, studios, Buddy/Petdex modals, and Roleplay-Console handoffs, then open a clean PR against dev.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All 8 child remediation tasks (TASK-45601 through TASK-45608) covering RP-01 through RP-35 are implemented, verified with targeted tests and live headless checks, and marked Done.
- [x] #2 Generated CSS bundles and all derived-artifact preflight checks (./scripts/preflight.sh) pass cleanly.
- [x] #3 Relevant architecture/UX tests (design token governance, theme contrast, roleplay stylesheet, module size ratchet, and Roleplay UI suites) pass with zero regressions.
- [x] #4 A clean pull request targeting dev is opened with complete verification evidence.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A (amends existing DESIGN.md task-1625 rule and implements existing ADRs 037, 046, 074, 150, 152, 161, 212, 242, 243, 294, 299, 325, 342, 346)
Reason: All fixes restore compliance with existing ADRs or correct concrete layout, contrast, data-loss, and runtime-honesty defects.

1. Execute TASK-45601 (Layout, editor slot collapse, preview, contrast & CSS governance).
2. Execute TASK-45602 (Mental model, Inspector layout, copy hygiene & cross-mode parity).
3. Execute TASK-45603 (Unified draft guards, dirty tracking & optimistic locking).
4. Execute TASK-45604 (Dictionary & Lore runtime honesty, form labeling & Try-It).
5. Execute TASK-45605 (Keyboard ergonomics, F6/Tab focus, pickers & F-037/ADR-299).
6. Execute TASK-45606 (Character editor progressive disclosure, message_example, macro preview & TTS).
7. Execute TASK-45607 (Living Portrait Performance, Region Editor & Composition Review studios).
8. Execute TASK-45608 (Policy Rules, Visual Packs, Workspace Defaults, Buddy/Petdex & Import/Export).
9. Rebuild CSS, run preflight + targeted test suites + live headless verification, mark all tasks Done, and open PR against dev.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- Completed all 8 child remediation tasks (TASK-45601 through TASK-45608) covering all 35 findings (RP-01 through RP-35) from Docs/QA/roleplay-ux-review-2026-12-06.md.
- Rebuilt all generated CSS sheets via build_css.py; all 13/13 checks in ./scripts/preflight.sh pass (including diagnostic inventory after removing created_id and raw exception interpolation so zero new path-privacy candidates were introduced).
- Targeted test suites pass across Roleplay workbench, editors, studios, Buddy/Petdex, Dictionaries, Lore, Console prompt transforms, design-token/component-pattern governance (test_python_style_ratchet), roleplay stylesheet, module size ratchet, and all 89 themes in test_theme_contrast.py (6 focus-edge debt rows permanently retired).
- Live headless run_test() post-fix verification confirmed: .personas-column-title 9.90:1 on paper_light and textual-light (up from 1.24:1 / 1.38:1), 72x24 single-pane max_right=68 (down from 351), 80x24 3-pane widths (16, 40, 22), 120x40 Character Editor body_h=23 with Save visible, TextArea:focus #57a5e2 ($ds-active-fg), zero Preview button overflow at 120x40, Select swallowing c/p/d/l, and Dictionary Settings Save and continue cleanly leaving Roleplay.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
