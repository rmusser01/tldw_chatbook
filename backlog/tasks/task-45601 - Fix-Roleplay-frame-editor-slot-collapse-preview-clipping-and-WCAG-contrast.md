---
id: TASK-45601
title: "Fix Roleplay frame, editor slot collapse, preview clipping, and WCAG contrast"
status: Done
assignee:
  - '@antigravity'
created_date: '2026-12-06 21:56'
updated_date: '2026-12-07 00:34'
priority: high
parent_task_id: TASK-45600
labels:
  - roleplay
  - layout
  - css
  - accessibility
dependencies: []
documentation:
  - Docs/QA/roleplay-ux-review-2026-12-06.md
  - DESIGN.md
  - backlog/docs/design-language.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Eliminate P0/P1 visual and layout defects across Roleplay (RP-01, RP-02, RP-07, RP-08, RP-13, RP-19, RP-28, RP-32, RP-33): ADR-342 demand-mounted editor slot collapse, sub-80 horizontal blowup, Preview clipping, light-theme pane title contrast failures, narrow Dictionary/Lore list truncation, 2-line scent and focused TextArea contrast, NO_COLOR/ASCII leaks, and CSS token violations.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Character and Persona editors render full usable body height at 80x24, 100x30, and 120x40 (never collapsing to 1-3 lines) with both collapsed and expanded Preview (RP-01).
- [x] #2 Terminals from 61 to 79 columns (verified at 72x24) no longer blow out horizontally past the viewport, and narrow-to-wide resize preserves rail handle widths (RP-02, RP-28).
- [x] #3 Expanded Preview pane scrolls cleanly without clipping its input/buttons vertically at 80x24/100x30, keeps all toolbar buttons within bounds at 120x40, and renders the Greeting Select unclipped (RP-07).
- [x] #4 Pane column titles (.personas-column-title and siblings) clear WCAG AA on textual-light and paper_light using $ds-active-fg (DESIGN.md amended), 2-line list scents clear AA on focused/unfocused themes, and focused TextArea borders clear 3:1 on textual-dark (RP-08, RP-19).
- [x] #5 Narrow 80x24 Dictionary/Lore rows preserve readable item names via compact status glyphs, and Dictionary/Lore Try-It is scrollable/compact so the Entries DataTable never collapses to height 0 (RP-13).
- [x] #6 NO_COLOR mode structurally differentiates active vs focused mode chips, ascii_glyphs=True eliminates Unicode leaks in Roleplay purpose/preview chrome, and raw border: round red / $error / $text-disabled CSS violations are replaced with $ds-* tokens (RP-32, RP-33).
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A (amends DESIGN.md task-1625 voice-carrier token from $accent to $ds-active-fg; preserves ADR-150/212/342)
Reason: Fixes concrete layout, contrast, and token-governance defects.

1. Give demand-mounted center view slots full height inside #personas-detail-stack and prevent auto-collapse.
2. Align _sync_personas_rails() single-pane fallback with compact CSS minimum widths and fix narrow-to-wide handle class restoration.
3. Make PersonasPreviewPane body scrollable, wrap/compact toolbar actions, and fix greeting Select height.
4. Update _agentic_terminal.tcss (.personas-column-title -> $ds-active-fg), _roleplay.tcss (2-line scent focus contrast, mode chip NO_COLOR distinction), focused TextArea border, and remove raw red/$error/$text-disabled in Persona_Widgets.
5. Compact narrow Dictionary/Lore status indicator and make Try-It scrollable/bounded.
6. Rebuild CSS bundle and run design-token, stylesheet, contrast, and layout tests.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- Fixed ADR-342 demand-mounted editor/detail slots (RP-01) with full height and display sync so Character/Persona editors render usable bodies (e.g. body_h=23 at 120x40, body_h=9 at 80x24).
- Raised narrow single-pane collapse threshold to PERSONAS_NARROW_WORKBENCH_MAX_WIDTH=75 and restored w-13/w-11 rail handles on narrow-to-wide resize (RP-02, RP-28).
- Converted PersonasPreviewPane body to VerticalScroll, wrapped/shortened preview actions so zero buttons overflow at 120x40, and fixed greeting Select row height (RP-07).
- Switched .personas-column-title (and 8 sibling column titles) to $ds-active-fg (amending DESIGN.md task-1625; 9.90:1 on paper_light/textual-light), moved TextArea:focus and Visual Pack focus outlines to $ds-active-fg (retiring 6 debt rows from focus_edge_shortfall_on_dev.tsv), switched 2-line list scents from dim to italic, added NO_COLOR structural distinction on active mode chips, routed purpose/preview glyphs through resolve_glyph, compacted narrow Dictionary/Lore status glyphs below 22 cols, made Try-It collapsible/scrollable, and eliminated raw red/$error/$text-disabled CSS violations (RP-08, RP-13, RP-19, RP-32, RP-33).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
