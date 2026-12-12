---
id: TASK-34675
title: >-
  Console: ASCII-glyph mode rewrites marker characters inside user text (staged
  file names, Inspect rows)
status: Done
assignee: []
created_date: '2026-10-09 17:24'
updated_date: '2026-12-11 18:00'
labels:
  - console
  - bug
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev today (not B1's), in ASCII-glyph mode resolve_glyph_text maps every character of Console user text through ASCII_GLYPH_FALLBACKS, so user text containing any of ● ◆ ⚠ ✗ ✓ ◈ ◌ ◉ ◐ ✕ ▸ ◂ ▾ ▢ ▦ ✎ ▌ 📎 is rewritten. Call sites: Widgets/Console/console_composer_bar.py (the staged-attachment indicator, resolve_glyph_text(f"📎 {normalized}")) and Widgets/Console/console_inspector_section.py (resolve_glyph_text(row.primary_text), three call sites). B1's own frame glyphs were already kept out of that table (TASK-33910.2, Task 12b); this task covers dev's markers.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 User text keeps its characters in ASCII-glyph mode while app-authored markers still resolve to their ASCII substitutes
- [x] #2 A regression test per surface (staged-attachment indicator, Inspect rows) fails on the current code
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm on origin/dev that both surfaces rewrite user text in ASCII mode (no later fix in history).
2. Write mounted regression tests: the composer's staged-attachment indicator with a file name holding a mapped character, and Inspect rows built by the real Environment, Tasks and fleet projections whose branch, check, task and agent names hold mapped characters (mount and in-place patch). Show them failing on origin/dev.
3. Composer: resolve only the app's own paperclip with `resolve_glyph` and append the label literally (the pattern every other glyph-plus-text label already follows).
4. Inspect rows: the composed `primary_text` cannot say which characters are the app's, so `InspectorSectionRow` declares its app-authored ends (`leading_marker` status glyph, `trailing_marker` expand chevron or app copy mark); the render seam resolves only those and paints the rest literally. Environment/Tasks projections and the fleet row builders declare the markers they compose.
5. Run the new tests plus the existing Inspector, Environment, fleet and composer test files, the size ratchet, ruff gate and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
ASCII-glyph mode now resolves only the app's own markers; user text paints literally on both surfaces.

- Composer staged-attachment indicator (`Widgets/Console/console_composer_bar.py`): resolves the paperclip alone with `resolve_glyph` and appends the file label as written, the way other glyph-plus-label sites already did. Line count unchanged (ratchet row untouched).
- Inspect rows: a composed `primary_text` cannot say which characters are the app's, so `InspectorSectionRow` (`Chat/console_inspector_state.py`) gained `leading_marker`/`trailing_marker`, the app-authored ends of the line (status glyph; expand chevron or the mark in fixed copy such as "Local instance ✓"). `__post_init__` refuses a marker that is not actually at that end. `resolved_primary_text()` in `Widgets/Console/console_inspector_section.py` runs only the declared ends through the fallback; the structural key (row shape), the in-place patch and the row widget all use it. The Environment and Tasks projections (`Chat/console_environment_state.py`) and the fleet row builders (`UI/Console_Modules/agent.py`) declare the markers they compose. A row that declares nothing paints literally, so new rows default to keeping user text.
- `Tests/UI/test_console_inspector_section.py`: the row-shape fixture now declares its "✓" as the leading marker, as the fleet builder does.
- `Docs/User_Guide/settings.md`: one sentence on what ASCII glyphs swaps and what keeps its characters.

Regression tests: `Tests/UI/test_console_glyph_fallback_user_text.py` checks painted text. The cases: the composer indicator in a full Console host with a real staged attachment named "todo ✓ ▸ v2.md"; Inspect rows built by the real projections (branch, changed file, check, task, fleet agent name) mounted in an Inspector section; the in-place patch path; the row shape at the width budget; marker validation. On origin/dev 647f3e6484 (product files restored from it): 11 failed, 3 passed (the 3 passes are controls: Unicode mode, and the app-only Changes and Local instance rows, whose markers must still resolve). With the fix: 14 passed.

Verification (base 647f3e6484, Windows, private-profile runner):
- `run_private.py ... Tests/UI/test_console_glyph_fallback_user_text.py Tests/UI/test_console_inspector_section.py Tests/Chat/test_console_environment_state.py -n 2`: 107 passed.
- A wider run (Chat environment/glyph/display state; the UI agent rail, steering bar, composer collapse, environment section/wiring/controller, fleet panel/targets/history/budget, inspector, right rail, tools inspector, rail colour grammar, projection idempotence, run-tick layout and voice chip files; the Architecture layer-direction and module-size-ratchet tests) gave 862 passed and 69 failed. Rerunning the 69 failing nodes alone gave the same 67 failures with the fix and with origin/dev's product files, so none comes from this change. 59 of the original 69 failed with `RecoveryRequired: raw_source_selection_changed`, the local-profile issue.
- Ruff gate exit 0; `scripts/check_markup_interpolation.py` OK; `scripts/preflight.sh`: every check passes except Canvas Mermaid generated assets, which fails locally on this machine (vendored `canvas_shell.css` integrity) and is unrelated.
<!-- SECTION:NOTES:END -->
