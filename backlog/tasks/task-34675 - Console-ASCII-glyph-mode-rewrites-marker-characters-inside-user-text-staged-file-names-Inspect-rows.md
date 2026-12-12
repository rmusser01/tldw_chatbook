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
- Inspect rows: a composed `primary_text` cannot say which characters are the app's, so `InspectorSectionRow` (`Chat/console_inspector_state.py`) now says so in one of two ways. `app_text=True` marks a line that is wholly app copy; it resolves in full, as every row did before. `leading_marker`/`trailing_marker` mark the app glyphs at the ends of a line that holds caller text (a status glyph, an expand chevron). `__post_init__` refuses a marker that is not at that end, and refuses markers combined with `app_text`. `resolved_primary_text()` in `Widgets/Console/console_inspector_section.py` applies this, and the structural key (row shape), the in-place patch and the row widget all use it.
  - Every app-copy row in the Environment and Tasks projections (`Chat/console_environment_state.py`) sets `app_text`. That covers the availability, error and empty rows; the Changes, Local, PR, Checks and Backlog heads (the PR head is "PR #7 · Draft": a number and GitHub's state word); "Local instance ✓"; the "N more", surface, insert and commit/push rows; and "Scanning backlog…".
  - Markers remain only where caller text sits between them: the branch, check-entry, task-head and task-entry rows, and the fleet rows built in `UI/Console_Modules/agent.py`.
  - A row that declares nothing paints literally. That is right for user text, but an undeclared app glyph would silently stop converting, so the `primary_text` docstring tells authors to declare app glyphs and to add each new row kind to `_review_states` in the test file.
- `Tests/UI/test_console_inspector_section.py`: the row-shape fixture now declares its "✓" as the leading marker, as the fleet builder does.
- `Docs/User_Guide/settings.md`: one sentence on what ASCII glyphs swaps and what keeps its characters.

Regression tests: `Tests/UI/test_console_glyph_fallback_user_text.py` checks painted text. The cases: the composer indicator in a full Console host with a real staged attachment named "todo ✓ ▸ v2.md"; Inspect rows built by the real projections (branch, changed file, check, task, fleet agent name) mounted in an Inspector section; the in-place patch path; the row shape at the width budget; marker validation.
- First commit's 14-test file, on origin/dev 647f3e6484 (product files restored from it): 11 failed, 3 passed. The 3 passes are controls: Unicode mode, and the app-only Changes and Local instance rows, whose glyphs must still resolve.
- The final file fails at collection on origin/dev, because it imports `resolved_primary_text` and builds rows with `leading_marker`/`app_text` (ImportError).
- Stubbing only that import as dev's whole-line pass, on origin/dev's product files (2ea33145bc): 18 failed, 25 passed.
  - Failed: the 8 user-text paint cases, the 4 validation cases, and the 6 mounted states that hold user text.
  - Passed: the 14 parity cases (by construction, since the stub is dev's pass), the 8 mounted states with no user text, and the 3 controls.
- With the fix: 43 passed.

Verification (base 647f3e6484, Windows, private-profile runner):
- `run_private.py ... Tests/UI/test_console_glyph_fallback_user_text.py Tests/UI/test_console_inspector_section.py Tests/Chat/test_console_environment_state.py -n 2`: 107 passed.
- A wider run (Chat environment/glyph/display state; the UI agent rail, steering bar, composer collapse, environment section/wiring/controller, fleet panel/targets/history/budget, inspector, right rail, tools inspector, rail colour grammar, projection idempotence, run-tick layout and voice chip files; the Architecture layer-direction and module-size-ratchet tests) gave 862 passed and 69 failed. Rerunning the 69 failing nodes alone gave the same 67 failures with the fix and with origin/dev's product files, so none comes from this change. 59 of the original 69 failed with `RecoveryRequired: raw_source_selection_changed`, the local-profile issue.
- Review round 1: the first commit (3958b37c3b) declared markers but no whole-line flag. The unbound note's fixed copy "Settings ▸ Workspaces" had no declaration, so its "▸" stopped converting. `app_text` fixes that row, and the rows above use it.
  - The truncation "…", "·" and "—" were never converted by the old whole-line pass either. They are not in `ASCII_GLYPH_FALLBACKS`: they are frame glyphs that resolve only one at a time through `resolve_glyph` (TASK-33910.2). They still paint as Unicode in these rows, as on origin/dev.
  - New tests cover 14 states (every git availability, a full expanded state with long names, more than 12 files, stale and failing/pending checks, the ahead/pending and merged states, four Tasks states, and live plus historical fleet rows). One test requires each row to paint exactly what the old whole-line conversion painted when user text has no mapped characters. The other mounts the rows and requires that no fallback-table glyph survives outside the user's own substrings.
  - On 3958b37c3b: 2 failed (env-unbound in both tests), 26 passed. Now: 28 passed. The new file (plus a check that `app_text` refuses markers), the inspector-section and environment-state test files: 136 passed.
  - Every test file that builds or renders these rows (agent controller/rail/steering bar, environment section/wiring, fleet panel/targets/history, the inspector focus/deferral/minors files, Chat glyphs, the Architecture size-ratchet and layer tests): 395 passed, 36 failed. 35 of the 36 are `RecoveryRequired: raw_source_selection_changed`, the local-profile issue. 29 are in the 67 already shown to fail identically on origin/dev. The other 7 (`test_console_agent_controller.py`) also fail 7/7 with origin/dev's product files.
- Review round 2 (final head, rebased on 2ea33145bc): the PR head moved from markers to `app_text` (it paints the same), and the guard sentence was added to the docstring.
  - `Tests/UI/test_console_environment_section.py Tests/Chat/test_console_environment_state.py Tests/Chat/test_console_glyphs.py` (no CI lane runs these): 73 passed.
  - The new file plus `Tests/UI/test_console_inspector_section.py`: 83 passed.
- Ruff gate exit 0; `scripts/check_markup_interpolation.py` OK; `scripts/preflight.sh`: every check passes except Canvas Mermaid generated assets, which fails locally on this machine (vendored `canvas_shell.css` integrity) and is unrelated.
<!-- SECTION:NOTES:END -->
