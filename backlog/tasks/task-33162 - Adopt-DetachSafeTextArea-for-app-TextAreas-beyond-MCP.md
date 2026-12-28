---
id: TASK-33162
title: Adopt DetachSafeTextArea for app TextAreas beyond MCP
status: Done
assignee:
  - '@claude'
created_date: '2026-09-28 02:11'
updated_date: '2026-12-28 08:00'
labels:
  - ci-throughput-3-candidate
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-33115 (PR #2866) swapped every TextArea construction site under tldw_chatbook/UI/MCP_Modules/ for DetachSafeTextArea, closing the text-area--gutter detach-race KeyError there. The spec scoped that fix (D) to the five MCP sites only. About 127 other TextArea( constructions across the app still use the stock widget and remain exposed to the same detach race (see also TASK-32456/TASK-32298, the Library Notes canvas instance). Candidate for CI throughput sub-project 3.

2026-12-28: reproduced on dev in 3 of 3 runs. A click focuses a text area, which marks it as to be painted. If the page around it is rebuilt right after, the screen's paint timer paints the removed text area before the next layout and the KeyError ends the whole app: `_handle_exception` keeps the app alive only for errors in a widget's own message handler. The task was to swap every site; one guard for all widgets does it instead, so the criteria below were rewritten to match.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A text area that was clicked, then removed and painted before the next layout, no longer ends the app; the same test fails on stock Textual. The same holds for a text area whose own handler raised
- [x] #2 Every text area of the app is covered, subclasses and ones added later included, without a change at each site
- [x] #3 Every other Textual widget is checked for the same failure, and a test notices when an upgrade adds one that paints itself
- [x] #4 Nothing else changes: a wrong component name or a lookup before mounting still raises, and start-up still does not import `TextArea`
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: a guard against a defect of the pinned Textual, beside the ones `tldw_chatbook/__init__.py` already installs; no new boundary, storage or dependency.

1. Find every place where Textual paints a removed widget, and which widgets raise there.
2. Test first: click a text area, remove it, let the paint timer run before the layout. Red on dev.
3. One guard for all widgets, installed with the other Textual shims.
4. Run the tests of the places that already had this crash (MCP, ingestion, Notes).
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**What.** `_install_removed_widget_style_guard` in `tldw_chatbook/__init__.py`, installed with the other Textual shims whenever `tldw_chatbook.UI` or `tldw_chatbook.Widgets` is imported. When `DOMNode.get_component_styles` does not find a style, and the widget was mounted and has no parent any more, and it declares that component, the guard returns empty styles. In every other case the `KeyError` still comes.

**Cause (Textual 8.2.8).** `Widget._message_loop_exit` detaches the widget and clears its component styles; the compositor keeps it until the next layout. A removed widget has no region, so Textual paints it blank without calling its `render_line`. Only `TextArea.render_lines` looks up component styles before that point. With the guard it comes out blank like every other removed widget, and like `DetachSafeTextArea`.

**Why not a swap at each site.** 135 places in 84 files, and the next plain `TextArea` would be open again. The guard sits on the lookup and not on `TextArea`, because start-up imports neither `TextArea` nor its tree-sitter (checked: still so).

**Other widgets (AC #3).** 31 kinds of widget were focused, removed and then put through every way the compositor reads a widget (full and partial paint, style and offset at each cell), with and without a text selection. Stock Textual raised in 2 of 62 cases, both `TextArea`; with the guard in none. A test lists the widgets that override `render_lines`, so an upgrade that adds one is noticed. In the app only `DetachSafeTextArea` overrides it.

**Found in review.** The first version took `_closing` as the sign of a removed widget. Textual does not set it when the widget's own handler raised, and the app stays up around such a widget, so the crash was still possible there. The condition is `_is_mounted` with no parent now, with a test.

**Cost.** About 0.07 µs per lookup.

**Not changed.** `DetachSafeTextArea` stays where it is used; new code does not need it. The `batch_update` around the pane swap in `library_browse_reader_shell.py` and the comment on `NoteEditorTextArea` still give this crash as their reason.

**Seen on the way, on dev as well.** In `Tests/UI/test_library_notes_reader.py`, `test_notes_global_f6_cycles_only_visible_regions_when_library_collapsed` and `test_emergency_width_preserves_manual_collapse_and_notes_adaptive_owner` fail in 2 of 2 runs on dev d8a2a5b27f and with this change. The gutter `KeyError` did not come up in that file.

**Files.** `tldw_chatbook/__init__.py`, `tldw_chatbook/Widgets/detach_safe_text_area.py` (docstring), `Tests/Widgets/test_detach_safe_text_area.py`, `backlog/docs/lessons-index.md`.
<!-- SECTION:NOTES:END -->
