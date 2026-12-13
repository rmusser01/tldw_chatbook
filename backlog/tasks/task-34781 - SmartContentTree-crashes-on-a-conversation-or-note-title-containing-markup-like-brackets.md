---
id: TASK-34781
title: >-
  SmartContentTree crashes on a conversation or note title containing
  markup-like brackets
status: Done
assignee: []
created_date: '2026-10-10 18:13'
updated_date: '2026-12-11 14:20'
labels:
  - bug
  - ui
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
SmartContentTree builds tree node labels from user titles (item.title plus subtitle) as plain str, and Textual's Tree runs every str label through Text.from_markup. A conversation or note titled with a stray closing tag such as [/b] raises MarkupError the same way the TASK-34780 toasts did, and a title with [tag] text loses it from the label. Found by the TASK-34780 review (SmartContentTree.py around the parent_node.add(label) call). The markup census does not check Tree labels.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A conversation or note whose title contains [/b] or other markup-like brackets renders its title literally in SmartContentTree and never raises
- [x] #2 A test on the real widget fails on dev with MarkupError and passes with the fix
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm the str label is still built on origin/dev (`_render_filtered_content` and `_mark_node_selected`).
2. Add a test that mounts the real widget, lets its load worker populate the tree, checks the laid-out row labels, then presses Select All / Select None (the check-mark relabel path).
3. Build the row label as a literal `rich.text.Text` (Tree runs str labels through Rich's `Text.from_markup`, so Textual's `escape_markup` is the wrong escaper here) and keep it as Text through the selection relabel.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Row labels in `SmartContentTree` are now literal `rich.text.Text` objects: `Text(item.title)` plus an appended ` (subtitle)`. `original_labels` stores that Text, and `_mark_node_selected` builds the selected label with `Text.assemble("✓ ", original)` instead of an f-string, which would be parsed as markup again on every Select All / toggle. Category labels are constants and stay str.

Files: `tldw_chatbook/UI/Widgets/SmartContentTree.py`, new `Tests/UI/test_smart_content_tree_markup_titles.py`.

Verified on base `82280a724f` (origin/dev): the new test fails on the unfixed widget in both cases, `closing-tag-raises-on-dev` with `WorkerFailed: Worker raised exception: MarkupError("closing tag '[/b]' at position 6 doesn't match any open tag")` (the load worker crashes the app) and `tag-text-vanishes-on-dev` with the labels `Keep  visible` / `not bold`; both pass with the fix. Also green: `test_smart_content_tree_perf.py`, `test_smart_content_tree_tooltips.py`, `test_markup_interpolation_widget_pins.py`, the Chatbook wizard tests, `Tests/Architecture/test_module_size_ratchet.py`, `scripts/check_markup_interpolation.py`, the ruff gate.

Not fixed here (same defect class, different widget): `Widgets/Writing/writing_outline_tree.py` passes project / manuscript / chapter / scene titles to `Tree.add` and `root.set_label` as str (`_record_title` returns str).
<!-- SECTION:NOTES:END -->
