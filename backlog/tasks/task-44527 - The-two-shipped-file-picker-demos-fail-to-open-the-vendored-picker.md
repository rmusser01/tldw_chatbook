---
id: TASK-44527
title: The two shipped file-picker demos fail to open the vendored picker
status: Done
created_date: 2026-12-02 18:21
priority: low
references:
- tldw_chatbook/Third_Party/textual_fspicker/__main__.py
- tldw_chatbook/Third_Party/textual_fspicker/example_enhanced.py
- tldw_chatbook/Third_Party/textual_fspicker/file_save.py
- tldw_chatbook/Third_Party/textual_fspicker/path_filters.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:36
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding SX-05 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

Run `python -m tldw_chatbook.Third_Party.textual_fspicker` or its `example_enhanced` module from the Chatbook environment without the independent upstream package. Developers cannot launch either vendored demo. Correcting only their imports would leave the enhanced Open filter and Save action broken.

Reached through The shipped package's Python module entry and the standalone enhanced example both construct the picker demonstration. Production Chatbook screens use separate, working imports.. Affected code is __main__.TestApp import, EnhancedFilePickerExample.on_button_pressed.

Evidence (measured). systems-picker.py checked that the staged wheel contains the exact source bytes for both entries and the two called APIs. The module entry exited 1 missing textual_fspicker, the enhanced module exited 1 missing file_open, and the direct enhanced script exited 1 on a relative import. Its save call passes default_filename where FileSave takes default_file. Calling the example’s glob filter raises TypeError because Filter expects a predicate.

Smallest improvement. Use package-relative imports and the vendored FileSave and Filters contracts. Exercise the shipped package's own demo entry points and both dialogs in a headless Textual test.

Related work. Compared example_enhanced, textual_fspicker.__main__, vendored picker demo imports and default_filename with prior findings and active/completed picker tasks. Existing tasks address production picker navigation, selection and formatting, not the shipped demo entry points.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both documented or retained demo module entries import and mount using only the Chatbook distribution dependencies.
- [x] #2 The enhanced Open dialog can apply its file filters, and Save initializes its default filename and returns a selected path.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Mount both vendored picker examples and drive filtering plus file selection and default save names.

ADR required: no
ADR path: N/A
Reason: Update shipped examples and tests to use their current public widget APIs.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Both packaged demos use the vendored imports, callable path filters and the current Save filename argument. Open and Save mounted, applied the filter, displayed the default and returned the selected path. The direct script also reached its entry from outside the checkout.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
