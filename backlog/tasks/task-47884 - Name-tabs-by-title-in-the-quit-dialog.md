---
id: TASK-47884
title: Name tabs by title in the quit dialog
status: To Do
created_date: 2026-12-19 21:24
labels:
- console
- ux
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). The quit dialog listed 'Affected tabs: "Tab 1"' with a note that tab numbers follow the strip, while the strip shows titles. Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The quit dialog names affected tabs by their visible titles
- [ ] #2 Regression test pins it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace where the quit dialog gets its tab labels, and check for a governing decision.
2. If the labels are positional by decision, send the finding back for an owner ruling rather than reversing a recorded privacy rule here (precedent: lessons-testing-evidence "A finding filed as 'the product contradicts the ADR'...", TASK-47519).
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
NOT IMPLEMENTED: this finding contradicts an ADR and needs an owner ruling.

Cause (traced on base 64e6b4b137):
- `loss_inventory.py:196-208` (`console_quit_impact`) labels every affected tab with `tab_display_title(tab_number)`.
- `loss_inventory.py:119-121` returns "Tab N". Its docstring: "Identify a tab without copying a possibly prompt-derived title."
- `quit_dialog_message` (`loss_inventory.py:252-263`) prints 'Affected tabs: "Tab 1"' and then `TAB_NUMBER_NOTE` (`loss_inventory.py:50`). The close dialog takes the same label through `session.py:3407-3422` `_session_close_display_title`.

This is deliberate. ADR-098, section "Loss-dialog label clarification (2026-10-31, TASK-33628.17)" (`backlog/decisions/098-visible-bounded-console-prompt-queue.md:210-227`), says the close and quit projections "must not include session titles". The reason it gives: an auto-title can be the complete first prompt, and a renamed title can hold private text. It also rules that sanitizing or truncating does not make either content-free. TASK-33628.17 (label `privacy`) implemented it, and `Tests/UI/test_console_session_close_impact.py` and `Tests/UI/test_app_quit_guard.py` pin "Tab N" and the numbering note.

AC#1 cannot be met without amending ADR-098 and reversing TASK-33628.17. No code was changed. Owner choices: (a) amend ADR-098 so the dialogs may show the strip's visible (truncated) titles; (b) keep positional labels and make them findable instead, for example by showing tab numbers in the strip.

Re-checked 2026-12-20 when asked to finish the task: ADR-098 (lines 210-227) is unchanged and still rules out titles in the close and quit projections, "Sanitization and truncation do not make either content-free". An owner ruling is still needed before AC#1 can be met. Option (a) means amending ADR-098 and changing `tab_display_title` plus the pins in `test_console_session_close_impact.py` and `test_app_quit_guard.py`. Option (b) changes the tab strip, which ADR-098 says "keeps its normal titles", and touches the strip-fit tests.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
