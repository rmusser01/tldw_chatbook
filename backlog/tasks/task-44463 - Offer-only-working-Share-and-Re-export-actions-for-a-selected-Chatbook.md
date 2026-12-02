---
id: TASK-44463
title: Offer only working Share and Re-export actions for a selected Chatbook
status: Done
created_date: 2026-12-02 18:07
priority: low
references:
- tldw_chatbook/UI/ChatbookExportManagementWindow.py
updated_date: 2026-12-02 19:51
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding UX-05 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

After selecting an exported file, activate either enabled toolbar action. The controls and their tooltips promise a completed action, but selecting either only displays a coming-soon notification.

Reached through Pack Manager → Manage Exports → select a local pack → Re-export or Share. Affected code is ChatbookExportManagementWindow._update_selected_chatbook_action_buttons, on_button_pressed, action_share and _re_export_chatbook.

Evidence (measured). At 86×30 the selection handler enabled both real buttons. Pressing Re-export delivered only 'Re-export functionality coming soon!' and pressing Share delivered only 'Share functionality coming soon!'. The corresponding keyboard bindings go to the same placeholders. File listing/detail I/O was replaced in this UI-only control.

Smallest improvement. Remove or disable the placeholders and their advertised shortcuts until they perform the operation; keep working selected-file actions available.

Related work. Checked exact placeholder strings, Share/Re-export actions, export-manager tooltips and previous Chatbook tasks. The existing tooltip tests cover selection gating only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every enabled Share or Re-export control performs its advertised operation or the control and its shortcut are unavailable with accurate guidance.
- [x] #2 A mounted selected-file test verifies the keyboard and toolbar behavior together, preserving Delete and Open Location.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/011-chatbook-workbench-ui-system.md. Retire the known placeholder controls and bindings, preserving the file actions that work. Verify toolbar and keyboard on a real mounted selection.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Share and Re-export stay disabled with accurate tooltips and have no keyboard actions. The mounted selected-file test verifies the toolbar, keys, Delete and Open Location.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
