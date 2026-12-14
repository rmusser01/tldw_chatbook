---
id: TASK-44051
title: Guide new users from first launch to a saved chat or note
status: Done
created_date: 2026-12-02 15:50
assignee:
- '@codex'
labels:
- documentation
updated_date: 2026-12-02 16:05
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Give first-time readers a short path from installation to something they can return to, and a reliable way to find the next guide by task.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The README and guide index lead to a walkthrough with a hosted or local chat path, a provider-free note path, and visible success and recovery steps.
- [x] #2 The index leads to every published user guide by task or destination and preserves existing navigation references.
- [x] #3 The existing setup, Console, Library and Settings guides give newcomers consistent routes and labels that agree with the app.
- [x] #4 The documented first-session paths, internal links and relevant guide contracts are verified.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Check the shipped setup, Console session switcher and Library note routes against their UI and existing tests.
2. Write the first-session walkthrough, organize links to the published guides by reader task, and align the README and relevant existing pages.
3. Run targeted mounted UI and guide tests, check internal links and anchors, and review the diff.

ADR required: no
ADR path: N/A
Reason: Documents existing behavior. ADR-217 (backlog/decisions/217-first-run-setup-shape-and-surfaces.md) gives the setup context. Describe only the parts present in this build.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Added the first-session walkthrough and linked it from the README, the User Guide index and the relevant entry pages. The task index links to all 51 published guides; a documentation contract now checks for omissions. Refreshed setup choices, the no-provider Notes route, the Console History shortcut, Research navigation and Settings entry points. Replaced a missing goal-run evidence link with the checked-in qualification report.

Verified on 2026-12-02 against dev at 23b402e74f. On isolated profiles the mounted app went from Welcome through Skip setup to creating, saving and reopening a note with its original body. In a separate run a scripted local gateway replied in Console, and Ctrl+K then Shift+F3 reopened the original exchange from a different chat. Provider-choice and setup-handoff tests used fixtures. No external provider was contacted.

42 documentation checks and 14 targeted setup/history checks passed. All 715 local file references in the README and published User Guide pages resolved; anchors in the edited guides were also checked. The changed test passed Ruff lint and changed-range formatting. The packaging validation still expects Python 3.11 instead of the declared 3.12, although all 24 README assertions match. Two additional UI checks still fail on the missing setup-provider-skip widget in the wizard harness and on expecting a second line in a conversation rail label. All three failures reproduced against the unmodified base; the UI comparison used the repository bootstrap_profile test marker.

ADR required: no. Documents the existing setup and navigation behavior; see [ADR-217](../decisions/217-first-run-setup-shape-and-surfaces.md).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
