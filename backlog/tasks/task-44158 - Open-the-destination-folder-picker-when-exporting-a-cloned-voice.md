---
id: TASK-44158
title: Open the destination folder picker when exporting a cloned voice
status: Done
created_date: 2026-12-02 16:55
priority: medium
references:
- tldw_chatbook/UI/Voice_Cloning_Window.py
- tldw_chatbook/Widgets/enhanced_file_picker.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:58
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding AUD-08 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Export a selected backend voice profile. The directory picker fails to open, so the export cannot start.

Reached through Speech Lab → Voice Cloning → select a voice → Export. Affected code is VoiceCloningWindow._export_profile at :670; EnhancedFileSave.__init__.

Evidence (measured). Mounted the production VoiceCloningWindow at 80×24 with a selected profile. Calling its Export action raised TypeError for the unexpected show_dirs_only argument to EnhancedFileSave. The callback is also attached as an unread property.

Smallest improvement. Use the existing directory selector and its result callback, capturing the requested profile. Check the chosen backend’s export-path contract.

Related work. Searched show_dirs_only, export_profile and VoiceCloningWindow in task descriptions and paths. The existing profile delete and transfer-format work has a different outcome.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Keyboard activation opens a folder picker and confirmation exports the selected profile exactly once to the chosen location.
- [x] #2 Cancelling performs zero export operations and restores focus to the originating view.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Correct existing Speech Lab controls and picker callback contracts without introducing profile storage or changing backend ownership.
1. Reproduce confirmed and cancelled picker actions on the mounted Voice Cloning view.
2. Capture the chosen backend/profile at open time and match its manager contract. Expose only actionable operations.
3. Run related mounted tests, check documented behavior and record results.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Export uses EnhancedSelectDirectory, preserves the originating backend/profile, and dispatches one operation on a worker. Keyboard confirmation and cancellation retained the expected destination and focus, with a real package round-trip.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
