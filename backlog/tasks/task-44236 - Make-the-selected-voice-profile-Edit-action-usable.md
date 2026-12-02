---
id: TASK-44236
title: Make the selected voice profile Edit action usable
status: Done
created_date: 2026-12-02 17:11
priority: low
references:
- tldw_chatbook/UI/Voice_Cloning_Window.py
assignee:
- '@codex'
updated_date: 2026-12-02 20:09
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding AUD-11 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Activate Edit on a selected voice profile. The user gets a coming-soon notice and cannot make a change through the advertised control.

Reached through Speech Lab → Voices → select profile → Edit. Affected code is VoiceCloningWindow._edit_profile at Voice_Cloning_Window.py:594.

Evidence (established by code inspection). The button handler awaits _edit_profile, whose sole selected-profile branch posts the placeholder notification.

Smallest improvement. Offer Edit when a supported change can be saved, or remove the enabled control until then.

Related work. Searched _edit_profile, profile editing and voice management. Done TASK-32892 fixed the Delete confirmation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An enabled Edit operation opens an actionable editor for the selected profile.
- [x] #2 If editing is unavailable, keyboard navigation and action hints omit the inactive operation.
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
Edit opens the existing profile dialog with the stored fields and immutable profile ID. The originating manager persists supported metadata; OmniVoice does not offer unsupported tags or transcript editing. Mounted save and cancellation and the manager CRUD tests passed.
The mounted keyboard regression also covers a selected table row whose backend has become unavailable. Edit is disabled and skipped in the focus chain; 10 mounted profile-action cases passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
