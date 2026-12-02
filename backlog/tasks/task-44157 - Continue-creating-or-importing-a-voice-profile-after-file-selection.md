---
id: TASK-44157
title: Continue creating or importing a voice profile after file selection
status: Done
created_date: 2026-12-02 16:54
priority: high
references:
- tldw_chatbook/UI/Voice_Cloning_Window.py
- tldw_chatbook/Widgets/enhanced_file_picker.py
assignee:
- '@codex'
updated_date: 2026-12-02 23:02
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding AUD-07 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Confirm a reference clip for a new voice or a saved profile for import. Confirmation returns to the original view without opening the details form or invoking the import manager.

Reached through Speech Lab → Voice Cloning → New Profile or Import → choose a file. Affected code is VoiceCloningWindow._create_new_profile at :591 and _import_profile at :698; EnhancedFileDialog._confirm_single.

Evidence (measured). Mounted the real VoiceCloningWindow from the repo’s _Harness at 80×24. Both actions opened EnhancedFileOpen; dismissing each with a nonempty Path returned to Screen. No details dialog appeared and the recording manager saw zero imports. The picker delivers its result through Textual dismissal; it never reads on_file_selected.

Smallest improvement. Pass callbacks to push_screen and bind their selected backend/profile identity at open time.

Related work. Searched on_file_selected, EnhancedFileOpen, VoiceCloningWindow and voice profile transfer. Done TASK-32892 repairs the separate Delete confirmation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Confirming a reference clip opens the profile details exactly once; confirming an exported profile calls the intended manager once and refreshes its list.
- [x] #2 Cancelling either picker leaves the profile list unchanged.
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
FileOpen dismissal now forwards the selected source to exactly one callback bound to its originating manager. Creation opens the details dialog, successful import refreshes the visible list, and cancellation leaves it intact. Confirmed a real OmniVoice WAV/transcript package round-trip.
The mounted profile-action tests wait for Textual to finish mounting each picker before choosing or cancelling it. A forced push-before-mount interleave reproduced the previous failure. Ten affected profile-action cases passed with that interleave, and fourteen profile-action and delete cases passed with the normal pilot.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
