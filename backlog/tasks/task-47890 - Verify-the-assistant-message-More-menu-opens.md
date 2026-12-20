---
id: TASK-47890
title: Verify the assistant message More… menu opens
status: Done
created_date: 2026-12-19 21:26
labels:
- console
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). During the walkthrough More… on an assistant message appeared not to open (unverified). Reproduce at 235x52; fix if broken, otherwise record the evidence and close.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 More… opens for an assistant message by mouse and keyboard, with a regression test if a defect was found
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce at 235x52 in a mounted Console (ConsoleHarness, ready provider). Use an assistant answer long enough to put its actions at the foot of the viewport. Select it, then open More… by a real mouse click and, separately, by focusing it and pressing Enter.
2. If the menu opens on screen both ways, record the evidence and close the task. Otherwise, trace the cause and fix it with a regression test.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Not reproduced on the base (dev 64e6b4b137 plus this branch's earlier commits, none of which touch the transcript). At 235x52, in the full Console (ConsoleHarness with a ready provider), an assistant answer of 40 paragraphs was selected and its More… scrolled into view. A real pilot.click on More… opened the message menu (ConsoleMessageMoreMenu, found by message_more_menus_on_screen) with a non-empty region on screen. Escape closed it. Focusing More… and pressing Enter opened it again on screen.

The press is handled by ConsoleTranscript._intercept_transcript_action_press (Widgets/Console/console_transcript.py:8215-8233), which opens the popup for the `console-message-action-more-` prefix before any other handling. Nothing in that path changed during the walkthrough's session, so the walkthrough's "appeared not to open" stays unexplained. Two possibilities that were not reproduced: a click during streaming, while rows re-render, or a menu that opened but went unnoticed.

Kept as evidence: Tests/UI/test_console_key_ownership.py::test_assistant_more_opens_by_mouse_and_by_keyboard_at_235x52 (bootstrap_profile). It passes on the base, so it is not a regression test for a fixed defect. It is not added to the PR-gate census because it takes ~33 s. No code or docs change.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
