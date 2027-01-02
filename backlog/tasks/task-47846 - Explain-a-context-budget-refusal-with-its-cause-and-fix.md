---
id: TASK-47846
title: Explain a context-budget refusal with its cause and fix
status: To Do
created_date: 2026-12-19 20:38
labels:
- console
- agents
- ux
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When an agent round outgrows the planned context budget the Console shows only 'Agent run failed: request exceeds model context budget.' It names neither the window (or that it was assumed), Max tokens, nor where to fix it. The Console already has copy that does this well for pre-send refusals (context_overflow_alert_copy: names the model, the assumed window and Settings ▸ Providers & Models / Max tokens).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The mid-run 'request exceeds model context budget' failure reaches the user through the existing context-overflow copy, naming the model, the window and whether it was assumed, and the fix
- [ ] #2 No raw 'exceeds model context budget' sentence remains as the only user-facing text for that failure
- [ ] #3 A regression test pins the user-facing copy for an assumed (unverified) window and for a verified one
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
