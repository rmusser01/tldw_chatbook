---
id: TASK-47844
title: Report a reasoning model that used its whole reply budget thinking, instead
  of an 'empty response' stuck error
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
On a local OpenAI-compatible server (llama.cpp) a reasoning model spent the default 4,096 Max tokens on reasoning_content and returned finish_reason length with empty content. The agent runtime counted it as an empty turn, retried once (a second full generation, about 6 minutes in total) and then reported 'Agent run stuck: 2 consecutive empty responses ... deterministic fault', naming neither the cause nor the fix. Hosted presets already raise 'reached the max-tokens limit before writing a reply. Raise Max tokens and try again.'; the local path has no such guard.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A reply that ends with finish_reason length and no visible content or tool call on the local OpenAI-compatible path (streaming and non-streaming) stops the run at once with a message that says the Max tokens limit was reached while the model was thinking and names the fix (raise Max tokens, Ctrl+O; or lower reasoning effort)
- [ ] #2 Such a reply is not retried as an empty turn
- [ ] #3 Ordinary empty replies keep the existing empty-turn handling (existing tests stay green)
- [ ] #4 Regression tests cover streaming and non-streaming length-exhausted replies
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
