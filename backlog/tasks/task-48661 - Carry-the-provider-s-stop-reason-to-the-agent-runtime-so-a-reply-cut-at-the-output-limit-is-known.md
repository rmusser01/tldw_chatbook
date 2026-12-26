---
id: TASK-48661
title: Carry the provider's stop reason to the agent runtime, so a reply cut at the
  output limit is known
status: To Do
created_date: 2026-12-24 20:43
labels:
- agents
- console
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The agent runtime never learns why a provider stopped a reply. A reply cut off inside a text tool fence is only guessed to have hit the output limit, so the Console says "probably". A native tool call whose arguments were cut is worse: it is invoked with empty arguments. In the round-14 review a stub probe made three model calls and ended on the loop guard ("it kept calling calculator with the same arguments (3 times)"), with no word about the limit. Knowing the stop reason lets a run stop on a cut call for certain and tell the user what to change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A native tool call whose arguments were cut at the output limit is not invoked
- [ ] #2 Such a run stops with the same cut-off reason and advice as a reply cut inside a text tool fence
- [ ] #3 When the provider reports a length stop, the stuck row says the limit was hit, without "probably"
- [ ] #4 OpenAI-compatible finish_reason "length", Anthropic stop_reason "max_tokens" and Google MAX_TOKENS are all recognised
- [ ] #5 Streaming and non-streaming replies behave the same
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Found in A1 review round 14 / live UAT, 2026-12-24
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
