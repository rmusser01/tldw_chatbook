---
id: TASK-43749
title: "A restored recovery's Retry anyway never reaches provider resolution in three of four runs"
status: To Do
assignee: []
created_date: '2026-11-30 23:53'
updated_date: '2026-11-30 23:53'
labels:
- follow-up
- console
- flaky
priority: medium
references:
- Tests/UI/test_console_restored_dispatch_recovery.py
- tldw_chatbook/Chat/console_chat_controller.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 29 (TASK-42656) and checked in round 30. `Tests/UI/test_console_restored_dispatch_recovery.py::test_restored_recovery_can_discard_after_refusal[retry_anyway]` is a private-profile test. In its child the press of Retry anyway on a restored `dispatch_started` recovery leaves `gateway.resolve_calls` at 0 (it asserts 1).

On dev a1e85a8fc9 it failed 3 of 3 alone (`-n 2`). It passed once when run serially after `Tests/UI/test_console_prompt_queue.py`, and once inside a combined `-n 2` run. Round 29 saw it red 6 of 6 on f25b733e25. The `[discard]` param passes.

A lead not yet confirmed: TASK-43742 found a dispatch-recovery Retry refused before the provider with `mixin_anchor_attempt_conflict` ("Mix-in attempt could not be saved; response was not sent."). The Retry path also gained `freeze_retry_capture` and the mix-in rebuild refusal in #3717/#3844. The node is now a non-strict xfail naming this task, because it also passes sometimes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The refusal that stops the Retry before provider resolution is found with evidence, and called a product defect or a stale test
- [ ] #2 It is fixed and the node passes 5 of 5 alone and in its file; the xfail is gone
<!-- AC:END -->
