---
id: TASK-43748
title: "Console send-draft snapshot tests wait a fixed moment for a send the Console now holds for review"
status: To Do
assignee: []
created_date: '2026-11-30 23:53'
updated_date: '2026-11-30 23:53'
labels:
- follow-up
- tests
- console
- flaky
priority: medium
references:
- Tests/UI/test_console_send_draft_snapshot.py
- Tests/Chat/test_console_default_send_capture.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 30 (TASK-42656). On dev a1e85a8fc9, under the scratch-profile wrapper at `-n 2`, `Tests/UI/test_console_send_draft_snapshot.py` had 15, 17, 20 and 21 of its 34 tests red in four runs.

**Red in every run (12, strict xfails naming this task):** `test_console_custody_snapshots_draft_before_late_keystrokes`, `test_mouse_send_completion_preserves_text_typed_after_acceptance`, `test_console_pre_durable_failure_keeps_newer_typing_and_recovery`, `test_console_blocked_send_retains_exact_recovery_after_runtime_custody`, `test_console_double_enter_sends_once_and_loses_nothing`, `test_console_fresh_profile_first_send_resolves_real_session_not_sentinel`, `test_console_same_session_send_waits_for_pending_enter_token`, `test_console_hidden_send_keeps_draft_and_unblocks_next_send`, `test_console_mouse_send_cannot_claim_another_sessions_pending_enter`, `test_console_enter_schedules_visible_send_without_a_watchdog`, `test_console_submit_exception_retains_exact_recovery_and_keeps_app_alive`, `test_console_deleted_owner_refuses_and_keeps_captured_inputs`.

**Red in some runs (9, non-strict xfails):** `test_refusal_recovery_restore_never_overwrites_another_visible_owner`, `test_custody_refusal_recovery_respects_durable_acceptance_and_undo[*]` (4) and `test_setup_refusal_after_custody_preserves_exact_recovery[*]` (4).

**What the logs show:**
- Most reds are a short wait that ends before the patched `submit_draft` is entered (`assert entered.is_set()` after 20 x 0.01 s, then `assert False`).
- The send-stage diagnostics of a run show `phase=ui_dispatch status=awaiting_review` (10) and `status=refused` (9). The Console now holds the send for a review, or refuses it, before the submit these tests patch.
- Two other signatures: `test_console_deleted_owner_refuses_and_keeps_captured_inputs` gets the notice "coroutine raised StopIteration" instead of "Console session is closed." (a patched sync callback now awaited), and `test_console_submit_exception_retains_exact_recovery_and_keeps_app_alive` keeps 'precious draft'.
- TASK-41958 traced at least six of these to "Console preparation source unavailable; Send again." (11d71e5db5, #3480).

**Tried, not enough:** adding `_wait_for_production_console_ready` after mount made it worse (24 of 34 red), because this harness's host is not the production app screen.

**Also here:** `Tests/Chat/test_console_default_send_capture.py::test_default_config_second_chat_reaches_provider_while_first_reply_runs[writable]`, red in all four runs (strict xfail) with three different messages:
- `OriginalSourceChanged: original agent storage source changed`;
- the private child's `assert 1 == 0`, with no provider call recorded (`'calls': []`);
- once, "Add chunking configuration support (v1 → v2)".

**Verdict so far:** stale tests (they patch a submit the send no longer reaches promptly), except the deleted-owner notice, which may be a product defect (an unawaited coroutine's `StopIteration` reaches the user as a notice). Not proven node by node.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each red node has a verdict with evidence
- [ ] #2 Stale tests wait for the send the way the product now does it (review, readiness) with their assertions kept; product defects are fixed or filed
- [ ] #3 The xfail marks naming this task are gone and the files pass 3 of 3 under load
<!-- AC:END -->
