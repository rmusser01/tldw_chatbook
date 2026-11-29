---
id: TASK-42680
title: >-
  Console: the prompt-queue UI tests are red on dev and evict any PR that edits
  the file
status: Done
assignee:
  - '@claude'
created_date: '2026-11-28 09:00'
updated_date: '2026-11-29 08:05'
labels:
  - console
  - tests
  - ci
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_console_prompt_queue.py` has tests that fail on dev. The light CI tier runs every test file a PR changes, so any PR that edits this file inherits those failures, and the merge queue evicts it.

PR #3769 (TASK-33621.30) edited one docstring in the file and was evicted after its required check failed twice (run 46042456647, attempts 2 and 3, job "Dev smoke and affected contracts"). The docstring edit was reverted from that PR rather than inheriting the reds.

Failing in CI:
- `test_dirty_queue_edit_vetoes_navigation_and_preserves_text`
- `test_wired_queue_admission_freezes_view_source_filter[busy|edit|race]`
- `test_wired_queue_rejects_wrong_owner_before_draft_or_queue_mutation[busy]`

Locally on 2026-11-24, the whole file showed 8 failed / 64 passed on dev 75bac413f5.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each failing test's cause is identified as a test defect or a product defect, with evidence
- [x] #2 Test defects are fixed so the file passes whole on dev
- [x] #3 Product defects are fixed or filed with their own task
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce on current dev: whole file, then each failing id alone x3, to separate deterministic reds from flakes.
2. Read CI job logs of run 46042456647 (Dev smoke and affected contracts) and compare failure messages with local ones.
3. For each failing test: read the test and the code it drives, find the commit that turned it red (git log -S / bisect), classify as test defect or product defect with evidence.
4. Fix test defects in the test (no assertion weakening); prove each fix with a mutation of the guarded product line, restored byte-exact.
5. Product defects: fix test-first if small and in scope; otherwise file a task with evidence and mark that test xfail(strict=True) naming the task.
6. Whole file x3 with zero failures; run the importing/imported test files by id against dev.
7. preflight.sh, tick ACs, Implementation Notes, Done; resync with NO_PUSH.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Two causes behind the seven red ids. Five ids were test defects and are fixed. Two ids are one product defect: it is filed as TASK-42950, and both ids are now strict xfails.

**Reproduction (dev c1eb4691ab).**
- Whole file: 5 failed / 67 passed.
- Each id alone, 3 runs each:
  - `dirty_queue_edit` failed 3 of 3.
  - `freezes[edit]` failed 3 of 3.
  - `freezes[busy]`, `freezes[race]`, `wrong_owner[busy]`, `wrong_owner[race]` and `wrong_owner[edit]` each failed 1-2 times in 3.
- CI attempt 3 of run 46042456647 ("Dev smoke and affected contracts") showed 5 failed / 67 passed, with the same three messages as local runs. Which ids are red changes from run to run, so the task's list is the union of the attempts.

**Cause A: test defect (5 ids).** Ids: `test_wired_queue_admission_freezes_view_source_filter[busy|race]` and `test_wired_queue_rejects_wrong_owner_before_draft_or_queue_mutation[busy|race|edit]`.
- These tests act right after mount and fake a busy Console. Since #3480 (e10ce63fe8, carrying 11d71e5db5), a capture refuses a skill trust slot that has not been published, or that changes mid-capture.
- The refusals seen were:
  - `RecoveryRequired: console_capture_source_not_ready` (`_ready_attribute`)
  - "Original queued trust publication is unavailable; send again." (`seal_pending_queue_capture`)
- The mounted Console publishes that slot during its startup skill discovery, so these tests race it.
- In the app, a Console is only busy after a send. That send already published the trust slot through `publish_cold_skill_trust` (TASK-41507), so the faked state is one the product never reaches.
- Bisect: all six wired params pass 3 of 3 at 7775edb567, the first parent of #3480, and fail 3 of 3 at e10ce63fe8.
- Fix: wait for `_wait_for_production_console_ready` after mount. This file's sibling mounted tests already do this (547310c50b).

**Cause B: product defect (2 ids), TASK-42950.** Ids: `test_dirty_queue_edit_vetoes_navigation_and_preserves_text` and `freezes[edit]`.
- Saving a queue-manager edit runs a synchronous capture: `edit_waiting` → `_capture_user_configuration` → `capture_authority`.
- Since 11d71e5db5, `capture_authority` raises "Console preparation source unavailable; Send again." whenever the app has a managed runtime. `TldwCli` always has one.
- A probe ran the full production `TldwCli` with keep-alive on. Save showed an error toast, closed the manager, lost the typed edit and left the entry unchanged.
- In the dirty test this failure was masked until now. At e10ce63fe8 the test first failed earlier, because Manage was pressed before the Console was ready.
- The fix needs edit Save to capture asynchronously under the queue seal (the ADR-356 capture machinery), so it is filed rather than fixed here.

**A sixth flaky id found after rebasing onto dev 6e69d986b7.** `test_navigation_confirmation_is_pure_and_preserves_manager_edit` failed once in a whole-file run, and 2 of 5 alone at load about 8. It failed with the Chat screen still on top after Manage was pressed, the symptom 547310c50b documented and the dirty test also hit at #3480. The cause, measured in review (19 of 24 failures): during startup, a pending control-bar replay coalesces `_sync_native_console_chat_ui()` into a "sync requested" flag, so the queue shelf is not painted yet, Manage has an empty region, and `pilot.click` returns False. Neither this branch nor dev's 15 new commits touched it or anything it calls, so it is a pre-existing load-dependent flake, and a test defect. Fixed with the same readiness wait before Manage: 6 of 6 alone at the same load.

**Test changes.** All in `Tests/UI/test_console_prompt_queue.py`; no product code changed.
- Readiness waits in the three affected tests.
- A test-local `QueueEditCaptureRefused` sentinel. It converts only the exact `RuntimeError` message, by exact type. `RecoveryRequired` subclasses `RuntimeError`, so `raises=RuntimeError` would also have hidden a readiness regression.
- Review round: the sentinel converts only once armed, at the edit save. The dirty test arms it just before the Save click; `freezes[edit]` arms it for the single `edit_waiting` call. As the outer context manager of `run_test`, it sees both a refusal raised in the test body and an app refusal that `run_test` re-raises on exit. `arm(app)` declines to arm while the app already holds an error, so an app error recorded before arming still fails outright. The dirty test drains the app's queued messages (`await pilot.pause()`) just before arming, so the messages the pre-save steps posted (the edit's `TextArea.Changed`) run and record their error first. Residual: app work that only starts after arming, such as the modal's 0.2 s `_poll_snapshot` interval, can still have the refusal converted. A new unit test, `test_queue_edit_refusal_sentinel_converts_only_the_armed_exact_refusal`, pins the contract: unarmed does not convert, armed converts only the exact message by exact type (not a `RecoveryRequired`, not another message), and it does not arm over a pending app error.
- `xfail(strict=True, raises=QueueEditCaptureRefused)` on the dirty test and on the `edit` param, with TASK-42950 in the reason.

**Mutations.** Each was restored with Edit, and `git diff -- tldw_chatbook/` was empty afterwards.
- `_frozen_rag_source_types` ignores `rag_defaults`: `freezes[busy|race]` go red on the freeze assertion.
- Both owner checks on the dispatch path removed (`synchronous_capture`, and `queue_prompt`'s `configuration.session_id`): `wrong_owner[busy|race]` go red.
- `edit_queued_prompt` owner check removed: `wrong_owner[edit]` goes red.
- `has_unsaved_edit` returns False: the xfailed dirty test FAILS outright on the veto assertion rather than xfailing.
- Review M6, `has_unsaved_edit` raises the exact refusal: the dirty test now FAILS outright, at the pre-Save veto check. Before the review round, the whole-test sentinel turned this into an xfail.
- The modal's Edit handler (`_begin_edit`, which runs in the app) raises the exact refusal at its start (M6b) or its end (M6c): the dirty test FAILS outright. The app refusal is re-raised unconverted by `run_test`.
- The sentinel's `self._armed` clause replaced by `True`: the sentinel unit test fails.
- `ChatScreen.confirm_navigation` pops the top screen: the navigation test goes red on its post-confirm assertion (the manager must still be open).
- `capture_authority`'s managed-runtime refusal lifted (review M1): both xfails XPASS(strict), so both fail. This was re-run after the review round, with the same result.
- The mounted capture check alone (`capture_mounted_configuration_owned`) was also mutated: nothing went red, because other layers still reject the wrong owner. That is why the dispatch mutation removes both checks.

**Verification.**
- Whole file, 3 runs in a row: 70 passed, 2 skipped each time, 0 failed.
- After the review round, which added one unit test: 2 more whole-file runs, 71 passed, 2 skipped each time, 0 failed. `scripts/check_backlog_task_ids.py` is clean. After rebasing onto dev 6e69d986b7, with the navigation fix: 2 whole-file runs, 71 passed, 2 skipped each time, 0 failed (load 8-9).
- The two skips are the strict xfails. `private_profile_test` maps a child's xfail (`<skipped>` in its JUnit report) to `pytest.skip` in the parent.
- Importers (`test_console_dispatch_recovery_repeated_actions`, `test_console_async_mcp_snapshot`, `test_console_projection_render_idempotence`) and imported test modules (`test_console_turn_execution_context`, `test_console_turn_preparation`, `test_console_dictation`, `test_console_mcp_approval`): four of the seven files are green: dispatch-recovery 19 passed, projection 35 passed, turn-preparation 129 passed, mcp-approval 124 passed. The other three have reds: async-MCP-snapshot 32 failed, turn-execution-context 17 failed, dictation 13 failed. Each of those failing ids was re-run alone on dev c1eb4691ab and the same set failed, with 0 differences. They are dev's own reds (for example `_compose_local_provider_async` and 'Console preparation source unavailable', TASK-41958; `raw_source_selection_changed`), not this change's.
- Ruff: no new findings. The one ASYNC109 and one format hunk in this file are on dev as well.

**Second review round.**
- The sentinel's `arm` reads `app._exception` directly, so a Textual rename raises instead of silently arming. The unit test pins the attribute on a real `textual.app.App()` (it exists and is `None` before running) and checks that an object without it raises.
- The comments at both readiness waits now name the cause above. All three Manage clicks in the file assert that the click landed, so a miss fails at the click. The third is in the region-app recovery test, whose actions assertion already requires both clicks to land.
- `freezes[edit]` has no pending-message window: its sentinel wraps one synchronous call and not `run_test`'s exit.
- Mutation (d), a modal `TextArea.Changed` handler raising the exact refusal for the typed edit: the dirty test FAILS outright, 3 of 3. Without the drain before arming, the reviewer saw it xfail.
- Mutation (b), `capture_authority`'s refusal lifted: both xfails XPASS(strict) and fail.
- After this round: 2 whole-file runs, 71 passed, 2 skipped each time, 0 failed (load about 5).

**Follow-up filed.** TASK-43020 (medium): `_preparation_refusal_detail` has copy only for `console_snapshot_owner_changed`, so any other `RecoveryRequired` reason reaches the composer warning as its raw code. No existing task covered it; TASK-41507 and TASK-41903 fixed specific senders, not the copy.

**Lessons (task notes only).**
- Under `private_profile_test`, a strict xfail shows up in the parent as SKIPPED with the xfail reason. Strictness still holds, because the child's XPASS(strict) fails the parent.
- Do not use `raises=RuntimeError` for a Console capture refusal: `RecoveryRequired` is a `RuntimeError`. Scope an xfail sentinel to the step that is expected to fail, not the whole test: a whole-test sentinel turned an injected refusal in the veto steps into an xfail.
- A test that fakes a busy Console straight after mount is racing the startup skill-trust publication.
<!-- SECTION:NOTES:END -->
