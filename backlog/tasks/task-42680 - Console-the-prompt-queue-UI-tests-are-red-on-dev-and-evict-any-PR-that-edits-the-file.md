---
id: TASK-42680
title: >-
  Console: the prompt-queue UI tests are red on dev and evict any PR that edits
  the file
status: Done
assignee:
  - '@claude'
created_date: '2026-11-28 09:00'
updated_date: '2026-11-29 05:41'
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

**Test changes.** All in `Tests/UI/test_console_prompt_queue.py`; no product code changed.
- Readiness waits in the three affected tests.
- A test-local `QueueEditCaptureRefused` sentinel. It converts only the exact `RuntimeError` message, by exact type. `RecoveryRequired` subclasses `RuntimeError`, so `raises=RuntimeError` would also have hidden a readiness regression.
- `xfail(strict=True, raises=QueueEditCaptureRefused)` on the dirty test and on the `edit` param, with TASK-42950 in the reason.

**Mutations.** Each was restored with Edit, and `git diff -- tldw_chatbook/` was empty afterwards.
- `_frozen_rag_source_types` ignores `rag_defaults`: `freezes[busy|race]` go red on the freeze assertion.
- Both owner checks on the dispatch path removed (`synchronous_capture`, and `queue_prompt`'s `configuration.session_id`): `wrong_owner[busy|race]` go red.
- `edit_queued_prompt` owner check removed: `wrong_owner[edit]` goes red.
- `has_unsaved_edit` returns False: the xfailed dirty test FAILS outright on the veto assertion rather than xfailing.
- `capture_authority`'s managed-runtime refusal lifted: both xfails XPASS(strict), so both fail.
- The mounted capture check alone (`capture_mounted_configuration_owned`) was also mutated: nothing went red, because other layers still reject the wrong owner. That is why the dispatch mutation removes both checks.

**Verification.**
- Whole file, 3 runs in a row: 70 passed, 2 skipped each time, 0 failed.
- The two skips are the strict xfails. `private_profile_test` maps a child's xfail (`<skipped>` in its JUnit report) to `pytest.skip` in the parent.
- Importers (`test_console_dispatch_recovery_repeated_actions`, `test_console_async_mcp_snapshot`, `test_console_projection_render_idempotence`) and imported test modules (`test_console_turn_execution_context`, `test_console_turn_preparation`, `test_console_dictation`, `test_console_mcp_approval`): four of the seven files are green: dispatch-recovery 19 passed, projection 35 passed, turn-preparation 129 passed, mcp-approval 124 passed. The other three have reds: async-MCP-snapshot 32 failed, turn-execution-context 17 failed, dictation 13 failed. Each of those failing ids was re-run alone on dev c1eb4691ab and the same set failed, with 0 differences. They are dev's own reds (for example `_compose_local_provider_async` and 'Console preparation source unavailable', TASK-41958; `raw_source_selection_changed`), not this change's.
- Ruff: no new findings. The one ASYNC109 and one format hunk in this file are on dev as well.

**Lessons (task notes only).**
- Under `private_profile_test`, a strict xfail shows up in the parent as SKIPPED with the xfail reason. Strictness still holds, because the child's XPASS(strict) fails the parent.
- Do not use `raises=RuntimeError` for a Console capture refusal: `RecoveryRequired` is a `RuntimeError`.
- A test that fakes a busy Console straight after mount is racing the startup skill-trust publication.
<!-- SECTION:NOTES:END -->
