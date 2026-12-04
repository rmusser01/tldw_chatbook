---
id: TASK-43742
title: "Three durable-turn round-1 tests are red on dev: a db-less adapter, a recovery Retry and a failed queue acknowledgement"
status: To Do
assignee: []
created_date: '2026-11-30 22:08'
updated_date: '2026-11-30 22:08'
labels:
- follow-up
- console
- tests
priority: medium
references:
- Tests/Chat/test_console_durable_turn_fix_round1.py
- tldw_chatbook/Chat/console_prompt_mixin_service.py
- tldw_chatbook/DB/console_prompt_mixins.py
- tldw_chatbook/Chat/console_chat_controller.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while laning `Tests/Chat/test_console_durable_turn_fix_round1.py` (TASK-33621.173, round 30, 2026-11-30). Three of its tests are red on dev a1e85a8fc9, the same three in every run here, and on dc371f0842 (2026-11-21). They are now strict xfails naming this task, so the file can run in a lane. Each was traced on dev; for the first two, the tests' own commit-pinned history is below.

1. **`test_db_none_adapter_with_atomic_capability_uses_durable_path`**
   - Red since 7970fbcada (2026-11-01, literal prompt mix-ins); green at its parent 2dcf038cb8.
   - The test's adapter reports `db = None` but advertises `commit_durable_turn`. The turn is accepted on the durable path (no checkpoint row), as pinned.
   - Then `ConsolePromptMixinService.accept_attempt` raises `MixinSnapshotUnavailableError("mixin_persistence_unavailable\")` because `persistence.db` is None. That happens before provider entry, and settlement then fails with "Dispatch terminal settlement previously failed." (blocker `dispatch_settlement`), so `gateway.calls == 0`.
   - Only `ChatPersistenceService` implements `commit_durable_turn`, and it always has a db, so the adapter is test-only.
   - Decide: retire the test naming 7970fbcada (a persisted turn now needs a DB to keep its mix-in attempt record), or make the mix-in check a capability check rather than a `db` attribute check.
2. **`test_real_postcommit_seam_failure_resumes_same_owner_once[provider_entry]`**
   - Red since 7970fbcada; green at 2dcf038cb8.
   - The seam calls `before_provider_dispatch` and raises without running the stream, so the first attempt never reaches the stream's `accept_attempt`.
   - The dispatch-recovery Retry (`retry_dispatch_recovery`, route RETRY, no previous attempt id) then writes a new attempt for the same anchor. `DB/console_prompt_mixins.py::write_attempt` refuses it with `mixin_anchor_attempt_conflict`, and the Retry returns "Mix-in attempt could not be saved; response was not sent." (`gateway.calls == 0` after the Retry).
   - In the product the stream accepts the attempt before `before_provider_dispatch`. The seam's state may therefore be unreachable, which would make this a stale test. Not proven.
   - Raising from inside `before_provider_dispatch` while running the real stream was tried: the stream then handles the error itself and retires the acceptance. That is a different scenario, so the injection cannot simply be moved.
3. **`test_real_queued_ack_reentry_settles_detached_claim_and_pauses_later`**
   - Red at 2dcf038cb8 as well (2026-11-02), so older than the mix-ins; not bisected.
   - After the injected queue-acknowledgement failure, the first submit is accepted with blocker `settlement_failed`, but the queue entry is `dispatch_refused` with its reservation released. The test expected it claimed (`claimed_count == 1` fails at line ~1108).
   - Whether a durably accepted queued turn may be shown as refused is the product question.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each of the three is classified with evidence as a stale test or a product defect
- [ ] #2 Stale tests are updated with their assertions kept, or retired naming the commit that changed what they pinned; product defects are fixed with the test as the pin
- [ ] #3 The strict xfail marks naming this task are gone and the file passes whole on dev
<!-- AC:END -->
