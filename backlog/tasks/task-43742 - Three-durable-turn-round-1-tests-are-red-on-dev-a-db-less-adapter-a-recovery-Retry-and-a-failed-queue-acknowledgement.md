---
id: TASK-43742
title: "Three durable-turn round-1 tests are red on dev: a db-less adapter, a recovery Retry and a failed queue acknowledgement"
status: Done
assignee:
- '@claude'
created_date: '2026-11-30 22:08'
updated_date: '2026-12-03 16:14'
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
- [x] #1 Each of the three is classified with evidence as a stale test or a product defect
- [x] #2 Stale tests are updated with their assertions kept, or retired naming the commit that changed what they pinned; product defects are fixed with the test as the pin
- [x] #3 The strict xfail marks naming this task are gone and the file passes whole on dev
<!-- AC:END -->

## Implementation Plan

1. Re-measure the three on dev 6b4da075a2 with `--runxfail`; trace each refusal.
2. db-less adapter: retire the test if the mix-in save genuinely needs the database's owner.
3. provider_entry seam: if the product always accepts the mix-in attempt before `before_provider_dispatch`, crash the real stream at provider entry instead, keeping every assertion.
4. Queued acknowledgement: find where the committed claim is returned; fix the product with the test as the pin.
5. Remove the three xfail marks; run the file whole.

## Implementation Notes

Re-measured on dev 6b4da075a2 with `--runxfail` (`-n 2`): all three still red, the same assertions as filed (#3971 did not change item 2: the Retry still returns "Mix-in attempt could not be saved; response was not sent.").

1. **db-less adapter: stale, retired.** Since 7970fbcada a persisted turn saves its mix-in attempt before the provider on its database's owner (`ConsolePromptMixinService._run_owned_save` -> `run_owned_db_call(persistence.db, ...)`), so a persistence with `db = None` cannot be sent. `ChatPersistenceService` is the only `commit_durable_turn` and always has a database; a capability check would need a save owner the adapter does not have. The test and its `_DbNoneAtomicWrapper` are gone; a comment where it stood names 7970fbcada. The sibling `..._without_atomic_capability_fails_closed` stays.
2. **provider_entry seam: stale, updated with its assertions kept.** Probe at the base: the durable commit writes attempt A and marks the reply in the database, but the in-memory reply has no marker until the stream's `accept_attempt` publishes it. The seam called `before_provider_dispatch` without the stream, so the Retry read no previous attempt and `write_attempt` refused it (`mixin_anchor_attempt_conflict`). In the product every `before_provider_dispatch` runs after `_stream_assistant_response`'s `accept_attempt` (agent and plain paths), and after a restart the reply's marker is read from the database (`MessageMetadata.from_json`), so that state is unreachable (wrong: TASK-49873 reached it from a queued turn whose trace record failed, fixed the missing marker and added the original seam back). The seam now runs the real stream and crashes it at provider entry (a `BaseException` raised after the real start); every assertion is unchanged and passes.
3. **Queued acknowledgement: product defect, fixed.** The settlement-failure branch for an ordinary native commit (added by 3e618d7119, 2026-10-15) published the recovery card but never fenced the committed queued claim, as the other failure branch does (`retain_durable_acceptance`). The drain then ran `return_claim_to_head`: the accepted body went back to the head of the waiting queue (`dispatch_refused`, reservation released), so resuming the queue would send it again as a new turn beside the card. ADR-079 says an accepted queued entry is never returned to pending, so this is not a product question. One line in `resume_durable_postcommit` now fences it for QUEUED origin; the test is the pin (red at the base on `claimed_count == 1`, green with the line).

The three xfail marks are gone. The file whole: 48 passed, 1 skipped (`--run-slow`) at `-n 2`; at the base 46 passed, 1 skipped, 3 xfailed.

Files: `tldw_chatbook/Chat/console_chat_controller.py`, `Tests/Chat/test_console_durable_turn_fix_round1.py`.

