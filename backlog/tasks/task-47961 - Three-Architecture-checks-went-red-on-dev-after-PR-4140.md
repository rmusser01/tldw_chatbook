---
id: TASK-47961
title: Three Architecture checks went red on dev after PR 4140
status: Done
assignee:
  - '@claude'
created_date: '2026-12-20 16:30'
labels:
  - architecture
  - ci
  - dev-red
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR 4140 (portable sync, merged as dev d926f130a7) left three Architecture checks failing on dev. The full CI tier gates on the Architecture lane, so every full-tier PR the merge queue reaches fails twice and is evicted until dev is green again.

- The Console review boundary test pins its own copy of the ChatScreen size row. PR 4140 lowered the row in the screen ratchet to the file's real size and left the copy behind.
- The Sync service's client Protocol scan cannot follow two client sites PR 4140 added in `server_sync_service.py`: the client handed to `nullcontext` in the enrollment-only path, and the client as a ternary branch in the pull path.
- The application services bundle test finds two names PR 4140 reads from the app, `collections_capture_repository` and `collections_offline_store`, that are neither a bundle field nor excluded.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The Console review boundary test pins the ChatScreen row dev's screen ratchet holds.
- [x] #2 The Sync service's client Protocol scan follows every client use in `server_sync_service.py`, with the enrollment and pull behaviour unchanged.
- [x] #3 The services bundle test accounts for both Collections capture names under the ADR-250 rule that fits them.
- [x] #4 All three checks pass on this branch, and the Sync enrollment and pull tests still pass.
- [x] #5 A regression test fails if fresh enrollment proceeds with a credential client that is not the service's client.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Re-run the 11 Architecture failures on dev d926f130a7, alone, to separate real reds from load timeouts.
2. Move the ChatScreen pin to the screen ratchet's row.
3. Rewrite the two Sync service sites in shapes the scan follows, keeping behaviour.
4. Add the two Collections names to the existing reset-and-rebuilt exclusion group.
5. Pin the enrollment account guard with a regression test (the only change left after PR 4250 landed steps 2-4 on dev).
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Outcome: the fixes landed through PR 4250; this PR adds the regression test (2026-12-20).** PR 4250 (another session's, merged as dev 99be1545f0) carried the same four fixes: the ChatScreen pin at 24,670, both Collections names in the rule-5 group, `enroll_default_home` taking the client's two methods, and the pull path's `if`. In the enrollment-only path it uses an `ExitStack` and checks the client only when a provider is present, as this PR did. The merge queue then evicted this PR for conflicts in all four files. It was rebuilt on dev 99be1545f0 and now carries only the new regression test and this task file; the old head d359aa440e is kept as `backup/devreds-pre-4250`. Dev had no test for the account guard.
- On this branch, the three Architecture files (`test_console_review_selection_controller_boundary.py`, `test_application_services_bundle.py`, `test_server_service_client_protocols.py`), `test_manual_database_notes.py` and `test_server_sync_service.py` give 215 passed. Ruff is clean.
- Negative control against dev's code: with dev's `if current is not client:` guard replaced by `if False:`, the new test fails.

**Review round 3** (Opus, on the rebuilt b3a5adac60) found nothing Important or Minor. It confirmed the test reaches dev's guard and cannot pass for the wrong reason, and that the notes match PR 4250. Its Nits are fixed:
- the test now asserts that neither client registered or bootstrapped, matching what the notes claim;
- the plan gains the regression-test step;
- the credential double is a one-line `nullcontext`.

The notes below describe the fixes as this PR first carried them.

**Triage (dev d926f130a7, 2026-12-20).** `Tests/Architecture` gave 11 failed, 1,632 passed. Five are the Lab checks PR 4301 fixes (the app string lookup census three times, layer direction, the legacy downloader root). The other six came with PR 4140. Re-run alone by node id, all six failed again:
- three are real and are fixed here;
- three are `test_persistent_diagnostic_inventory.py`'s TASK-15103 review ledger tests, which hit the 300 s pytest timeout. They are load, not code. One of them took 719 s on d926f130a7 and 515 s on the dev before PR 4140 (242c0515a8), at load averages of 65 to 95 both times. Their git history walk is pinned to a fixed planning commit. CI passed them on PR 4118's run on 25b29cdea8.

**Fixes.**
- `Tests/Architecture/test_console_review_selection_controller_boundary.py`: `LIVE_RATCHET_ROW` 24690 -> 24670, the row PR 4140 set in `test_screen_size_ratchet.py` (the file measures 24,670).
- `tldw_chatbook/Sync_Interop/server_sync_service.py`:
  - Enrollment-only path. It now uses the file's own `nullcontext(None)` pattern (as in the Notes restore pull) instead of `nullcontext(client)`. The "account changed" identity check now runs only when a client provider is present. Without one, the old check compared the client with itself and could not fail. The client's `register_sync_v2_device` and `bootstrap_sync_v2_profile` go to `enroll_default_home`, not the client, so the scan counts both uses. Both were already on `ServerSyncClient` and used directly in this file.
  - One ordering difference: both methods are now looked up before registration. The old code looked up `bootstrap_sync_v2_profile` only after registration succeeded. `TLDWAPIClient` and every test double that reaches `enroll_default_home` define both, so no real client behaves differently.
  - Pull path. `client = self._require_client() if bound_client is None else bound_client` became an `if` statement.
- `tldw_chatbook/Sync_Interop/manual_database_notes.py`: `enroll_default_home` takes the two client methods. The service is its only caller.
- `Tests/Architecture/test_application_services_bundle.py`: both names join the existing "rule 5, replaced afterwards / reset and rebuilt" group beside their sibling `collections_legacy_recovery_service`. All three are set by `_wire_collections_capture_services` and the deferred `_publish_collections_capture_parts`, and set to None by `_reset_collections_capture_services`. ADR-250 section 2 rule 5 already lists both names.
- `Tests/Sync_Interop/test_manual_database_notes.py`: a new test has the enrolled credential yield a different client. Enrollment must raise `SyncV2EnrollmentError` before either client registers or bootstraps. With the guard disabled, the test fails (`DID NOT RAISE`).

**Review round 1** (Opus, on 80232cf726) found nothing Important. It confirmed the behaviour case by case, the scan's intent, the ADR-250 grouping and the sole caller. Its Minor and all three Nits are fixed:
- the untested "account changed" guard now has the test above;
- the ordering difference is recorded above;
- the exclusion reason names the deferred publish path and ADR-250's list;
- the product comments describe the client contract instead of the test scan.

**Review round 2** (Opus, on a54257950e) found nothing Important or Minor. It confirmed the guard test exercises the guard and cannot pass for the wrong reason. Two Nits are fixed: the test asserts only on the service's own client, and the ordering note names only the doubles that reach `enroll_default_home`.

**Verification.** The three tests, both size-ratchet files, `Tests/Sync_Interop/test_server_sync_service.py`, `test_manual_database_notes.py` and `test_notes_organization_enrollment.py` give 491 passed after review round 1 (490 before the new guard test). Ruff (F and the default rules) is clean on the changed files. The negative control is dev itself: all three failed there by node id before the change.
<!-- SECTION:NOTES:END -->
