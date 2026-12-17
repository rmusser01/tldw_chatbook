---
id: TASK-38593
title: Recover MCP permission publication fence after transient write failure
status: In Progress
created_date: 2026-11-02 14:28
labels:
- bug
- mcp
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The fence uncertain flag is never cleared and begin is not paired with complete or fail around the temp-file write, so one transient disk-full during a permission save permanently fails-closed passive-hook MCP grants until restart. Note this was introduced by commit e7dc47f289 which is on local dev but not yet pushed to origin/dev. See bug-sweep-2026-11-02-dev.md section 1.7.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 uncertain flag clears when a subsequent load positively re-reads the file
- [x] #2 begin is paired with complete or fail in a try finally
- [x] #3 A transient write failure no longer disables passive-hook grants for the whole session
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm the fence (`_PermissionPathFence`) is on dev now (it landed in 37273cff7b) and that the fix commit 8162e28ded is not.
2. Write regression tests on a real store file that fail on dev: a failed save must leave the fence fail-closed, a later load must recover it with a fresh token, an unreadable re-read must not, and a real `MCPHookPermission` must be refused while uncertain and usable again after revalidation.
3. Port 8162e28ded's permission_store.py change: pair `begin()` with `fail()`/`complete()` in `_save_locked` and `_backup_corrupt_file`, and clear `uncertain` in `observe()` only when no write is in flight.
4. Run the store, hook, plugin and source-lifetime test files; ruff; preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
**Awaiting the owner: broad (any completed load) vs positive-read reading.** AC#1 says "positively re-reads the file"; the code clears `uncertain` on any completed `load()`, fallbacks included (missing file and inactive store both return defaults). A corrupt-reset load does not clear it: its backup re-arms `pending`, so only a later load can. AC#1 stays unticked until the owner picks a reading. The stricter rule would need `_load_locked` to return a positive-read signal and the caller of `_load_in_owned_scope` (the Console-owned load) to adapt; the import-time code-identity captures (`_CONSOLE_OWNED_LOAD_MEMBERS`, the two `__code__` tests) do not block that edit.

History: on 2026-11-06 this was parked because the fence existed only in draft PR #3411. It reached dev in 37273cff7b; the fix commit 8162e28ded (from PR #3361's original branch) never did. This change ports 8162e28ded's `permission_store.py` intent; its `Tests/Backup_Recovery/test_activation_mcp.py` edits belong to TASK-38582 and were left out.

- Cause, two ways (both on dev 647f3e6484): (a) a save that failed with no native effect (mkstemp, ENOSPC in json.dump or at the temporary's native flush, an unserializable payload) never paired `begin()` with `complete()`/`fail()`, so `pending` stayed True; (b) a failure with a native effect called `fail()`, and `observe()` returned early while `uncertain`, so nothing ever cleared it. Either way `MCPHookPermission.refresh()` raised `hook_mcp_permission_publication_unavailable` and plugin MCP calls raised `plugin_permission_changed` until restart.
- Fix (`tldw_chatbook/MCP/permission_store.py`):
  - `_save_locked`: `try / except BaseException: fail(); complete(); raise` around everything after `permission_mutation` (AC#2; the description places it around the temp-file write). A successful save stays `pending` until the outermost raw scope's native close (`mcp_sources.complete`), as on dev; every successful save runs inside a guarded raw scope whose close calls it, bound or unbound.
  - `_backup_corrupt_file`: an exception other than the expected OSError calls `fail()` and `complete()` and re-raises. Success and the OSError (logged; anything raised inside that handler too) complete without `fail()` and keep base behaviour: `pending` holds until the native close. The `logger.warning` keeps its indentation, so the production diagnostic inventory pin does not change.
  - `observe()` still returns while `pending`; when `uncertain` it clears the flag and forces a new token. It runs only after `_load_locked` returned under the path lock, so an unreadable store (OSError) or a refused native read raises first and the fence stays closed.
- Review round 1 (local review of PR #4118 at e75c65b20f): e75c65b20f's `finally: complete()` in `_backup_corrupt_file` made every corrupt-reset load publish a token over `_fresh_payload()`, including while the backup kept failing with OSError, where base never published. That loosened the fence, so base behaviour is restored (fail-closed); no acceptance criterion requires publishing after a failed corrupt-file backup.
- Safety: no token exists between the failure and the next completed load, and the recovered token is always a new object, so a grant captured before the failure is refused by `check_memory()` and must re-run its policy check against what `load()` returns now. With the corrupt-reset behaviour restored, a recovered fence publishes only where a never-failed store would.
- Owner note:
  - (i) Corrupt-file backup: base behaviour kept on success and OSError (no token from the resetting load; none while the backup keeps failing), per review round 1. The price of that revert: two rare fail-closed corners from base come back, where `pending` sticks until restart: (a) the native close fails after a successful corrupt backup (`_retire` raises, so `mcp_sources.complete` never runs); (b) the Console-owned `_load_in_owned_scope` raises after the backup (its `except` sets `_mcp_persistence_error` but calls neither `fail()` nor `complete()`).
  - (ii) Failed saves that are enforced after recovery: after a failed revocation the "allow" still on disk is what every consumer enforces once the fence recovers, passive hooks included. The mirror: on the hand-rolled (unbound) path, a "failed" grant whose `os.replace` landed before `_fsync_parent_directory` raised is enforced after recovery, passive hooks included. Both match the file on disk, but the user saw a save error.
  - (iii) Found in review: `_mcp_persistence_error` stays set on the instance whose native publication failed, so hook grants held through that instance stay refused (tested). Plugin MCP calls do resume after the next `load()`, because `Plugins/mcp_provider.py` (`require_current`, lines 276-282) checks the fence but never reads `_mcp_persistence_error`; so do hook grants held through another store instance on the same path. That is consistent with the file on disk, but was unstated before.
- Tests:
  - `Tests/MCP/test_permission_publication_fence.py` (new, 7 tests, plain store): failed save fail-closed then recovered with a fresh token; uncertain kept while a write is in flight; unreadable re-read keeps the fence closed (a real directory in place of the file); corrupt-file reset publishes only after the backup landed; no token while the backup keeps failing (a real non-empty directory at `.bak`); a backup failing with a non-OSError (`mcp_source_participants.backup_corrupt` patched to raise `RecoveryRequired("raw_entry_identity_changed")`, the refusal `check_destination` raises before the replace, which leaves no native state behind) leaves the fence uncertain, not pending, with no token and no `_mcp_persistence_error`, and once the backup lands the next load publishes nothing and the one after it publishes; a real `MCPHookPermission` refused while uncertain, usable after revalidation, refused after a successful revocation. The write fault replaces only the store module's `json` binding.
  - `Tests/Backup_Recovery/test_mcp_source_lifetimes.py` (bound native-participant store, 3 tests): a real TypeError from an unserializable payload; ENOSPC injected at the temporary's native flush (`raw_participants.flush_file`); root cause (b), `stamp_payload` raising after `write_json` published: fence uncertain with no token, `_mcp_persistence_error` set, the next `load()` publishes a new token, a hook grant on that instance still refused.
  - The 10 new tests: with dev's `permission_store.py` 8 failed and 2 passed (the two OSError/success corrupt-file tests pin base behaviour); with e75c65b20f's 3 failed (the three corrupt-file tests) and 7 passed; with this change 10 passed. The non-OSError backup test fails on dev at `uncertain is True` (stuck pending instead) and on e75c65b20f at the "publishes nothing" step (a token over the defaults).
- Regression (Windows, private-profile runner, base 647f3e6484, `-n 2`): the new fence file, `Tests/MCP/test_permission_store.py`, `test_permission_store_read_errors.py`, `Tests/Backup_Recovery/test_mcp_source_lifetimes.py`, `Tests/Chat/test_native_v2_mcp_events.py`, `Tests/Agents/test_hooks_v2_execution.py`, `Tests/Architecture/test_module_size_ratchet.py` and `test_code_identity_ratchet.py`: 398 passed, 78 skipped, 17 failed. 15 also fail with dev's `permission_store.py` (6 chmod-000 read-error tests, which Windows does not deny, and 9 POSIX child-process lifetime tests). 2 are child-pytest 45 s timeouts under load: `test_none_native_hold_does_not_grant_history_pause_authority` passed alone; `test_installed_exact_file_binding_does_not_enroll_permission_sidecars` timed out 2 of 2 with dev's file and 2 of 2 with this change. Ratchets: 215 + 19 passed.
- Review round 2 rerun (same runner, `-n 2`): the fence file, `test_permission_store_read_errors.py`, the 3 bound tests and both ratchets: 245 passed, 6 failed (the chmod-000 tests named below).
- Verification plan (CI does not run all of the evidence; plan agreed in review round 3). Not run here: the guards below skip or fail on Windows.
  1. The final head is pushed without the `ci:full` label. Its light job runs the changed test files (the 10 new tests: the 7 in `Tests/MCP/test_permission_publication_fence.py` and the 3 bound ones in `Tests/Backup_Recovery/test_mcp_source_lifetimes.py`) and their importers.
  2. Then `ci:full` is added and one more run triggered, for the macOS guards only. `Tests/Chat/test_native_v2_mcp_events.py` calls `require_managed_runtime` in its fixtures, so it needs the Darwin managed runtime and skips everywhere else, Linux included. It runs in the full-tier "Managed plugin recovery UI" job (`plugins-recovery-ui` in `.github/workflows/derived-artifacts.yml`, macos-latest), whose junit check rejects skips. The guards: `test_passive_accepted_mcp_context_still_refuses_actual_saved_grant_revocation` (all 11 cases; `[pending]` matters most, because this change moved the first `complete()` from the native close into `_save_locked`'s `finally`), `test_actual_child_receiver_refreshes_original_passive_mcp_grant` (3 cases), `test_native_owned_result_rechecks_original_grant_after_positive_retirement`, `test_revocation_during_actual_nested_capture_discards_without_host_leak`. `ci:full` runs none of the 10 new tests and not the chmod-000 file: the label sets `full=True` and switches the light job off, and no full-tier lane names those files.
  3. **Open, for the owner (not run):** `Tests/MCP/test_permission_store_read_errors.py` runs in no CI lane (`test.yml`'s `pytest Tests --ignore=Tests/UI` runs only for PRs into main or a release). It needs a manual run on Linux as a non-root user: `pytest Tests/MCP/test_permission_store_read_errors.py Tests/MCP/test_permission_publication_fence.py Tests/Backup_Recovery/test_mcp_source_lifetimes.py -q -rs`. Settled when these 6 chmod-000 nodes are reported passed (not skipped) and the 10 new nodes pass: `test_a_read_error_does_not_resolve_from_permissive_defaults`, `test_a_read_error_leaves_the_live_file_alone`, `test_policy_survives_a_transient_read_error`, `test_display_getters_fail_closed_rather_than_permissive`, `test_named_profile_also_fails_closed_on_unreadable`, `test_builtin_gate_denies_when_the_store_is_unreadable`. A skip whose reason is "chmod 000 does not deny root" voids the run. (On Windows they fail rather than skip, because chmod 000 does not deny the read there.)
  - The 35 Windows-skipped nodes of `Tests/Agents/test_hooks_v2_execution.py` ("standalone v2 command execution refuses Windows") do not guard this change: none touches the permission store or its fence. The file's one `MCPHookPermission` test (`test_mcp_hook_permission_stays_current_to_other_jobs_while_it_refreshes`, a fake publication) runs on Windows and passed. Of the 43 nodes of `test_native_v2_mcp_events.py` that skip here, the other 27 are not named above as guards; the full-tier job runs them all anyway.
- Burn-down review r1 (2026-12-17, at 1fb4c66859): the earlier `finally: complete()` cleared `pending` when a successful save returned, so a same-thread `load()` later in the same outer raw scope published a token before the write's native close (not reachable from another thread: the path lock is held until the close). Fixed by completing only on the failure path. Red first: `test_a_successful_save_stays_pending_until_its_outer_scope_closes` (plain store) and `test_permission_save_stays_pending_until_the_outer_native_close` (bound store) failed at their `pending` assertion inside the outer scope on 1fb4c66859, then passed.
- Close path (2026-12-17): an outer raw scope whose body raised after a successful nested save skipped `mcp_sources.complete` (no positive close), so `pending` stayed set until some later successful save, as on dev. `raw.scope`'s close now calls `mcp_sources.abandon(state)` on the MCP route when `_retire` succeeded but the body raised: no caller stamps, and the begun publication gets `fail()` then `complete()`, so the fence ends with no token and the next `load()` publishes a new one. Only the permission store sets `state.permission_publication` (via `permission_mutation`), so other MCP sources and non-MCP routes are unaffected; when `_retire` fails the lingering state already refuses later scopes. Traced, not tested: owner-note corner (i)(b) should now take the same path, because `_load_in_owned_scope` runs inside `_checked_read`'s raw scope (`console_snapshot.py:349`), unless its raise leaves the raw state uncertain. Red first on 3546d2fb83: `test_a_scope_failing_after_a_successful_save_closes_the_fence_without_sticking` (plain) and `test_permission_scope_failing_after_a_bound_save_closes_the_fence` (bound) failed with `pending` still True after the scope exit, then passed.
- Linux non-root run (2026-12-17, Docker, uid 1001, TMPDIR on ext4, at 1fb4c66859): the three files, 75 passed, 0 skipped; the 6 chmod-000 nodes PASSED. With TMPDIR on the container's overlay root, 25 older lifetime tests fail with `raw_native_scope_unqualified` (environment, not this change).
- Checks: pinned ruff 0.16.6 gate passes. `scripts/preflight.sh` fails only the expected Canvas Mermaid check (Python 3.12.10 here); the diagnostic inventory verifies.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
