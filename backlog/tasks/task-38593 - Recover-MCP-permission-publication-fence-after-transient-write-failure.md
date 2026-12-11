---
id: TASK-38593
title: Recover MCP permission publication fence after transient write failure
status: Done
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
- [x] #1 uncertain flag clears when a subsequent load positively re-reads the file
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
History: on 2026-11-06 this was parked because the fence existed only in draft PR #3411. It reached dev in 37273cff7b; the fix commit 8162e28ded (from PR #3361's original branch) never did. This change ports 8162e28ded's `permission_store.py` part; its `Tests/Backup_Recovery/test_activation_mcp.py` edits belong to TASK-38582 and were left out.

- Cause, two ways (both on dev 647f3e6484): (a) a save that failed with no native effect (mkstemp, ENOSPC in json.dump, an unserializable payload) never paired `begin()` with `complete()`/`fail()`, so `pending` stayed True; (b) a failure with a native effect called `fail()`, and `observe()` returned early while `uncertain`, so nothing ever cleared it. Either way `MCPHookPermission.refresh()` raised `hook_mcp_permission_publication_unavailable` and plugin MCP calls raised `plugin_permission_changed` until restart.
- Fix (`tldw_chatbook/MCP/permission_store.py`): `_save_locked` wraps everything after `permission_mutation` in `try / except BaseException: fail(); raise / finally: complete()`. `_backup_corrupt_file` adds the same `except BaseException` and `finally` to its existing `try` (flat, unlike 8162e28ded's nested version, so its `logger.warning` keeps its indentation and the production diagnostic inventory pin does not change; a failing `logger.warning` would now complete without `fail()`, which is right there because the OSError branch means the backup did not happen). The corrupt-backup pairing has no dedicated test: its non-OSError failure needs an uncertain native replace. `observe()` still returns while `pending`; when `uncertain` it clears the flag and forces a new token. `observe()` runs only after `_load_locked` returned under the path lock, so an unreadable store (OSError) or a refused native read raises first and the fence stays closed.
- Safety: no token exists between the failure and the next completed load, and the recovered token is always a new object, so a grant captured before the failure is refused by `check_memory()` and must re-run its policy check against what `load()` returns now. A completed load also covers the store's documented fallbacks (missing file, corrupt file reset, inactive store returns defaults); those are the same results the fence already publishes tokens for in normal operation, so recovery grants nothing a never-failed store would not. The per-instance `_mcp_persistence_error` flag stays sticky for real native publication uncertainty; hook grants on that instance stay refused, as before.
- Success path: `complete()` now also runs at the end of `_save_locked`, before the raw scope's native close calls it again (idempotent). The raw scope holds the same path lock until it exits, so no other thread can observe the earlier clear.
- Tests: `Tests/MCP/test_permission_publication_fence.py` (new, 4 tests: failed save fail-closed then recovered with a fresh token; uncertain kept while a write is in flight; unreadable re-read keeps the fence closed, using a real directory in place of the file; a real `MCPHookPermission` refused while uncertain, usable after revalidation, refused after a successful revocation) and `Tests/Backup_Recovery/test_mcp_source_lifetimes.py::test_permission_failed_save_leaves_publication_fence_recoverable` (bound source fixture, real TypeError from an unserializable payload). On dev's `permission_store.py`: 5 failed; with the fix: 5 passed.
- Regression (Windows, private-profile runner, base 647f3e6484): `Tests/MCP/test_permission_store.py`, `test_permission_store_read_errors.py`, the new file, `Tests/Backup_Recovery/test_mcp_source_lifetimes.py`, `Tests/Chat/test_native_v2_mcp_events.py`, `Tests/Agents/test_hooks_v2_execution.py`: 162 passed, 78 skipped, 15 failed; the same 15 fail with dev's `permission_store.py` (6 chmod-000 read-error tests, which Windows does not deny, and 9 POSIX child-process lifetime tests). `Tests/Plugins/test_mcp_initialization.py`, `Tests/MCP/test_control_plane_permissions.py`, `test_permission_resolution.py`: 136 passed, 19 skipped. `test_native_v2_mcp_events.py`'s revocation cases (including `pending`) skip here ("native platform required"); Linux CI runs them.
- Checks: pinned ruff 0.16.6 gate passes; `Tests/Architecture/test_module_size_ratchet.py` and `test_code_identity_ratchet.py` pass (234); `scripts/preflight.sh` failed only the expected Canvas Mermaid check (Python 3.12.10 here) and the diagnostic inventory, which the flat `_backup_corrupt_file` then cleared (`check_persistent_diagnostic_inventory.py`: verified). After that change the new tests, `test_permission_store.py` and `test_hooks_v2_execution.py` pass again (113 passed, 35 skipped).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
