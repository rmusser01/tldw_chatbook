---
id: TASK-47103
title: test_loose_voice_finite_operations two nodes red once its shared setup was repaired
status: Done
assignee:
  - '@claude'
created_date: '2026-12-13 23:38'
updated_date: '2026-12-14 02:30'
labels:
  - tts
  - backup-recovery
  - testing
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-47102 repaired the shared `_SETUP` in `Tests/TTS/test_loose_voice_finite_operations.py`. All 21 of its tests had failed since b5251e9a6e with `storage_scope_not_enrolled` at the first config import. In a CI-like Linux run, 19 now pass. Two reach their own assertions and fail:
- `test_installed_backend_exact_root_roundtrip[higgs]` fails with `ImportError: PyTorch is required for Higgs Audio backend`, because the CI image has no torch. It passes on macOS.
- `test_deletion_traversal_close_uncertainty_blocks_drain[retention]` calls `manager._backup_before_save` outside a voice operation. The product refuses with `tts_voice_operation_missing`, logs "Failed to create backup" and carries on, so the injected close never happens and `assert failed_fd is not None` fails.

No PR lane runs the file.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each node's cause is named (test drift or product defect)
- [x] #2 Each node is fixed or re-pinned with a negative control, with no assertion weakened (an optional-dependency node may skip with a reason when its backend is not installed)
- [x] #3 The file passes on macOS and in a CI-like Linux run, and lane entries for it are proposed
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce both nodes on macOS (run.sh) and in the CI-like Linux container; read each child's own failing line.
2. `[retention]`: trace when `invoke` stopped being a fenced voice operation (`git log` of the test and of `_create_backup`/`_backup_before_save`), list every product caller of `_backup_before_save`, and judge the swallow-and-continue against ADR-126 Task10 and TASK-32893. Test drift -> drive retention through a real public save (`update_profile` -> `save_profiles` -> `_backup_before_save`) inside the voice operation; product defect -> fix failing-first; owner call -> stop and report.
3. `[higgs]`: skip only when torch is not installed (the backend's own `import torch` gate), with a reason; it must still run on macOS where torch is present.
4. Negative controls, applied to archived copies in the container, never the worktree: a product that forgets a native-close uncertainty must turn both `[delete]` and `[retention]` red at the drain assertion; a product that never prunes must turn `[retention]` red at `failed_fd`.
5. Run the file and `Tests/Backup_Recovery/test_runtime_complete_capture.py` on macOS at -n 4 and serially in the container (also under `--storage-lease-guard --timeout=180` for the budget); ruff F, ruff_gate, preflight; propose lane lines.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Both nodes were test errors; no product code changed. The fix is in `Tests/TTS/test_loose_voice_finite_operations.py`.

**`test_deletion_traversal_close_uncertainty_blocks_drain[retention]`: test drift.**
- At b5251e9a6e the node called `HiggsVoiceProfileManager._create_backup`, which was decorated with `@voice_files.call` and so opened its own voice operation.
- 51abc0dc9a (TASK-32863) kept that method. The merge 4eb7213492 (TASK-32893 rework) folded its copy-and-prune into the undecorated `VoiceManagerBase._backup_before_save` and renamed the test's call to match. A bare call is now refused in `voice_files.copy` with `tts_voice_operation_missing` (logged at `voice_manager_base.py:169`) before any traversal. The node had never run since landing because of the broken `_SETUP` (TASK-47102), so nobody saw the rename go red.
- In the product, `_backup_before_save` has one caller, `save_profiles`, and `save_profiles` is `@voice_files.call`. Retention therefore always runs inside a voice operation.
- Fix: the node drives retention through `manager.update_profile('one', description='retention')`, which goes through `save_profiles` and then `_backup_before_save`. A comment says why. No assertion changed.

**Is "log and carry on" a product defect? No.**
- ADR-126 Task10 requires that an "uncertain native close keeps capture blocked". `_Call.close` sets `uncertain` before it re-raises. `_backup_before_save`'s swallow therefore cannot clear the flag, and the operation stays in `_raw_operations`, which blocks drain. The repaired node proves this.
- Continuing the save after a failed backup is TASK-32893's recorded decision (docstring: "an absent backup is not a reason to refuse the save the caller actually asked for"). The pre-refactor `_create_backup` already swallowed the same way at b5251e9a6e.
- No owner decision is needed.

**`test_installed_backend_exact_root_roundtrip[higgs]`: test error since landing (an unguarded optional dependency), not a product defect.**
- `HiggsAudioTTSBackend.__init__` has refused without torch since 4b593f387f (2025-07-24). The CI image has no torch.
- Fix: the `higgs` param carries `skipif(importlib.util.find_spec("torch") is None, reason="Higgs Audio backend requires torch, which is not installed")`. That is the pattern of `Tests/Performance/test_app_import_weight.py`. The `importorskip` used elsewhere in `Tests/TTS` would import torch in the parent process, and this file keeps every import in its children.
- A broken torch install still finds the spec, so the node fails rather than skips. On macOS, where torch is present, it still runs and passes (1.7 s, no skip under `-rs`).

**Evidence.** Product mutations were applied only to the archived copy in the container.
- Before the fix (macOS): `[retention]` failed at child line 64 (`assert failed_fd is not None`), after "Failed to create backup: tts_voice_operation_missing".
- After the fix (Linux, the child surfaced on purpose): "Failed to create backup: injected actual deletion traversal close uncertainty". The swallowed failure is now the injected one, inside the save, and the child ran past the drain assertion.
- Control A: `_Call.close` forgets a failed close (it discards the fd and leaves `uncertain` unset). `[delete]` and `[retention]` both go red at child line 70, `assert not pause.drain(...)`, after passing lines 66-68 (fd captured, still open, target kept).
- Control B: `BACKUP_KEEP = 100`, so nothing is pruned. `[retention]` goes red at child line 66 (`failed_fd is not None`); `[delete]` stays green.

**Runs.**
- macOS via run.sh, this file plus `Tests/Backup_Recovery/test_runtime_complete_capture.py` at -n 4: 26 passed, 0 skipped. The children import the worktree (`ACTUAL_PROJECT_ROOT` is `.worktrees/p4-bl-rtcapture/tldw_chatbook`).
- Linux container (`tldw-chatbook-dec10-ci:local`, uid 1001, no network, own ext4 volume), serial:
  - this file alone: 20 passed, 1 skipped (`[higgs]`, with the reason above);
  - both files: 25 passed, 1 skipped.
- Linux under the recovered-suites flags (`--storage-lease-guard --timeout=180`, serial), in the proposed order `test_home_citation_retirement.py`, `test_runtime_complete_capture.py`, this file, then the step's next target `Tests/Prompt_Management/test_prompt_scope_service.py`: 238 passed, 1 skipped in 87.8 s. This file took 9.4 s.
- Gates: ruff F clean, `Tests/lint/ruff_gate.py` exit 0, `./scripts/preflight.sh` passed.

**Proposed lane lines.** Not applied; no workflow edits.
- This file is on `Tests/conftest.py`'s `keep_bootstrap_profile` file-name set (line 1748), so it goes last, after every sandboxed suite: the step's rule is that a bootstrap_profile file must not precede one (TASK-32873). (An earlier version of this note placed it in the sandboxed group and said its parent imports no `tldw_chatbook`. That is wrong: the autouse `isolate_test_environment` imports `tldw_chatbook.config`, and the bootstrap teardown restores the config and clears console receipts. The review's ordering run was clean, but its control for the hazard did not reproduce, so that run is no evidence either way.)
- `.github/workflows/derived-artifacts.yml`, job `recovered-suites`, step "Run the recovered suites": as the last target, after `Tests/Agents/test_hooks_v2_execution.py::test_mcp_hook_permission_stays_current_to_other_jobs_while_it_refreshes \` and before the `--deselect` line:
  `            Tests/TTS/test_loose_voice_finite_operations.py \`
- `Tests/CI/test_ci_queue_pressure_contract.py`, `RECOVERED_SUITES_TARGETS`, as its last entry:
  `    "Tests/TTS/test_loose_voice_finite_operations.py",`
- Review round 2: `[retention]` now also asserts the save carries on (the update returns True, and the new description is read back from `voice_profiles.json` on disk, not from the manager's cache), pinning TASK-32893's decision. The review's control D (`_backup_before_save` re-raises) had left both nodes green; with the assert, `[retention]` goes red. Review round 3: the first version read the description through `load_profiles()`, the cache `update_profile` edits in place, so a save that reported success without writing (the review's control F2) stayed green; it now reads the file.
- Budget: 9.4 s serial is about 0.4 min at CI's 2.6x factor. With TASK-47102's proposed 1.1 min, the step goes from about 34.5 to about 36 of its 40-minute cap.

Files changed:
- `Tests/TTS/test_loose_voice_finite_operations.py`
- `backlog/docs/lessons-testing-evidence.md` (a bullet added to the TASK-47102 entry)
<!-- SECTION:NOTES:END -->
