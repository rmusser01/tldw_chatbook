---
id: TASK-47103
title: test_loose_voice_finite_operations two nodes red once its shared setup was repaired
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-13 23:38'
updated_date: '2026-12-14 02:20'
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
- [ ] #1 Each node's cause is named (test drift or product defect)
- [ ] #2 Each node is fixed or re-pinned with a negative control, with no assertion weakened (an optional-dependency node may skip with a reason when its backend is not installed)
- [ ] #3 The file passes on macOS and in a CI-like Linux run, and lane entries for it are proposed
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce both nodes on macOS (run.sh) and in the CI-like Linux container; read each child's own failing line.
2. `[retention]`: trace when `invoke` stopped being a fenced voice operation (`git log` of the test and of `_create_backup`/`_backup_before_save`), list every product caller of `_backup_before_save`, and judge the swallow-and-continue against ADR-126 Task10 and TASK-32893. Test drift -> drive retention through a real public save (`update_profile` -> `save_profiles` -> `_backup_before_save`) inside the voice operation; product defect -> fix failing-first; owner call -> stop and report.
3. `[higgs]`: skip only when torch is not installed (the backend's own `import torch` gate), with a reason; it must still run on macOS where torch is present.
4. Negative controls, applied to archived copies in the container, never the worktree: a product that forgets a native-close uncertainty must turn both `[delete]` and `[retention]` red at the drain assertion; a product that never prunes must turn `[retention]` red at `failed_fd`.
5. Run the file and `Tests/Backup_Recovery/test_runtime_complete_capture.py` on macOS at -n 4 and serially in the container (also under `--storage-lease-guard --timeout=180` for the budget); ruff F, ruff_gate, preflight; propose lane lines.
<!-- SECTION:PLAN:END -->
