---
id: TASK-47103
title: test_loose_voice_finite_operations two nodes red once its shared setup was repaired
status: To Do
assignee: []
created_date: '2026-12-13 23:38'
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
