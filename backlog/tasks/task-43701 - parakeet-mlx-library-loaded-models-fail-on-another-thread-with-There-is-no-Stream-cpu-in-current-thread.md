---
id: TASK-43701
title: >-
  parakeet-mlx: library-loaded models fail on another thread with 'There is no
  Stream(cpu, 1) in current thread'
status: To Do
assignee: []
created_date: '2026-11-30 13:24'
labels:
  - stt
  - dictation
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found during TASK-33621.110.1 review (2026-11-29), and present on dev. parakeet-mlx 0.5.2's `from_pretrained` returns a model whose weights and dtype cast are still lazy, and MLX 0.32 keeps streams per thread. A model loaded on one thread and first used on another fails with "There is no Stream(cpu, N) in current thread" (reproduced standalone: load and cast on thread A, use on thread B raises; `mx.eval` on A fixes it). Console loads on its warm-up daemon and transcribes on the DictationProcessor thread, so a library-loaded model can fail its first real segment. Dev materializes at none of its three load sites (`transcription_service.py` ~2739/3882/4134).

TASK-33621.110.1 routes all three sites through one loader and materializes both the managed load and the library load on the loading thread (`mx.eval(loaded.parameters())`), with `test_a_library_loaded_model_transcribes_on_another_thread` (real MLX, skipped without it, red without the eval). What remains here is to confirm the fix in the real app on every surface, measure its cost, and check the other MLX provider.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A library-loaded model, including mlx-community/parakeet-tdt_ctc-110m, transcribes on a thread other than its loader in Console dictation with warm-up, in Meetings, and in the Dictation window
- [ ] #2 A real-MLX cross-thread test, skipped without MLX, fails without the fix and passes with it
- [ ] #3 Load time and peak memory with and without materializing are recorded for parakeet-tdt-0.6b-v2
- [ ] #4 Lightning Whisper MLX is checked for the same cross-thread failure, and fixed or recorded as unaffected
<!-- AC:END -->
