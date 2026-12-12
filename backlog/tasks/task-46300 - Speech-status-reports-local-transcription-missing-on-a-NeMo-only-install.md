---
id: TASK-46300
title: Speech status reports local transcription missing on a NeMo-only install
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - optional-deps
  - speech
  - stt
  - bug
  - follow-up
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On a machine where NeMo is the only local transcription backend, Lab > Speech shows `Local transcription: missing - pip install "tldw_chatbook[transcription_faster_whisper]"` and leaves it out of the rail's "Local N/M" count, so the user is told to install a backend they do not need. Both probes look for a module named `nemo_toolkit`. That is the PyPI distribution name; the package imports as `nemo` (`Local_Ingestion/transcription_service.py:225` imports `nemo.collections.asr`).

Checked on origin/dev 87e7233194:
- `UI/Lab_Modules/lab_speech_status.py:72` passes `"nemo_toolkit"` to `_speech_dependency_installed` (line 93, a `find_spec` presence check), which never finds it. The STTS screen calls this with `refresh=True` for its rail summary and inspector lines.
- `Utils/optional_deps.py:1280` (`check_stt_deps`) calls `check_dependency("nemo_toolkit")`, which runs `__import__("nemo_toolkit")` (line 630) and fails, so `stt_processing` is False and NeMo is never listed among the STT backends. The registry key is `nemo_toolkit` (line 80).
- PR #4114 (TASK-25704) keeps the same probe name; it changes how the speech snapshot is cached, not what it probes.

Not run with NeMo installed (no environment here has it); the import name comes from the code that uses the package.

Source: local review of PR #4114 (TASK-25704), 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With a module named `nemo` importable and no other local STT backend, the Speech status reports Local transcription as ready
- [ ] #2 `check_stt_deps` reports STT available, with NVIDIA NeMo among its backends, when only `nemo` imports
- [ ] #3 The Speech status still answers without importing NeMo
- [ ] #4 A test with a stand-in `nemo` package fails on dev and passes with the fix
<!-- AC:END -->
