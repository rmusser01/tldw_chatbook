---
id: TASK-44464
title: Meetings and local diarization save SpeechBrain model files under the current
  working directory
status: Done
created_date: 2026-12-02 18:07
priority: medium
references:
- tldw_chatbook/Audio/diarizer_engine_speechbrain.py
- tldw_chatbook/Audio/diarizer_local.py
- tldw_chatbook/Local_Ingestion/diarization_service.py
assignee:
- '@codex'
updated_date: 2026-12-02 20:07
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding SX-03 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

Run the same SpeechBrain diarization setup from two different working folders, or from a folder in which the user cannot create a model-cache directory. The same model is looked up or deposited beneath each launch folder. Repeated launches leave distinct model cache directories in user projects. A read-only launch folder can prevent initialization even when the user’s own model data directory is writable.

Reached through Meetings constructs LocalDiarizer, which spawns its worker without a cwd override. diarizer_worker dispatches the SpeechBrain engine by name and load calls _load_encoder. Ingest’s DiarizationService separately uses the same relative pretrained_models convention.. Affected code is _load_encoder (Audio/diarizer_engine_speechbrain.py:53) and DiarizationService embedding initialization (Local_Ingestion/diarization_service.py:587).

Evidence (measured). systems-speechbrain.py called the pinned _load_encoder twice in fresh ordinary launch directories with the same model and configuration. The native loader boundary recorded folder-one/pretrained_models/spkrec-ecapa-voxceleb and folder-two/pretrained_models/spkrec-ecapa-voxceleb, then successfully wrote a disposable marker to each location. No model was downloaded. Local ingest has the same relative path by inspection. The sibling ONNX backend already roots its models under get_user_data_dir().

Smallest improvement. Derive a stable absolute SpeechBrain model cache from the selected profile’s configured data/cache location and reuse it for Meetings and local ingest.

Related work. Searched diarizer_engine_speechbrain, spkrec-ecapa-voxceleb, pretrained_models, cache path, working directory and repeated model downloads in active/Done/archived tasks. Done TASK-31827 separated the diarizer backends and documented coarse-label fallback. Its criteria do not cover SpeechBrain cache placement.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Starting diarization from two unrelated working directories passes the same absolute per-profile cache path to the SpeechBrain loader.
- [x] #2 A read-only application launch directory still supports model initialization when the configured model cache is writable.
- [x] #3 Both Meetings and local media ingestion honor the same model cache policy without creating pretrained_models in a user project.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/040-profile-owned-state-and-shared-asset-paths.md
Reason: Apply the existing distinction between an active-user loader workspace and shared model artifacts. Keep the native download cache and its policy intact.
1. Reproduce both loaders across unrelated working directories with a private read-only launch fixture.
2. Resolve their per-model SpeechBrain workspace under the selected active-user data root at the load boundary.
3. Verify distinct profile selection, safe model paths and no project writes; document the location.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Meetings and ingest now pass the same absolute, per-model SpeechBrain link workspace under the active user data root. The native shared Hugging Face cache remains configured by SpeechBrain, in line with ADR-040. Verified two read-only launch directories, a profile change and distinct model IDs at the native loader boundary without downloading weights. 60 audio tests and 12 local ingestion tests passed; five real-inference cases skipped for missing optional dependencies. Full diagnostic inventory matches the committed artifact.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
