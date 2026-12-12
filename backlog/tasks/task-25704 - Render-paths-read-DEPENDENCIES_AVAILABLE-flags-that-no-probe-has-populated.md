---
id: TASK-25704
title: Render paths read DEPENDENCIES_AVAILABLE flags that no probe has populated
status: Done
assignee: []
created_date: '2026-08-30 16:51'
labels:
  - tech-debt
  - optional-deps
  - correctness
  - critique-2026-08-30
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-24704 (Qodo #4) found the Console Inspect rail reporting 'RAG: Unavailable' on a machine where the extras ARE installed: it read DEPENDENCIES_AVAILABLE['embeddings_rag'] directly, and that entry starts False and is only ever populated by check_embeddings_rag_deps(), which nothing calls automatically. Demonstrated on the dev machine -- the registry flag read False while embeddings_rag_deps_installed() read True.

optional_deps.py already documents the shape of the fix: embeddings_rag_deps_installed() is a cheap find_spec probe with no imports and no registry mutation, explicitly safe for render paths, and lazy_embeddings_rag_available() re-probes a False flag rather than trusting it. Both exist precisely because reading the raw flag was already known to be wrong (task-657 records the same defect in EmbeddingFactory).

The Inspect rail's own reader is fixed. This task is the sweep: 14 other raw reads across 7 modules (Voice_Cloning_Window, lab_speech_status, ingest_capabilities, widget_helpers, Web_Server/serve, Embeddings_Lib, and chat_screen's remaining ones). Each needs checking against whether its key is lazily populated and whether a cheap probe exists for it -- some may be fine because their key is eagerly set.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every render-path read of a lazily-populated DEPENDENCIES_AVAILABLE key either probes or is documented as safe to read raw
- [x] #2 A feature that is installed is never reported as unavailable purely because nothing probed it
- [x] #3 Any probe added to a render path is cheap and non-mutating, or cached
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Re-survey every DEPENDENCIES_AVAILABLE read under tldw_chatbook on origin/dev (subscript and .get forms) and classify each: probes first, trusts only a True and probes otherwise, or reads a pristine False as a negative.
2. lab_speech_status: replace the refresh=False raw-registry branch with a cached find_spec snapshot so no call shape reads the unprobed flags.
3. widget_helpers: build the embeddings/audio alert missing-package lists, and check_feature_availability, from the same find_spec probes the subscriptions alert already uses; document the show_feature_alert guard as safe (only a True suppresses).
4. Add an architecture guard that fails when any module other than optional_deps references DEPENDENCIES_AVAILABLE outside an allowlist of reviewed (module, function) sites, each with its reason, and fails on stale rows.
5. Regression tests that fail on origin/dev and pass with the fix; run the touched modules' existing tests, ruff gate and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Survey on origin/dev 82280a724f (every DEPENDENCIES_AVAILABLE reference in tldw_chatbook, AST-level, outside optional_deps itself). Most of the 14 reads named in the description were already gone: Voice_Cloning_Window probes via lab_speech_status (TASK-32950), Embeddings_Lib calls lazy_embeddings_rag_available, chat_screen's Inspect rail uses embeddings_rag_deps_installed (TASK-24704). Nothing under Chat/ or Event_Handlers reads the registry. What remained:

- lab_speech_status.speech_local_dependency_availability: its refresh=False branch returned the five raw flags. Every production caller passes refresh=True, so no screen showed the wrong answer, but the default call shape did. Now refresh=False reuses the last find_spec snapshot (probing once if none); the registry import is gone.
- widget_helpers.alert_embeddings_not_available / alert_audio_not_available built their missing-package lists from raw flags (an unprobed registry named every package as missing); check_feature_availability returned the raw flag. None has a production caller today. They now use Library.ingest_capabilities._module_present / _is_installed, the find_spec probes the subscriptions alert already uses (_is_installed trusts a True and memoises its probe).
- Documented safe, left raw: widget_helpers.show_feature_alert (only a True suppresses an alert the caller already chose to show), ingest_capabilities._is_installed and serve.check_web_server_available (trust only a True, otherwise probe), doctor.check_optional_dependencies (runs initialize_dependency_checks first).

Guard: Tests/Architecture/test_dependency_registry_raw_reads.py fails when any module other than optional_deps references DEPENDENCIES_AVAILABLE from a (module, function) site not listed in REVIEWED_SITES with its reason, fails on stale rows, and has a negative control. It sees the bare name, attribute access, `from ... import DEPENDENCIES_AVAILABLE as alias` (module-level or local) and `getattr` with the literal name; names computed at run time are out of its reach, and its docstring says so. Regression tests: Tests/Utils/test_render_path_dependency_probes.py (pristine all-False registry, find_spec faked; nothing imported).

All probes added are find_spec only (no import, no registry write); the speech snapshot is cached (refresh=False reuses it), check_feature_availability's _is_installed path is memoised, and the two alerts call _module_present uncached (once per alert shown).

Verified on base 82280a724f (Windows, private-profile runner): the 5 regression tests and the guard's unreviewed-site test fail on origin/dev code (6 failed, 2 passed) and all 8 pass with the fix. Related files (stts capability state, voice cloning omnivoice, install-command clipboard, subscriptions gate, layer direction, module size ratchet, import-diet closure, ingest capabilities, optional_deps) -n 2: 416 passed, 1 failed (test_speech_rail_exposes_and_opens_voice_profiles, which passed 7 of 7 when its file was rerun alone). Tests/UI/test_settings_speech_tts_panel.py (no bootstrap_profile marker) fails here with RecoveryRequired: raw_source_selection_changed on unchanged origin/dev too: 116 failed, 16 passed on dev code, against 116 failures for the whole 10-file run with the fix. Ruff gate passes; preflight fails only the known local Canvas Mermaid check (Python 3.12.10 vs 3.12.11).

Files: tldw_chatbook/UI/Lab_Modules/lab_speech_status.py, tldw_chatbook/Utils/widget_helpers.py, Tests/Architecture/test_dependency_registry_raw_reads.py, Tests/Utils/test_render_path_dependency_probes.py.

Review round (PR #4114 local review): the guard now catches aliased imports and literal getattr, and its docstring warns that lazy_embeddings_rag_available deep-imports torch/transformers/chromadb on a False, so it is not a render-path probe. check_feature_availability's docstring now states its limit. AC#2 is met because no code in the app reports through `check_feature_availability` (zero callers, verified at head 96de3a37fd). For keys its fallback cannot resolve, it still returns the unprobed default, as on base.

Known limit, check_feature_availability (its fallback probes a module that never exists, so it cannot return True for these while the registry is unprobed): flags only an optional_deps checker defines (local_llm, tts_processing, stt_processing, ocr_processing, image_processing, svg_rendering, chinese_chunking, japanese_chunking, token_chunking); chunker (an OPTIONAL_FEATURES extra whose scikit-learn maps to scikit_learn, not sklearn); chatterbox (an extra; chatterbox-tts imports as chatterbox); pillow (imports as PIL); nemo_toolkit (imports as nemo); qwen2audio (its checker imports qwen2_audio); scikit-learn, a key check_chunker_deps writes (imports as sklearn). higgs_tts resolves through its extra's packages, not the boson_multimodal module its checker imports, so the two can disagree. The list comes from comparing every registry key, and every check_dependency(module, key) pair whose names differ, against what the fallback probes.

<!-- SECTION:NOTES:END -->
