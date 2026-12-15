---
id: TASK-47518
title: App voice-bundle service raises AttributeError when binding its configured source
status: To Do
assignee: []
created_date: '2026-12-15 05:10'
labels:
  - tts
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found during TASK-47503. In the shipped app, the first `TldwCli._ensure_tts_voice_bundle_service()` raises `AttributeError: module 'tldw_chatbook.app' has no attribute 'TTSVoiceBundlePortabilityService'` whenever the app's TTS repository is on its configured path, which is every normal profile.

The chain: `_ensure_tts_voice_bundle_service` assigns `self._tts_voice_bundle_service`, then calls `profile_source.bind_app_bundle_service(self)`, which builds a `_ConfiguredBundleSource` and calls its `check`. `check` compares `self.app_module.TTSVoiceBundlePortabilityService` with the service class. Since a2c09daa81 (TASK-21108, 2026-08-23) `app.py` imports that class only inside `_ensure_tts_voice_bundle_service` (the module-level name is `TYPE_CHECKING`-only), and the module's `__getattr__` raises for it. `_ConfiguredBundleSource` came with b5251e9a6e (2026-09-16), so the binding has raised since it landed.

Effect, read from the code: `STTS_Window._load_voice_bundle_service` catches the error and reports portability as unavailable on first use. Because the service was assigned before the binding raised, a later call returns that service with `_configured_source = None`, so the bundle's configured-source drift refusals never arm in the shipped app.

Evidence (TASK-47503, macOS, base ad05860944): a private child that builds the app on its configured TTS store (`Tests/TTS/test_profile_repository_maintenance._configured_test_app`) gets the AttributeError from `profile_source.py` `_ConfiguredBundleSource.check` via `bind_app_bundle_service`. The nine `Tests/TTS/test_voice_bundle_maintenance.py` nodes that need the binding (`test_actual_app_bundle_rejects_configured_source_drift[profile|callback]` and seven `test_exact_app_source_relationship_and_cleanup` modes) are strict-xfailed on exactly that error. With the two lines that compare `self.app_module.TTSVoiceBundlePortabilityService` removed as a temporary edit, all nine pass (12 of 12 with the three ordinary nodes). With that edit plus a `check` that accepts everything, the eight drift nodes fail and `normal` passes. The edit was not committed: what the binding should compare is an owner call.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The app's first voice-bundle service build on its configured store binds a `_ConfiguredBundleSource` without raising
- [ ] #2 The nine strict-xfailed nodes in `Tests/TTS/test_voice_bundle_maintenance.py` pass with their `_BUNDLE_BINDING_DEFECT` marks removed, and each drift mode fails when the bundle source check is disabled
<!-- AC:END -->
