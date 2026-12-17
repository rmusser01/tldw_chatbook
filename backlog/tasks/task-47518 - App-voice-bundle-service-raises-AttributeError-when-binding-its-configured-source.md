---
id: TASK-47518
title: App voice-bundle service raises AttributeError when binding its configured source
status: Done
assignee:
  - '@claude'
created_date: '2026-12-15 05:10'
updated_date: '2026-12-15 07:30'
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
- [x] #1 The app's first voice-bundle service build on its configured store binds a `_ConfiguredBundleSource` without raising
- [x] #2 The nine strict-xfailed nodes in `Tests/TTS/test_voice_bundle_maintenance.py` pass with their `_BUNDLE_BINDING_DEFECT` marks removed, and each drift mode fails when the bundle source check is disabled
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Coordinator decision (TASK-47503 review round 1): fix it as engineering, in TASK-47503's branch.
2. Delete the `self.app_module.TTSVoiceBundlePortabilityService is not self.service_class` clause from `_ConfiguredBundleSource.check`. The two `service_module` checks above it and `_ensure_tts_voice_bundle_service is self.factory` already pin the built class.
3. Make a binding that raises never leave its service published unbound. Clear `app._tts_voice_bundle_service` and re-raise; the STTS window's existing handling reports it as unavailable.
4. Remove the 9 strict-xfail marks, add a regression test, run negative controls, the size/inventory/bundle checks, and Tests/Architecture serially.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Fixed in `tldw_chatbook/TTS/profile_source.py` alone. `app.py` is 1 line under its size budget (5,768 of 5,769), so the clear-on-failure lives in the binder, not the factory.
- **(a)** `_ConfiguredBundleSource.check` no longer reads `tldw_chatbook.app.TTSVoiceBundlePortabilityService`. Since a2c09daa81 that name exists only under `TYPE_CHECKING` (the class is imported inside `_ensure_tts_voice_bundle_service`), and the module's `__getattr__` raises for it. *Correction (review round 2):* round 1 said the built class was "still pinned three ways". It was not. `type(service) is self.service_class` and `self.service_module.TTSVoiceBundlePortabilityService is self.service_class` check only consistency with whatever the module held at build time, so a class substituted before the first build would have bound (the reviewer's probe). Round 2 pins the original class; see below.
- **(b)** `bind_app_bundle_service` keeps its guards (they decline by returning) and runs the binding in `_bind_published_bundle_service`. If that raises, it clears `app._tts_voice_bundle_service` (only if it is still the service being bound) and re-raises. A failed bind therefore never leaves a published service that the next call would hand out without drift checks; the next call builds and binds again. The dropped service holds only Python objects (no native resources at construction). `STTS_Window._load_voice_bundle_service` already reports an error as "unavailable".

**Tests.** `Tests/TTS/test_voice_bundle_maintenance.py`:
- The 9 `_BUNDLE_BINDING_DEFECT` marks are removed. The app-source children run on `_configured_test_app()` (TASK-47503).
- New `test_failed_app_bundle_binding_publishes_no_unbound_service`: `_ConfiguredBundleSource.check` fails once, so the first build raises and leaves `_tts_voice_bundle_service is None`. The second build returns a new service with a bound `_ConfiguredBundleSource`.

**Evidence (macOS, through run.sh, `RUN_NO_CONFIG_PATH=1`, -n 4; no log has "Operation not permitted").**
- Before the fix, on the configured store, the 9 nodes failed with the AttributeError (TASK-47503's run). With the fix, they and the 3 ordinary app nodes, the new test and the original-factory node pass: 14 passed. The whole file: 81 passed.
- Negative controls (temporary edits to `profile_source.py`, restored and checked against a saved copy with `cmp`):
  - C2, `_ConfiguredBundleSource.check` returns at once: the 8 drift nodes go red ("stale actual app source created operation root", `DID NOT RAISE TTSVoiceBundleError`). `normal`, `custom`, the two fence nodes and the new test stay green.
  - C3, the clear is removed (the pre-fix (b) behaviour): the new test goes red, "a failed bind left its service published".
  - C4, the deleted clause is put back (the pre-fix (a) behaviour): 10 red, all with `has no attribute 'TTSVoiceBundlePortabilityService'`.
- The other tests that reach the binding: `Tests/TTS/test_tts_app_ownership.py`, `test_tts_request_admission.py`, `Tests/UI/test_speech_playground_pane.py`, `test_speech_profile_navigation.py`, `test_stts_profile_library.py` and `Tests/App/test_construct_runtime_imports.py` give 82 failed, 307 passed both with the fix and with `profile_source.py` reverted, with identical red ids (73 are `RecoveryRequired: raw_source_selection_changed`, the TASK-45911 family). So the fix changes none of them.
- Size, inventory and bundle: `profile_source.py` has no row in `Tests/Architecture/test_module_size_ratchet.py`, is not in `backlog/docs/backup-recovery-owner-inventory.md` (the Dreams `profile_sources.py` rows are a different module), and is not in `BUNDLE_MODULES`. `app.py` is untouched.
- Tests/Architecture serially (`-p no:xdist --timeout=2400`): 2 failed, 1,612 passed, 5 skipped. The 2 also fail with `profile_source.py` reverted, so they are base reds: `test_app_string_lookups_match_their_pin[UI]` (1,309 lookups, pin 1,310) and `test_every_persistence_source_symbol_has_reviewed_owner_row` (`Chatbooks/chatbook_creator.py`, `_NoteFileNamer.create` added, `ChatbookCreator._collect_notes` gone).
- `ruff check --select F` is clean. `ruff format` shows the same 1 pre-existing hunk in `profile_source.py` on base and head.

**Review round 2.**
- **I-1, pin the original class.** ADR-126 (:868-872): "Only the actual original lazy app factory can bind a configured bundle source … Custom constructor/selector/profile/fence routes remain ordinary and unqualified." `voice_bundle_service.py` now ends with `_ORIGINAL_BUNDLE_SERVICE_CLASS = TTSVoiceBundlePortabilityService`, mirroring `profile_service._ORIGINAL_PROFILE_SERVICE_CLASS`.
  - `_bind_published_bundle_service` declines (returns, ordinary, not an error) unless `type(service)` and the module's `TTSVoiceBundlePortabilityService` are both that class.
  - `_ConfiguredBundleSource.check` also requires `self.service_class is self.service_module._ORIGINAL_BUNDLE_SERVICE_CLASS`.
  - New matrix mode `test_exact_app_source_relationship_and_cleanup[substituted_class]`: the module's class is replaced by a subclass before the first build, and the service must stay ordinary (`_configured_source is None`, inspect works).
  - Red on round 1's product (`profile_source.py` and `voice_bundle_service.py` at 407a9397cd, swapped in and restored with `cmp`): "a custom route gained a source". Green after.
  - NC-I1, the bind guard put back to its pre-pin form: the node is red with `TTSVoiceBundleError: operation_failed`. The new `check` clause refuses the substituted class, the bind raises and clears its service; that blocks binding, but as an error, not as an ordinary service.
  - The not-a-regression note: the deleted `app_module` clause never ran (AttributeError) since b5251e9a6e, so dev never enforced this either.
- Size, inventory and bundle: `voice_bundle_service.py` has no size-ratchet row. Its owner-inventory rows are functions (`_bundle_open`, `_cleanup_operation`, …), and the new module constant writes nothing. It is not in `BUNDLE_MODULES`, and the constant adds no import.
- **M-2.** A comment at the clear-on-failure (`profile_source.bind_app_bundle_service`) records why the dropped unbound service is not closed: `TTSVoiceBundlePortabilityService.__init__` (`voice_bundle_service.py`) creates only Python objects (locks, sets, identities). Close it there if construction ever allocates.
<!-- SECTION:NOTES:END -->
