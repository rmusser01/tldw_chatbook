---
id: TASK-45163
title: >-
  Console dictation uses an installed Parakeet instead of the shipped
  faster-whisper default
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-04T19:42:00Z'
labels:
  - console
  - dictation
  - stt
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A user (2026-12-04) could not dictate in the Console: it reported a model download error and fetched a Whisper model although they had Parakeet. On Windows and Linux a fresh config writes transcription.default_provider = faster-whisper, and installing Parakeet from Lab > Models or the Library import rail never changes that key, so Console dictation keeps resolving faster-whisper and downloads Whisper base on the first press. Docs/Features/TRANSCRIPTION.md already promises the Console microphone uses an installed Parakeet v2 bundle and never downloads a model. Two related gaps: the Console warm-up failure copy sends users to Settings > Speech & TTS, which has no transcription controls; and dictation.provider, which the STTS Dictation view saves, is ignored by the Console, so there is no way to keep faster-whisper once Parakeet is installed. Owner decisions (2026-12-04): prefer an installed Parakeet only while the configured provider is the shipped default; honour dictation.provider as the explicit override; reword the dead settings pointer.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With the Parakeet ONNX runtime installed, a loadable Parakeet source that reads transcription.default_language available for the configured precision (an active managed install, a saved Lab > Models source, the legacy model folder, or the bundle an older version installed), and transcription.default_provider unset or still faster-whisper, Console dictation resolves parakeet-onnx and downloads no Whisper model
- [x] #2 Any other installed transcription.default_provider still wins over an installed Parakeet
- [x] #3 dictation.provider naming an installed local provider overrides both; auto, blank, a cloud provider, or a provider that is not installed is ignored
- [x] #4 An explicit dictation.model that is not a Parakeet model keeps faster-whisper unless dictation.provider names another engine; a model name is never handed to an engine it does not belong to
- [x] #5 Choosing Parakeet this way is not reported as a provider substitution: no fallback status in speech_stack_available and no provider-overridden notice
- [x] #6 Without the runtime or without a Parakeet source, resolution is unchanged (faster-whisper base), and deciding costs no import of the Parakeet stack when the runtime is absent
- [x] #7 The warm-up failure and stall copy no longer point at a Settings panel that has no transcription controls
- [x] #8 The Console voice User Guide page and Docs/Features/TRANSCRIPTION.md describe how dictation picks its engine and how to override it
- [x] #9 Choosing the provider never blocks the UI loop: the startup speech-stack diagnostic runs on a thread worker, allowlisted in the boot worker census
- [x] #10 Parakeet is preferred only for a language an installed model reads: v2 or v3 for English, v3 for its validated languages, never for auto or any other language
- [x] #11 A Parakeet source that could not load (missing or wrong-size files, no managed VAD) is not preferred, so dictation stays on faster-whisper
- [x] #12 Meetings and the process-based hands-free pipeline, which cannot run Parakeet ONNX from an installed source, keep resolving the configured engine
- [x] #13 The Speech Recognition view offers Parakeet ONNX, opens with any saved dictation.provider without changing it, and saves the engine the user picks
- [x] #14 Choosing an installed engine or Parakeet in the setup wizard decides what Console dictation uses, whatever dictation.provider held before
- [x] #15 Buddy's Dictate button works with the engine Console dictation uses, Parakeet included
- [x] #16 With dictation.provider or default_provider naming Parakeet, dictation loads an installed model whatever the language, and never asks for one that is missing while another is there
- [x] #17 The Speech Recognition view writes only the settings changed in it, and shows an engine saved over it (the setup wizard)
- [x] #18 Parakeet dictation works with a regional spelling of its language in config.toml (`en_US` as well as `en-US`)
- [x] #19 The setup wizard makes an installed Parakeet the default only when Console could load it, keeps a saved language that Parakeet reads, says beforehand when a choice would replace one it does not read, and its Summary counts a model folder as installed
- [x] #20 The Speech Recognition view on Auto, or on a cloud engine in local-only mode, runs the engine Console's rules give for the view's language, on the app's shared executor when that is Parakeet
- [x] #21 The Speech Recognition view opens with any saved dictation.language without changing it, and uses and saves the language the user picks
- [x] #22 `auto`, a regional spelling, a locale encoding and the English name of a language the setup wizard lists work with faster-whisper, Canary, Parakeet, batch routing and process-based hands-free alike
- [x] #23 Parakeet stands in for a configured engine that is not installed only when a model for the language is there or no other engine is installed, and never for meetings or process-based hands-free while another engine is installed
- [x] #24 Missing or damaged voice detection files are replaced by installing again from any install screen, after consent, without downloading the model again and without disabling or switching away from another installed model; files that could not be read are left alone, and the install says so instead of reporting success; a repair never interrupts dictation, and finishing an interrupted install selects the model like a first install
- [x] #25 Start in the Speech Recognition view chooses the engine off the UI loop, pressing it again before the microphone opens cancels, and a setting changed meanwhile counts
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Add `parakeet_source_available(key)` to `STT/parakeet_sources.py`: a write-free, hash-free walk of `ParakeetSourceService.resolve()`'s source order (saved preference, active managed install, legacy v2 INT8 folder) that checks presence only.
2. In `Chat/console_voice_input.py::resolve()`: read `dictation.provider` first (installed local provider only; `auto`, blank, cloud or uninstalled ignored); else prefer `parakeet-onnx` when the configured provider is unset or `faster-whisper`, `parakeet-onnx` is installed, and a source exists for the configured precision and the `dictation.model` (or v2 when unset); else keep today's configured/fallback order. Only the last fallback sets `was_overridden`. The Parakeet stack is imported lazily and only once `parakeet-onnx` is installed.
3. Reword `WARMUP_REMEDY` / `WARMUP_STALLED_REMEDY` to name `dictation.provider` in config.toml instead of Settings > Speech & TTS.
4. Tests: unit tests for the source probe (each source, missing folder, legacy only for v2 INT8, no writes) and for `resolve()` (each AC row, no substitution flag, no Parakeet import without the runtime).
5. Move the startup speech-stack diagnostic from a UI-loop timer callback to a thread worker (the Parakeet probe costs 0.2-0.3 s when the runtime is installed) and add its boot-census row.
6. Docs: `Docs/User_Guide/console/voice-and-hands-free.md` and `Docs/Features/TRANSCRIPTION.md`.
7. Run the voice test files, ruff, and `scripts/preflight.sh`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Console dictation now uses an installed Parakeet instead of downloading Whisper `base` while the config still holds the shipped `faster-whisper` default.

- `STT/parakeet_sources.py`: new `parakeet_source_available(key)`. It walks `ParakeetSourceService.resolve()`'s source order (saved preference, active managed install, legacy v2 INT8 folder) and checks presence only. It writes nothing, hashes nothing, does not migrate the legacy key and does not check VAD; `resolve()` still does all of that when the model loads.
- `Chat/console_voice_input.py::resolve()` precedence: `dictation.provider` (installed local engine only; `auto`, blank, cloud, uninstalled or non-string are ignored; legacy ids normalized on read) -> `parakeet-onnx` when the configured provider is unset or `faster-whisper`, `parakeet-onnx` is installed and `_parakeet_source_ready()` finds a root for `dictation.model` (v2 when unset) at `transcription.default_precision` -> configured provider -> first installed. Only the last step sets `was_overridden`, so the startup diagnostic stays `status=ok` and no provider-overridden notice fires. A Whisper name in `dictation.model` has no Parakeet root, so it keeps faster-whisper. The Parakeet stack is imported lazily and only once `parakeet-onnx` is installed.
- `WARMUP_REMEDY` / `WARMUP_STALLED_REMEDY` now name `dictation.provider` in config.toml. Settings > Speech & TTS has no transcription controls.
- The speech-stack startup diagnostic moved from a UI-loop timer callback to a thread worker (`speech-stack-diagnostics`), and its body moved from `app.py` to `app_speech.py` behind two stubs. The worker starter had pushed `app.py` 18 lines past its size ratchet; the budget drops to the measurement, 5,776 -> 5,704 (after the 2026-12-28 rebase onto dev `51c7766b23`). With the Parakeet runtime installed, the probe's import is 170-200 ms plus a 12-90 ms store read (measured on this Windows machine). The worker is allowlisted in `Tests/Performance/test_boot_worker_census.py`. Dictation presses already resolve on a worker; the hands-free factory is loaded off the loop.
- Diagnostic inventory: four new log statements, reviewed. The non-string `dictation.provider` warning logs only the value's type; the other three log a provider id, a constant message, or an exception, matching existing statements in the same file. Pin regenerated.
- Docs: `Docs/User_Guide/console/voice-and-hands-free.md` (new "Which speech-to-text engine dictation uses" section, install row, troubleshooting pointer) and `Docs/Features/TRANSCRIPTION.md`.
- Tests: `Tests/STT/test_parakeet_source_available.py` and `Tests/Chat/test_console_voice_parakeet_preference.py` (new). Two copy assertions were updated in `Tests/Chat/test_console_voice_input.py` and `Tests/UI/test_console_dictation_firstrun.py`.

Review fixes, 2026-12-28 (12 findings on PR 4005; AC 1 and 4 widened, 10-14 added). Where these differ from the bullets above, these are current:
- Language: `_parakeet_models_for()` follows `stt_batch_routing`'s rule. English loads v2, or v3 when only v3 is installed; v3's validated languages load v3; `auto` and the rest stay on faster-whisper. A named `parakeet-onnx` also loads the installed model for the language.
- `parakeet_source_available()` now needs every declared file at its exact size and the managed VAD, and accepts the older installer's verified bundle (v2 INT8, no VAD needed). It still hashes no model file; the VAD is verified as at load.
- `resolve_configured()` is the same resolver without `dictation.provider` and the Parakeet preference. Meetings and the voice-process factory use it: a meeting's facade has no shared executor and refused every Parakeet segment, and the voice child gets no Parakeet source and resolves on the UI loop.
- `model_fits_provider()` (`Utils/local_stt_providers.py`): a `dictation.model` that clearly belongs to another engine is ignored and logged.
- Speech Recognition view: `parakeet-onnx` crashed it (`InvalidSelectValueError`), and so did a saved cloud engine with local-only on. It now shows Auto for a value it does not list and leaves the saved value alone. The selector had no change handler, so a picked engine was never saved; it is now, and the service is rebuilt for it. Parakeet runs there through the app's `_create_console_dictation_service`.
- Wizard: "Already available" with faster-whisper writes `dictation.provider`; choosing another engine clears one that would outrank it. `dictation` joined `WIZARD_OWNED_SECTIONS`.
- The guides, the `[meetings]` template comment and the warm-up copy (now naming Lab > Speech > Speech Recognition) describe the above.
- Evidence: each fix was undone on its own in the working tree and its tests went red, then restored.
- Verification, 2026-12-28, Windows, against unchanged dev `51c7766b23`:
  - Final run of the changed areas (13 files): 770 passed, 6 failed. Four of the six also fail on dev; the other two were timeouts under load and passed five repeats out of five.
  - 76 dictation, STT, wizard and packaging files: 4,507 passed, 54 failed, 23 errors. `Tests/Architecture`: 1,622 passed, 68 failed. Rerunning what was not already red on dev left five real regressions (module size budget, template byte pin, two app-lookup rows, diagnostic inventory), all fixed; the rest fail on dev too or pass when repeated.
  - 97 UI and wizard files: 601 ids failed, 468 of them on the profile-sandbox errors (`raw_source_selection_changed`, `raw_resources_not_retired`) before reaching any product code. Those ids were rerun on both trees with the `bootstrap_profile` marker added from outside, and the voice, dictation and meetings files again with empty stand-ins for the missing `sounddevice` and `faster-whisper`. No failure is left that dev does not also show. `Tests/UI/test_first_run_speech_saved_transcription.py` (7 tests) fails on dev here as well, so it says nothing about this change.
  - ruff and mypy gates pass. Preflight: only "Canvas Mermaid generated assets" fails (needs Python 3.12.11).
  - Not verified: no live run with a real Parakeet model, microphone or meeting, and no Linux run.
- Pins: template hash re-pinned for the one `[meetings]` comment, `first_run_speech_step.py` budget 1,724 -> 1,723, inventory +2 statements (one logs a fixed text with the exception, one names the provider id only).

Second review, 2026-12-29 (five bugs in the PR's own code; AC 15-17 added):
- Buddy (`UI/Navigation/buddy_conversation.py`) built its session without a service factory, so once Parakeet was preferred every Dictate press failed: that engine needs the app's executor. It now uses the app's `_create_console_dictation_service`. The other builders of a dictation service were listed and read: Console and the Speech Recognition view already ask the app, meetings use `resolve_configured()`, the troubleshooting dialog only lists and meters devices.
- `parakeet_model_override()`: a user-named Parakeet looks for the language's models, then v3, then v2. `auto` with only v3 installed used to ask for v2 and fail. The automatic preference keeps its strict language rule.
- `external_files_present()` in `STT/parakeet_external.py` applies the verifier's own path rules, so a folder reached through a link, a junction or `..` no longer counts as available when the loader would refuse it.
- Wizard: with Parakeet already the default and `[dictation] provider` naming another engine, the step says so and offers "Use ... for Console dictation"; picking Parakeet again in the engine list does the same. It is offered and written only when some saved source of the model could load. An untouched re-run still writes nothing.
- Speech Recognition view: it saved all its fields at once, from values read when it opened, over newer ones. It now writes only what changed (a failed write is retried with the next save) and takes a newly saved engine when a dialog over the screen closes.
- Evidence: with the product files put back to the previous commit, the new tests for each of the five go red; the screen-resume hook was also removed on its own. `Tests/Architecture`: 60 red, 58 of them red on the base too; the other two (inventory pin, a re-arming timer) were fixed and rerun. ruff, mypy and markup gates pass; preflight fails only on the Canvas Mermaid assets (needs Python 3.12.11). The new diagnostic logs an exception type only. Not run: a real Parakeet model, a microphone, a meeting, Linux.

Third review, 2026-12-29 (five bugs in the fixes above; AC 14 and 17 had been ticked but were not fully met, AC 18 added):
- Wizard, Back: with Parakeet the default, saving another engine, going back and picking Parakeet kept the old "Already your default" line and wrote nothing. The line is now read again on every show and engine change, and picking Parakeet in the list is itself the choice, written only when a saved source of the model can load. The step checks that in its load worker (about 0.05 s, 0.5 s the first time here).
- `update_privacy_settings()` no longer writes config. Start and the auto-clear switch in the Speech Recognition view had put back older privacy values and turned `save_history` off. A new service reads the file, then takes the switches flipped in the view and every protection the view shows as on. The local-only switch now also reaches a service that is already built.
- A settings save cancelled while still waiting for a thread had its settings counted as saved. They go back to unsaved, for the save that replaced it.
- The wizard named, and cleared, a `[dictation] provider` that Console ignores (cloud, or not installed). It now uses Console's own rule.
- `begin_dictation()` sends the language as a canonical tag; `en_US` failed every segment.
- Evidence: the new tests were red on the previous commit, and ten parts of the fixes were then undone one at a time, each caught. The first case was also replayed in the real wizard with a real config file.
- Test changes to existing files: the wizard step helpers no longer count their injected engine as a pick, two tests stub the installed engines, one rebuilds the step after changing whether the runtime is installed, and one counts only the check made on Next.
- Checks: `Tests/Architecture`, the 85 test files that touch this code, and the ruff, mypy and markup gates were run. Of the related files, 52 non-UI ones gave 2,674 passed and 15 failed; 32 UI and performance ones gave 802 passed and 50 failed; the dictation engine file gave 15 passed. No failure is specific to this change: they also fail on the previous or the base commit, fail at random on both (a model lease timeout, a voice clone test), or pass when the file or test is run alone. UI and profile-bound files ran with the `bootstrap_profile` marker added from outside. Preflight: only "Canvas Mermaid generated assets" fails (needs Python 3.12.11).

Fourth review, 2026-12-29 (eight bugs; AC 14 and 18 had been ticked but were not fully met, AC 19 to 22 added):
- Wizard: "active" stood in for "loads". A Parakeet whose preferred folder was gone, or whose voice detection was missing, could replace a working engine. The step and its Summary now ask Console's own check, and an active model that cannot load offers Activate again.
- Wizard: the step opened on English, so picking Parakeet turned a saved `fr`, `de_DE` or `auto` into the English-only model. It starts from the saved language. For one it has no row for, only the default button or a language pick replaces it.
- Wizard: a folder saved in the step counts at once after Back.
- Speech Recognition view: Auto, and a cloud engine under local-only, used the first installed engine, which could be Parakeet without the app's executor. They use Console's rules now (`resolve_automatic()`), and the service is rebuilt whenever provider, model or language changes.
- Speech Recognition view: an unlisted `dictation.language` crashed it; closing the troubleshooting dialog reloaded settings behind the switches and lost an unsaved edit. The language selector had no handler at all, so a pick was never used or saved (found while fixing, not in the review).
- Languages: one clean-up in `STT/contracts.py` (`canonical_language_tag`, `language_code`, `whisper_language`) for faster-whisper, Canary, Parakeet and batch routing. `auto` and `en_US` had failed every faster-whisper dictation segment; `de_DE` was read as English by Canary.
- Trade-off (removed by the fifth review): Start in the Speech Recognition view checked the sources on the UI loop, 80 to 140 ms here on a busy machine, more the first time.
- Evidence: 21 parts of the fixes were undone one at a time, and each turned a test red.
- Test changes to existing files: the wizard helpers stub Console's check instead of the active-folder lookup, two Summary tests patch the store itself, one saved-config fixture writes a path TOML can read on Windows, and `test_burst_of_edits_collapses_into_one_batched_write` waits for the write to end, not for it to start (its `KeyError: 'punctuation'` was that race).
- The wide run caught three mistakes in this round before the commit: a "no engine installed" message that broke 21 dictation view tests (taken out again), a wizard test fixture that patched a moved name, and a Summary test that expected the old call.
- Checks: 226 related test files and all of `Tests/Architecture` were run, and every file with failures was compared with `f9e50fd151`. No failure is traced to this change: each also fails there, fails at random on both, or passes when run alone or in a smaller group. The faster-whisper unit tests divide by zero at random here (Windows clock); with a steady clock all 42 pass on both. `Tests/Backup_Recovery/test_first_run_restore.py` and `Tests/integration/test_pocket_tts_character_roleplay.py` stop in their setup here, on `f9e50fd151` too. UI and profile-bound files ran with the `bootstrap_profile` marker added from outside. The ruff, mypy and markup gates pass. Preflight: only "Canvas Mermaid generated assets" fails (needs Python 3.12.11).
- Diagnostic inventory: `first_run_speech_step.py` 16 -> 15; the removed error line's check now lives in `parakeet_source_ready()`, which logs its own warning.

Fifth review, 2026-12-30 (eight bugs, none of them a crash or data loss; AC 19 and 22 had been ticked for more than was true and are reworded, AC 23 to 25 added):
- Speech Recognition view: Auto ran `base` instead of the configured faster-whisper model without saying so. It loads the configured model; a cloud engine's model name is never handed to faster-whisper.
- Speech Recognition view: Start looked for a Parakeet model on the UI loop. The choice runs on a thread, Start is a worker, a second press cancels it, and a view removed meanwhile starts nothing (preflight's worker check found the missing guard for that).
- Wizard: "activate again, or delete and install again" repaired nothing when only the voice detection files were damaged, because an install skips every artifact whose manifest is there. Each preflight now removes a damaged detector first (`discard_damaged_parakeet_vad()`), and the step offers the install, about 2 MB.
- Wizard: the step says before a choice that it also replaces a saved language it has no model for. Not changed: going back to another engine does not restore that language.
- Summary: `default_precision = "INT8"` counted as not installed.
- Languages: every language the wizard lists can be given by its English name; a test keeps the two lists together. Process-based hands-free accepts `en_US.UTF-8` and `de_DE@euro`.
- Engine choice: with a cloud or uninstalled default, Parakeet headed the installed list and was chosen without a model to load. It is passed over unless it has a model for the language or is the only engine.
- Evidence: 18 parts of the fixes were undone one at a time, and each turned a test red. The detector repair runs against a local HTTP server with tiny files, three kinds of damage and three install paths.
- Test changes to existing files: `test_resolve_fallback_prefers_the_first_declared_provider` expected Parakeet without a model; view tests await the start, which is now asynchronous.
- Checks (Windows, 2026-12-30, before a rebase): 120 related test files and all of `Tests/Architecture`, each in its own process. Failures were compared with `33f5514f01`: each also fails there, fails at random on both or under load, or is the local `raw_resources_not_retired` profile knock-on that stops later tests in a long file; the same tests pass in small groups. One was real and is the expected-result change named above. ruff, mypy, markup and worker gates pass; preflight fails only "Canvas Mermaid generated assets" (needs Python 3.12.11).
- Not run: a real Parakeet model, a microphone, a meeting, Linux.

Sixth review, 2026-12-30 (eight bugs, five of them new in the fifth round; AC 19 and 24 had been ticked too early, AC 24 and 25 are reworded):
- Detector repair, reworked. It deleted the detector while the install plan was still being made, for any file it could not read. So a working Parakeet whose detector another program had open was switched off before the user agreed to anything. It now belongs to the shared install (`Model_Artifacts/dependency_repair.py`): the plan only lists a detector proven damaged; the verified download takes its place after consent, under the store's writer leases. `discard_damaged_parakeet_vad()` is gone.
- Lab > Models never repaired the detector: delete and install downloaded the model and then failed. Every install screen uses the same repair now.
- A repair switched off every other installed Parakeet, and the wizard then offered only Delete. Readiness is kept, because the replacement has the contents it was checked with. A model that is not ready for another reason (the store's reconcile found the damage first) can be activated in the wizard.
- With the detector in use the install names that, not the application log. A lease timeout while staging is a typed, retryable `TransferError` now.
- Speech Recognition view: Auto gave faster-whisper another engine's `default_model`, and `whisper-1` counted as a local Whisper model. It uses `base` then.
- Speech Recognition view: a setting changed while the view said "Initializing…", local-only included, did not count for that capture. The engine is chosen again.
- Wizard: the saved-language warning was missing without the Parakeet runtime, where a model from disk still saves its own, and with no saved engine.
- Wizard: a detector repair announced the whole model's size, hid Delete, and moved a user with a model folder of their own to the managed copy.
- Behaviour kept: a detector with an extra file in its folder still counts as damaged, as the store refuses to load it.
- Size budgets: `service.py` 4,648 -> 4,659, `first_run_speech_step.py` 1,727 -> 1,738.
- Test changes to existing files: `test_broken_or_not_ready_artifact_still_offers_activation_controls` expected Activate disabled, `test_replacing_a_language_the_step_cannot_keep_is_said` and `test_runtime_absent_states_the_config_without_directing_to_a_button` expected no language warning without the runtime, and `test_only_a_damaged_detector_is_removed` went with its function.
- Evidence: 17 parts of the fixes were undone one at a time, and each turned a test red. The repair tests run against a local HTTP server with tiny files: several kinds of damage, a file held open by another handle, a failed and a cancelled download, and damage that appears after the plan.
- Checks (Windows, 2026-12-30, before a rebase): 145 related test files, `Tests/Model_Artifacts` and all of `Tests/Architecture`, compared with `fc208430ce`. One failure was real, the runtime-absent copy test named above, now updated. Every other failure also happens there, or passes when repeated on both. `test_vllm_handoff_stages_only_current_target_and_uses_normal_navigation` gives no result here on either commit. UI and profile-bound files ran with the `bootstrap_profile` marker added from outside. The ruff, mypy, markup and worker gates pass; preflight fails only "Canvas Mermaid generated assets" (needs Python 3.12.11).
- Not run: a real Parakeet model, a microphone, a meeting, Linux.

Seventh review, 2026-12-30 (six bugs, all in the detector repair of the sixth round; AC 24 had been ticked too early and now says more):
- After dictation the app's own speech process keeps the model loaded and the detector's lease held, so a repair failed with "stop dictation" when nothing was running. The process's owner registers in the new `Model_Artifacts/idle_users.py`; the acquisition service asks it to let go once, then tries again. A process that is transcribing is not stopped.
- A detector that could not be read counted as intact, so the install downloaded nothing and reported success. That is a retryable error now. In the wizard it is its own state, with **Check again** and no repair offer.
- A detector locked at the last step gave an error that could not be retried. It is retryable now.
- "Stop dictation" was shown for any wait on the store, such as a store check during a first install. It is shown only when the voice detection files themselves are in use.
- Lab > Models disabled the button of an installed model, so the repair the guide describes could not be started there. The row now says what is wrong and offers **Repair…**. A repair does not make the model the active variant or move the user off a folder of their own.
- A damaged detector whose manifest another app version wrote was listed for download and then refused. It is judged by its own manifest at the last step too.
- Found while testing this round: the Lab list waited up to 5 s when another operation held the shared files. The list takes no lease.
- Size budgets: `service.py` 4,659 -> 4,663, `first_run_speech_step.py` 1,738 -> 1,754, `llm_screen.py` 5,142 -> 5,143, `app_ingest_queue.py` 5,107 -> 5,112.
- Test changes to existing files: the two tests for a detector that cannot be read expected the install to go through and now expect the retryable error; the wizard tests patch `voice_detector_state` instead of `voice_detector_ready`; two Lab tests give the pending report a root and entries.
- Diagnostic inventory: one new owner, `idle_users.py`, one warning that logs only an error's type. Read, then regenerated.
- Evidence: each new test was red before its fix. 17 parts of the fixes were then undone one at a time. One first turned nothing red, so its test was made stricter; now each turns a test red. The idle-process case runs with the real worker process and a fake model.
- Checks (Windows, 2026-12-30, before a rebase): 93 related test files, `Tests/Model_Artifacts` and all of `Tests/Architecture`, compared with `64c02bc68a`. No failure is traced to this change: each also happens there, fails at random on both, or passes when repeated. Some tests give no result here on either commit (time limit or no summary): one in `test_vllm_lab_geometry.py`, five in `test_vllm_lab_workflow.py` and one group of `test_voice_bundle_service.py`. The ruff, mypy, markup and worker gates pass; preflight fails only "Canvas Mermaid generated assets" (needs Python 3.12.11).
- Not run: a real Parakeet model, a microphone, a meeting, Linux.

Eighth review, 2026-12-30 (four bugs in the seventh round; AC 24 now covers the first two):
- An install that stopped before the detector left the model stored, so its retry in Lab or the wizard counted as a repair and did not switch to the model. `only_repairs()` replaces `root_already_installed()`: a repair needs a model that was ready before the install.
- A repair could stop the speech process between two dictated phrases, when the executor is idle. `LocalSTTDispatchCoordinator.recycle_idle_managed_reference()` now decides. It refuses while a capture is reserved, a request runs or a capture holds the process, and takes the request slot while the process stops: a Library job is tried again afterwards and new dictation waits. The Speech Recognition view reserves no capture, so `TranscriptionService.hold_speech_model()`, which it already calls for the whole capture, also holds the process. Deleting a model uses the same check.
- The wizard hid a model's own problem, and its Delete and Activate buttons, when the detector could not be read. The model's own problem comes first now, and **Delete** stands next to **Check again**.
- With a model folder of the user's own, the Library blamed the folder for a detector that could not be read, and Lab and the wizard gave no reason. `detector_failure_message()` names a file in use, an unreadable file, a full disk or another download in all three.
- Size budgets: `first_run_speech_step.py` 1,754 -> 1,764, `llm_screen.py` 5,143 -> 5,151, `app_ingest_queue.py` 5,112 -> 5,116.
- Test changes to existing files: the test for an unreadable detector in the wizard expected no Delete button and now expects one; the Lab and wizard repair tests give the installed model a readiness flag.
- Evidence: each new test was red before its fix. 21 undo checks, one part at a time, each turn a test red. One case runs with the real worker process and a fake model.
- Checks (Windows, 2026-12-31, before a rebase): 226 related test files and all of `Tests/Architecture`; every failure was compared with `9d5860f87f`. None is traced to this change: each also fails there, always or at random, or passes when repeated. One test in `test_vllm_lab_workflow.py` gives no result here on either commit (time limit). The ruff, mypy, markup and worker gates pass; preflight fails only "Canvas Mermaid generated assets" (needs Python 3.12.11).
- Not run: a real Parakeet model, a microphone, a meeting, Linux.

Ninth review, 2026-12-31 (two bugs in the eighth round):
- `only_repairs()` took a stored model without a ready mark for an interrupted install. A managed copy never has that mark, and a check of the store (`reconcile()`) takes it from every model with a damaged detector, so a repair of either could switch the user away from their own folder or active precision. The store now records an install the user started and that is not finished, in `unfinished/<model>.json`, inside the call that stores the model. Selecting a version removes the record; so does choosing a folder of one's own, or making a managed copy. Re-selecting the version already in use, which a repair does, leaves another version's record alone.
- While the idle speech process was being stopped, a queued Library transcription was refused and started again without a pause: 1,442 times in 0.5 s in the test. The queue now asks `LocalSTTDispatchCoordinator.library_must_wait`, which covers a reserved dictation and a stopping process, and continues at the idle callback.
- Found while testing the first fix, before it was committed: the first version wrapped the store's call in a helper, and an install then failed when a backup or restore began during it (`provision_continuation()` admits only the store's own calls); and the backup inventory refused a full copy of a profile whose store held the new folder. Both have a test now. `backup-recovery-owner-inventory.md` has a row for the new writer.
- Size budget: `service.py` 4,663 -> 4,667. Diagnostic inventory: `dependency_repair.py` is a new owner with two warnings that log only an error's type. Read, then regenerated.
- Test changes to existing files: four stand-ins for `_install_artifact` take the new `chosen` argument; the Lab and wizard repair tests use the record instead of a ready mark.
- Evidence: each new test was red before its fix. 14 undo checks, one part at a time, each turn a test red.
- Checks (Windows, 2026-12-31, before a rebase): the related tests and all 94 files in `Tests/Architecture` were run on the final code. Every failure but two was compared with `194dbb7064` and also fails there, always or at random (Windows limits, lease timeouts, 46 audio.cpp hand-over tests that fail the same way on both). The two: the missing row in the backup owner inventory for the new record, now added and green; and `test_real_picker_verifies_off_loop_reports_bytes_and_commits_after_success`, which failed once in the busy run and then passed three times on both versions. Preflight passes except the Mermaid check, which needs Python 3.12.11; the ruff and mypy gates pass
- Not run: a real Parakeet model, a microphone, a meeting, Linux.

Tenth review, 2026-12-31 (two bugs in the ninth round, both about when the `unfinished/` record is written and removed):
- `activate()` removed the record before it wrote the active selector, so a write that failed left a stored model that nothing remembered as chosen. `settle_unfinished()` is now a context around that write: it decides first and removes the record only after the write succeeded.
- `_finalize_download_stage()` wrote the record after the model was in the store, and only warned when that failed. A retry skips a stored model, so the record never came. It is now written before the model is stored, and an install that cannot write it stops with a retryable error and keeps the download. This replaces the ninth round's choice to go on without the record.
- Size budget: `service.py` is 4,665 lines (was 4,667). Diagnostic inventory: one warning less in `dependency_repair.py`; read, then regenerated.
- Evidence: four new test cases, each red before its fix. One of them replaces the test that expected the install to go on.
- Four undo checks, one part at a time, each turn a test red.
- Checks (Windows, 2026-12-31, before a rebase): the related tests and all 94 files in `Tests/Architecture`. The architecture failures are the same 58 as on `3f38a3ac26`. Four other tests failed that were not on the list of known failures, so they were repeated ten times on each commit: `test_validate_local_gguf_accepts_case_insensitive_extension` and `test_dictation_reprobes_on_activation_and_recovers_without_a_remount` fail at random on both; `test_rejects_snapshot_of_temporary_file_identity` and `test_external_copy_planning_keeps_cancel_responsive_off_loop` failed once in the busy run and never again on either. The repair tests also failed twice at random in reruns: once because Windows refused to rename a new folder, which an earlier round's log of 2026-12-30 shows too, and once on a lease timeout, as in earlier rounds. Preflight passes except the Mermaid check (needs Python 3.12.11); the ruff and mypy gates pass.
- Not run: a real Parakeet model, a microphone, a meeting, Linux.

Eleventh review, 2026-12-31 (one bug in the tenth round):
- The record named one version per model, and since the tenth round it is written before the model is stored. An install that then could not be stored had already erased the entry of another precision whose install was unfinished. The record now lists every version whose install has not finished; a finished install or a choice of the user's own files still removes it whole.
- Found while fixing it: a leftover entry of the version in use would have let a repair of that version remove the others' entries, so it drops out when the record is next written. A record that cannot be read now stops the install with a retryable error, because writing it anew would lose what it says; a damaged one is replaced.
- Records in the old form (one `root`) exist only on this unmerged branch and are not read.
- Evidence: three tests were red first (a rename that fails, a record that cannot be read, a leftover entry). Four cases with a damaged record guard the reading. Six undo checks, one part at a time, each turn a test red.
- Checks (Windows, 2026-12-31, before a rebase): all 53 repair tests pass. The related tests and all 94 files in `Tests/Architecture` were run; the architecture failures are the same 58 as before. Four related tests failed that were not on the list of known failures. Repeated on `b93e4797fe`, all four fail there too: two in `test_gguf_admission.py` and `test_real_worker_cancel_on_screen_unmount_drains_before_request_release` at random, and one case of `test_facade_retains_real_source_precedence_precision_and_omitted_defaults` every time. The cancel test failed more often with the fix (24 of 26 runs against 16 of 26), but a trace shows that it calls nothing in the changed file. Preflight passes except the Mermaid check (needs Python 3.12.11); the ruff and mypy gates pass.
- Not run: a real Parakeet model, a microphone, a meeting, Linux.

Twelfth review, 2026-12-31 (two bugs in the eleventh round, which made the record a list):
- A record that stayed behind after a version was selected (the app was stopped, or Windows refused the delete) still listed older stopped installs, so repairing one of those put it in use. What the record lists before the version in use now counts as answered, as long as that version is stored.
- A choice of the user's own files removed the record without waiting for an install that was adding itself to it, and that install could write the old entries back. Both now take a lease of their own, held only for the rewrite or the removal; the store's writer lease would make the choice wait for a whole install. If the wait runs out, the record is removed anyway, as before.
- The wider tests caught two faults in the first version of this fix. Taken outside the store's own methods, the new lease counted as new work, so an install still running when a backup starts would have failed (`test_model_native_maintenance[provision_shared]`). And `service.py` had outgrown its size budget. The lease is now a method of the store whose code is in `dependency_repair.py`.
- Evidence: both bugs had a red test first, and a third test covers the wait that runs out. A fourth, green before the fix, guards a selected version whose files are gone. Five undo checks, one part at a time, each turn a test red.
- Checks (Windows, 2026-12-31, before a rebase): all 57 repair tests and the 12 backup tests of the store pass. The related tests and all 94 files in `Tests/Architecture` were run; the architecture failures are the same 58 as before. `test_persistent_diagnostic_inventory.py` ran out of time in the busy run and passed when repeated in six parts. Related tests that failed and were not on the list of known failures were repeated on `5171cda6b5` and fail there at random too, except `test_omnivoice_second_download_after_a_cancel_can_be_cancelled_too`: it failed twice with the fix and never in 14 runs without it, but a trace shows that it calls nothing in `dependency_repair.py`. Two cases of `test_a_later_choice_outranks_an_interrupted_install` failed once in their setup, for a reason the test hides, and passed in 24 repeats each. Preflight passes except the Mermaid check (needs Python 3.12.11); the ruff and mypy gates pass.
- Not run: a real Parakeet model, a microphone, a meeting, Linux.

Thirteenth review, 2026-12-31 (one bug in the twelfth round):
- What the record lists before the version in use counts as answered. But a version stays selected when its files are deleted outside the app. If installing it again stopped after its files were stored, it looked finished and hid an older stopped install, so finishing that one counted as a repair and did not put it in use. The install now removes that old selection before it stores the files; if it cannot, it stops with a retryable error. The selection is written again when the install finishes.
- Evidence: two tests, both red before the fix. One stops the second install after the files are stored; the other makes Windows refuse to remove the old selection, and expects the install to stop, keep the older entry and work on the next try.
- Checks (Windows, 2026-12-31 and 2027-01-01, before a rebase): all 59 repair tests passed, some only when repeated, because this busy computer ran past their 0.2 s lease limit. The related tests and every test file in `Tests/Architecture` were run; the architecture failures are all among the 58 known ones. 13 related tests failed that were not on the list of known failures. Repeated twice on this fix and on `f64a3e01bd`, 12 passed every time on both. `test_reset_action_advances_revision_exactly_once` failed once more with the fix (1 of 20 repeats, against 0 of 20 without it) because a dropdown had not finished building; a trace shows that it calls nothing in `dependency_repair.py`. Preflight passes except the Mermaid check (needs Python 3.12.11); the ruff and mypy gates pass.
- Not run: a real Parakeet model, a microphone, a meeting, Linux.

Verification (branch `claude/console-dictation-prefers-parakeet` on dev `c760598803`, Windows, 2026-12-04):
- New tests: 44 pass. Behavioural negative control: `test_end_to_end_a_saved_lab_models_folder_switches_dictation_to_parakeet` goes through the real probe with only config stubbed. It fails on unchanged `resolve()` (`'faster-whisper' == 'parakeet-onnx'`) and passes with the change.
- 28 affected test files, `-n 4`: 240 reds with the change. The same ids on the base commit leave only 6 that are red with the change but not on base, and all 6 are the copy assertions above, which now pass. The other 234 are red on unchanged dev here: 187 are the `RecoveryRequired: raw_source_selection_changed` profile trap; the rest are Settings-panel `NoMatches`, `save_setting_to_cli_config` and voice-preflight failures.
- 88 targeted tests pass on the committed branch: the six copy tests, `Tests/App/test_app_lifecycle_events.py`, the boot worker census, the stagger policy, and the dictation-model suite.
- `Tests/Architecture -n 4` on the final branch: 68 failed, 1,530 passed. The same 68 ids fail on the base commit; none is new.
- `scripts/preflight.sh`: only "Canvas Mermaid generated assets" fails. It needs Python 3.12.11; this machine has 3.12.10.
- Not verified live: no app run against a real Parakeet install. The reporting user's download error is not reproduced; its raw cause was not in the log they shared.
<!-- SECTION:NOTES:END -->
