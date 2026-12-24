---
id: TASK-45821
title: 'Kokoro voice mixer: blended voices, saved and starter mixes, Speech mixer
  view'
status: Done
created_date: 2026-12-10 23:11
labels:
- tts
- speech
priority: medium
updated_date: 2026-12-11 07:33
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Port soundglade/kokoro-voice-mixer (MIT) to chatbook, matching tldw_server PR #4466: people blend Kokoro voices into their own voice, and seven starter mixes ship by default, for those who want neither the stock voices nor voice cloning. This replaces the existing Voice Blends feature, which never produced a blended voice (two disconnected stores, silent af_bella fallback, audio layering on ONNX). Design: Docs/superpowers/specs/2026-12-10-kokoro-voice-mixer-design.md.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A Kokoro request whose voice is a recipe (e.g. af_nicole+af_aoede(0.2)) or a mix: ID speaks one blended voice on ONNX and PyTorch; unresolvable mixes and malformed recipes fail with a clear error instead of a fallback voice
- [x] #2 Recipe grammar, validation verdicts and the seven starter mixes match tldw_server exactly
- [x] #3 People can create, edit, rename, duplicate and delete saved mixes; deleted mixes leave voice lists but keep speaking where already stored
- [x] #4 Blends saved by the old Voice Blends view become mixes without loss, and stored blend: selections keep working
- [x] #5 Starter and saved mixes appear in every live Kokoro voice picker (playground, both audiobook pickers, Settings default voice), and a newly saved mix is selectable without restart
- [x] #6 A Voice Mixer view (Speech sidebar row, Voice tools button, playground link when Kokoro is selected) lets people build, preview, surprise-me, save and use a mix
- [x] #7 The old mixing switch, voice:weight grammar, audio-layering path and engine blend store are removed, with backup/recovery fence coverage preserved
- [x] #8 Lab user guide documents the mixer, recipe syntax, starters (with MIT credit) and delete behaviour
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Summary: ported soundglade/kokoro-voice-mixer (MIT) to chatbook, matching tldw_server PR #4466. Kokoro now blends voice styles (ONNX and PyTorch) for any recipe or `mix:` voice; seven starter mixes ship; saved mixes live in the profile's kokoro_voice_blends.json and appear in every Kokoro picker; a Voice Mixer view replaces the Voice Blends view. Spec: Docs/superpowers/specs/2026-12-10-kokoro-voice-mixer-design.md; plan: Docs/superpowers/plans/2026-12-10-kokoro-voice-mixer.md.

What changed
- Mix core (TTS/kokoro_voice_mix.py): server-identical grammar, validation, format_recipe and blend math (numpy and torch); the 7 starters copied verbatim; known voices are chatbook's 54.
- Engine (TTS/backends/kokoro.py, kokoro_pytorch.py): one resolver (mix: / blend: / recipe / plain voice) on both streaming paths. ONNX blends get_voice_style arrays and passes a float32 style to create_stream; PyTorch blends the loaded packs; the base voice sets the language. Unresolvable voices raise TTSOperationError(request_invalid, non-retryable); the af_bella fallback is gone. Removed: KOKORO_ENABLE_VOICE_MIXING everywhere, the voice:weight grammar, _generate_mixed_voice (audio layering), the engine blend store with its 8 hidden defaults, and the @voice_files.call wrapper on Kokoro's __init__. The five fence tests that rode on the store were ported (Tests/TTS/test_loose_voice_finite_operations.py).
- Store (TTS/kokoro_voice_mix_store.py): v1 format in the same file; reads never write; old blends converted in memory (SHA-1-derived ids, legacy_key, " (2)" name clashes); the first save keeps the raw old entries under legacy_blends; an unreadable file is never overwritten.
- Pickers: legacy_catalogs.legacy_voice_options feeds the playground, the audiobook narrator and per-character pickers and the Settings default voice; stored blend: selections map to their mix; mix IDs and recipes are Kokoro-only.
- UI: UI/Speech/voice_mixer_pane.py + voice_mixer_model.py (build, shares, base voice, speed, Surprise me, recipe field, in-place Preview, Save / Save as new / Duplicate / Edit / Delete / Use, unsaved-edits report to the backup check); Speech sidebar row, Studio TTS Preferences Voice tools button, playground "Mix a voice" link. VoiceBlendsPane, VoiceBlendDialog and the blend import/export code are deleted.
- Docs: Docs/User_Guide/lab.md "Speech: Kokoro voice mixer"; stale blend passages in Docs/Development/TTS/TTS-Implementation-Summary.md, TTS_MODULE_GUIDE.md and Docs/Features/Speech-Services-Guide.md.
- Cleanups: the orphaned kokoro_ui_blend_file import (ruff F401) and the unread KOKORO_VOICE_BLENDS_DIR key in Kokoro test configs and scripts/validate_live_tts.py are gone; recovery/backup code that names the old path on disk is kept.

Decisions that changed behaviour (controller rulings)
- R14: the audiobook narrator's Kokoro default is af_alloy (the app-wide Kokoro default) instead of af_bella, for users who never picked one.
- R17: a Settings default voice stored as blend:<name> shows there as "blend:<name> (custom)"; the engine still speaks the converted mix (documented in lab.md).
- R21: every resolved ONNX voice, single voices included, is checked against the installed voice file -> request_invalid; an old voice:weight literal is request_invalid (never parsed as a mix).
- R16: the cross-provider "Kokoro-only" check needs is_recipe AND the full recipe syntax, so a malformed recipe typed for another provider reaches that provider's own error.
- R5 / R11: a bad mix: ID shape reports "Voice mix not found"; v1 load validates id/name/legacy_key/deleted shapes; a blank old blend key becomes "Untitled blend" keeping its legacy_key; upsert keeps legacy_key.
- R18: Edit or Duplicate with a dirty draft asks "Discard unsaved changes?"; leaving the view still discards silently (spec).
- R12 / R19: the mix store is imported at call time in STTS/settings modules (pre-import payload unchanged); boot-budget snapshots were not refreshed.
- R10: the archived QA script Docs/QA/.../validate_linux_onnx.py keeps its old keys.
- Task 9 fix: the mixer probed Kokoro's install from an unfilled cache (speech_local_dependency_availability() without refresh=True), so in the real app Preview read "Local Kokoro isn't installed" while the playground said ready. Now refresh=True like every other Speech readiness check; regression test test_preview_probes_the_kokoro_install_itself.

Files: tldw_chatbook/TTS/{kokoro_voice_mix.py, kokoro_voice_mix_store.py, backends/kokoro.py, kokoro_pytorch.py, legacy_catalogs.py, voice_blend_paths.py, TTS_Backends.py, loose_voice_lifetime.py}; tldw_chatbook/UI/Speech/{voice_mixer_pane.py, voice_mixer_model.py, speech_settings_pane.py, speech_settings_mixin.py, speech_catalog_mixin.py, speech_playground_pane.py, settings_speech_tts.py, speech_settings_{contracts,group,model}.py}; UI/STTS_Window.py; UI/Screens/stts_screen.py; Widgets/Settings_Widgets/speech_tts_settings_panel.py; Widgets/TTS/character_voice_widget.py; Widgets/voice_blend_dialog.py (deleted); Backup_Recovery/unsaved_editors.py; config.toml; CSS bundles; tests under Tests/TTS, Tests/UI, Tests/Backup_Recovery; censuses and the diagnostic inventory.

Verified (feat/kokoro-voice-mixer at 8d2f80542c plus the Task 9 commits, 2026-12-10)
- Suites (Tests/TTS, Tests/Backup_Recovery, Tests/Performance and the nine Speech UI files, -n auto, load ~25-30): 14367 passed, 505 failed, 114 errors, 170 skipped. Of the 619 failing nodes, 617 exist on origin/dev 39e8d85d58: run there, 595 fail the same way (mostly the local-only RecoveryRequired raw_source_selection_changed class) and 22 Backup_Recovery nodes passed; those 22 also pass when re-run on the branch (load flakes). The 2 nodes absent on dev (test_kokoro_validation.py::TestKokoroValidation::test_recipe_voice_blending, test_speech_profile_navigation.py::test_voice_mixer_opens_as_an_ordinary_view_without_back) replace older tests and fail alone with that same RecoveryRequired, as every sibling in their files does on dev.
- Pre-existing, also on dev: Tests/Performance first-send warm-up 203 > 202, ui_ready census 1042 > 1041 (both trees, run alone), boot CSS 609,286 B on the branch vs 609,623 B on dev (limit 608,090). Tests/CI test_ci_queue_pressure_contract (2) fails on the branch's base and passes on origin/dev (fixed there by 669a68ee19); a rebase picks it up.
- Gates: ./scripts/preflight.sh all passed; ruff --select F on changed files clean; Tests/lint/ruff_gate.py RATCHET OK; check_markup_interpolation OK; R2 grep (voice_mixing) shows only the old-key test and Docs history.
- Live check (verify skill, tmux, sandboxed scratch HOME, real ONNX model.onnx + voices-v1.0.bin from tldw_server2): the playground showed "Mix a voice" under the text box with Kokoro selected and "Kokoro (Local) is ready". Lab > Speech > Voice Mixer opened from the sidebar row and from the link. A seeded old-format blend ("Old Narrator") was listed under My mixes and its file stayed byte-identical through reads. Duplicate on Grace saved "Grace copy" (rows Nicole 83% / Aoede 17%); two + presses gave 77% / 23% and recipe af_nicole+af_aoede(0.3). Preview went "Generating preview..." to "Playing preview." in about 8 s (log: 13.46 s of audio, voice=af_nicole+af_aoede(0.3)); a second Preview during the next one said "A preview is already being generated.". Save wrote the v1 format with legacy_blends kept and Old Narrator's SHA-1 id e375d7d00415. The playground voice list ended with the seven starters, "Grace copy · mix" and "Old Narrator · mix"; Generate with Grace copy (WAV) gave "Ready · WAV ... Voice: mix:9504000a4e57", Play showed "Playing current result..." then returned to Ready. Use on Old Narrator switched the playground to Kokoro with that mix and it generated (9.24 s audio). The AudioBook narrator list (default Alloy) and Settings > Speech & TTS voice list also showed the starters and both mixes. MP3 generation failed in conversion because pydub is not installed in this venv (unrelated to mixes). Before the Task 9 fix the mixer showed "Local Kokoro isn't installed" here. No writes to ~/.config/tldw_cli or ~/.local/share/tldw_cli.
- Final whole-branch review (2026-12-11, rebased onto dev de1e1eca1b): server parity byte-identical against tldw_server PR #4466 head 0fa74a0fbd. Fixed after it:
  - a saved recipe must re-parse, as on the server, so a 10,000:1 weight ratio (written as `1e-05`) is refused at save and skipped on migration;
  - the store reader treats an OverflowError as an unreadable file, and an old blend named "format" no longer passes for the new format;
  - `unique_mix_name` falls back to "Untitled mix";
  - mixer steps never move against the button pressed;
  - Edit/Duplicate build the draft after the discard prompt;
  - saving a mix another instance deleted saves it as a new mix;
  - old `voice:weight` text fails as request_invalid on PyTorch before any I/O;
  - Settings escapes stored values in its "(custom)" labels;
  - a stale row Changed is ignored;
  - Preview follows the engine's ONNX-to-PyTorch fallback;
  - the boot-budget snapshots drop the deleted dialog's modules and CSS (only those entries).
- Follow-up: the playground status row, the Settings dependency rows and the Speech status chip still check only the ONNX runtime. They are display-only and unchanged from base.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
