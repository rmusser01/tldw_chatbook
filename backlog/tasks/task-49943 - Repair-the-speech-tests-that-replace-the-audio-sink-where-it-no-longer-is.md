---
id: TASK-49943
title: Repair the speech tests that replace the audio sink where it no longer is
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 15:14'
updated_date: '2026-12-28 11:16'
labels:
  - tests
  - tts
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two test files have failed on `dev` since PR 4035 (2026-12-10) moved the audio sink to `tldw_chatbook/TTS/audio_output_runs.py`: `Tests/TTS/test_console_audio_cpp_native.py` (2 tests) and `Tests/integration/test_pocket_tts_character_roleplay.py` (all 4). They still replace the sink in `tts_events`. No CI job names either file, so nobody noticed, and a PR that touches one gets a red required check for a reason it did not cause.

With the replacement pointed at the right module, two of the tests still fail. They guard streaming a spoken reply, and the whole way from first-run setup to a character that speaks and can be stopped. So it must first be settled whether those tests are out of date or the app broke.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 For each of the two tests that still fail with the right replacement, it is shown whether the test or the app is wrong
- [x] #2 Every test in `Tests/TTS/test_console_audio_cpp_native.py` passes
- [x] #3 Every test in `Tests/integration/test_pocket_tts_character_roleplay.py` passes within CI's limit of 180 s per test
- [x] #4 No check is dropped or loosened, and the repaired tests fail when the app behaviour they guard is broken on purpose
- [x] #5 Neither file opens an audio device or starts a system audio player
- [x] #6 Stop and Speak in a message's header act on that message, also when it is not selected
- [x] #7 The header shows a changed speech state by itself, also in a chat where nothing else happens
- [x] #8 The two files with the new tests pass when each runs alone in a fresh process, as CI runs them
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce both files on plain `dev`, then with only the replacement target corrected, and read the errors the app swallows.
2. Compare each failure with how the app wires the handler and the wizard, and find the commit that changed it.
3. Bring the stale setup and steps up to date, reusing the fakes other tests already use.
4. Break the app on purpose in a throwaway copy to see that the tests notice.
5. Run both files completely, locally and in CI on Linux.
6. Repair the two faults in a message's header that the journey uncovers, as approved on 2026-12-26: forward its buttons, and let a changed speech state repaint it. The third fault, in the settings code, gets a task of its own.
7. Once that one is on `dev`, rebase and run everything again.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Both tests were out of date. Behind that, the second one shows three faults in the app; its expectations are right and stay. Two of the faults are repaired here, as approved on 2026-12-26. The third was in the settings code and is repaired on `dev` (PR 4524).

- **`test_a_sink_eligible_wav_response_streams_live_and_deletes_its_artifact`**
  - A spoken reply now reserves its turn in the app's shared audio output (`9ec50c6143`, merged with PR 4035). The app is the only place that builds the handler, and it always gives it that output (`app_speech.py`).
  - The file's `_Handler` had no app, so the reservation raised `AttributeError: 'TTSEventHandler' object has no attribute 'app'`, which users see as "Unexpected TTS generation failure; retry". It now carries an `AudioOutputOwnership`, as in the other speech tests.
- **`test_clean_profile_character_roleplay_uses_pocket_tts`** was out of date before PR 4035; the patch error only hid it. What changed in the app, and what the journey does now:
  - `7209a6e6c9` (2026-08-25): quick setup always shows Protect between Voice and the summary. The journey passes it.
  - `55f6848384` (2026-10-04): the Voice step opens on "No voice for now", and its status no longer says "Verified". The journey picks PocketTTS and waits for "Played the sample". That is stricter: the old word also appeared in "Verified, playback failed".
  - `8c434090e8` (2026-10-29): an import counts as overtaken when Roleplay opens its first character meanwhile, and is then not selected (until PR 4517 its row was missing as well). The journey waits for that first selection before it imports.
  - September 2026: a send also reads llama.cpp's own settings in the background (`GET /props`). The journey allows exactly those two addresses; any other request still fails it.
  - PR 4035: the app ends a live reply through the sink's `retire()`, which also confirms the end. The journey's fake sink had none; the app hides that error, but treats its audio output as blocked from then on. The fake now has `retire()`, as the real one does.
  - Three waits were missing, which shows on a busy machine:
    - The journey asked for Roleplay before the app had handled the finished setup. Such a request, posted straight to the app, can overtake the setup's result, and Home then replaced Roleplay. A real key or click cannot overtake it. The journey now lets the app handle the result first.
    - The consent dialog counts as open a moment before its buttons exist, and a message is on the screen a moment before its text is. The journey waits for the button and for the text.
  - Its end is stricter now. A sink that the app gives up on (7 s after the last sound with this fake) looked the same as one that was stopped. The fake now reports a longer buffer, so the app does not give up while the test waits, and after Stop no file may have reached the file player.
- **Repaired in the app: Stop in a message's header.** While a reply is read aloud, its header has the only Stop that works without selecting the reply (`8ae87242a2`).
  - **Its buttons did nothing.** `f0df0b9b8f` (2026-08-14) gave them ids of their own, `console-message-speech-action-...`, and taught the message handler to read them. `ChatScreen.on_button_pressed` forwarded only `console-message-action-...`; now it forwards both. In all four runs that got this far, three on a Mac and one on Linux (CI), the app was still playing the reply 20 s after the press.
  - **The header did not change in a quiet chat.** Since `c6d91555a4` (2026-10-14) the transcript is repainted only when one of a list of inputs has changed. The speech state is now on that list (`transcript_gate_inputs`).
  - No test noticed. The header's tests only look at it, the tests of Stop build their own button and call the handler directly, and no CI job names this journey. Two small tests now cover both; one follows a mouse click on Stop until the header says "Stopped". That file had no `bootstrap_profile` marker, which its older tests need as well.
  - **Three waits in that file's older tests were wrong**, so these could fail at random. CI runs the whole file for this PR, so they are repaired here:
    - The star test puts rows of its own into the left rail, and the Console's last start-up refresh put the real ones back about 0.1 s later: 19 of 24 fresh runs failed, here, on `dev` and on the old base alike. The file's shared helper now waits for the end of the start-up, as `test_console_workspace_context_rail.py` does since TASK-42148, and checks that the rows stayed. All six tests that use the helper pass with one late refresh forced; the old helper fails, and so does the wait without the check.
    - The star test also waited with `workers.wait_for_complete()`. The star repaints the rail, which can replace a running worker there, and that wait then raises `WorkerCancelled`. Never seen in a normal run, but with that worker slowed down to 0.3 s on the Mac's slow cores it failed 3 of 3 times. It now waits for the star's own worker only: 4 of 4 pass. It still fails when the star or its removal is not saved, when one choice toggles it twice, and when that worker crashes after the write.
    - The session tab test failed once, in a run on `dev`'s app code (`NoMatches: #console-session-tab-…`): it asked for a tab before the strip had built it. It now waits for it, as `_close_tab_button` in the same file does. With a strip that mounts its tabs 0.3 s late, the old test fails and the new one passes, 2 of 2 times each.
    - The whole file passed 10 of 10 times on the Mac's slow cores (`taskpolicy -b`, 2.5 to 4 times slower), twice in its final form.
  - Checked with mouse clicks in the running app (scratch profile, fake model, silent stand-in for the player). Before: while the reply played, the header stayed empty in one run, with no Stop anywhere on the screen, and in another stayed on "Generating", with its Stop switched off. After: "Playing"; Stop ended the player at once and the header said "Stopped" within 0.6 s; Speak there started the reply again. The same with no message selected.
- **Repaired separately (TASK-50917, PR 4524, on `dev` since 2026-12-28): the first spoken reply of a new profile was often lost.** Every save emptied the settings in memory for a moment. The app saves "first send completed" just when it looks up the voice for that reply. The voice store then counted as unavailable (`TTS/profile_source.py`, `b5251e9a6e`), and the reply was not spoken, or "Use global voice?" opened. Three of four traced runs on a busy Mac. With it on `dev`, the journey passed 14 of 14 times, 10 of them on the Mac's slow cores.
- **No real sound:** the wizard hands its sample to a system player, on a Mac the real `afplay`. The journey uses the shared fake player (`capture_file_playback`) and checks that exactly one sample reached it.
- **Results** (2026-12-28, on a Mac, on top of `dev` `a44dfdaf34`, each file alone and complete): 28 of 28 pass in `test_console_audio_cpp_native.py`, 4 of 4 in `test_pocket_tts_character_roleplay.py`, and 33 of 33 in the two files with the new tests for Stop. Before the rebase CI on Linux passed all of them (`bf56b0e9a1`), the longer test in 26 s. In the running app on the new base, Stop in the header ended the player at once and the header said "Stopped" after 0.2 s, with the reply selected and with nothing selected. Each of these deliberate breaks fails the test that guards it, at the right check (the first one tried again on the new base):
  - Stop's repair is missing, or only one of its two parts is there.
  - Stop is accepted and the header says "Stopped", but the sound goes on.
  - The wizard says it played the sample, but plays nothing.
  - A WAV above the size limit is streamed anyway, or a WAV that was played live is not deleted.
- **Neighbouring files:** 1,338 tests in 38 files, both size ratchets included. 8 fail, none because of this change; `dev` has the same 8. 4 lack the `bootstrap_profile` marker and pass with it, 3 are the canvas tests below, and `test_no_timer_path_update_defaults_to_layout_true` has been red since PR 4233 (PR 4367 has the missing line).

Found along the way, not part of this task, and still open on `dev` on 2026-12-28:

- `Tests/UI/test_console_readback_lifecycle.py` (4 tests) lacks the `bootstrap_profile` marker.
- `test_shared_evidence_change_refreshes_the_console_once` (`Tests/UI/test_console_endpoint_discovery.py`) failed once in CI with `assert 3 == 1`, and passed when that job ran again. It counts every attempt at a refresh, but the app postpones one on purpose while another thread holds the storage lock. With that lock held for 50 ms it fails on `dev` in the same way.
- `test_late_canvas_compile_refusal_cannot_replace_stale_draft` (3 cases in `Tests/UI/test_console_message_controller.py`) fails with `canvas_base_unavailable`: its test app has no database, which an import into a normal chat's canvas needs.

Repaired on `dev` since: the other users of the old sink (PRs 4495 and 4520), the missing row of an overtaken import (PR 4517), and the marker in `Tests/UI/test_console_transcript_region.py` (TASK-49460).
<!-- SECTION:NOTES:END -->
