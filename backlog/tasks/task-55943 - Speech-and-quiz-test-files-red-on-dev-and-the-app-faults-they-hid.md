---
id: TASK-55943
title: Speech and quiz test files red on dev and the app faults they hid
status: Done
assignee:
  - '@claude'
created_date: '2026-12-28 20:49'
updated_date: '2026-12-28 21:46'
labels:
  - testing
  - study
  - speech
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Five test files fail on dev, and no CI lane runs them unless a PR touches them: the Speech Playground pane, speech synthesis wiring, TTS backend admission, Study quizzes and audio player files. Most failures are the test-setup fault of TASK-45911. Under them sit a crash in Study's Quizzes section, a Windows audio hand-off that opens a different path from the one it checked, and a few outdated tests.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The five files pass whole, each alone and all together in one process
- [x] #2 Quitting the app, or opening another Study section, while Quizzes loads ends quietly
- [x] #3 Opening Quizzes lists each question of the selected quiz once, and picking another quiz during a load lists only that quiz's questions
- [x] #4 Coming back to Quizzes during an attempt starts without that attempt, as before
- [x] #5 The Windows audio hand-off opens the resolved file it checked
- [x] #6 Each app fault has a test that fails without its fix
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Count each file's failures on dev, then check that none of them writes the shared config.
2. Mark the files `bootstrap_profile`, as TASK-45911 describes, and look at what stays red.
3. For each remaining failure, find out whether the app or the test is wrong, and fix that side.
4. Give each app fault a test and show it red without the fix.
5. Run the files alone and together, then the checks CI selects.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**The setup fault.** Files that only read config now carry the `bootstrap_profile` marker (TASK-45911). A probe that logs every write to `config.toml` saw none from any test in them. `test_speech_live_render_defects.py` had the same 5 failures and joined them, because CI runs it when the pane tests change.

| File | Failed before (dev 097186b3c3) | Failed after | Tests |
|---|---|---|---|
| `Tests/UI/test_speech_playground_pane.py` | 46 | 0 | 62 |
| `Tests/UI/test_speech_synthesis_wiring.py` | 2 | 0 | 7 |
| `Tests/UI/test_tts_backend_playground_admission.py` | 7 | 0 | 42 |
| `Tests/UI/test_study_quizzes_screen.py` | 15 | 0 | 16 |
| `Tests/TTS/test_audio_player.py` | 5 | 0 | 42 |
| `Tests/UI/test_speech_live_render_defects.py` | 5 | 0 | 5 |

All six also pass together in one process (182 tests with the new file).

**Quizzes: the app was wrong.** The `MountError` came from a refresh that outlived its panel, and most refreshes should not have run at all.
- `_suppress_quiz_change_events` never suppressed anything. The picker's `Changed` is handled after the flag is down again, so every refresh ran twice and could list each question twice. `Select.prevent` replaces it.
- A refresh that resumed after the app began to quit raised `MountError`; one that resumed after the user opened another Study section raised `NoMatches`. Both ended the app. The Flashcards guard for this (`_quiet_when_swapped_out`, TASK-34751) now serves both controllers through `SUB_VIEW`.
- The second refresh had two useful side effects, which are now explicit. It ended an unfinished attempt when the panel came back: `refresh_quizzes` does that. It kept a pick made during a load waiting its turn: `refresh_questions` now takes a lock, as `refresh_cards` does (TASK-33007). Without the lock the list mixed both quizzes' questions, and Delete goes by row number. An attempt-history answer that arrives after another quiz was picked is dropped.

**Audio hand-off: the app was wrong.** On Windows, `hand_off` checked the resolved path and then opened the path as given. The fix was written in 43a7ec7dc1, but only its test reached dev. `can_hand_off` now returns the path to open.

**Outdated tests.** AllTalk's default voice is `alloy` on purpose since TASK-32152. The player launches the executable its probe found, not the bare name. The Speech host stand-in lacked `query`.

This does most of TASK-34752, which had described the overlap without reproducing it; what is left is noted there.

`Tests/UI/test_study_quizzes_quit_mid_refresh.py` is new. Each of its tests was seen failing without its fix.
<!-- SECTION:NOTES:END -->
