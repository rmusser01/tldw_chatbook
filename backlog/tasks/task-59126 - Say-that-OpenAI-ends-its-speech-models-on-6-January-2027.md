---
id: TASK-59126
title: Say that OpenAI ends its speech models on 6 January 2027
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 17:55'
updated_date: '2026-12-29 22:58'
labels:
  - tts
  - speech
dependencies:
  - TASK-58013
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
OpenAI shuts down `tts-1`, `tts-1-hd` and `gpt-4o-mini-tts` on 6 January 2027. These are all the models of `/v1/audio/speech`, and OpenAI names no other for that address. Chatbook uses OpenAI for speech unless another provider is chosen.

- After that day, a user with an OpenAI voice would read "TTS is not configured; open STTS Settings", or in the setup wizard "there is no speech endpoint at api.openai.com … Check Endpoint under Advanced", although nothing in the settings is wrong.
- Until then, neither Settings nor the setup wizard says that the voice is about to stop.
- The official endpoint gets `tts-1` in place of every other model name, so not even a newer OpenAI model could be used by typing its name.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 From 6 January 2027 (UTC), when OpenAI refuses one of the ended models, Console, the Speech Lab, the audiobook pane and the setup wizard say that OpenAI has ended it and what to choose instead
- [x] #2 Other failures (a rejected key, too many requests, an outage, a custom server) keep their own message
- [x] #3 Settings and the setup wizard name the date where OpenAI's voice is set up, before and after it
- [x] #4 No request is held back because of the date, and custom OpenAI-compatible servers work as before, also with models named `tts-1` and `tts-1-hd`
- [x] #5 The official endpoint gets the model name as the user typed it
- [x] #6 The user guide says what is true after the date
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Read OpenAI's deprecation, speech guide and reference pages again.
2. Write failing tests with a set clock: the backend through a fake service, the shown messages, the wizard's texts and the Settings form.
3. Turn OpenAI's refusal of an ended model into one clear error where all callers get it, and show that text.
4. Put the date in the Settings form and in the wizard's line about OpenAI. Stop replacing model names.
5. Check in the running app without sound, then update the user guide.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
From 6 January 2027, someone with an OpenAI voice reads "OpenAI ended its speech models on 6 January 2027. Choose another provider or voice profile, or point OpenAI at a compatible server in Settings ▸ Speech & TTS."

- **What OpenAI says** (read on 2026-12-29): all models of `/v1/audio/speech` end that day. The replacement it names, `gpt-realtime-2.1-mini`, works only on `v1/realtime`. No page says which HTTP status an ended model gets.
- **The request is always sent**, because OpenAI may move the date. Only OpenAI's own refusal (400, 403, 404 or 410) of an ended model, on or after the date in UTC, becomes the new error in `TTS/backends/openai.py`. Every caller uses that backend, except the wizard, which sends its own sample and has its own text.
- **PCM voices:** Console plays PCM live and reported any failure of the source as "TTS playback failed; retry". `PumpResult` now carries the exception, and an error that already has its own text shows that text. This also helps the other providers.
- **Wizard:** the line about OpenAI and the failed test go by the address, not by the chosen service, because another model or voice under Advanced turns OpenAI into "Custom".
- **Model names are no longer replaced** at the official endpoint. The voice check stays for `tts-1` and `tts-1-hd`, the only models whose voices are known.
- **Defaults stay as they are.** OpenAI has no better model for this endpoint, and the wizard starts on "No voice for now". Which service new users should start with is the user's decision.
- **Checked** in the running app (scratch profile, clock set, OpenAI replaced by a local answer, no sound): Console, the Speech Lab and the wizard after the date, and the wizard before it.
- **Known limits:** after the date, a 400 or 403 with another cause is also reported as the shutdown. So is a mistyped model name in the wizard. Any other OpenAI address than `api.openai.com` counts as a custom server, as before, and keeps the old messages. Hands-free conversation goes on as text without a reason, as it does for every speech failure.
- **Not part of this:** the Realtime API needs a WebSocket client, and OpenAI warns that its models may change the wording. OpenAI's transcription and realtime voice models end later (26 February and 20 January 2027).

Modified: `TTS/openai_compatible_config.py`, `TTS/backends/openai.py`, `Audio/streaming_sink.py`, `Event_Handlers/TTS_Events/tts_events.py`, `UI/Wizards/first_run_voice_status.py`, `Widgets/Settings_Widgets/speech_tts_settings_panel.py`, their tests, two size limits (+4 and +8 lines) and the user guide pages `openai-compatible-tts.md`, `First_Run_Setup.md` and `settings.md`.
<!-- SECTION:NOTES:END -->
