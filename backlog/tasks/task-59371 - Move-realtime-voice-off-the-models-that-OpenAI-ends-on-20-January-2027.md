---
id: TASK-59371
title: Move realtime voice off the models that OpenAI ends on 20 January 2027
status: Done
assignee: []
created_date: '2026-12-29 12:00'
updated_date: '2026-12-29 14:00'
labels:
  - console
  - voice
  - settings
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
OpenAI ends `gpt-realtime` and `gpt-realtime-mini` on 20 January 2027 (https://developers.openai.com/api/docs/deprecations, read on 2026-12-29). `gpt-realtime` is the default of the Console's Realtime engine, so realtime voice would stop for everyone who uses the default. Settings also writes the model whenever someone saves the Realtime block, so the old name is in saved settings of people who never chose it. After the date they would only see "server rejected WebSocket connection".
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Without a saved model, the Realtime engine asks OpenAI for `gpt-realtime-2.1`
- [x] #2 With a saved model that has an end date, Settings ▸ Speech & TTS says under the field when OpenAI ends it and which model to choose, and the line goes away when the field names another model
- [x] #3 The saved model is never changed by the app, and it is still requested, also after the date
- [x] #4 When the Realtime engine cannot start because a connection that asked for an ended model fails after its date, the Console message keeps the provider's reason and adds the end date and the model to choose
- [x] #5 The cost display has a price for every replacement model
- [x] #6 Settings ▸ Speech & TTS shows the saved Realtime and pipeline conversation values, not the defaults, so that a Save there does not overwrite them
- [x] #7 The User Guide names the new default and the date
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Compare the session settings that the app sends with OpenAI's reference for `gpt-realtime-2.1`.
2. Change the default and its copy in the Settings panel.
3. Keep one table of ending models, dates and replacements next to the default. Settings and the Console's connection failure both read it.
4. Add the missing price and update the guides.
5. Added after the live check: hand the Settings panel the config section that holds the saved Realtime values.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The default is `gpt-realtime-2.1`. OpenAI's reference gives it the same address and accepts every session setting the app sends. The model that writes down what the user said stays `whisper-1`; it ends on 26 February 2027 and no replacement is a plain swap, so it is separate work.

`console_voice_input.realtime_model_end_notice()` reads one table of ending models. Settings shows the sentence under the Model field and follows the field while someone types. In the Console it is added to the reason for a failed start, only after the date and only when a connection really asked for that model, so a missing microphone or key is not blamed on it. The saved name is never rewritten and is still sent, because OpenAI may move the date.

The live check found an older fault: Settings gave the panel the runtime snapshot, which has `[realtime]` and `[dictation]` only inside `COMPREHENSIVE_CONFIG_RAW`. The panel therefore showed the defaults for everyone (since TASK-32804.8), and a Save there wrote them over the saved model, voice and timing. `category_panels.py` now hands over the raw config. The mounted panel tests had not seen it because they build the panel without a snapshot.

Checked on 2026-12-29 on a scratch profile with `gpt-realtime` saved, on the branch from dev 88764bf709: the field shows the saved name with the notice and no unsaved change, typing the new name removes the notice, and the file keeps the old name until Save. Not checked: a real session with OpenAI, because that needs a key, a microphone and money. The Console message is covered by a test with a fake connection.

A failed reconnect in a session that was already running still says only "connection lost", as before.
<!-- SECTION:NOTES:END -->
