---
id: TASK-64963
title: Make setup's Cloud choice transcribe Library audio and video with OpenAI
status: Done
assignee: []
created_date: '2026-12-29 18:00'
updated_date: '2026-12-29 18:00'
labels:
  - library
  - ingest
  - voice
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
First-run setup offers a cloud engine and says that audio and video files then go to OpenAI. They never do: an import with the transcription provider on Auto turns a configured `remote-whisper` into faster-whisper, and hands it the saved model name `whisper-1`, which faster-whisper refuses. The import form has no other way to choose the cloud engine, so the choice breaks imports instead of enabling them. The same holds for someone who configured a Whisper server of their own.

OpenAI also ends every transcription model the app names (`whisper-1` and the `gpt-4o` ones on 26 February 2027, https://developers.openai.com/api/docs/deprecations, read on 2026-12-29). The replacement, `gpt-transcribe`, takes other request fields, so it is not a plain change of name. The user decided on 2026-12-29 that Cloud should work.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With a cloud engine or a Whisper server of the user's own saved and turned on, a Library import with the provider on Auto sends the audio there, and the line beside Start says where the audio goes and with which model
- [x] #2 Translation, the VAD filter and speaker diarization still run on this computer under Auto, and the line beside Start says why
- [x] #3 A faster-whisper import or retry never gets an OpenAI model name
- [x] #4 Setup's Cloud choice saves `gpt-transcribe`, and a request for it to OpenAI has the fields OpenAI documents for that model
- [x] #5 A recording over OpenAI's upload limit is sent in parts and comes back as one transcript
- [x] #6 The import works when the config file is encrypted, and the key is only ever sent to the server it belongs to and does not appear in logs or saved jobs
- [x] #7 Without an OpenAI key, Start explains what to do and queues nothing; a failed cloud import offers Retry and Retry with faster-whisper
- [x] #8 With a saved model that has an end date, setup and the import form say when OpenAI ends it and what to choose; after the date a refused import says so; the saved name is still sent and never changed by the app
- [x] #9 A server that is not OpenAI's gets the same request as before, also for a model called `whisper-1`
- [x] #10 The User Guide describes the above
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Let the batch router resolve Auto to a configured `remote-whisper`, with the same fallbacks to faster-whisper that Parakeet MLX has, plus diarization.
2. Read the server and its model when a file starts, not when it is queued, so that a retry uses a corrected setting.
3. Resolve the key in the app process and pass it, tied to its endpoint, to the import process, which has no config password.
4. Put what only OpenAI's endpoint needs (fields, size limit, end dates, refusals) in one small module.
5. Change setup's model and wording, and update the guides.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A Library import on Auto now follows `default_provider = "remote-whisper"` when that server is turned on. The router keeps translation, the VAD filter and diarization on this computer, and the form's line says why.

- `Local_Ingestion/openai_transcription.py` (new) holds what only OpenAI's own endpoint needs: the model that stays, end dates, request fields, parts for long recordings, and readable refusals. Every rule is skipped for another address, so a custom server gets the same request as before, also for a model called `whisper-1`.
- The address and the model are read when a file starts, not when it is queued, so Retry uses a corrected setting.
- The import process never has the config password, so the app resolves the key and passes it with the endpoint it belongs to; the process ignores it if the endpoint has changed since. It is a `SecretStr`, and OpenAI's answer to a wrong key (which quotes part of the key) is no longer logged.
- An OpenAI model name never reaches faster-whisper, also for jobs saved before this change; Auto and Retry use `base`.
- `remote-whisper` is Auto's own answer and not a value the form accepts.
- Long recordings are cut at a quiet moment, at most 20 seconds before ten minutes. If one part fails, the import fails and a retry sends all parts again.

Not covered: live speech in a realtime session still asks for `whisper-1` (it ends on the same day; changing it needs one test with a real key). Research jobs and jobs restored after a restart skip the Start check, so without a key they fail with OpenAI's refusal. No request was made to OpenAI: the fields follow its documentation, read on 2026-12-29.

Checked against `origin/dev` `0dd8cc6063` on 2026-12-29: the real app on a scratch profile with a local stand-in server (audio import through the form), a spawned import process with an encrypted config (audio and video), and the OpenAI profile with all outside network blocked (summary line, end-date notice, failure row with both retries; setup's Speech step keeps `whisper-1` and says when it ends, and choosing Cloud there saves `gpt-transcribe`).
<!-- SECTION:NOTES:END -->
