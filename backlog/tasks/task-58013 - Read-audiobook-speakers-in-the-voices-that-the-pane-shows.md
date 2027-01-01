---
id: TASK-58013
title: Read audiobook speakers in the voices that the pane shows
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 02:20'
updated_date: '2026-12-29 02:20'
labels:
  - tts
  - speech
  - bug
dependencies:
  - TASK-57231
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In Lab ▸ Speech ▸ AudioBook/Podcast, an audiobook with Enable Multi-voice on does not always use the voice that the Voice Assignment group shows for a speaker.

- Five of the eleven OpenAI voices on offer are read in Alloy: Ash, Ballad, Coral, Sage and Verse. Detect hands the voices out in order, so the first four speakers sound the same.
- "Use Narrator Voice" goes to the speech service as a voice named `narrator`, which OpenAI's backend replaces with Alloy and ElevenLabs' with its default voice.
- A speaker without a voice shows Narrator, but the generator picks a voice of its own. With Kokoro it sends `default`, a voice Kokoro doesn't have.
- After a change of provider, choosing a speaker whose voice the new provider lacks leaves the previous speaker's voice in the list, where Save would store it. The old provider's voice still goes to the new one.
- Detect and the generator look for speakers in different ways. Detect lists the speaker of `Anna: "Hello."`, whom the narrator then reads, and never lists the one of `"Hello," Anna said.`, who then cannot be given a voice.
- One unclosed quote, which novels leave whenever a speech runs over several paragraphs, makes the narrator read speakers named after it. In `"No," said Ann, "never."` the narrator reads the second half.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every OpenAI voice on offer is one that both `tts-1` and `tts-1-hd` accept, and reaches the official endpoint unchanged
- [x] #2 A speaker with "Use Narrator Voice", and one without a voice, is read in the narrator's voice
- [x] #3 A speaker whose voice the current provider lacks shows Narrator in the table, the details and the list of assignments, and is read in the narrator's voice; the earlier voice is back after a change back to its provider
- [x] #4 Every speaker that Detect lists is read in the voice shown for them, and every speaker the generator can voice is listed
- [x] #5 Each fault has a test that fails without its fix and checks the voice that reaches the speech service
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Check in OpenAI's documentation which voices each model accepts.
2. Write failing tests: each offered voice through the real backend with a recorded HTTP request, speakers without a voice through the generator, a change of provider in the widget, and one run from the pane to the recorded request.
3. Keep one list of OpenAI voices, for the backend and every place that offers them.
4. Resolve "narrator" and a missing voice in the generator, and a voice the provider lacks in the widget.
5. Let Detect use the generator's search for speakers.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
With Enable Multi-voice on, every speaker is now read in the voice that Voice Assignment shows.

- **OpenAI's voices:** OpenAI's guide (read on 2026-12-28) gives `tts-1` and `tts-1-hd` the same nine voices: Alloy, Ash, Coral, Echo, Fable, Onyx, Nova, Sage and Shimmer. `OPENAI_VOICES` in `legacy_catalogs.py` holds them. The backend, the audiobook group with its narrator list, the Speech Lab, Settings and the setup wizard all use that list; the hand-kept copies are gone.
- **Ballad and Verse are no longer offered.** Neither model accepts them, and the official endpoint always read them in Alloy. A saved one stays in Settings as "(custom)". A custom endpoint that has them still gets them, but the Speech Playground, which has no field for other names, only shows a saved one.
- **The narrator:** the generator replaces "narrator" and a missing voice with the narrator's voice. Its own default voices are gone.
- **A change of provider:** the widget shows and passes on Narrator for a voice that the provider lacks. It keeps the assignment, so going back brings the voice back.
- **One search for speakers:** Detect uses the generator's `CharacterDetector`, which also learned `Anna: "Hello."` and `"Really?" Anna replied.` from the old Detect. Without this, the narrator rule would have left `"Hello," Anna said.` with no way to get a voice.
- **Which quote belongs to whom:** a pattern now always needs a speaker, and only a listed one takes a quote. That fixes texts with an unclosed quote. After a line break, `Bob said, "Yes."` takes the quote that follows, unless a comma ends the one before. A split line goes to its speaker whole.
- **Known limits:** a word before a colon is listed as a speaker, unless it is on a short English list of labels (`Note`, `Warning`, `Example`, `Quote` and the like, `_LABELS` in `audiobook_generator.py`), which the narrator reads. Only straight quotes count.
- **Checked** with 24,000 random texts of six paragraphs each, half with an unclosed quote: no quote was read in a wrong voice. In the running app (scratch profile, HTTP replaced by a recorder, no sound), a WAV made after changing the provider to ElevenLabs and back used the voices shown.
- **Not part of this:** OpenAI shuts down `tts-1`, `tts-1-hd` and `gpt-4o-mini-tts` on 2027-01-06 and names no replacement for `/v1/audio/speech`.

Modified: `TTS/audiobook_generator.py`, `TTS/backends/openai.py`, `TTS/legacy_catalogs.py`, `Widgets/TTS/character_voice_widget.py`, `UI/STTS_Window.py`, `UI/Speech/speech_settings_mixin.py`, `UI/Wizards/first_run_voice_prefill.py`, `UI/Wizards/first_run_voice_step_state.py`, `Utils/Utils.py`, five test files, and the user guide pages `lab.md` and `openai-compatible-tts.md`.
<!-- SECTION:NOTES:END -->
