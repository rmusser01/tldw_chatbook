# Console: voice & hands-free — speaking to the Console and hearing replies

The Console has two voice features that work together:

- **Speak replies** (in the status row, reads **Speak replies: Off**, **On**
  or **Paused**): new assistant replies in this conversation are spoken
  automatically. Per-conversation and consent-gated — turning it on asks
  you to confirm the TTS provider and destination, and changing that
  destination later asks again.
- **Hands-free** (beside it, reads **Hands-free: Off**, **Starting…** or
  **On**; or **Ctrl+Shift+H**): the full voice loop — speak, it sends, the
  reply is spoken, speak again. Turning it on asks first (see below).

Each control's word is its state. Tab to one and press **Enter** or
**Space** to change it; a focused control shows its word as a solid bar, so
the value stays readable while it has focus.

While hands-free is running, it owns reply speech; the two features never
double-speak. **Speak replies** persists per conversation for normal
(keyboard) use.

## Living character portraits

Prepare a character's six mouth/blink poses in [Personas → Living portrait](../roleplay-chat-dictionaries/characters-and-personas.md).
The Console's Character section then follows that character's speech, with mouth
movement reacting to measured audio and closing during pauses. Blinking and gentle
idle movement are independent. **Static**, **Reduce motion**, animation/reaction
settings and hiding the portrait retain their existing behavior.

The radio status reads **Ready**, **Preparing voice**, **Transmitting**, **Paused** or
**Voice unavailable**. The level bar requires fresh qualified output timing; silence
empties it. An external file player can report actual playback status while leaving
the mouth closed and bar hidden. It does not estimate lip sync from text or elapsed
file duration. Changing conversations or profiles prevents an old speech owner from
animating the new character. Normal speech transitions keep sidebar rows stable;
compact layouts omit the level bar first.

Eligible PCM streaming and complete PCM16 WAV artifacts use local device timing.
Natural completion waits for the device's finished acknowledgement and any validated
pending output tail before the next sentence or listening handoff. **Stop** still interrupts immediately. Synchronization
accuracy depends on the selected player/device; the source qualification record
lists exercised paths and measurement limits.

Pocket TTS can use the existing [OpenAI-compatible TTS settings](../openai-compatible-tts.md)
with its native `/tts` URL and WAV output. This endpoint's WAV must finish arriving
before playback starts; once playing through the local PCM16 WAV path, the portrait
uses measured device timing.

## How formatted replies are spoken

**Speak replies** and a completed message's **Speak** action turn Markdown
into spoken text:

- Headings, emphasis, lists, and quotations keep their words, with pauses
  between blocks. Links use their labels; images use their alternative text.
- Checklist items announce **“Checked”** or **“Unchecked”** before their words.
- HTML formatting keeps visible words and pauses at line breaks and block
  boundaries. Comments and script/style bodies are skipped.
- Inline code is read without backticks, including commands and identifiers.
- Each fenced or indented code block is replaced by **“Code block omitted.”**
  The code remains available in the onscreen response.
- Tables are read row by row with column labels, such as “Fruit: Apples;
  Count: 2.”

Retry and global voice fallback use the same conversion. Replies containing
only formatting are skipped without pausing automatic speech. Both the original
reply and the spoken version must fit the existing 5,000-character speech limit.

## Hands-free: the loop

| Phase | What you see | What is happening |
|---|---|---|
| Listening | `● 0:07` + live recognized words | The mic is open; speech is recognized as you pause |
| Countdown | "hands-free · sending in 1.5s…" | A pause finalized a segment; it sends when the countdown ends unless you keep talking |
| Thinking | "hands-free · thinking…" | Your message was sent; the reply is being generated |
| Speaking | "hands-free · speaking" | The reply streams out sentence by sentence |

- **Turning it on asks first.** Hands-free opens your microphone and
  speaks every reply through the same TTS provider as Speak replies, so it
  shows the same dialog (provider, destination, whether charges may apply)
  before anything starts. **Cancel** or **Esc** leaves it Off with nothing
  running. With no TTS destination available, the dialog says replies will
  not be spoken.
- **Starting…** means the speech model is still loading (minutes on a
  first run); the mic button reads **Cancel** meanwhile. After two minutes
  the voice chip reads **Still preparing… or Cancel**: the load is still
  running and nothing has failed. Leaving Hands-free
  then (**Esc**, the control, Ctrl+Shift+H or **Cancel**) cancels it:
  nothing is recorded. The load itself runs to the end in the background,
  and the capture it would have opened is discarded.
- **Interrupt a spoken reply** by typing anywhere in the composer, or press
  **Esc** / **Ctrl+Shift+H** to exit the loop from any phase.
- The mic closes while a reply is generated/spoken (no echo cancellation),
  then reopens for your next turn.
- A capture ends itself at 60 seconds — in the normal pipeline that ends
  the turn (retained text lands in your draft); it is not a turn boundary.

### Spoken commands

Whole-phrase only, after the wake word (default "Console"):

| Say | Effect |
|---|---|
| "Console, send." | Send the dictated text immediately (skips the countdown) |
| "Console, stop." | Stop the capture / exit the loop |
| "Console, discard." | Throw away the dictated text |
| "Console, new paragraph." / "new line" | Insert a line break |
| "Console, read that back." | Speak the dictated text |
| "Console, new session." | Start a new conversation |
| "Console, hands free." | Enter the loop (mic button / switch / Ctrl+Shift+H also work) |

Anything else is dictated text — an ambiguous phrase is never treated as a
command. Change the wake word with `dictation.command_prefix` in
config.toml.

### Tuning

Settings ▸ Speech & TTS ▸ **Realtime engine** section (works for the
pipeline engine too):

- **Send delay (seconds)** — how long the countdown runs after you pause
  (default 1.5). Blank keeps the default.
- **Acoustic barge-in (headphones)** — lets your *voice* interrupt a
  speaking reply. Off by default: there is no echo cancellation, so on
  speakers the recognizer hears the reply itself. Use headphones.
- **Hands-free engine** — Auto / Pipeline / Realtime (the optional
  low-latency provider-hosted engine; see
  [Settings](../settings.md) for its privacy/cost notes).

## Speak replies: consent and failures

The first time you enable it, a dialog names the TTS provider and
destination and whether charges may apply. If you later switch TTS
provider, endpoint, or voice profile destination, consent is asked again
("The speech destination changed. Confirm Speak replies again.") — that is
the destination-fingerprint guard, not a glitch.

If speaking fails, automatic speech pauses itself — the control reads
**Speak replies: Paused** — and two buttons appear: **Retry speech** (retry
the reply that failed) and **Resume auto-speak** (keep speaking future
replies). A hands-free reply in which *every*
sentence fails produces one error notice with remedies.

## Setup by platform

Voice needs three local pieces: **microphone capture**, **speech-to-text**,
and **audio output**. The app checks them when hands-free starts and tells
you exactly what is missing.

| Piece | Install | Notes |
|---|---|---|
| Mic capture + VAD | `pip install 'tldw_chatbook[speech_recording]'` | Includes `sounddevice` (mic + playback) and `webrtcvad`. On Linux, building `pyaudio` (also included) needs `dnf install portaudio-devel gcc` — `sounddevice` alone is enough to capture |
| Speech-to-text | `pip install 'tldw_chatbook[transcription_faster_whisper]'`, or Parakeet: `pip install 'tldw_chatbook[transcription_parakeet_onnx]'` plus its model from Lab ▸ Models | faster-whisper downloads its model on the first run (several minutes); Parakeet never downloads during dictation |
| Reply audio output | Built in for WAV/PCM via `sounddevice`; compressed formats (MP3/Opus/AAC/FLAC) need a player binary | Linux: `dnf install mpv` (or `apt install mpv`). `pw-play`/`paplay` cover WAV/FLAC |

If a machine cannot play the configured format at all, Console speech
automatically requests **WAV** instead — you can also set Settings ▸
Speech & TTS ▸ Output format to WAV to make it explicit. When nothing can
play audio, hands-free warns once on entry ("replies will be silent") and
each fully-silent reply says so.

### Which speech-to-text engine dictation uses

Pick an engine under **Provider** in Lab ▸ Speech ▸ **Speech Recognition**, or
set `[dictation] provider` in `config.toml`; they are the same setting.
Settings ▸ Speech & TTS has no control for it. Console dictation then uses
the first of these that applies:

1. `[dictation] provider`, when it names an engine that is installed on
   this computer (`faster-whisper`, `parakeet-onnx`, …). `auto` or blank
   means no choice; a cloud engine or one that is not installed is ignored.
2. Parakeet, when its package (`onnx-asr`), a Parakeet model that reads your
   language, and its voice-activity detector are all installed, and
   `[transcription] default_provider` is still the shipped `faster-whisper`
   (or unset).
3. `[transcription] default_provider`.
4. The first other engine that is installed — and the app tells you it
   substituted one. Parakeet is taken here only when a model that reads your
   language is installed, or when it is the only engine.

Which Parakeet model reads your language depends on
`[transcription] default_language`:

| Language | Parakeet model used |
|---|---|
| English (`en`) | v2, or v3 when only v3 is installed |
| Another language v3 supports (`de`, `es`, `fr`, `it`, `pl`, `pt`, `ru`, `uk` and others) | v3 |
| `auto`, or any other language | None — dictation stays on faster-whisper |

A regional spelling (`en-US`, `en_US`, `en_US.UTF-8`) counts as its language,
and so does the English name (`German`, `Polish`) of any language in the setup
wizard's list, or of Chinese, Japanese or Korean. Use the code for any other.

The model must also be installed at `[transcription] default_precision`
(`int8` unless you changed it): with only an F32 model, set
`default_precision = "f32"`.

So for those languages, installing a Parakeet model from Lab ▸ Models or the
Library import rail is enough for dictation to use it; the voice-activity
detector comes with it. A model folder of your own counts too, as long as all
its files are there and the detector is installed. To keep faster-whisper
anyway, choose **Faster Whisper** under **Provider**, or "Already available —
faster-whisper" in the setup wizard.

The Speech Recognition view has its own **Language**, saved as
`[dictation] language`, for dictating there; Console dictation keeps to
`[transcription] default_language`. With **Provider** on Auto, or on a cloud
engine while the local-only switch is on, the view runs the engine the rules
above give for its own language, skipping the first. If that is faster-whisper,
it loads the `[transcription] default_model` you set for faster-whisper, where
Console uses the smaller, faster `base` and says so; if `default_model` names
another engine's model, the view uses `base` too. Pressing **Start
Dictation** again while the view still says "Initializing…" cancels the start.
A setting you change during that time already counts for this dictation.

`[dictation] model` picks the model for that engine. A Whisper model name
there keeps dictation on faster-whisper, unless `[dictation] provider` names
another engine: a model that belongs to a different engine is ignored.

If you pick **Parakeet ONNX** yourself and no installed model reads your
language (`auto` included), dictation uses an installed one anyway: v3 if you
have it, else v2, which writes everything as English.

A model folder counts only by its real path: one reached through a shortcut
link, a junction or `..` is refused, as it is when you pick it in Lab ▸ Models.
Buddy's **Dictate** button uses the same engine as the Console.

[Meetings](../meetings.md) follow only steps 3 and 4, and take Parakeet ONNX in
step 4 only when nothing else is installed.

### Linux notes (Fedora and friends)

- Stock Fedora ships **no** player binary the legacy path can use (`mpv`,
  `mplayer`, `ffplay`, `aplay`, `paplay` are absent; `pw-play` covers
  WAV/FLAC only). Install `mpv`, or use WAV output — otherwise reply
  speech depends on the automatic WAV fallback.
- macOS needs nothing extra (`afplay` is built in).
- Without `webrtcvad` the loop runs **degraded**: nothing is auto-sent
  (retained speech lands in your draft), and spoken commands cannot fire
  mid-capture — the entry warning says this. Esc, the mic button, or
  Ctrl+Shift+H still end a capture.

## Troubleshooting

- **"Microphone support isn't installed…"** — install the
  `speech_recording` extra; hands-free refuses to start until then.
- **Control turns on but nothing happens / replies are silent** — check the
  toast: either a player is missing (install `mpv` or set Output format to
  WAV) or the TTS provider failed (Settings ▸ Speech & TTS).
- **On Windows, a reply opens in another app and ⏹ does not stop it** —
  without the legacy Windows Media Player (`wmplayer.exe`), each clip is
  handed to your default audio app, and a toast says so: "Playing in your
  default audio app. Pause or stop it there." The app cannot pause or stop
  that player; use its own controls, or add Windows Media Player Legacy from
  Windows' optional features so the app can stop playback itself. Pressing
  ⏹ in the app for such a clip is refused rather than reported as a stop,
  and the clip's file is kept for five minutes so the other app can finish
  reading it (closing the app releases it at once). In the Speech
  playground the progress bar hides and the status says where the clip is
  playing. Only a local audio file is handed over: a clip on a network
  share (including a mapped network drive) or behind a link to another file
  type does not play this way.
- **"No audio was captured from the microphone."** — check the OS
  microphone permission for your terminal.
- **"Dictation failed: The '…' speech model could not be downloaded or
  loaded."** — nothing was recorded and Hands-free turns Off. Check the
  network and turn Hands-free on (or press **Dictate**) to try again, or
  pick another engine (see "Which
  speech-to-text engine dictation uses" above); the app log names the
  underlying error. Current speech adapters have no exact download observer,
  so quiet native loading is not reported as a stalled download. **Cancel**
  leaves the attempt while background preparation finishes. Retry waits for
  that physical work and cleanup; a cleanup failure requires quitting and
  restarting. No automatic timeout is promised for opaque native loading.
- **Turns send too early / too late** — adjust **Send delay** in Settings
  (or `dictation.handsfree_send_delay_seconds`).

## Related docs

- [Attachments, images & voice](attachments-images-voice.md) — one-shot
  dictation into the composer (the Mic button).
- [Speech services](../../Features/Speech-Services-Guide.md) — STT/TTS
  provider deep dive.
- [Settings](../settings.md) — Realtime engine section and global speech
  defaults.
