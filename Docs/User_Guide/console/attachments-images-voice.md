# Console: attachments, images & voice — files, pictures, image generation, and dictation in the composer

## What this page is for

How to get files and images into a Console message, what happens to each
kind of file, how images in replies are displayed and saved, how to generate
images with `/generate-image`, and how to dictate into the draft with the
**Mic** button. For the composer's text-editing basics, see
[Chat basics](chat-basics.md); for the screen as a whole, see
[Console](../console.md).

## Getting there

Everything on this page lives in the Console composer — the input strip at
the bottom of the Console screen (**Ctrl+2**). The buttons referenced here
are **Send** and **Dictate** (the Mic button), to the right of the draft, and
the composer's **Menu**, left of the draft, which holds **Attach file**.

## Layout tour

![Console composer with a staged attachment](../images/console/attachment-staged.svg)

With a file staged, the composer shows a **📎** indicator between the draft
and the buttons — `📎 photo.png · 184 B` for one file, or `📎 3 files` for
several — and a **✕** button appears after **Dictate** for clearing what's
staged. While dictating, a status chip
(for example `● 0:07` plus the words heard so far) appears in the same area.

## Features & controls

### Three ways to attach a file

1. **Menu ▸ Attach file** — opens the **"Select File to Attach"** picker, with
   file-type filter rows: **All Supported Files**, **Image Files**,
   **Document Files**, **E-book Files**, **Text Files**, **Code Files**,
   **Data Files**, and **All Files**.
2. **Paste or drop a file path** — dropping a file onto the terminal window
   (or pasting its path) attaches it instead of inserting the path as text.
   The file must exist, live under your home folder, and match one of the
   picker's file types. Dropping several files attaches only the first
   ("Attached first 1 of N dropped files.").
3. **Alt+V** — pastes an image straight from the OS clipboard (staged as
   `clipboard-YYYYmmdd-HHMMSS.png`). Files copied in a file manager (e.g.
   Finder's Copy) also work and are attached in order until the limit.
   With nothing usable on the clipboard you get "No image on the clipboard."

No slash command attaches files. The **Attach context** action in the top
control bar is different — it opens the "Console context" rail (source
staging is done from Library — see [Context & RAG](context-and-rag.md)),
not the file picker. (That control is labeled **Context rail** as of
2026-09; older documentation called it "Attach context".)

### What "attach" actually does — images vs. everything else

- **Images** become true attachments: they stay out of your text, show up
  on the **📎** indicator, and are sent to the model as an image.
  Toast: "<name> attached".
- **Text, code, data, document, and e-book files are not attached** — the
  file's text is inserted **into your draft** as a compact `📄 name` tag
  (the full content is what actually gets sent), with the toast
  "<name> inserted as text (not attached)".

### Limits

| Limit | Value |
|---|---|
| Attachments per message | 5 — at the cap: "Attachment limit reached (5 per message). Remove one to attach another." |
| Image file size | 10 MB by default; change with `max_size_mb` under `[chat.images]` in config.toml |
| Any other file | 100 MB (fixed) |
| Image formats | `.png`, `.jpg`, `.jpeg`, `.gif`, `.webp`, `.bmp`, `.tiff`, `.tif`, `.svg` are offered — but see the `.tiff`/`.svg` quirk below |

### Managing staged attachments

- The **📎** indicator names a single staged file with its size; two or
  more collapse to a count (`📎 3 files`).
- **Menu ▸ Attach file** stages another file; the **📎** indicator shows the
  new count.
- **✕** removes **everything** staged at once — toast "Attachment cleared".
  There is no per-file removal; to drop one of three, clear all and
  re-attach the two you want.
- A staged image is enough to send: with an image staged and an empty
  draft, **Send** is ready and sends the image on its own, provided the
  current model accepts images (otherwise Send is blocked; see the vision
  check below). Clearing the image with **✕** returns Send to "Send
  disabled: type a message" at once. After a send, Send shows the queue
  copy while the reply runs and returns to "Send disabled: type a message"
  once it finishes. An inserted text file is draft text, so it makes Send
  ready like anything you type.

### Vision check before sending

If an image is staged but the current model can't accept images, Send is
disabled and a row above the status line names the model and the cause —
`<model> can't accept images` — with two buttons:

- **Remove images** clears what's staged (the same as **✕**); your draft
  stays.
- **Switch model** opens Switch model (**Alt+M**); your draft and the image
  stay staged, and Send is ready again once you pick a model that reads
  images. The row goes away and the keyboard is back in your draft, so you
  can keep typing or press Enter to send.

From the composer, **Shift+Tab** reaches **Switch model**, then **Remove
images**; **Enter** presses the focused one.

A model name too long for the row is cut short with `…`; hover the row's
text for the full message. If no model is chosen yet, the row stays hidden
and the strip asks you to choose a model first; the row appears once you
pick one that can't read images.

Where the composer row has room, the strip beside Send reads
`Send blocked — this model can't accept images` (it is not a link). Hovering
Send, or pressing Enter, gives the full message: "Console send blocked:
<model> can't accept images. Remove the attachment, switch to a vision
model, or mark this model as vision-capable under
[model_capabilities.models] in config.toml."

With the Anthropic provider, every Claude model from the 4 generation on
(Haiku 4.5, Sonnet, Opus and Fable included) is treated as able to read
images, even when your
config.toml still carries an older `[model_capabilities]` pattern list. An
explicit `vision = false` entry for a model under
`[model_capabilities.models]` still wins.

An image already in the conversation is re-sent with every later turn. If the
provider refuses it (a 400, 413, 415 or 422 whose message is about the
image), the failure row suggests switching to a vision-capable
model, or typing `/rewind` and restoring to the prompt that added the image —
the later turns stay available as a branch. It never suggests Delete, which
would remove every turn after that message.

### Images in replies and messages

Select a message that carries an image (click it, or `j`/`k`) and use its
action row:

- **View** — cycles how the image renders inline: pixels → graphics →
  hidden.
- **Save Image** — writes the message's images to disk; the default folder
  is `save_location` under `[chat.images]` in config.toml (`~/Downloads`).

### Character radio portrait

Open **Context → Character** to see the active character's portrait inside a
recessed frame, with its identity above and voice status below. **Ready**,
**Preparing voice**, **Transmitting**, **Paused** and **Voice unavailable**
follow the character's owned speech activity. The level bar uses fresh measured
output; silence empties it, and unavailable timing hides it while retaining
status. Normal layouts reserve its row, so speech does not move the controls.
Compact layouts omit the bar first. Authored image colors and the current theme
are preserved; no radio noise or continuous static is added.

Prepared living portraits use audio-reactive mouth poses plus independent blinking
and subtle idle movement. Reduce motion, Static and existing animation/reaction
preferences still apply. Click the portrait for its full-size viewer; the existing
reaction picker still selects expressions. Prepare/import or generate the six poses
under [Personas → Living portrait](../roleplay-chat-dictionaries/characters-and-personas.md).

### Generating images — `/generate-image`

Type `/generate-image [:backend] [@style] <prompt>` in the composer to run
an image-generation batch; with no prompt it composes one from the
conversation. Insert an `@style` token with the **"Insert image style"**
picker (command palette: **"Console: Insert image style…"**). A generation
message shows an **Image Generation** card; when a batch produces several
variants, browse them with **<** / **>** and press **keep** to make the
browsed variant the message's canonical image. If nothing is set up you
get: "No image generation backend configured. Set
[image_generation].default_backend, or use /generate-image :backend
<prompt>."

If a batch fails, the command comes back into the composer so **Enter**
runs it again. Anything you typed after sending it stays in the composer;
if the composer has changed since (new text, another chat), your text is
left alone and the failure message shows the command to send again.

### Voice dictation — the Mic button

The **Mic** button walks through four states:

| Button reads | Meaning | Pressing it |
|---|---|---|
| **Dictate** | Idle | Starts dictation |
| **Cancel** | Preparing the speech model | Cancels ("Dictation cancelled."); in Hands-free it leaves the loop |
| **Dictating** | Recording | Stops and transcribes |
| **Dictate…** | Transcribing | Disabled — wait for the text |

A status chip beside the draft tracks progress: "◌ Preparing microphone…",
then `● 0:07` with the latest recognized words while recording, then
"◌ Transcribing…". The finished text is inserted **into your draft** — it
is never sent automatically, so you can edit before pressing Enter.

- **First run:** "Preparing the speech model for the first time. The first
  run downloads it and can take several minutes. Nothing is being recorded
  yet — the microphone opens once the model is ready." Current adapters
  show **Loading speech model…**: they do not expose an exact download
  artifact or a native-load heartbeat. After two minutes of that, the chip
  reads **Still preparing… or Cancel**. Nothing has failed: keep waiting and
  the microphone opens once the model is ready. **Cancel** ends the recording attempt
  promptly; preparation continues in the background until it finishes or you
  quit. Another press cannot start a second preparation while that work or its
  cleanup is still running, even after leaving and returning to Console.
  Completed disk-cache bytes remain available to the provider on a later try;
  resumability depends on that provider and transport. If cleanup fails, quit
  and restart before trying again.
- **Model download or load fails:** the attempt ends with one message —
  "Dictation failed: The 'parakeet-mlx' speech model could not be downloaded
  or loaded. Nothing was recorded. Check your network connection and try
  again, or pick another engine in Lab ▸ Speech ▸ Speech Recognition
  (dictation.provider in config.toml). The log has the details." The microphone never opens, the chip clears and the button reads
  **Dictate** again; pressing it is the retry.
- **Download inactivity:** `dictation.model_prepare_stall_seconds` defaults
  to 120 seconds, but applies only when an adapter identifies an exact active
  download artifact. Current legacy speech adapters do not supply this, so
  they have no automatic inactivity bound. Quiet cache files cannot establish
  that a native load is stuck. Use **Cancel** to leave Loading; quitting ends
  remaining background work. Byte progress is not qualified for Xet,
  Lightning Whisper, NeMo or opaque post-download loading.
- **Length cap:** a capture stops itself at 60 seconds — "Dictation limit
  reached; transcribing the captured audio."
- **Requires optional extras.** Without a microphone backend: "Microphone
  support isn't installed. Install with: pip install
  'tldw_chatbook[speech_recording]'". Without a speech-to-text provider:
  "No speech-to-text provider installed. Install with: pip install
  'tldw_chatbook[transcription_faster_whisper]'".
- **Engine:** faster-whisper by default, or Parakeet once a Parakeet model
  for your language is installed. To choose one yourself, use Lab ▸ Speech ▸
  **Speech Recognition** or `[dictation] provider`; see
  [Which speech-to-text engine dictation uses](voice-and-hands-free.md#which-speech-to-text-engine-dictation-uses).
  The language comes from `[transcription] default_language` (English by
  default). Only local engines are used — audio never leaves your machine.

### Hands-free voice conversation

Use the visible **Hands-free** switch beside **Speak replies**, separately
from one-shot Mic dictation. The optional **Ctrl+Shift+H** binding works only
where the terminal delivers it; use the switch on macOS. Its state reflects
the actual session, including failed startup.

Packaged platforms remain unqualified and use the existing legacy pipeline.
The speculative pipeline described below is available through the exact-HEAD
[source-only development launcher](../../Development/TTS/speculative-duplex-voice.md#source-only-development-and-release-status).
It listens, transcribes incrementally, asks the configured model, and speaks
the answer. After 700 ms of silence by default, it may start a speculative reply.

Speech detected at any point while that reply is being generated or spoken
extends the same user turn. The obsolete reply is stopped and hidden, the new
words are added to the rolling transcript, and generation restarts from the
updated turn. Once the assistant finishes speaking, later speech starts a new
turn. **Stop**, **Esc**, the **Mic** control, or the **Hands-free** switch can
end the active voice operation without waiting for a spoken command.

The transcription mode is shown as one of these capabilities:

- **Native live** — preferred when the selected speech-to-text backend emits
  revisions while audio arrives.
- **Rolling-window fallback** — re-transcribes a bounded overlapping window
  when native streaming is unavailable. A remote backend may therefore
  process some audio more than once.

Echo cancellation is on by default. While it warms up, or whenever it is
unhealthy or unavailable, the Console closes microphone speech admission
during assistant playback and reports safe **half duplex**. Turning echo
cancellation off under **Settings ▸ Speech & TTS ▸ Pipeline conversation** is
for troubleshooting only and also forces half duplex.

Response eagerness is configurable from 500 through 3000 ms in the same
Settings block: **Fast** is 700 ms, **Balanced** is 1200 ms, and
**Deliberate** is 2000 ms. Shorter pauses reduce the wait but can create more
restarts. Cancelled model, speech-to-text, or text-to-speech work may still be
billed; rolling-window remote transcription can also process overlapping
audio more than once.

Cancelled audio, transcripts, and reply text remain temporary and are not
written to messages, logs, traces, notifications, sync, or export. Only the
winning user/assistant pair is saved. In a temporary chat, exchange capture
is unavailable for the voice attempt; saving the chat later does not
retroactively create a trace for it.

The provider-native **Realtime engine** is unchanged and remains a separate
option. The legacy `dictation.acoustic_barge_in` key belongs only to Realtime,
and `dictation.handsfree_send_delay_seconds` belongs only to the legacy
pipeline during rollout. Neither key is migrated or interpreted as the new
response-eagerness setting.

Leaving or covering Console stops view-owned microphone, playback, and
unaccepted speculative work. Returning does not restart Hands-free. Accepted
chat/agent turns and already-claimed winning voice saves remain app-owned;
navigation does not cancel them. Explicit Stop, confirmed session close, and
confirmed app quit are their cancellation boundaries.

## Common tasks

1. **Attach an image and ask about it** — choose **Menu ▸ Attach file**, pick the image
   in "Select File to Attach" (the **Image Files** filter helps), confirm
   the `📎` indicator appears, type your question, press Enter.
2. **Paste a screenshot** — take the screenshot to the clipboard, focus the
   composer, press **Alt+V**, then send with a question.
3. **Insert a text file into your draft** — attach it any of the three
   ways; it lands in the draft as a `📄 name` tag with the toast
   "… inserted as text (not attached)". Add your instructions around it.
4. **Clear staged attachments** — click **✕** next to the buttons; the
   toast "Attachment cleared" confirms everything staged was removed.
5. **Dictate a message** — click **Mic**, wait for the chip to show `● 0:00`,
   speak, click **Rec ●** to stop, wait for "◌ Transcribing…" to finish,
   then edit the inserted text and press Enter.
6. **Start a voice conversation** — turn on the visible **Hands-free** switch,
   speak naturally, and interrupt a speculative answer by
   continuing to talk. Turn **Hands-free** off to leave the mode.

## Keyboard & commands

| Key / command | Action |
|---|---|
| Alt+V | Paste an image from the clipboard |
| Ctrl+Shift+H (terminal-dependent; not reliable on macOS) | Optional alternative to the visible Hands-free switch |
| `/generate-image [:backend] [@style] <prompt>` | Generate an image for this session |

One-shot dictation has no dedicated keyboard shortcut — use the **Mic**
button. Use the visible **Hands-free** switch for a voice conversation;
**Ctrl+Shift+H** is optional only where the terminal delivers it reliably.
On macOS, use the switch.

## Related settings & docs

- `[chat.images]` in config.toml — `max_size_mb`, `save_location`,
  `supported_formats`, `show_attach_button`, resize options.
- `[transcription]` — default speech-to-text engine, and the dictation language.
- `[dictation]` — `provider` and `model` for dictation, speculative response eagerness and the troubleshooting-only
  pipeline echo-cancellation switch.
- `[image_generation]` — backends and `default_backend` for
  `/generate-image`.
- `[console]` — composer paste-collapse behavior (affects inserted text
  files too).
- Settings ▸ Console Behavior ▸ **Chat images** — toggle for fetching and
  rendering http(s) image links found in replies (off by default; fetching
  a model-suggested link reveals your IP address to that host).
- [Console](../console.md) · [Chat basics](chat-basics.md) ·
  [Context & RAG](context-and-rag.md)

## Quirks & troubleshooting

- **Text files are not "attached".** Only images become attachments;
  everything else is inserted into the draft as text. The `📄` tag keeps it
  compact, but it counts toward your message, not the attachment list.
- **✕ is all-or-nothing** — there is no way to remove just one of several
  staged files.
- **`.tiff` and `.svg` appear in the picker but are rejected** when
  actually processed (task-222).
- **Alt+V says "Clipboard images aren't readable on this platform — use
  Attach or drop a file."** — clipboard image capture isn't available in
  this environment; use **Menu ▸ Attach file** or drop the file instead.
- **Dropping several files attaches only the first** — drop the rest one at
  a time, or copy them and use **Alt+V**, which attaches up to the limit.
- **"No audio was captured from the microphone."** after stopping —
  check the OS microphone permission for your terminal and try again.
