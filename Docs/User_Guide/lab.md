# Lab — Models, speech, and evaluation runs

> 🚧 **This page is a stub.** The full write-up is planned; the sections
> below cover orientation only. See the [guide index](index.md).

## What this screen is for

Lab is the nav label for Models, speech, and evaluation runs. Opening it
lands on a screen titled **"Models"** ("Manage providers, models, and
endpoints.") — its default sub-area; the other sub-areas (speech,
evaluation runs) are reached from within that screen.

### Installing a managed model

Install review and progress are shared with the first-run wizard. The review
leads with the download size, where the model installs and the free space
there, and each component's licence; source, pinned revision hash,
provenance and staging figures are under **Details** (a Hugging Face GGUF or
audio.cpp package install also lists each selected file's SHA-256 there, and
a model whose licences are stated on its model card links it as "Licence
terms (model card)"). If an earlier download of the same model was
interrupted, the review says how far it got ("A previous download stopped at
X of Y MiB") and its button reads **Resume download**. The progress line
shows the bytes received, the speed and the time left. Only one model
downloads at a time: an install started while another is running says which
model is still downloading, by the name this screen shows for it.

**Curated** lists only models that run on this computer. On an Apple Silicon
Mac it also offers the dictation models for the `parakeet-mlx` speech provider:
`mlx-community/parakeet-tdt-0.6b-v2` (the provider's default, 2357.1 MiB) and
the smaller `mlx-community/parakeet-tdt_ctc-110m` (437.4 MiB), both CC-BY-4.0
MLX conversions of NVIDIA's Parakeet models. Once one is installed, dictation
with that model name loads it from this computer without contacting Hugging
Face. While the model is loaded it is in use and **Delete…** is refused.
Console dictation loads it for each press and releases it when that dictation
stops or is cancelled. Meetings keep their model loaded after the meeting
ends, so once you have used it in a meeting, **Delete…** stays refused until
you restart Chatbook or run a backup, which unloads it. If you dictate while
the model is being deleted or checked, dictation says "The speech model is
busy (being deleted or checked). Try again in a moment." instead of
downloading it again. Console dictation does not start while a backup or
restore is running.

A backup never unloads a model that is still transcribing or recording (a
meeting, a dictation, or hands-free voice): it waits for it, and if it is
still in use when the backup's pause runs out, the backup stops with "The
application could not pause background work in time…". End the meeting,
dictation or hands-free voice and run the backup again. If the backup still
stops the same way after hands-free voice has ended, its voice process may not
have shut down cleanly and still holds the model: restart Chatbook, then run
the backup.

A `parakeet-mlx` model name that is not installed here, including any name
not on this list, is still downloaded by the library itself the first time
you dictate.

## Getting there

- Press **F2**, click **F2 Lab** in the nav bar, or press **Ctrl+P** →
  "Tab Navigation: Switch to Lab".
  There is no hotkey digit for Lab.

## Word-bench results keys

Select a word-bench run in the **Catalog** to open its results grid. While
its table or closed selectors hold focus, **l** cycles the lens, **b** switches
the row/column baseline, **s** cycles sorting, and **e** exports the results.
These keys appear in the footer only where they work. They keep their normal
text or search meaning in an editor or an open selector.

Use **F6** to move between Catalog, detail and Inspector; collapsed panes are
skipped. **Tab** moves between individual controls. **F1** lists the supported
grid keys even when the narrow footer cannot fit them, and tells you to focus
the results grid when you are in another pane. A run with no loadable results
shows its explanation without advertising grid commands.

## Skill eval

Skill eval answers "how good is this skill?" — it scores a skill as the
subject under test (triggering, instruction fitness, simulated behavior)
without ever executing it. To run one, pick the **Evals** chip on the Lab
mode strip, then:

1. Press **"+ New skill eval"** in the library rail. This creates a draft
   skill-eval bench.
2. Pick the **subject**: either a skill from the store picker (each entry
   shows its trust tier) or, for a skill that lives outside the store, type
   its directory path in the input below the picker — whichever you set
   last wins. Then pick a **depth** (quick / standard / deep) and the
   **generator** and **judge** models. The panel shows the estimated LLM
   call count for the chosen depth before anything is spent (quick 0,
   standard 16 with a worst case of 32, deep 67 with a worst case of 84 —
   the maximum counts each judge cell's one retry).
3. Press **Run**. Progress ticks per completed call; **Stop run** (armed
   only while a run is in flight) keeps the partial results. Every pick —
   subject, depth, and both models — is saved as you make it, so
   navigating away and back loses nothing; **Escape** on the panel closes
   it. If no eval models exist yet, the panel says so and names the two
   ways to create one ("+ New target" in a bench editor, or "Create
   sample bench" once).

When the run finishes it appears as a group in the library rail; selecting
it opens the skill-eval report: the composite score with letter grade and
confidence label (Estimated / Assessed / Certified by depth), per-dimension
bars, layer statistics (judge rubrics and trigger F1; simulation activation,
consistency and failure rates with confidence intervals), any
anti-pattern findings with their remediation text, and — expanding the old
artifact count — one read-only line per captured judge/simulation cell.
**Run again** reruns the bench from its saved configuration, and when an
earlier run of the same bench exists, **Compare with previous** shows the
composite and per-dimension deltas between the two reports. A preflight check blocks
the run early if the chosen models aren't configured. Skill bodies longer
than 8,000 characters are truncated in the prompts and the report says so.

## Speech: the OmniVoice (ONNX) provider

The speech sub-area offers **OmniVoice (Local)** as a TTS provider: a
CPU-only ONNX int8hq engine for multilingual speech with zero-shot voice
cloning, independent of the audio.cpp runtime.

- **Install**: `pip install ".[omnivoice_tts]"` (onnxruntime + tokenizers),
  then fetch the model in the model browser — the consent step states both
  licenses. The LM weights are **Apache-2.0** (the model card forbids
  unauthorized voice cloning, impersonation and fraud). The audio tokenizer,
  which every synthesis needs, is under the **Boson Higgs Audio 2 Community
  License**: commercial use above 100,000 annual active users needs a license
  from Boson AI, use must follow the Llama 3 Acceptable Use Policy, and
  products built with it must credit "Built with Higgs Materials". Or point
  `[OmniVoiceSettings] model_root` at a local copy of the
  `ct03/omnivoice-onnx-int8hq` tree.
- **Latency**: the engine runs at roughly 2–7× real time on desktop CPUs —
  a 10 s clip can take well over half a minute. It is a batch provider:
  expect progress reporting per diffusion step, not streaming audio.
  Every step processes the reference clip too, so **long references are
  slow**: a 20 s reference made a 2 s line take ~30 s (upstream recommends
  3–10 s references).
- **Quality/speed dial**: **Diffusion steps** (default 32; lower is faster,
  slightly rougher), **Guidance (CFG)** and **Max reference (s)** are set in
  Settings ▸ Speech & TTS ▸ OmniVoice. The speech playground's knobs of the
  same names start blank — blank uses the Settings value; a typed value
  overrides it for that request only.
- **Language**: *Auto* lets the model infer the language; picking the
  language (e.g. `es`) is slightly better when you know it.
- **Voice profiles** support metadata editing and folder-based package export.
  To import an exported profile, open its `profile.json` under Voice Cloning.
  The reference clip travels with the package. Editing preserves the profile ID.
- **Voice cloning**: cloning needs the reference clip *and its exact
  transcript*, so clone voices are managed as profiles in the Voice
  Cloning window (which asks for the transcript). A bare reference upload
  in the playground cannot clone.

## Speech: Kokoro voice mixer

The Voice Mixer makes a new Kokoro voice by blending up to five stock Kokoro
voices. Kokoro blends the voices' styles and speaks in one voice, not a
chorus. It runs on the local Kokoro provider (ONNX or PyTorch) and needs no
internet connection.

**Opening it.** In Lab ▸ **Speech**, use any of these:

- the **🎛️ Voice Mixer** row in the sidebar, under *Additional features*
  below Voice Cloning;
- **Studio TTS Preferences** ▸ *Voice tools* ▸ **Voice Mixer**;
- **Mix a voice** in the TTS Playground, under the text box. It appears only
  while Kokoro is the provider.

**Building a mix.**

- **+ Add voice** adds a voice row. Any of Kokoro's 54 stock voices can be
  used, each once, up to five per mix. A mix cannot contain another mix.
- **−** and **+** set a voice's weight from 0.05 to 1.00 in steps of 0.05;
  with the weight bar focused, **←** and **→** do the same. **Share** shows
  each voice's part of the mix; the shares always add up to 100%.
- **★** marks the base voice. It is the first voice in the mix and sets the
  language the text is read in. Press **☆** on another row to make that voice
  the base. Removing the base voice (**✕**) makes the next voice the base.
- **Speed** runs from 0.60 to 1.30 in steps of 0.05 (0.90 to start). A saved
  mix keeps its speed, but only the mixer uses it; other screens use their own
  speed setting.
- **Surprise me** makes a random mix of two or three voices in the base
  voice's language (English when the mixer is empty), with random weights.
  Italian has only two voices, so it always gives two; French has one, so it
  gives that one voice on its own.
- **▶ Preview** speaks the **Sample** line with the current mix and speed,
  without saving it first, and plays it while you stay in the mixer. Only one
  preview runs at a time. Preview follows Kokoro's **Use ONNX** setting in
  global Settings, as speaking does. With it on, Preview needs the ONNX
  runtime, or the PyTorch runtime that Kokoro falls back to when ONNX is
  missing. With it off, Preview needs the PyTorch runtime, which runs only on
  Python 3.12; on Python 3.13 or later, turn **Use ONNX** on. When no usable
  runtime is installed, or Kokoro isn't ready, Preview is disabled and the
  reason is shown below it.

**Recipes.** The **Recipe** field shows the current mix as text, and pasting
a recipe into it loads that mix. A recipe is one to five voice IDs joined by
`+`. A voice can be followed by a weight in brackets; a voice without one has
weight 1. For example:

- `af_nicole+af_aoede(0.2)`: Nicole with a little Aoede (the Grace starter).
- `af_bella(2)+af_sky(1)`: twice as much Bella as Sky.

Only the ratio between weights matters, so `af_bella(2)+af_sky(1)` and
`af_bella+af_sky(0.5)` are the same voice; the mixer shows the first as the
second when it loads it. A recipe that can't be used shows an error naming
the problem: an unknown voice, a voice listed twice, a weight that is not a
positive number, or more than five voices.

Recipes use the same syntax as the Kokoro voice mixer in tldw_server, so a
recipe copied from one works in the other. The server knows only Kokoro's
English voices (IDs starting `af_`, `am_`, `bf_` or `bm_`), so only recipes
made of those work in both.

**Mixes as voices.** Every Kokoro voice list shows the stock voices, then the
starters (`Grace · starter`) and then your saved mixes (`Narrator · mix`).
That covers the TTS Playground, the AudioBook/Podcast narrator and
per-character voices, and Settings ▸ Speech & TTS ▸ default voice. A mix you
save appears in those lists straight away. **Use**, next to *Starter mixes*
or *My mixes*, switches the TTS Playground to Kokoro with that mix selected
and opens the playground.

Each mix has a voice ID: `mix:starter-grace` for a starter, and `mix:`
followed by 12 hexadecimal characters (such as `mix:9504000a4e57`) for a saved
mix. A `mix:` ID or a recipe can also be typed wherever a custom voice ID is
accepted, such as Studio TTS Preferences' exact voice ID; they work only with
Kokoro. A saved mix's ID belongs to this Chatbook profile, so copy the recipe
to use the mix in tldw_server. A mix ID or recipe that can't be found or read
is an error that names it; Kokoro never speaks a different voice in its place.

**Starter mixes.** Seven ready-made mixes ship with Chatbook. They use the
same recipes as tldw_server's starters:

| Starter | Recipe | Speed |
|---|---|---|
| Grace | `af_nicole+af_aoede(0.2)` | 0.90 |
| Kate | `af_nicole+af_aoede` | 0.85 |
| Emily | `bf_lily+af_nicole(0.3)` | 0.85 |
| James | `bm_lewis+am_onyx(0.2)+af_aoede(0.2)` | 0.85 |
| Matthew | `am_michael+af_aoede(0.5)` | 0.85 |
| Ben | `am_echo` | 0.85 |
| Santa | `am_santa` | 0.90 |

Starters can't be changed. Choosing one fills in its sample line; **Use**
speaks with it, and **Duplicate** saves an editable copy called "Grace copy"
("Grace copy (2)" if that name is taken). The idea, the recipe format and the
starter mixes come from
[soundglade/kokoro-voice-mixer](https://github.com/soundglade/kokoro-voice-mixer)
(MIT licence).

**Saving, editing and deleting.** Name the mix (1–80 characters, different
from your other mixes, ignoring case) and press **Save**. **Save as new**
saves a copy and leaves the original as it was; to rename a mix, change its
name and press **Save**. *My mixes* lists your saved mixes: **Edit** loads
one into the mixer, **Use** speaks with it and **Delete** removes it. Delete
asks first:

> Screens already using this mix keep using it, but it leaves the voice
> lists. Some screens may switch to another voice the next time they open.

A deleted mix keeps speaking wherever it is already stored as a voice, such
as the Settings default voice. The TTS Playground and the AudioBook voice
list pick another voice the next time they build their lists. Unsaved changes
are dropped when you leave the mixer; **Edit** or **Duplicate** with unsaved
changes asks before discarding them.

Mixes are stored in `kokoro_voice_blends.json`, next to the profile's
`config.toml`, and backups include that file. If the file can't be read, the
mixer says so, lists only the starters and refuses to save until the file is
fixed or moved, so it is never overwritten.

**Voice blends from earlier versions.** The mixer replaces the old Voice
Blends view and its import/export; copy recipes instead. Blends saved there
were converted to mixes automatically, with the same voices and weights, the
blend's name and speed 1.00. Blends whose voices aren't valid are skipped and
logged. The file is rewritten in the new format the first time you save in
the mixer, and the old entries are kept in it unchanged. A voice stored as
`blend:<name>` still speaks with the converted mix, and the TTS Playground
and the AudioBook voice list show it as that mix. One exception: a
Settings ▸ Speech & TTS default voice stored as `blend:<name>` shows there as
"blend:<name> (custom)", and still speaks with the converted mix.
