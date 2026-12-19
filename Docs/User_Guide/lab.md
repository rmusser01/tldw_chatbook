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
meeting, a dictation, or hands-free voice): it waits for it for up to about 30
seconds, and if it is still in use then, the backup stops as **Failed:
capturing**. The status names what holds the model and when to run Backup, for
example "A meeting is still transcribing; run Backup after it ends.", above
"Chatbook could not pause a speech model in use. (speech_model_in_use)". End
the meeting, dictation or hands-free voice and run the backup again. If
hands-free voice has ended but Chatbook could not confirm that its voice
process stopped, that process may still hold the model until Chatbook
restarts. The status then says "Hands-free voice ended, but its voice process
was not confirmed stopped. Restart Chatbook, then run Backup."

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
