# Lab — Models, speech, and evaluation runs

## What this screen is for

Open **F2 Lab** for Models, Speech and Evals. Use the mode buttons, or
press **[** or **]** outside a text field, then **Enter** to open a mode.
On short or narrow terminals use **Catalog**, **Task** and **Inspector**
or **F6** to switch panes. Switching to that layout does not change your saved rail preference.
Search **Ctrl+P** for “Lab” to jump directly to setup, file ingestion,
live dictation, generation or experiments. These shortcuts open the task
without starting a download, recording or model request.

### Get a working chat

* **API key → Settings** opens Providers & Models. Choose the provider and
  model, then save. New and unused chats take the defaults. In a chat with
  existing work, press **Alt+M** in Console to change that chat.
* Already running llama.cpp? Use the connection shortcut, enter its URL,
  **Check connection**, then select the verified model. For vLLM choose
  **vLLM** in Catalog and use its existing API setup. You do not need to
  start a second server.
* **Install local** opens **GGUF downloads**, which starts with a short list
  of recommended chat models. **Speech models** and **Parakeet folders** are
  for speech. A downloaded file still needs a compatible runtime. Check the API model
  ID before choosing **Use in Console**. **Make default** is separate.
* **Back to Console** returns without sending a prompt or changing models.
  If repairing a failed turn, verify that the right conversation and model
  are selected before retrying. A running process alone does not verify a
  connection. A local URL can point to a forwarding proxy.

### Installing a managed model

Use **View download** to return to the active transfer within Models.
Stay in Models until completion. After interruption, reopen the same
model and check the review for retained progress before trying again.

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

**Speech models** lists only models that run on this computer. On an Apple Silicon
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

### Choosing a model with Recommended Models

New to local models? Choose **Install local**, or open **GGUF downloads** in
the Models screen. Before you search, the left side shows **Recommended
Models**, a short list picked by Chatbook:

| Pick | Model | Good for | Download |
|---|---|---|---|
| **Best starting point** | Gemma 4 E4B Instruct | Everyday chat, questions and summaries | 4378.1 MiB |
| **Lightweight** | Gemma 4 E2B Instruct | The same tasks with a smaller download | 2709.8 MiB |
| **Coding** | Nanbeige 4.2 3B | Writing, explaining and fixing code | 2559.7 MiB |
| **Reasoning · larger download** | Qwen4 35B A3B | Multi-step problems, on a computer with plenty of memory | 31373.8 MiB, in three files |

1. Press **View model** on a card. Chatbook asks Hugging Face for that
   repository's current file list, the same request a search result makes.
2. The right side opens with the recommended download first in the list. It is
   marked **Recommended by Chatbook** and already selected. For a model split
   into several files, the whole set is selected.
3. Read the memory estimate on that row, then press **Review and install…**.
   Nothing downloads until you confirm the review.

The cards need no connection; opening one does. If the request fails, the cards
stay, so press **View model** again. If the recommended files are not found in
the repository, the screen says so and selects nothing. The list is a
starting point, not a guarantee: Chatbook has not checked that a model runs
with your installed runtime.

Search results take the place of the cards. **Show Recommended Models** above
the results brings the cards back.

In a narrow or short window the model opens in place of the cards. Press **Back to
repositories** to return to them.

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

Use **F6** to move between Catalog, detail and Inspector. On wide layouts
collapsed panes are skipped. **Tab** moves between controls. **F1** lists the supported
grid keys even when the narrow footer cannot fit them, and tells you to focus
the results grid when you are in another pane. A run with no loadable results
shows its explanation without advertising grid commands.

### What will the evaluation run?

**Review sample** lets you check the destination before creating data and
running a sample. **Add prompt variant** uses the configured llama.cpp
model. Two names can refer to the same model. Compare the effective model
IDs and steering, and check for route changes before rerunning. Model IDs
alone cannot prove which weights a server has loaded. **Stop run** stops new
work cooperatively. Wait for the partial run to settle and check coverage
before comparing it to a complete run. A run counts as cancelled only if
Stop skipped something. The text under **Run** names a word bench's models,
size and destination. Character and skill runs have no such review; they
start as soon as you press **Run**.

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
   last wins. Then pick a **depth**. Quick runs static checks without a
   model. Standard and deep require **generator** and **judge** models.
   The panel shows the estimated LLM
   call count for the chosen depth before anything is spent (quick 0,
   standard 16 with a worst case of 32, deep 67 with a worst case of 84 —
   the maximum counts each judge cell's one retry).
3. Press **Run**. Progress ticks per completed call; **Stop run** (armed
   only while a run is in flight) keeps the partial results. Every pick —
   subject, depth, and both models — is saved as you make it, so
   navigating away and back loses nothing; **Escape** on the panel closes
   it. If no eval models exist yet, the panel says so and names the two
   ways to create one (add a prompt variant in a bench editor or review
   and run a sample).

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

## Speech inputs and outputs

For a recording, use **Transcribe file** to open Library ingest. Check
where the audio will be processed before starting. Ingestion stores the
result in Library. **Dictate live** is for microphone input. Changing
provider, language or privacy stops recording. Verify the selection and
start again. Local-only applies to dictation, not other providers. If the
chosen engine is not ready, **Start** says "Capture blocked", gives the
reason and leaves the microphone off. When Remote Whisper is chosen, the
status names the host that receives the audio. Some engines, such as Parakeet
MLX and Lightning Whisper, cannot be told a language. For anything but English
the status then adds "not enforced by this engine"; choose Faster Whisper to
enforce it. While you dictate, **Ctrl+P** pauses and resumes. Speech during a
pause is ignored, even if you stop without resuming. The microphone stays open
while paused, and words spoken just before the pause are still transcribed.
Otherwise **Ctrl+P** opens the command palette.

If part of a dictation fails, recording continues and the status says that some
speech was not transcribed. After Stop, it also says when the last words failed
or took too long. Repeat those words; Start replaces the transcript, so copy it
first.

Playground scripts are temporary. Keep your own copy before closing the
app. Inserting a sample is undoable. Check the selected provider before
generating speech, especially when using private text. **Stop playback**
controls the player. Use **Save as…** to keep a generated take. Chatbook
asks before a new generation, a guided sample or a voice preview replaces a
take you have not saved.

## Speech: the OmniVoice (ONNX) provider

The speech sub-area offers **OmniVoice (Local)** as a TTS provider: a
CPU-only ONNX int8hq engine for multilingual speech with zero-shot voice
cloning, independent of the audio.cpp runtime.

- **Install**: `pip install ".[omnivoice_tts]"` (onnxruntime + tokenizers),
  then fetch the model in Models ▸ **Speech models** — the consent step states both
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


## llama.cpp transport checks

For a server started in Models, Chatbook checks API health and the reserved model alias at the launch's exact endpoint. Expert `--api-prefix /tenant` or `--api-prefix=/tenant` options retain that prefix. A complete `--ssl-key-file` and `--ssl-cert-file` pair selects HTTPS; both separate and `=value` forms are recognized. The corresponding `LLAMA_ARG_API_PREFIX`, `LLAMA_ARG_SSL_KEY_FILE` and `LLAMA_ARG_SSL_CERT_FILE` environment values are included in the launch snapshot. Later edits apply to the next launch.

HTTPS keeps certificate verification enabled, and checks never follow redirects. Credentials configured in Settings are used only for that exact endpoint, including its scheme and prefix. A running process alone does not enable **Use in Console**.

Automatic prefixes use letters, digits, slashes, underscores and hyphens. URL escapes and pattern characters require manual verification. If options are incomplete, repeated, ambiguous, or cannot be represented exactly, Chatbook shows **Automatic verification is unavailable** instead of checking a guessed HTTP root. Enter the exact HTTP(S) address in **Verified connection** and choose **Check connection**. This checks it as an existing endpoint; it does not grant authority to stop another server. **Stop Server** still controls only the process Chatbook launched. Prefixes that the endpoint parser would rewrite, such as a prefix ending in `/v1`, require an endpoint the existing provider contract can represent; automatic verification does not silently remove them.

Prompt-cache snapshots remain unavailable for TLS and custom-prefix launches. Certificate/key paths and raw expert values are never added to redacted launch previews or diagnostic messages. No certificate verification bypass is offered by this flow.

### Read the selected GGUF’s model details

In **Lab → llama.cpp**, choose a **Managed GGUF** or an **External GGUF**.
Open **GGUF model details** beside the source picker and choose **Read model
details**. The panel shows the selected file’s size, declared model size, tensor
element count, and training context when the header supplies usable evidence.
For a split model, the file size and tensor count describe the selected file.

**Training context** describes the model’s training window. See **Runtime
observations** for the serving capacity after Start. Vision and audio encoder
hints can help you identify projector setup to check. Runtime support depends
on the actual model, projector, runtime, and launch settings.

Changing the source clears the details. While the panel is open, Chatbook
checks for replacement or removal of the selected file. Read the details again
after a change.

### Choose a projector for a GGUF

Choose the model in **Lab → llama.cpp**, then open **Projector** below its
source controls. Pick an installed companion under **Managed projector**, or
enter a local projector path and choose **Use external projector**. **Browse**
lets you choose a file. Use **Import as managed projector** to copy that file
into the managed store, then select the imported entry. The original stays in
place. External choices last for the app session.

The managed list explains its pairing evidence. A reviewed bundle links the
exact companion to the model. A pinned repository revision links their
provenance. Any other entry is a manual choice. The Lab asks you to choose
the companion in each case. Successful image inference establishes that a
particular runtime, model and projector work together.

**Preview launch** shows the projector source and a placeholder. **Start**
checks the exact file and passes it to llama.cpp. A changed model selection
clears the pairing. If a selected file changes on disk or goes missing, choose
it again or use **Clear projector** before starting. Clear removes the draft
selection and leaves imported files available. The running server keeps its
launch inputs, and managed files remain protected until the process group exits.

Use the picker or specify a projector in **Additional Arguments** with the
picker cleared. Snapshot compatibility compares the verified projector bytes
alongside the model, runtime and launch settings. A changed projector can
make an older snapshot unavailable for Restore while keeping its record in the
catalog.

### Remember a setup for a managed GGUF

Choose **Managed GGUF** and select the model. Choose a saved tuning profile or
**Runtime defaults**, then open **Saved setups** and choose **Remember setup**.
Select **Remember selected runtime** to include the registered build chosen
for Start. Leave it clear to keep the runtime choice independent. Save or reset
any tuning edits before remembering.

Choose **Recall setup** to apply the saved profile and runtime to the next Start.
The Lab asks before changing tuning or switching runtimes. A remembered profile
follows edits to that profile, and **Runtime defaults** clears the structured
tuning fields so omitted options use the chosen binary’s defaults. The running
server keeps its captured launch settings.

Each revision, variant, and shard group has its own setup. If a model, profile,
or runtime is missing, choose valid resources and remember a replacement or
select the saved entry and choose **Forget setup…**. Forget removes only the
saved entry. Setups stay on this device, and external GGUFs use the session’s
launch controls.

Use **Reload setups** after changing a setup in another Chatbook session.
If the Lab reports damaged saved setup storage and offers **Recover previous…**,
choose it to restore the previous validated revision.

### View runtime observations

After the Lab verifies the connection and model, open **Runtime observations**
and choose **Refresh observations**. On a server with several models, choose
the model and use **Check connection** again before refreshing. The panel
shows when it last read the server, along with the reported slot count and
context per slot. Console uses that same per-slot capacity when the server
reports it.

For a server started from the Lab, **Configured context** is the size requested
at Start. **Total runtime context** comes from that process's startup
diagnostics. Either can be **Unknown** when the evidence is unavailable.
Slots can share a context pool, so a per-slot size and a slot count alone
cannot establish the total.

When the server exposes metrics, the panel shows its reported prompt and
generation rates and any supported KV cache occupancy gauges. The rates
reflect the server's scrape interval, which can include other clients'
activity. A refresh can end that interval on builds that reset the gauges on
each scrape. KV occupancy describes space currently in use. It gives no
measure of prompt reuse. Missing or unreadable metrics show **Unavailable**.
[llama.cpp metrics](https://github.com/ggml-org/llama.cpp/blob/b13145/tools/server/README.md#get-metrics-prometheus-compatible-metrics-exporter)

Metrics are optional. If you manage the server, enable them explicitly with
`--metrics` when you start it. Each refresh is a read for the verified model.
**Cancel** stops a refresh in progress. Closing the section or leaving the Lab
clears the observation. [Native verification](../superpowers/reviews/2026-12-11-llamacpp-runtime-observations.md)

### Fit the next llama.cpp launch

Open **Launch fit** in the llama.cpp Lab. The panel names the selected GGUF,
projector, runtime, and device. It shows payload size and training context
when available. **Refresh fit guidance** reads local memory again. The host
budget includes a reserve, and unified memory appears once under host RAM.
Reported dedicated devices have separate capacities. These observations
provide context for your settings and cannot predict whether the model
will load.

For **Fit on next Start**, select the reviewed b13144 macOS arm64 release,
choose **Check executable**, and select the reported Metal device. Pick a
verified single-file text GGUF with the projector unset. Open **Launch fit**
and choose **Fit on next Start**. Leave fields like context or GPU layers
automatic when you want the runtime to choose them. Set an optional minimum
context in tokens and device headroom in MiB where offered. Explicit tuning
still applies. **Preview launch** shows the request before you use **Start**.

**Manual** requests fit off when the checked runtime supports that form.
**Runtime default** follows the selected executable and existing expert
arguments. The reviewed b13144 build defaults to native fit on. Both explicit
choices apply to the next admitted Start. Changing the launch selection or
leaving the Lab clears the choice. If startup fails, adjust the setup and
choose Start again. Fit does not save changes to profiles or Console defaults.

Once the Lab verifies the owned launch, the panel shows the requested values
and the effective context, cache, slots, placement, and other observed
settings. Unknown values are labelled. The prompt-cache manager enables
**Save** and **Restore** only when it can prove compatibility for that launch.
An inferred capacity, a successful process start, or a successful completion
does not supply compatibility evidence. [Snapshot management](../LLMs/llamacpp-snapshots.md) · [ADR-390](../../backlog/decisions/390-llamacpp-launch-fit-and-profile-comparison.md)

### Compare two llama.cpp launch profiles

In **Lab → llama.cpp**, select a verified, single-file managed text GGUF
(up to 2 GiB, architecture `llama`) and leave the projector unset. In
**Registered runtimes**, select the reviewed b13144 macOS arm64 installation
for Start and choose **Check executable**. Stop any active Chatbook llama.cpp
run for this profile before comparing.

Open **Compare profiles** and choose a saved profile for A and B. To use
unsaved tuning, fill out **Tuning and launch profiles** and choose
**Capture draft for A** or **Capture draft for B**. Each capture freezes the
current values for that arm. For both profiles, set 0 GPU layers, one slot,
Flash Attention off and f16 K/V. Enter an explicit context of 512–4,096 tokens,
a positive thread count up to the machine's logical CPU count (capped at 64),
and positive logical and physical batches up to 1,024 tokens. The physical
batch must fit the logical batch, and the logical batch must fit the context.
Change at least one of context, threads, or the two batch sizes between arms.
The run sets CPU-only placement, Fit off and the same generation and batch
thread count within each arm. Serving arguments and credentials stay with
the serving launch.

Choose **Review comparison** and confirm the shared GGUF, runtime and profile
differences. The Lab starts eight fresh, authenticated loopback processes in
AB, BA, BA, AB order. Each runs one warmup and one timed request using the
same built-in prompt, fixed sampling, 64 generated tokens and zero reported
prompt reuse. Allow up to 20 minutes. **Cancel comparison**, leaving the Lab,
or quitting requests cancellation. Wait for the owned child to stop before
starting again. If cleanup is pending, use the Lab's **Stop** to retry.

Complete results show median and min–max first-token latency, prompt
throughput, and decode throughput for each arm, plus signed differences
between their medians. Process warmup is fixed. OS cache, system load,
temperature and power can vary across runs. If the workload or effective
settings cannot be verified equally, measurements show as unavailable and
there is no new history entry.

Use **Results on this device** to revisit the newest 20 completed comparisons
and **Delete result** to remove one. History includes exact model and runtime
provenance, captured and verified tuning, and bounded measurement evidence.
Paths, credentials, chat or generated text, and hardware identifiers stay out
of history. Comparison history stays outside portable backup, recovery
payloads and sync. [Native acceptance evidence](../superpowers/reviews/2026-12-11-llamacpp-profile-comparison-verification.md)

### Install a reviewed llama.cpp release

In **Lab → llama.cpp**, open **Install release** and choose a reviewed
release. The Lab shows the GitHub source, build commit, asset, download size,
and target before you press **Install release**. **Cancel install** stops
an in-progress install. **Retry install** starts a fresh download.

After installation, open **Registered runtimes**, highlight the installed
release, and choose **Select for Start** when you want to use it. Installing a
release leaves the current server and next Start selection as they were.
**Check executable** is a separate action that reads the installed binary's
capabilities. Use absolute paths for expert file options such as a projector
or chat template when launching an installed release. Use a manual or custom
executable for options that launch external programs.

The catalog offers b13144 and b13145 for macOS arm64 CPU use. The native
gate verified side-by-side installation, inference and rollback with
`stories260K-f32.gguf` on macOS 26.5.2 (25F84). Installation checks the
archive and bundle against Chatbook's pinned SHA-256 digests. Publisher
signatures remain unverified. Use **Qualify with this model** to record
evidence for your own GGUF and launch settings. Use **Browse** or **Detect**
to work with an external binary on other platforms. [Native results and reproduction steps](../superpowers/reviews/2026-12-11-llamacpp-native-release-gate.md)

### Registered llama.cpp runtimes

Enter a local server executable or use **Browse** or **Detect**, then open
**Registered runtimes** and choose **Register file**. Chatbook remembers the
exact executable on this device. Highlight its generated ID and choose
**Select for Start** to use it on the next launch. Choose **Manual executable**
and **Select for Start** to use the executable field.

**Check executable** runs the highlighted binary with your OS permissions.
Select it for Start and open **Advanced help and device** to search the
observed option names and Chatbook's short descriptions. Help can be partial
when a build advertises more than 256 options. The Lab labels unlisted
options in partial help as unknown. **Cancel check** stops the check.

**Device for next launch** offers Runtime default and the backend selectors
reported by a check of the selected executable. This choice lasts for the
current Lab session. Start rechecks the device before launching. If the
device is missing, choose Runtime default or check the executable again.
For native device options, RPC devices, or device-visibility environment
settings, choose Runtime default. Enter any native arguments in
**Additional Arguments (expert)**.

If Preview or Start flags a saved tuning value, clear the field in the launch
draft or select a compatible runtime. The saved profile still holds its
values. For an unverified option or a build with a different argument form,
clear the corresponding tuning field and enter the native syntax in
**Additional Arguments (expert)**. Manual Browse and Detect keep the existing
launch workflow and display help as unknown.

To use a model in Console, start the server with that model, verify the
connection, then choose **Use in Console**.

If the executable changes, register the new version. To remove an old
registration, first select another runtime or the manual choice, then choose
**Unregister**. Your executable file stays on disk. Chatbook retains the
runtime and managed model claims while an owned process can still be running.

**Reload** reads the current registry from disk. If Chatbook detects a damaged
registry, **Recover previous** restores the last validated revision when the
process claims can be reconciled. **Use manual for this session** lets you
use the executable field while a saved selection is unavailable. The
device-local registry is excluded from portable backups. Durable custom
registration uses verified private files on POSIX systems. On other
platforms, use **Browse** or **Detect** with the manual executable choice.

### Qualify a runtime and roll back

Start a registered or Chatbook-installed runtime with the GGUF you want to
qualify. Set **GPU layers** to `0` and **Flash attention** to `off`. Once
**Verified connection** shows the API and model are ready, choose
**Qualify with this model**. The Lab sends one short test prompt and records
the result for this exact GGUF and observed CPU configuration. A custom
build that supports `--verbosity 4` may need that option in
**Additional Arguments (expert)** to expose its startup evidence.
Unsupported options, missing CPU evidence, and failed or cancelled
inference leave the qualification history as it was.

In **Qualification history**, choose the model and configuration. The
history keeps the last known good and the previous distinct qualified
runtime. **Rollback for next Start** selects the newest usable entry
different from the current selection. After a failed update, this will
usually select the build you just upgraded from. A live server continues
serving until you choose **Stop Server**. Start the retained build, wait
for fresh readiness, and choose **Use in Console** to adopt it. If Start
reports port unavailable after Stop, choose an available port. Snapshot
records keep their original runtime identity. An incompatible launch
cannot restore them.

### Free runtime storage

In **Registered runtimes**, choose an unused Chatbook-owned bundle, then
choose **Remove installation…** and confirm the exact build. Pick a
different build for the next Start first. If a process claim is still
held, finish stopping that server before retrying. If qualification
history retains the build, choose the relevant model and configuration
and confirm **Forget history…**. That clears both rollback records for
that configuration. You can create new records by qualifying a running
build again.

If removal is interrupted, reopen the Lab or choose **Reload** to retry
cleanup. The Lab reports pending removal if it cannot verify or reclaim
the remaining files. **Unregister** removes only a custom executable's
record. Register a new copy if the old custom runtime is missing or its
file changed.

When the runtime registry is full, remove an unused managed bundle or
unregister an unused custom entry before adding another. A full
qualification history requires forgetting a model and configuration before
qualifying a new one. If installation runs out of disk space, removing an
unused managed bundle frees its space.

## Speech: Kokoro voice mixer

The Voice Mixer makes a new Kokoro voice by blending up to five stock Kokoro
voices. Kokoro blends the voices' styles and speaks in one voice, not a
chorus. It runs on the local Kokoro provider (ONNX or PyTorch) and needs no
internet connection.

**Opening it.** In Lab ▸ **Speech**, use any of these:

- the **🎛️ Voice Mixer** row in the sidebar, under *Additional features*
  below Voice Cloning;
- **Studio TTS Preferences** ▸ *Voice tools* ▸ **Voice Mixer**;
- **Mix a voice** in **Generate speech**, under the text box. It appears only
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
That covers **Generate speech**, the AudioBook/Podcast narrator and
per-character voices, and Settings ▸ Speech & TTS ▸ default voice. A mix you
save appears in those lists straight away. **Use**, next to *Starter mixes*
or *My mixes*, switches **Generate speech** to Kokoro with that mix selected
and opens it.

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
as the Settings default voice. **Generate speech** and the AudioBook voice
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
`blend:<name>` still speaks with the converted mix, and **Generate speech**
and the AudioBook voice list show it as that mix. One exception: a
Settings ▸ Speech & TTS default voice stored as `blend:<name>` shows there as
"blend:<name> (custom)", and still speaks with the converted mix.
