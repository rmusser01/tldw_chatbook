# Kokoro Voice Mixer (chatbook) — Design

Date: 2026-12-10
Status: Approved 2026-12-10; review revisions awaiting sign-off
Companion: tldw_server PR #4466 (branch `feat/kokoro-voice-mixer`), spec
`Docs/superpowers/specs/2026-12-09-kokoro-voice-mixer-design.md` in that repo.

## Intent

Let people make their own Kokoro voice by blending Kokoro voices, and ship a set of
ready-made blends ("starter mixes") by default. It is for people who like neither the
stock Kokoro voices nor voice cloning. The feature ports
[soundglade/kokoro-voice-mixer](https://github.com/soundglade/kokoro-voice-mixer)
(MIT) to chatbook, as the server PR did for the WebUI.

Mixes must be interchangeable with the server: the same recipe grammar and the same
starter recipes, so a recipe copied from one works in the other.

## Background (chatbook today, `origin/dev` 9fc2b5ae5b)

Chatbook already has a half-built blend feature. It does not work:

- **UI side.** Lab ▸ Speech has a "Voice Blends" view (`VoiceBlendsPane`,
  `UI/Speech/speech_settings_pane.py`; nav destination `voice-blends` in
  `UI/STTS_Window.py`). It shows blends as text, with Add / Import / Export actions.
  `Widgets/voice_blend_dialog.py` offers 10 hard-coded voices with weights 0–1 and
  saves to `<profile>/kokoro_voice_blends.json` (`TTS/voice_blend_paths.py`,
  `kokoro_ui_blend_file` / `write_kokoro_ui_blends`). The old format is
  `{name: {"name", "description", "voices": [[voice, normalized_weight], ...], ...}}`.
  Saved blends appear in pickers as `blend:<name>`.
- **Engine side** (`TTS/backends/kokoro.py`). `_parse_voice_config` resolves
  `blend:<name>` from a *different* store, `<profile>/kokoro_voice_blends/voice_blends.json`
  (`voice_blends_dir`, `saved_blends`). On every start that store is seeded with 8 default
  blends that no UI shows. A blend made in the UI is not found there, so the engine
  logs a warning and speaks `af_bella`.
- **Mixing is off by default** (`KOKORO_ENABLE_VOICE_MIXING`, default `False`), and uses
  the grammar `voice1:w1,voice2:w2`. With it on, the ONNX path (the default) speaks the
  text once per voice and sums the waveforms (`_generate_mixed_voice`). That gives a
  chorus of voices instead of a new voice. Only the PyTorch path blends voice styles
  (`kokoro_pytorch.mix_voices`). Its `parse_voice_mix` accepts `a(2)+b(1)`, but only
  with integer weights.
- **The engine's blend API has no product callers.** Only tests call `save_voice_blend`,
  `list_voice_blends`, `delete_voice_blend`, `get_voice_blend` and
  `create_blend_from_preset` (`Tests/TTS/test_kokoro_backend_profile_paths.py`,
  `Tests/TTS/test_loose_voice_finite_operations.py`).
- **Voices.** Chatbook lists all 54 Kokoro voices, in 9 languages
  (`TTS/legacy_catalogs.py` `KOKORO_VOICE_OPTIONS` / `KOKORO_VOICES`). The language
  comes from the first letter of the voice ID (`KOKORO_VOICE_LANGUAGES`); a request's
  `extra_params["language"]` overrides it.
- **kokoro-onnx 0.6.1** (installed) accepts `voice: str | NDArray[np.float32]` in
  `create` and `create_stream`, and exposes `get_voice_style(name)`. So ONNX can take a
  blended style array directly.
- **Live Kokoro voice pickers** (4):
  1. Speech playground: `UI/Speech/speech_catalog_mixin.py` `_legacy_voice_choices` +
     `_kokoro_blend_choices`, which list all 54 voices plus blends.
  2. The audiobook voice select: `UI/STTS_Window.py` ~1321, 7 voices plus blends.
  3. The audiobook per-character voice picker:
     `Widgets/TTS/character_voice_widget.py` ~345, 6 hard-coded voices, mounted at
     `STTS_Window.py` ~390.
  4. Global Settings ▸ Speech & TTS default voice:
     `Widgets/Settings_Widgets/speech_tts_settings_panel.py` `_legacy_voice_options`. It
     shows no blends, only "Custom…", and keeps an unknown current value as
     "(custom)".

  `speech_settings_mixin.py` `_update_default_voice_options` (~528) also reads the
  blend file, but it fills the retired settings form, which is never mounted
  (`SpeechSettingsGroup` has no importers).
- **Voice-list checks.** For Kokoro, `TTS/effective_settings.py` runs only
  `_validate_identifier`, which already accepts `mix:x` and recipes. Its voice-list check
  (~1211, `missing_exact`) runs only for audio_cpp. Profile availability also skips
  Kokoro voices.

  Kokoro selections are *reset* in two places:
  - the playground: `_legacy_voices` / `_retain_or_first` in
    `UI/stts_playground_catalog.py` ~462–490, against the choices from
    `_legacy_voice_choices`;
  - the audiobook select: `normalize_provider_voice_selection` in
    `speech_settings_mixin.py`.

  `speech_settings_pane.py` (~1055) only accepts `blend:` IDs when the provider is
  Kokoro.
- **Voice Blends navigation.** The view has no row in the Speech rail
  (`SPEECH_RAIL_SECTIONS`, `UI/Screens/stts_screen.py` ~48). It opens only from Studio
  TTS Preferences ▸ Voice tools (`speech_settings_pane.py` ~585). It behaves as a
  temporary voice tool: it has a Back button and is reset when you leave
  (`STTS_Window.py` ~1866, ~1915, ~2463).
- **No tldw_server TTS provider.** `Audio_Services_Interop/server_audio_services_service.py`
  wraps the server's audio API, but nothing in Speech or the TTS layer calls it.
- **Backup/recovery** already knows both blend paths (`TTS/recovery.py` ~166/179,
  `Backup_Recovery/detached_layout.py` ~983, `Backup_Recovery/config_adapter.py`
  `KOKORO_VOICE_BLENDS_DIR`).

## Goals

1. **Real blends in the engine.** Any Kokoro request may use a recipe or a `mix:` ID as
   its voice, on ONNX and PyTorch. The engine blends the voices' style vectors and
   produces one voice.
2. **Saved mixes.** Create, rename, edit, duplicate and delete mixes. A mix is a name,
   1–5 weighted Kokoro voices and a suggested speed. Mixes are stored in the profile.
3. **Mixes are voices everywhere.** Starter mixes and saved mixes appear in all four
   Kokoro pickers, and every voice-list check accepts them.
4. **Starter mixes ship by default:** the server's 7, identical recipes.
5. **A Voice Mixer view** replaces Voice Blends: build a mix, preview it, "Surprise
   me", save, and start from a starter or a saved mix.
6. **Nothing the user saved is lost.** Existing UI blends become mixes.

## Non-goals

- Server passthrough: listing or speaking the server's `mix:` voices from chatbook.
  That needs a tldw_server speech provider in chatbook first; it is separate work.
- Syncing mixes between chatbook and the server. The recipe text is the bridge.
- Mixing across providers. Blending only works within Kokoro's style space.
- Blend operators beyond weighted sums (Kokoro-FastAPI's `-` syntax).
- Exporting the blended style array as a voice file.
- Import/export of blend files (removed; recipe copy/paste replaces it).

## Anti-goals (failure even if it technically works)

- A selected voice that silently turns into another voice. Today's silent `af_bella`
  fallback for missing blends must go; a mix that can't be resolved is a clear error.
- A mix that stops working where it is already selected because the user deleted it.
- Mixes that only appear in the mixer.
- Breaking plain Kokoro voice IDs or the generic aliases `map_voice_to_kokoro` handles.
- Losing a user's saved blends, or overwriting a mix file chatbook can't read.

## Approaches considered

**Where blending happens** (the user chose local only, 2026-12-10):

- **Local only (chosen).** Chatbook's own Kokoro engine blends, and mixes are stored
  locally. It works offline, and it is the only option that can work today.
- **Both local and server passthrough.** Needs a new tldw_server speech provider in
  chatbook, which would change voice pickers app-wide. A project of its own.
- **Passthrough only.** Blocked on that provider, and useless offline.

**Where saved mixes live** (the user chose A, 2026-12-10):

- **A. One JSON file in the profile folder (chosen).** Reuse `kokoro_voice_blends.json`,
  with a new format inside. Backup and recovery already cover it, it is per-profile,
  and it is how blends are stored today.
- **B. A database table.** Needs a schema migration and its checks for a few dozen
  small records, and gains nothing.
- **C. Mixes as Voice Profiles.** The existing code deliberately keeps blends out of
  profiles ("without presenting them as profiles"), and a profile is a much heavier
  record.

## Design

### 1. Mix core — `tldw_chatbook/TTS/kokoro_voice_mix.py` (new)

Port the server's `kokoro_voice_mix.py` and the data half of `kokoro_starter_mixes.py`.
Keep the following identical to the server:

- **Grammar:** `voice[(weight)]` terms joined by `+`; `_TERM =
  [a-z]{2}_[a-z]+(?:\(\d+(?:\.\d+)?\))?`; 1–5 terms; no duplicates; weight finite and
  > 0; a term without a weight has weight 1. `is_recipe(v)` is `"+" in v or "(" in v`.
- **Blend:** `peak = max(w)`; `w_i' = w_i / peak`; `style = Σ(w_i' · style_i) / Σw_i'`.
  It works on numpy arrays and torch tensors.
- **format_recipe** leaves out weights equal to 1 and writes others with `{w:g}`.
- **Saved-mix limits:** weight ≤ 100 (`MIX_WEIGHT_MAX`), speed 0.5–2.0.
- **IDs:** `MIX_ID_RE = ^mix:[A-Za-z0-9_-]{1,100}$`. Starter IDs are `mix:starter-<slug>`;
  saved-mix IDs never start with `starter-`. **Chatbook only generates lowercase IDs**
  (12 hex characters), and every `mix:` lookup lowercases first.
  `TTS/legacy_request_builder.py` ~102 lowercases every voice (`voice=voice.lower()`), so
  a mixed-case ID would break in briefing audio and the first-run wizard, which build
  their requests there.
- **Starters:** the same 7 `StarterMix` rows (slug, name, recipe, speed, sample line):
  grace `af_nicole+af_aoede(0.2)` 0.9, kate `af_nicole+af_aoede` 0.85, emily
  `bf_lily+af_nicole(0.3)` 0.85, james `bm_lewis+am_onyx(0.2)+af_aoede(0.2)` 0.85,
  matthew `am_michael+af_aoede(0.5)` 0.85, ben `am_echo` 0.85, santa `am_santa` 0.9,
  with the server's sample lines verbatim. The module docstring credits
  soundglade/kokoro-voice-mixer (MIT).

One deliberate difference: **known voices are chatbook's 54** (`KOKORO_VOICES`), not
the server's 28 English ones, because chatbook already speaks all 54. A mix made only
of English voices also works on the server. *(My call.)*

Errors raise a chatbook error type that names the offending term, not the server's
`TTSInvalidInputError`.

### 2. Engine blending — `TTS/backends/kokoro.py`

- **One resolver** turns a request's voice string into `(base_voice_id, voice_arg)`:
  1. `mix:<id>`: a starter, or a saved mix *including deleted ones*, becomes its recipe.
  2. `blend:<key>` (legacy alias): the mix whose `legacy_key` equals `<key>`,
     case-insensitively (§3), deleted or not. It is never looked up by the mix's current
     name, so a rename can't break it and a new mix with the same name can't capture
     it. The comparison is case-insensitive because `TTS/legacy_request_builder.py`
     ~102 lowercases voices.
  3. A recipe is parsed against the known voices.
  4. Anything else is a plain voice: `map_voice_to_kokoro` as today (aliases kept).

  `voice_arg` is a plain ID for one plain voice, and a blended style otherwise. Both
  streaming generation paths (`_generate_onnx_stream`, `_generate_pytorch_stream`) go
  through this resolver. `generate_from_phonemes` and the two
  `generate_with_timestamps` methods have no product callers. The phoneme method also
  needs an API kokoro-onnx 0.6.1 lacks. So they are left as they are. *(My call.)*
- **ONNX:** for each term, `kokoro_instance.get_voice_style(id)` (cast to float32);
  blend; pass the array as `voice` to `create_stream` through the existing
  `_create_onnx_stream` wrapper. The language comes from the base voice.
- **PyTorch:** load each pack through the existing download-and-load path
  (`_download_voice_if_needed`, `_load_voice_pack`) and blend with the core's math.
  Replace `parse_voice_mix`'s integer-only grammar with the core parser.
- **Single-voice mixes** (Ben, Santa) speak as that voice.
- **Failures are loud.** An unknown `mix:` ID, an unknown `blend:` name, a malformed
  recipe, or a voice that isn't in the installed ONNX voice file raises
  `TTSOperationError` with a non-retryable code and a message naming the problem. It
  never falls back to `af_bella`.
- **Removed:**
  - `KOKORO_ENABLE_VOICE_MIXING`, everywhere it appears: the engine config,
    `TTS_Backends.py`, `settings_speech_tts.py`, `speech_settings_model.py`,
    `speech_settings_group.py`, `speech_settings_contracts.py`, the global Settings
    switch (`speech_tts_settings_panel.py` ~3515), `settings_search_index.py`, the
    `stts_events.py` binding and the shipped `config.toml`. Update the pinned tests and
    fixtures that list the key (`Tests/UI/fixtures/tts_settings_save_baseline.json`,
    `test_speech_settings_contracts.py`, `test_stts_settings_reconfiguration.py`,
    `test_legacy_backend_registry.py`). Grep for the key before calling this done.
  - The `voice:weight,…` grammar and `_generate_mixed_voice`.
  - The engine blend store: `voice_blends_dir`, `saved_blends`, `_load_saved_blends`,
    `_save_blends`, `_create_default_blends`, `save/get/list/delete_voice_blend`,
    `create_blend_from_preset` and the `KOKORO_VOICE_BLENDS_DIR` read.
- **Tests of the removed code.** Tests that check the blend store itself are deleted.
  Five tests in `Tests/TTS/test_loose_voice_finite_operations.py` use the blend store
  only as a vehicle for the backup/recovery file-operation fence:
  - `test_active_worker_drains_after_cancelled_waiter_and_resumes`
  - `test_ambiguous_native_close_blocks_capture_drain`
  - `test_rejected_write_preserves_cache_without_fictitious_writer`
  - `test_accepted_default_chain_finishes_after_intake_closes`
  - `test_partial_native_write_retires_only_after_temporary_cleanup`

  Port them to a backend that still does fenced loose-voice file I/O (Chatterbox's or
  Higgs's voice manager), so the fence keeps its coverage. If those managers don't fit
  the scenarios cleanly, run the same scenarios against a minimal test-only receiver
  decorated with `@voice_files.call` instead. Either way, the coverage stays.
  *(My call.)*
- **The fence and Kokoro.** Once the store is gone, Kokoro does no loose-voice file I/O.
  Drop the `@voice_files.call` wrapper from its `__init__` rather than giving
  `TTS/loose_voice_lifetime.py` `_root` a new Kokoro root. Rooting it at `voice_dir`
  would make recovery report that directory as an uncovered live source
  (`TTS/recovery.py` ~236–252).
- **Left untouched:** the backup/recovery references to the old paths. A user's old
  `kokoro_voice_blends/` directory stays on disk, unread.

### 3. Mix store — `kokoro_voice_blends.json`

- **Same file, new format**, written through `write_kokoro_ui_blends` (atomic, private):
  ```json
  {"format": "kokoro_voice_mixes", "version": 1,
   "mixes": [{"id": "k3f9a2c1d0e4", "name": "Narrator", "speed": 0.9, "deleted": false,
              "voices": [{"id": "af_nicole", "weight": 1.0}, {"id": "af_aoede", "weight": 0.2}]}]}
  ```
  The order of `voices` matters: the first entry is the base voice.
- **Validation on save**, as in the server's `normalize_voice_mix_config`: 1–5 voices,
  known IDs, no duplicates, 0 < weight ≤ 100, speed 0.5–2.0. Names are non-empty and
  trimmed, at most 80 characters, and unique (case-insensitive) among non-deleted
  mixes. Names are plain text: escape them wherever they are rendered.
- **Delete is a soft delete** (`"deleted": true`). Deleted mixes leave pickers but still
  resolve wherever their ID is stored. Pickers that reset unlisted voices may switch
  away; the delete confirmation says so.
- **Migration from the old format. Reads never write.** The engine and the pickers read
  the file while speaking and building lists. A write there would be an unfenced profile
  write during a possible backup capture, because the engine's fenced blend store is
  removed (§2). So the reader understands both formats and converts the old one in
  memory, the same way every time:
  - Each entry becomes a mix with its voices in order, speed 1.0, and
    `"legacy_key": "<original blend key>"`. `legacy_key` is an optional field of the v1
    format, present only on migrated mixes, and the `blend:` alias resolves through it.
  - Its ID is derived from the old key (the first 12 hex characters of its SHA-1). It is
    lowercase and stable across reads, so a selection made before the first save still
    resolves after it.
  - Its name is the old key, trimmed to 80 characters. A case-insensitive clash with
    an earlier entry gets " (2)", " (3)", and so on.
  - The description is dropped.
  - Entries whose voices don't validate are skipped, with a log line naming the entry.

  The mixer's first save writes the new format. It keeps the old file's raw entries
  verbatim under a `"legacy_blends"` key, so nothing is lost. There is no second file:
  recovery lists the profile files it covers by name (`TTS/recovery.py` ~179).
- **A file chatbook can't read is never overwritten.** If the file exists but doesn't
  parse as either format, the mixer shows the error and lists only the starters, and
  Save is refused until the user fixes or moves the file.
- **Reads** happen at speak time and when the pickers build their choices. The file is
  tiny, so there is no cache.

### 4. Mixes as voices

- **One choice helper** returns the Kokoro picker entries: all 54 stock voices, then the
  starters (`"Grace · starter"`), then the non-deleted saved mixes by name. The four
  live pickers in Background use it, and it replaces their blend-file code. The two
  audiobook pickers widen from 7 and 6 voices to the full list. The global Settings
  picker gains the mixes; "Custom…" stays. The retired form's blend-reading block is
  deleted along with the rest of the old blend UI code; the retired form is otherwise
  left alone. *(My call.)*
- **The picker is the voice list.** For Kokoro, the pickers' choices are what selections
  are checked against (Background), so nothing in `legacy_catalog` changes. Each picker
  reads the choice helper when it builds its options.
- **Pickers stay current.** The playground rebuilds its Kokoro list only when a catalog
  is applied (provider change and similar, `speech_catalog_mixin.py` `_apply_catalog`
  callers), not when you come back from the mixer. After a save, rename, duplicate or
  delete, the mixer posts a "Kokoro mixes changed" message, and the mounted Speech
  pickers (playground, both audiobook pickers) rebuild their Kokoro options. If the
  builder finds those panes are remounted on every view switch anyway, the message can
  go. Either way, a mix saved in the mixer must be selectable in the playground at once,
  with no restart or provider switch. "Use" depends on this.
- **Unlisted selections.** A selection that isn't in a picker's list, such as a deleted
  mix, is reset by the pickers that reset today (the playground and the audiobook
  select). The server accepted the same behaviour, and the delete confirmation warns
  about it. Everything that speaks without a picker in the way keeps resolving it: the
  global Settings value (kept as "(custom)"), and any stored setting the engine reads
  directly.
- **Stored `blend:` selections** are translated to their migrated `mix:<id>` wherever a
  picker keeps or normalizes a selection (`_retain_or_first` /
  `normalize_provider_voice_selection` and their callers). They then show as the mix
  instead of being reset.
- **Typed voices.** A recipe or `mix:` ID typed in a "Custom…" voice field already
  passes `_validate_identifier` and now works for Kokoro. The `blend:`-only checks
  (`normalize_provider_voice_selection`, `speech_settings_pane.py` ~1055) become "mix
  IDs and recipes are Kokoro-only" checks.

### 5. Voice Mixer view (replaces Voice Blends)

- **Placement** (the user's choice, 2026-12-10):
  - A "🎛️ Voice Mixer" row in the Speech sidebar, under "Additional features" directly
    below Voice Cloning (`SPEECH_RAIL_SECTIONS`). It is an ordinary view, so the
    temporary voice-tool behaviour (Back button, reset on leave) goes.
  - The Studio TTS Preferences ▸ Voice tools button opens the same view, and its
    helper copy says "Voice Mixer".
  - A "Mix a voice" link in the playground, shown only while Kokoro is the provider,
    opens the mixer. It sits under the text box with the other voice-source rows
    (Chatterbox's reference clip, Higgs's voice upload), which already appear and
    disappear with the provider. *(Placement refined in plan review.)* It works like the server's link on its Voice tab.
  - The view reuses the existing `blends` view slot and `voice-blends` destination;
    renaming those internal IDs is the builder's call. `VoiceBlendsPane`'s content,
    `VoiceBlendDialog`, and the blend import/export/list code in
    `speech_settings_mixin.py` are replaced.
- **Sketch** (no slider widget exists in Textual 8 or this codebase, so weights use −/+
  buttons and ←/→ when focused):
  ```
  Voice Mixer · Kokoro
  Name   [ Narrator                     ]
         Voice                       Weight            Share
   ★     [Nicole (US Female)   ▾]  [−] ██████████ [+]   83%  [✕]
   ☆     [Aoede (US Female)    ▾]  [−] ██░░░░░░░░ [+]   17%  [✕]
   [+ Add voice]  [Surprise me]
   Speed  [−] 0.90 [+]
   Recipe [ af_nicole+af_aoede(0.2)                     ]
   Sample [ Hi, I'm Grace. Today we're making pasta…    ]
   [▶ Preview]  [Save]  [Save as new]  [Delete]
  ─────────────────────────────────────────────────────────
   Starter mixes  Grace · Kate · Emily · James · Matthew · Ben · Santa
                  [Use] [Duplicate]
   My mixes       Narrator · Bedtime · …          [Use] [Edit] [Delete]
  ```
- **Controls:**
  - Add a voice from the 54 stock voices (no mixes inside mixes). At most 5.
  - Each voice has a weight from 0.05 to 1.00 in steps of 0.05. The share column shows
    `w / Σw` as percentages that total 100 (largest-remainder rounding, as in the
    reference app). A recipe loaded with weights above 1 (for example `a(2)+b(1)`) is
    rescaled by its largest weight when it loads (`a+b(0.5)`). The blend already
    divides by the largest weight, so the voice is identical, and there is no special
    mode for "unedited" weights. *(My call.)*
  - ★ marks the base voice; choosing ★ on another row moves that voice to the top.
    Removing the base voice promotes the next one.
  - Speed 0.6–1.3, step 0.05, default 0.9. A saved mix's speed is only the mixer's
    default; other screens use their own speed setting.
  - "Surprise me" makes a random mix of 2–3 distinct voices that share the language of
    the current base voice (English when the mixer is empty). A random Japanese base
    reading the English sample line would sound broken. *(My call.)*
  - **Recipe field:** it shows the current recipe, and pasting a valid recipe loads it.
    An invalid one shows an inline error naming the bad term.
  - **Preview** speaks the sample text with the recipe and the mixer speed, so nothing
    needs saving first. The precedent is the audiobook chapter preview, which posts
    `STTSPlaygroundGenerateEvent` from outside the playground (`STTS_Window.py` ~1483).
    But that event's result may land in the playground's output panel rather than play
    where the user is. Requirement: the user hears the preview while staying in the
    mixer, and a second Preview while one is running is refused, not queued. The builder
    verifies the routing before building on it. When Kokoro isn't ready, Preview is
    disabled with the reason, as the playground shows it. Choosing a starter fills in its
    sample line.
  - **Save / Save as new / Rename (name field) / Delete.** The delete confirmation says:
    "Screens already using this mix keep using it, but it leaves the voice lists. Some
    screens may switch to another voice the next time they open."
  - **Use** switches the Speech playground to Kokoro with this mix selected, and returns
    to the playground.
  - Starters are read-only: Use and Duplicate only. Duplicate creates a saved mix called
    "<name> copy", or "<name> copy (2)" and so on when that name is taken.
- **Unsaved edits and backups.** The mixer tells the backup/maintenance check whether
  its draft differs from the mix it was loaded from. Today any open Voice Blends view
  makes that check refuse as "unknown editor state". Leaving the mixer with unsaved
  edits discards them without asking, as the old dialog did. *(Plan review.)*
- Follow the repo's markup rules (TASK-1513): mix names are user text, so escape them in
  labels and tooltips, and pass `markup=False` to `notify` calls that include them.

### 6. Docs

- `Docs/User_Guide/lab.md`: a "Speech: Kokoro voice mixer" section covering how to
  mix, recipe syntax, `mix:` IDs, the starters (with the MIT credit), the delete
  behavior, and the fact that recipes work in tldw_server too.
- Remove the stale blend claims (`blend:` prefix, 🎭 emoji) from
  `Docs/Development/TTS/TTS-Implementation-Summary.md`.

## Decisions

The user's (2026-12-10):
- Local only; no server passthrough in this PR.
- Storage A: one JSON file in the profile folder.
- Grammar and starter recipes identical to the server.
- The mixer gets a Speech sidebar row below Voice Cloning, plus a "Mix a voice" link in
  the playground when Kokoro is selected.

Settled by the server design and carried over: 1–5 voices; the first voice is the base
and sets the language; the weighted-mean blend; soft delete; a mix's speed applies only
in the mixer; starters read-only with Duplicate; `mix:` ID shapes.

Designer's calls (open to override):
- Mixes may use all 54 voices.
- Import/export is replaced by the recipe field.
- Every Kokoro picker shows all 54 voices plus mixes, which widens the two audiobook
  pickers.
- A deleted mix may be reset by pickers that reset unlisted voices (as on the server);
  stored `blend:` selections are translated to their migrated mix.
- The five backup/recovery fence tests that rode on the old blend store are ported, not
  dropped.
- The engine blend store, its 8 hidden defaults, the mixing switch and the
  audio-layering path are deleted rather than kept beside the new code.
- `blend:<name>` stays as a legacy alias for migrated blends.
- Unresolvable mixes and recipes are errors, never a fallback voice.
- Weights are edited with −/+ in steps of 0.05; shares are derived.
- Reads never write; old blends are converted in memory and the first mixer save persists them, keeping the raw old entries in the same file.

## Left to the builder

- Helper names and module split within `TTS/`, and where the choice helper lives.
- The exact `TTSOperationError` codes and messages.
- How the mixer reuses the playground's synthesis and playback path for Preview.
- Mixer layout details, within the Speech views' existing styling.
- Whether internal IDs (`voice-blends`, `blends`) are renamed.

## Delivery

One PR into `dev`, in this order of commits: the mix core (§1); engine blending and the
removals (§2); the store and migration (§3); mixes as voices (§4); the mixer view (§5);
docs (§6).

**Derived artifacts this touches.** `./scripts/preflight.sh` catches all of them; read
what it reports before regenerating anything.
- Removing `VoiceBlendDialog` and adding the mixer change the generated CSS bundles
  (`screen_css_scoped.tcss` / `screen_css_self.tcss`).
- They also change the boot-budget snapshots. `Tests/Performance/boot_budget_snapshots/
  preimport_payload.json` lists `voice_blend_paths` and `voice_blend_dialog`, and
  `boot_css_bytes.json` lists the dialog's CSS.
- `Tests/UI/modal_wide_tier_registry.py` names `VoiceBlendDialog`.
- New log lines may need rows in the persistent-diagnostic inventory, and new label or
  notify sites must pass the markup census.

## Testing

- **Core:** parity tables against the server: the same good and bad recipes (`mix:../x`,
  6 terms, `af_bella(-1)`, `af_bella(nan)`, duplicates, unknown voice) give the same
  verdicts. The starter list equals the server's recipes and speeds. Blend math is
  checked against hand-computed arrays, for numpy and torch.
- **Engine:** the resolver handles a plain ID, an alias, a recipe, a starter, a saved
  mix, a deleted mix, an unknown mix, a `blend:` alias and a malformed recipe (error,
  no fallback). ONNX passes a float32 array to `create_stream` (fake instance with a
  voices dict). The base voice sets the language. PyTorch blends packs. Nothing calls
  the audio-layering path anymore.
- **Real model:** speak a recipe through the real ONNX bundle and assert non-silent
  audio that differs from either source voice. The test is skipped when the model files
  are absent. A local copy is in the main server checkout,
  `/Users/macbook-dev/Documents/GitHub/tldw_server2/models/kokoro/onnx/`, as
  `model.onnx` and `voices-v1.0.bin`. Chatbook's default model name is
  `kokoro-v1.0.onnx`, so the test takes the paths from environment variables.
- **Store:**
  - save, rename, duplicate, soft delete, and name uniqueness;
  - an old-format file is read correctly: good and bad entries, stable derived IDs,
    and a working `blend:` alias;
  - resolving a voice and building a picker leave the file's bytes unchanged;
  - the first save writes the new format, with the raw old entries under
    `legacy_blends`;
  - an unreadable file is never overwritten.
- **Case:** a saved `mix:` ID and a starter survive `build_legacy_speech_request`'s
  lowercasing and still resolve.
- **Voices everywhere:**
  - the choice helper's contents;
  - `effective_settings` accepts a Kokoro `mix:` voice and a recipe;
  - all four live pickers list the starters and saved mixes, and a newly saved mix
    appears without a restart;
  - a stored `blend:<key>` selection shows as its migrated mix in the playground and
    the audiobook select;
  - a deleted mix still speaks through the global Settings value.
- **Fence coverage:** the five ported backup/recovery tests pass on their new backend.
- **UI (Textual pilot):** add and remove voices, base promotion, shares totalling 100,
  recipe paste (valid and invalid), Save / Save as new / Delete, Use, and Preview
  disabled when Kokoro isn't ready. The sidebar row, the Voice tools button and the
  playground's "Mix a voice" link (shown only for Kokoro) all open the mixer. A mix
  saved in the mixer is selectable in the playground at once. Preview plays while the
  mixer stays open. "Surprise me" stays within one language. Plus a live check with the verify skill against a
  scratch profile.
- Run every pytest through the scratch HOME/XDG/`TLDW_CONFIG_PATH` wrapper, never
  against the real profile.
