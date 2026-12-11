# Kokoro Voice Mixer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace chatbook's broken Kokoro "Voice Blends" with a working voice mixer:
blended Kokoro voices from recipes and `mix:` IDs on ONNX and PyTorch, saved and starter
mixes usable in every Kokoro picker, and a Voice Mixer view. Recipes and starters must
be interchangeable with tldw_server PR #4466.

**Architecture:**
- A pure core module holds the grammar, blend math and starter list.
- A store module owns `kokoro_voice_blends.json` (new format; reads never write) and
  resolves `mix:` / `blend:` IDs.
- The Kokoro engine turns any voice string into one style: an ID, a numpy array
  (ONNX) or a tensor (PyTorch).
- The pickers share one choice helper.
- The new `VoiceMixerPane` replaces `VoiceBlendsPane` and `VoiceBlendDialog`.

**Tech Stack:** Python 3.12, Textual 8.2, numpy, kokoro-onnx 0.6.1, torch (optional),
pytest + pytest-asyncio + xdist.

**Spec:** `Docs/superpowers/specs/2026-12-10-kokoro-voice-mixer-design.md`. Read it before
any task. Server reference (read-only):
`/Users/macbook-dev/Documents/GitHub/tldw_server2/.worktrees/kokoro-voice-mixer/tldw_Server_API/app/core/TTS/{kokoro_voice_mix.py,kokoro_starter_mixes.py}`.

**Backlog task:** TASK-45821
(`backlog/tasks/task-45821 - Kokoro-voice-mixer-blended-voices-saved-and-starter-mixes-Speech-mixer-view.md`).

## Global Constraints

- **Work location.** Work only in
  `WT=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/kokoro-voice-mixer`
  (branch `feat/kokoro-voice-mixer`, PR base `dev`). Start every shell command with
  `cd $WT &&`. Never touch the main checkout.
- **Running tests.** Run every pytest through the scratch wrapper, never bare:
  `PT=/private/tmp/claude-501/s/403814046672/scratchpad/pt.sh; $PT $WT <paths> -q -n auto`.
  It sets a scratch HOME/XDG/`TLDW_CONFIG_PATH`. Use xdist (`-n auto`) for every run
  except `Tests/Architecture`.
- **UI tests and config.** A UI test that reaches a config read must be decorated
  `@private_profile_test` (from `Tests.private_profile`), or it errors locally with
  `RecoveryRequired`.
- **Git.**
  - Pass `-c gc.auto=0 -c maintenance.auto=false` to every fetch, commit, rebase,
    merge, cherry-pick and pull.
  - Stage explicit paths; never `git add -A`.
  - Never use `--no-verify`. Never use `git stash`.
  - End every commit message with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Grammar** (identical to the server): term `[a-z]{2}_[a-z]+(?:\(\d+(?:\.\d+)?\))?`.
  Terms are joined by `+`. A recipe has 1–5 terms with no duplicates, and each weight is
  finite and > 0. A missing weight is 1. `is_recipe(v) = "+" in v or "(" in v`.
- **Blend:** `peak = max(w)`; `style = Σ((w_i/peak)·style_i) / Σ(w_i/peak)`.
- **Saved mixes:** weight ≤ 100, speed 0.5–2.0, name trimmed, 1–80 characters, unique
  (casefold) among non-deleted mixes.
- **IDs.**
  - Pattern: `^mix:[A-Za-z0-9_-]{1,100}$`. Starters are `mix:starter-<slug>`.
  - Chatbook generates only lowercase 12-hex IDs (`secrets.token_hex(6)`).
  - Every `mix:` lookup lowercases the ID first, because `legacy_request_builder.py`
    lowercases voices.
- **Known voices:** chatbook's 54 (`tldw_chatbook.TTS.legacy_catalogs.KOKORO_VOICES`).
- **Starters**, verbatim from the server (slug, name, recipe, speed, sample text): grace,
  kate, emily, james, matthew, ben, santa. Copy the `StarterMix(...)` rows from the
  server's `kokoro_starter_mixes.py` exactly.
- **Errors.**
  - The engine never falls back to `af_bella`.
  - A voice the engine can't resolve raises
    `TTSOperationError(code="request_invalid", retryable=False, operation_id="kokoro_voice", message=<names the problem>)`.
- **Markup** (TASK-1513 rules). Mix names are user text:
  - `escape_markup(...)` (`tldw_chatbook/Utils/input_validation.py`) wraps them in Select
    option labels, Button labels and tooltips; Select options parse markup.
  - `notify(..., markup=False)` for messages that contain them.
- **Starter labels** in pickers are `"<Name> · starter"`; saved-mix labels are
  `"<Name> · mix"`.

## Review Focus

1. **Lowercased IDs.** A saved `mix:` ID goes through `build_legacy_speech_request`,
   which lowercases it; it must still resolve. Pinned in Task 2
   (`test_resolve_is_case_insensitive`) and Task 3
   (`test_mix_voice_survives_legacy_request_lowercasing`).
2. **Corrupt or hand-edited mix file.** Bad JSON, a wrong top-level type, or a
   non-object mix entry must never be overwritten, and must never crash a picker
   (starters still listed). Pinned in Task 2 (`test_unreadable_file_lists_only_starters`,
   `test_save_refuses_unreadable_file`).
3. **Mix names with markup** (`[b]`, `[/]`) in Select options and notifications must not
   raise `MarkupError`. Pinned in Task 2 (`test_choice_labels_escape_markup`) and Task 7
   (`test_markup_name_round_trips_through_mixer`).
4. **A voice missing from the installed ONNX voice file** (an older `voices.bin`) gives a
   clear `request_invalid` error naming the voice, not a crash or a fallback. Pinned in
   Task 3 (`test_onnx_missing_voice_is_clear_error`).
5. **Old blend file edge cases.** Duplicate names that differ only in case, overlong
   names, and invalid voices: migration keeps every valid entry, and IDs are stable
   across reads. Pinned in Task 2 (`test_legacy_names_dedupe_and_trim`,
   `test_legacy_ids_are_stable`).

---

### Task 1: Mix core — grammar, blend math, starters

**Files:**
- Create: `tldw_chatbook/TTS/kokoro_voice_mix.py`
- Modify: `tldw_chatbook/TTS/backends/kokoro.py:111-122`. Move `KOKORO_VOICE_LANGUAGES`
  into the new module, and have `kokoro.py` import it so the name stays importable from
  `kokoro.py`.
- Test: `Tests/TTS/test_kokoro_voice_mix.py`

**Interfaces:**
- Produces (all in `tldw_chatbook.TTS.kokoro_voice_mix`):
  - `class KokoroMixError(ValueError)`
  - `KOKORO_MIX_VOICES: tuple[str, ...]` (= `legacy_catalogs.KOKORO_VOICES`)
  - `KOKORO_VOICE_LANGUAGES: dict[str, str]` (moved)
  - `MAX_MIX_VOICES = 5`, `MIX_WEIGHT_MAX = 100.0`, `MIX_SPEED_MIN = 0.5`,
    `MIX_SPEED_MAX = 2.0`, `MIX_NAME_MAX = 80`
  - `MIX_ID_RE`, `RECIPE_SYNTAX_RE`, `STARTER_PREFIX = "mix:starter-"`
  - `@dataclass(frozen=True) class MixTerm: voice_id: str; weight: float`
  - `is_recipe(voice: str) -> bool`
  - `parse_recipe(recipe: str, known_voice_ids: Collection[str] | None = None) -> list[MixTerm]`
  - `format_recipe(terms: Sequence[MixTerm]) -> str` (omits weight 1; others `{w:g}`)
  - `blend_styles(terms: Sequence[MixTerm], load_style: Callable[[str], T]) -> T`
  - `validate_mix(terms: Sequence[MixTerm], speed: float) -> tuple[tuple[MixTerm, ...], float]`:
    known voices, 1–5 terms, no duplicates, 0 < weight ≤ 100, speed 0.5–2.0. Raises
    `KokoroMixError`.
  - `voice_language(voice_id: str) -> str` (from the first letter; default `"en-us"`)
  - `@dataclass(frozen=True) class StarterMix: slug: str; name: str; recipe: str; speed: float; sample_text: str`
  - `STARTER_MIXES: tuple[StarterMix, ...]`
  - `starter_by_id(mix_id: str) -> StarterMix | None` (lowercases first)

- [ ] **Step 1: Write the failing tests** in `Tests/TTS/test_kokoro_voice_mix.py`

```python
import math
import numpy as np
import pytest
from tldw_chatbook.TTS import kokoro_voice_mix as m

GOOD = {
    "af_nicole+af_aoede(0.2)": [("af_nicole", 1.0), ("af_aoede", 0.2)],
    "af_bella(2)+af_sky(1)": [("af_bella", 2.0), ("af_sky", 1.0)],
    "af_bella+af_sky": [("af_bella", 1.0), ("af_sky", 1.0)],
    "am_echo": [("am_echo", 1.0)],
    "jf_alpha+af_sky(0.5)": [("jf_alpha", 1.0), ("af_sky", 0.5)],  # chatbook: all 54 voices
}
BAD = ["mix:../x", "af_a+af_b+af_c+af_d+af_e+af_f", "af_bella(-1)", "af_bella(nan)",
       "af_bella+af_bella", "af_nobody", "af_bella()", "AF_BELLA", "af_bella+", ""]

@pytest.mark.parametrize("recipe,expected", GOOD.items())
def test_parse_good_recipes(recipe, expected):
    terms = m.parse_recipe(recipe, m.KOKORO_MIX_VOICES)
    assert [(t.voice_id, t.weight) for t in terms] == expected

@pytest.mark.parametrize("recipe", BAD)
def test_parse_bad_recipes(recipe):
    with pytest.raises(m.KokoroMixError):
        m.parse_recipe(recipe, m.KOKORO_MIX_VOICES)

def test_format_round_trip():
    assert m.format_recipe(m.parse_recipe("af_nicole+af_aoede(0.2)")) == "af_nicole+af_aoede(0.2)"
    assert m.format_recipe([m.MixTerm("af_bella", 2.0), m.MixTerm("af_sky", 1.0)]) == "af_bella(2)+af_sky"

def test_blend_is_weighted_mean_numpy():
    styles = {"af_a": np.full((2, 1, 3), 1.0, np.float32), "af_b": np.full((2, 1, 3), 4.0, np.float32)}
    out = m.blend_styles([m.MixTerm("af_a", 2.0), m.MixTerm("af_b", 1.0)], styles.__getitem__)
    assert out.shape == (2, 1, 3)
    assert np.allclose(out, (2 * 1.0 + 1 * 4.0) / 3)

def test_blend_is_weighted_mean_torch():
    torch = pytest.importorskip("torch")
    styles = {"af_a": torch.full((2, 3), 1.0), "af_b": torch.full((2, 3), 4.0)}
    out = m.blend_styles([m.MixTerm("af_a", 2.0), m.MixTerm("af_b", 1.0)], styles.__getitem__)
    assert torch.allclose(out, torch.full((2, 3), 2.0))

def test_blend_with_huge_weights_stays_finite():
    styles = {"af_a": np.ones(3), "af_b": np.zeros(3)}
    out = m.blend_styles([m.MixTerm("af_a", 1e300), m.MixTerm("af_b", 1e300)], styles.__getitem__)
    assert np.allclose(out, 0.5)

def test_starters_match_server_exactly():
    assert [(s.slug, s.name, s.recipe, s.speed) for s in m.STARTER_MIXES] == [
        ("grace", "Grace", "af_nicole+af_aoede(0.2)", 0.9),
        ("kate", "Kate", "af_nicole+af_aoede", 0.85),
        ("emily", "Emily", "bf_lily+af_nicole(0.3)", 0.85),
        ("james", "James", "bm_lewis+am_onyx(0.2)+af_aoede(0.2)", 0.85),
        ("matthew", "Matthew", "am_michael+af_aoede(0.5)", 0.85),
        ("ben", "Ben", "am_echo", 0.85),
        ("santa", "Santa", "am_santa", 0.9),
    ]
    for starter in m.STARTER_MIXES:
        m.parse_recipe(starter.recipe, m.KOKORO_MIX_VOICES)
        assert starter.sample_text

def test_starter_lookup_is_case_insensitive():
    assert m.starter_by_id("MIX:STARTER-GRACE").slug == "grace"
    assert m.starter_by_id("mix:starter-nope") is None

@pytest.mark.parametrize("terms,speed", [
    ([], 1.0), ([m.MixTerm("af_bella", 101)], 1.0), ([m.MixTerm("af_bella", 1)], 2.5),
    ([m.MixTerm("af_bella", math.inf)], 1.0), ([m.MixTerm("xx_nobody", 1)], 1.0),
])
def test_validate_mix_rejects(terms, speed):
    with pytest.raises(m.KokoroMixError):
        m.validate_mix(terms, speed)

def test_voice_language():
    assert m.voice_language("bf_lily") == "en-gb"
    assert m.voice_language("jf_alpha") == "ja"
```

- [ ] **Step 2: Run and confirm failure:** `$PT $WT Tests/TTS/test_kokoro_voice_mix.py -q -n auto`.
  Expected: collection error, `No module named 'tldw_chatbook.TTS.kokoro_voice_mix'`.
- [ ] **Step 3: Implement** `tldw_chatbook/TTS/kokoro_voice_mix.py`.
  - Port the server's `kokoro_voice_mix.py` (grammar, `parse_recipe`, `format_recipe`,
    `blend_styles`) and the `StarterMix` rows. Swap `TTSInvalidInputError` for
    `KokoroMixError`.
  - `validate_mix` reuses `parse_recipe` on `"+".join(f"{id}({w:g})")` for the
    known-voice and duplicate checks, as the server's `normalize_voice_mix_config` does.
  - The module docstring credits soundglade/kokoro-voice-mixer (MIT).
  - The module imports nothing heavy (no numpy, no torch).
  - Move the `KOKORO_VOICE_LANGUAGES` dict here, and import it in `kokoro.py`.
- [ ] **Step 4: Run** `$PT $WT Tests/TTS/test_kokoro_voice_mix.py Tests/TTS/test_kokoro_onnx_lifecycle.py -q -n auto`.
  Expected: all pass.
- [ ] **Step 5: Commit**
  `git add tldw_chatbook/TTS/kokoro_voice_mix.py tldw_chatbook/TTS/backends/kokoro.py Tests/TTS/test_kokoro_voice_mix.py`,
  message `feat(tts): add Kokoro voice-mix core (grammar, blend, starters)`.

---

### Task 2: Mix store — file format, old-blend migration, resolution, picker choices

**Files:**
- Create: `tldw_chatbook/TTS/kokoro_voice_mix_store.py`
- Test: `Tests/TTS/test_kokoro_voice_mix_store.py`

**Interfaces:**
- Consumes: Task 1 (`MixTerm`, `parse_recipe`, `format_recipe`, `validate_mix`,
  `starter_by_id`, `STARTER_MIXES`, `MIX_ID_RE`, `KokoroMixError`, `MIX_NAME_MAX`).
  Also `voice_blend_paths.kokoro_ui_blend_file()`, `write_kokoro_ui_blends(payload)` and
  `write_private_json(path, payload, application_owned_directory=...)`.
- Produces (all in `tldw_chatbook.TTS.kokoro_voice_mix_store`):
  - `MIXES_FILE_FORMAT = "kokoro_voice_mixes"`, `MIXES_FILE_VERSION = 1`
  - `class KokoroMixStoreError(RuntimeError)`
  - `@dataclass(frozen=True) class SavedMix: id: str; name: str; terms: tuple[MixTerm, ...]; speed: float; deleted: bool = False; legacy_key: str | None = None`,
    with properties `voice_id -> f"mix:{id}"` and `recipe -> format_recipe(terms)`
  - `@dataclass(frozen=True) class MixStore: mixes: tuple[SavedMix, ...] = (); legacy_blends: Mapping[str, Any] | None = None; error: str | None = None`
    - `active() -> tuple[SavedMix, ...]`
    - `by_voice_id(voice_id: str) -> SavedMix | None` (lowercases; includes deleted)
    - `by_legacy_key(key: str) -> SavedMix | None` (casefold; includes deleted)
  - `load_mix_store(path: Path | None = None) -> MixStore`. Never writes. `None` means
    `kokoro_ui_blend_file()`, resolved on every call (it follows `TLDW_CONFIG_PATH`, so
    a profile switch is seen; never cache the path). A file over 1 MiB counts as
    unreadable (`error` set), so a stray huge file can't stall a picker on the UI
    thread.
  - `save_mix_store(store: MixStore, path: Path | None = None) -> None`. Raises
    `KokoroMixStoreError` when `store.error`. `None` means `write_kokoro_ui_blends`.
  - `new_mix_id() -> str` (12 lowercase hex)
  - `upsert_mix(store: MixStore, mix: SavedMix) -> MixStore`. Validates through
    `validate_mix` plus the name rules; name uniqueness ignores the mix itself, so a
    rename to a different case of its own name works. Rejects any `id` that is not 12
    lowercase hex characters, so a starter ID or a hand-made ID can never be saved.
    Raises `KokoroMixError`.
  - `unique_mix_name(store: MixStore, base: str) -> str`. Returns the first of `base`,
    `"base (2)"`, `"base (3)"`, … that no active mix uses (casefold), with `base`
    trimmed so the result fits in 80 characters. The old-blend conversion and Duplicate
    both use it.
  - `soft_delete_mix(store: MixStore, mix_id: str) -> MixStore`
  - `resolve_mix_voice(voice: str, store: MixStore | None = None) -> str`. Turns
    `mix:`/`blend:` into a recipe. Raises `KokoroMixError("Voice mix not found: …")`.
    Reads the file only when the voice isn't a starter. When the store has `error`, a
    saved-mix lookup raises `KokoroMixError` naming the file problem
    (`"Kokoro voice mixes file can't be read: …"`) instead of "not found".
  - `kokoro_mix_choices(store: MixStore | None = None) -> list[tuple[str, str]]`: the
    starters in `STARTER_MIXES` order, then the active saved mixes sorted by
    `name.casefold()`, as `(label, voice_id)`.
  - `legacy_blend_selection(voice: object, store: MixStore | None = None) -> object`.
    Returns `"blend:<key>"` as its migrated `"mix:<id>"`; any other value is returned
    unchanged.

- [ ] **Step 1: Write the failing tests** in `Tests/TTS/test_kokoro_voice_mix_store.py`.
  Use `tmp_path / "kokoro_voice_blends.json"` and pass `path=` explicitly. Follow
  `Tests/TTS/test_voice_blend_paths.py` for private-file setup.
  - `test_missing_file_is_empty_store`: `load_mix_store(p)` gives `MixStore()` with no
    error.
  - `test_save_and_reload_round_trip`:
    - upsert `SavedMix(new_mix_id(), "Narrator", (MixTerm("af_nicole", 1), MixTerm("af_aoede", .2)), .9)`;
    - save, then load;
    - assert the file's JSON has `format == "kokoro_voice_mixes"`, `version == 1`, and
      `mixes[0]["voices"] == [{"id": "af_nicole", "weight": 1.0}, {"id": "af_aoede", "weight": 0.2}]`;
    - the reloaded mix equals the original.
  - `test_name_rules`: blank, 81 characters, or a casefold duplicate of an active mix →
    `KokoroMixError`. A duplicate of a *deleted* mix's name is allowed.
  - `test_soft_delete_keeps_resolving`: after `soft_delete_mix`, `active()` excludes it,
    and `resolve_mix_voice(mix.voice_id, store) == mix.recipe`.
  - `test_resolve_starter_without_file`: patch `load_mix_store` to raise;
    `resolve_mix_voice("mix:starter-grace") == "af_nicole+af_aoede(0.2)"`.
  - `test_resolve_is_case_insensitive`: `resolve_mix_voice(mix.voice_id.upper(), store) == mix.recipe`.
  - `test_resolve_unknown_raises`: for `"mix:nope"`, `"mix:../x"` and `"blend:nope"`,
    `pytest.raises(KokoroMixError, match="not found")`.
  - `test_legacy_file_converted_in_memory`:
    - write the old shape
      `{"Duet": {"name": "Duet", "description": "d", "voices": [["af_bella", 0.6], ["af_sarah", 0.4]]}}`;
    - load; one mix named `"Duet"` with `legacy_key == "Duet"`, terms
      `af_bella 0.6, af_sarah 0.4`, speed `1.0`;
    - the file's bytes are unchanged after load;
    - `resolve_mix_voice("blend:duet", store)` resolves (case-insensitive);
    - `legacy_blend_selection("blend:Duet", store) == store.mixes[0].voice_id`.
  - `test_legacy_ids_are_stable`: two loads of the same old file give equal IDs, and the
    ID is the first 12 hex characters of `sha1("Duet".encode()).hexdigest()`.
  - `test_legacy_names_dedupe_and_trim`: keys `"Duet"`, `"duet"` and an 90-character key
    give names `"Duet"`, `"duet (2)"` and the first 80 characters. An entry with voice
    `"zz_bad"` is skipped and the rest are kept.
  - `test_first_save_preserves_legacy_raw`: load the old file, upsert a new mix and save.
    The JSON has `legacy_blends` equal to the original mapping, and the migrated mix is
    persisted with its `legacy_key`. A second load-upsert-save keeps `legacy_blends`
    unchanged.
  - `test_legacy_entry_with_only_voices`: `{"first": {"voices": [["af_bella", 1.0]]}}` (the
    shape `Tests/TTS/test_voice_blend_paths.py` uses, with no name or description)
    converts to a mix named `"first"`.
  - `test_choices_follow_active_profile_and_ignore_home_decoy`: port
    `test_voice_blend_paths.py`'s two profile tests (lines ~75–131) to
    `kokoro_mix_choices()` with no `store` argument. Switching `TLDW_CONFIG_PATH`
    switches which saved mixes are listed, and a decoy
    `~/.config/tldw_cli/kokoro_voice_blends.json` is never read.
  - `test_upsert_rejects_foreign_ids`: IDs `"starter-grace"`, `"ABCDEF012345"` and
    `"abc"` raise `KokoroMixError`.
  - `test_unique_mix_name`: with an active `"Grace copy"`,
    `unique_mix_name(store, "Grace copy") == "Grace copy (2)"`; a name owned only by a
    deleted mix is free.
  - `test_saved_mix_with_unreadable_file_names_problem`: with `store.error` set,
    `resolve_mix_voice("mix:0123456789ab", store)` raises with `"can't be read"` in the
    message.
  - `test_oversized_file_is_unreadable`: a 1 MiB + 1 byte file sets `store.error`.
  - `test_unreadable_file_lists_only_starters`: for `"{not json"`, `"[]"` and
    `{"format": "kokoro_voice_mixes", "version": 1, "mixes": [5]}`, `store.error` is set.
    `kokoro_mix_choices(store)` returns exactly the 7 starter entries.
  - `test_save_refuses_unreadable_file`: `pytest.raises(KokoroMixStoreError)`, and the
    file's bytes are unchanged.
  - `test_choice_labels_and_order`: the first entry is `("Grace · starter", "mix:starter-grace")`,
    and the saved active mixes follow, sorted by name, as `("Narrator · mix", "mix:<id>")`.
    Deleted mixes are absent.
  - `test_choice_labels_escape_markup`: a mix named `"[b]Loud[/b]"` gets the label
    `escape_markup("[b]Loud[/b]") + " · mix"`.
- [ ] **Step 2: Run and confirm failure:** `$PT $WT Tests/TTS/test_kokoro_voice_mix_store.py -q -n auto`.
  Expected: import error.
- [ ] **Step 3: Implement** `kokoro_voice_mix_store.py`.
  - **Detecting the old format:** a top-level dict with no `"format"` key, whose values
    are dicts carrying a `"voices"` list of `[voice, weight]` pairs. `"name"` and
    `"description"` are optional.
  - **Converting old entries:**
    - ID: `sha1(key.encode()).hexdigest()[:12]`.
    - Name: the key trimmed to 80 characters; casefold collisions get `" (2)"`,
      `" (3)"`, and so on.
    - Skip entries that fail `validate_mix`, with
      `logger.warning("Skipping old Kokoro blend {!r}: {}", key, error)`.
  - **Unreadable file:** JSON or shape errors set `error` and return no mixes.
    `OSError` on read does the same.
  - **`save_mix_store`** serializes `{"format", "version", "mixes": [...], "legacy_blends"?}`.
- [ ] **Step 4: Run** `$PT $WT Tests/TTS/test_kokoro_voice_mix_store.py Tests/TTS/test_voice_blend_paths.py -q -n auto`.
  Expected: pass.
- [ ] **Step 5: Commit**: the two new files, message
  `feat(tts): add Kokoro mix store with in-memory blend migration`.

---

### Task 3: Engine blending (ONNX + PyTorch); old mixing paths removed

**Files:**
- Modify: `tldw_chatbook/TTS/backends/kokoro.py`
  - `__init__` ~351: drop `enable_voice_mixing`.
  - `_generate_onnx_stream` ~847–1068. Both of its `voice_config` call sites (the
    streaming one at ~904–909 and the encoded one at ~967–978) take the new voice
    argument. The debug log at ~884 must log `request.voice` (the recipe or ID), never
    the voice argument: a blended style is a 510×256 float array.
  - Delete `_parse_voice_config` ~1074–1123 and `_generate_mixed_voice` ~1125–1182.
  - `_generate_pytorch_stream` ~1334–1370.
- Modify: `tldw_chatbook/TTS/kokoro_pytorch.py:254-273`. `parse_voice_mix` delegates to
  `parse_recipe` (decimal weights).
- Modify: `tldw_chatbook/TTS/TTS_Backends.py:290-295`. Drop the
  `KOKORO_ENABLE_VOICE_MIXING` pass-through.
- Test: `Tests/TTS/test_kokoro_mix_engine.py` (new).
- Update the existing tests that use the old grammar or remove pieces:
  - `Tests/TTS/test_kokoro_onnx_lifecycle.py`: the `"mixed"` mode voice becomes
    `"af_heart+bf_emma"`, and its fake runtime gains `get_voice_style`.
  - `Tests/TTS/test_kokoro_validation.py:28,109`.
  - `Tests/TTS/test_kokoro_pytorch_runtime.py` (`mix_voices` at ~423/436/543,
    `backend.enable_voice_mixing = True` at ~537).
  - `Tests/TTS/test_kokoro_encoded_audio_limits.py:~115–160`. The two tests that set
    `backend.enable_voice_mixing = True` exercise the per-voice duration limit of the
    removed audio-layering path. Delete them; the single-voice limit tests stay.
  - `Tests/TTS/test_legacy_backend_registry.py:128`.
- Create: `Tests/TTS/test_kokoro_mix_real_model.py`

**Interfaces:**
- Consumes: Task 1 (`parse_recipe`, `is_recipe`, `blend_styles`, `voice_language`,
  `KOKORO_MIX_VOICES`, `KokoroMixError`, `MixTerm`) and Task 2 (`resolve_mix_voice`).
- Produces, in `kokoro.py`:
  - `@dataclass(frozen=True) class ResolvedKokoroVoice: base_voice: str; terms: tuple[MixTerm, ...]`
    with property `is_blend -> len(terms) > 1`.
  - `KokoroTTSBackend._resolve_voice(self, voice: str) -> ResolvedKokoroVoice`. Order:
    1. `mix:`/`blend:` → `resolve_mix_voice`;
    2. `is_recipe` → `parse_recipe(..., KOKORO_MIX_VOICES)`;
    3. otherwise `map_voice_to_kokoro` as a single term.

    Any `KokoroMixError` becomes the Global Constraints `TTSOperationError`.
  - `KokoroTTSBackend._onnx_voice(self, resolved) -> str | np.ndarray`. Returns the plain
    ID for one term. Otherwise it returns the float32 `blend_styles` over
    `self.kokoro_instance.get_voice_style(id)`. A `KeyError` becomes `request_invalid`
    with "Kokoro voice '<id>' is not in the installed voice file".
  - Language for both paths: the request's `extra_params["language"]` if present, else
    `voice_language(resolved.base_voice)`.

- [ ] **Step 1: Write the failing tests** in `Tests/TTS/test_kokoro_mix_engine.py`.
  Reuse `make_backend` and the `SimpleNamespace(create_stream=...)` fake pattern from
  `test_kokoro_onnx_lifecycle.py`, adding `get_voice_style=styles.__getitem__`, where
  `styles` maps voice IDs to `np.full((510, 1, 256), k, np.float32)`.
  - `test_recipe_reaches_onnx_as_blended_float32_array`: request voice
    `"af_nicole+af_aoede(0.2)"`. The captured `kwargs["voice"]` is an `np.ndarray`,
    `dtype == np.float32`, `shape == (510, 1, 256)`, its values equal the hand-computed
    weighted mean, and `kwargs["lang"] == "en-us"`.
  - `test_plain_voice_reaches_onnx_as_string`: `voice == "af_heart"`.
  - `test_plain_alias_still_maps`: an OpenAI-style alias from `KOKORO_VOICE_MAP` (pick
    one key from it) reaches `create_stream` as its mapped Kokoro ID string.
  - `test_single_voice_mix_speaks_plain_voice`: `"mix:starter-ben"` reaches
    `create_stream` as the string `"am_echo"`, and `get_voice_style` is not called.
  - `test_starter_mix_resolves`: `"mix:starter-emily"` gives the blend of
    `bf_lily`/`af_nicole`, `lang == "en-gb"`.
  - `test_saved_and_deleted_mix_resolve`: monkeypatch
    `kokoro_voice_mix_store.load_mix_store` to return a store with one deleted mix; that
    mix's `voice_id` speaks.
  - `test_blend_alias_resolves`: `"blend:duet"` → the migrated mix.
  - `test_unresolvable_voice_is_request_invalid_without_fallback`: for `"mix:nope"`,
    `"af_bella(-1)"` and `"af_bella+af_bella"`, `TTSOperationError` with
    `.code == "request_invalid"`, `.retryable is False`, and `create_stream` never
    called.
  - `test_onnx_missing_voice_is_clear_error`: `get_voice_style` raises `KeyError` for
    `"af_aoede"`; the message contains `"af_aoede"`.
  - `test_mix_voice_survives_legacy_request_lowercasing`: build the request with
    `build_legacy_speech_request(provider_id="kokoro", model_id="kokoro", voice=mix.voice_id.upper(), text="hi", response_format="pcm", speed=1.0)`;
    the backend resolves it.
  - `test_pytorch_blends_packs`: fake `_kokoro_pt_modules` / `_load_voice_pack` /
    `_download_voice_if_needed` as `test_kokoro_pytorch_runtime.py` does. The voice pack
    handed to generation equals the weighted mean of the two packs (`torch.allclose`).
    `pytest.importorskip("torch")`.
  - `test_old_mixing_paths_are_gone`: `not hasattr(KokoroTTSBackend, "_generate_mixed_voice")`,
    `not hasattr(KokoroTTSBackend, "_parse_voice_config")`, and the old-grammar voice
    `"af_bella:0.5,af_sky:0.5"` is no longer parsed as a mix. It contains no `+` or
    `(`, so it is a plain voice, and it reaches `create_stream` as that literal string,
    which kokoro-onnx rejects as it would any unknown voice.
  - The language rule is unchanged from today: `extra_params["language"]` wins, then
    the base voice's prefix.
- [ ] **Step 2: Run and confirm failure:** `$PT $WT Tests/TTS/test_kokoro_mix_engine.py -q -n auto`.
- [ ] **Step 3: Implement** the resolver, `_onnx_voice` and the PyTorch blend
  (`blend_styles` over the loaded packs, replacing the `mix_voices` call). Remove
  `_parse_voice_config`, `_generate_mixed_voice`, `enable_voice_mixing` and the
  `TTS_Backends.py` pass-through. Leave `generate_from_phonemes` and both
  `generate_with_timestamps` alone (spec §2).
- [ ] **Step 4: Update the existing tests listed above** to the new grammar and
  behaviour; delete assertions that only exercised the removed paths.
- [ ] **Step 5: Write the real-model test** `Tests/TTS/test_kokoro_mix_real_model.py`.
  - Skip unless the env vars `KOKORO_TEST_MODEL_PATH` and `KOKORO_TEST_VOICES_PATH` name
    existing files, and `kokoro_onnx` is importable.
  - Build `KokoroTTSBackend({"KOKORO_USE_ONNX": True, "KOKORO_MODEL_PATH": ..., "KOKORO_VOICES_JSON_PATH": ...})`
    and `await backend.initialize()`.
  - Speak `"Hello there."` as `pcm` with `"af_nicole+af_aoede(0.2)"` and with
    `"af_nicole"`.
  - Assert both are non-silent (`np.abs(samples).max() > 0.01`) and that the two arrays
    differ.
  - Run it once locally with
    `KOKORO_TEST_MODEL_PATH=/Users/macbook-dev/Documents/GitHub/tldw_server2/models/kokoro/onnx/model.onnx`
    and `KOKORO_TEST_VOICES_PATH=.../voices-v1.0.bin`. Expected: pass.
- [ ] **Step 6: Run** `$PT $WT Tests/TTS/test_kokoro_mix_engine.py Tests/TTS/test_kokoro_onnx_lifecycle.py Tests/TTS/test_kokoro_validation.py Tests/TTS/test_kokoro_pytorch_runtime.py Tests/TTS/test_kokoro_encoded_audio.py Tests/TTS/test_kokoro_encoded_audio_limits.py Tests/TTS/test_legacy_backend_registry.py -q -n auto`.
  Expected: pass (the real-model test is skipped without the env vars).
- [ ] **Step 7: Commit** the touched files, message
  `feat(tts): blend Kokoro voice styles on ONNX and PyTorch; drop audio layering`.

---

### Task 4: Remove the engine blend store; port the backup/recovery fence tests

**Files:**
- Modify: `tldw_chatbook/TTS/backends/kokoro.py`
  - Delete the `voice_blends_dir` setup (~354–390), `_load_saved_blends`,
    `_save_blends`, `_create_default_blends`, `save/get/list/delete_voice_blend` and
    `create_blend_from_preset`.
  - Drop `@voice_files.call` from `__init__` and the now-unused imports
    (`default_kokoro_backend_blend_directory`, `voice_files` if unused,
    `secure_private_directory` / `verify_trusted_directory` if unused).
- Modify: `tldw_chatbook/TTS/loose_voice_lifetime.py:64`. Drop `"voice_blends_dir"` from
  the root-attribute tuple, since no fenced class has it any more.
- Modify: `tldw_chatbook/TTS/voice_blend_paths.py`. Delete
  `default_kokoro_backend_blend_directory` if nothing else uses it; grep `Backup_Recovery`
  and `TTS/recovery.py` first. Recovery code that names the old path by string stays.
- Modify: `Tests/TTS/test_kokoro_backend_profile_paths.py`. Delete the blend-dir and
  blend-store tests; keep any that still apply to remaining behaviour.
- Modify: `Tests/TTS/test_loose_voice_finite_operations.py`.
  - Drop the `"kokoro"` cases in `test_installed_backend_exact_root_roundtrip` and
    `test_fresh_constructor_denied_before_filesystem_effects`.
  - Port the five Kokoro-only scenarios.
- Modify: `Tests/TTS/test_voice_recovery_sources.py`, only if it constructs the Kokoro
  blend store.

**Interfaces:**
- Consumes: nothing new.
- Produces: `KokoroTTSBackend` without blend-store attributes. Kokoro does no fenced
  loose-voice I/O.

- [ ] **Step 1: Port the five fence scenarios** named in spec §2:
  `test_active_worker_drains_after_cancelled_waiter_and_resumes`,
  `test_ambiguous_native_close_blocks_capture_drain`,
  `test_rejected_write_preserves_cache_without_fictitious_writer`,
  `test_accepted_default_chain_finishes_after_intake_closes` and
  `test_partial_native_write_retires_only_after_temporary_cleanup`.
  - Replace `KokoroTTSBackend.save_voice_blend` with a synchronous, fenced write on
    `HiggsVoiceProfileManager` or `ChatterboxVoiceManager` (read both; pick the one whose
    write path matches the scenario: private atomic write plus an in-memory cache).
  - Keep each scenario's assertions about drain, pause, `RecoveryRequired` and cache.
  - If neither manager fits a scenario, define a minimal test-only receiver in the child
    script: a class with one root attribute (`voice_samples_dir`) and one
    `@voice_files.call` method that writes through `atomic_private_write_text`.
  - Run them **before** deleting the store:
    `$PT $WT Tests/TTS/test_loose_voice_finite_operations.py -q -n auto`. Expected: pass.
- [ ] **Step 2: Delete the store code and its Kokoro-only tests** (Files above).
- [ ] **Step 3: Run** `$PT $WT Tests/TTS/test_loose_voice_finite_operations.py Tests/TTS/test_kokoro_backend_profile_paths.py Tests/TTS/test_voice_recovery_sources.py Tests/TTS/test_voice_blend_paths.py Tests/TTS/test_kokoro_mix_engine.py Tests/Backup_Recovery -q -n auto`.
  Expected: pass, with no new failures against a detached `origin/dev` run of the same
  `Tests/Backup_Recovery` set.
- [ ] **Step 4: Check** `cd $WT && git grep -n "saved_blends\|save_voice_blend\|voice_blends_dir\|_create_default_blends" -- tldw_chatbook Tests`.
  Expected: no hits outside comments in recovery code.
- [ ] **Step 5: Commit**, message
  `refactor(tts): remove Kokoro engine blend store; port fence tests`.

---

### Task 5: Remove the `KOKORO_ENABLE_VOICE_MIXING` setting everywhere

**Files** (from `git grep -n KOKORO_ENABLE_VOICE_MIXING`; re-run it first):
- Modify:
  - `tldw_chatbook/UI/Speech/settings_speech_tts.py:1053,2158`
  - `tldw_chatbook/UI/Speech/speech_settings_model.py:435`
  - `tldw_chatbook/UI/Speech/speech_settings_group.py:354`
  - `tldw_chatbook/UI/Speech/speech_settings_contracts.py:476`
  - `tldw_chatbook/Widgets/Settings_Widgets/speech_tts_settings_panel.py:~3515` (the
    switch row)
  - `tldw_chatbook/UI/Screens/settings_search_index.py:160`
  - `tldw_chatbook/Event_Handlers/STTS_Events/stts_events.py:188`
  - the shipped `config.toml:201` (find its real path with `git grep -n` on the key)
- Update the pinned tests and fixtures:
  - `Tests/UI/fixtures/tts_settings_save_baseline.json`
  - `Tests/UI/test_speech_settings_contracts.py:94`
  - `Tests/TTS/test_stts_settings_reconfiguration.py:249`

**Interfaces:** none produced. A user's existing config that still holds the key must
load and save without error; the key is ignored.

- [ ] **Step 1: Update the pinned expectations first:** drop the key and the
  `kokoro-voice-mixing-switch` control from the save-baseline fixture and the two pinned
  test lists above. Add `test_saved_config_with_old_mixing_key_still_loads` to
  `Tests/TTS/test_stts_settings_reconfiguration.py`: a config whose `[app_tts]` holds
  `KOKORO_ENABLE_VOICE_MIXING = true` loads into Kokoro settings values with no
  `voice_mixing` entry, and saving them raises nothing.
- [ ] **Step 2: Run and confirm failure:** the pins now disagree with the code.
- [ ] **Step 3: Remove the key and the switch** at every site, and update the
  fixtures/pins.
- [ ] **Step 4: Run** `$PT $WT Tests/UI/test_speech_settings_contracts.py Tests/TTS/test_stts_settings_reconfiguration.py Tests/UI/test_speech_settings_completeness.py Tests/UI/test_speech_kokoro_defaults.py -q -n auto`,
  plus every test file matching `git grep -l "speech_tts_settings_panel\|settings_search_index" -- Tests`.
  Expected: pass. Then
  `cd $WT && git grep -n "KOKORO_ENABLE_VOICE_MIXING\|voice-mixing-switch" -- tldw_chatbook Tests config.toml`.
  Expected: no hits. (The spec and this plan mention the key; that's fine.)
- [ ] **Step 5: Commit**, message `refactor(settings): remove the Kokoro voice-mixing switch`.

---

### Task 6: Mixes in every Kokoro picker; typed-voice checks; `blend:` translation

**Files:**
- Modify: `tldw_chatbook/UI/Speech/speech_catalog_mixin.py:1402-1438`.
  `_legacy_voice_choices` appends `kokoro_mix_choices()` for Kokoro; delete
  `_kokoro_blend_choices`. The selected voice passes through `legacy_blend_selection`
  before `controls_from_catalog` / `_retain_or_first`.
- Modify: `tldw_chatbook/UI/STTS_Window.py:~1282-1345`. `_update_voice_options` builds
  Kokoro as `list(KOKORO_VOICE_OPTIONS) + kokoro_mix_choices()`. Delete the blend-file
  block, the `#audiobook-voice-blends-label` Static (~378) and its toggling. Run the
  current value through `legacy_blend_selection` before `normalize_provider_voice_selection`.
- Modify: `tldw_chatbook/Widgets/TTS/character_voice_widget.py:~345`. Kokoro gets
  `list(KOKORO_VOICE_OPTIONS) + kokoro_mix_choices()`.
- Modify: `tldw_chatbook/Widgets/Settings_Widgets/speech_tts_settings_panel.py`
  `_legacy_voice_options`. For `"kokoro"`, append `kokoro_mix_choices()` before
  "Custom…".
- Modify: `tldw_chatbook/UI/Speech/speech_settings_mixin.py:85`.
  `normalize_provider_voice_selection` treats `mix:` IDs and recipes as Kokoro-only (was
  `blend:`). Delete the retired form's blend-reading block (~528–549); leave the rest of
  that form alone.
- Modify: `tldw_chatbook/UI/Speech/speech_settings_pane.py:~1055`. An exact voice that
  starts with `mix:` or `blend:`, or `is_recipe`, needs Kokoro. Error copy:
  `"Voice mixes are available only with Kokoro"`.
- Test: `Tests/UI/test_kokoro_mix_pickers.py` (new).
- Update:
  - `Tests/UI/test_stts_profile_library.py:81-108,1183`: the `blend:duet` fixtures
    become mixes;
  - `Tests/UI/test_speech_kokoro_defaults.py:126`;
  - `Tests/TTS/test_voice_blend_paths.py`: delete the three `_kokoro_blend_choices`
    assertions (~89–131). Task 2's
    `test_choices_follow_active_profile_and_ignore_home_decoy` carries their
    guarantees.

**Interfaces:**
- Consumes: Task 2 (`kokoro_mix_choices`, `legacy_blend_selection`, `load_mix_store`)
  and `legacy_catalogs.KOKORO_VOICE_OPTIONS`.
- Produces: none new. Every live Kokoro picker reads the choice helper each time it
  builds options. Speech views are re-mounted on every view switch
  (`STTS_Window._mount_view` removes and re-mounts children), so no change message is
  needed.

- [ ] **Step 1: Write the failing tests** in `Tests/UI/test_kokoro_mix_pickers.py`.
  Monkeypatch `kokoro_voice_mix_store.load_mix_store` to return a store holding
  "Narrator" (active), "Old" (deleted) and a migrated "Duet" (`legacy_key="Duet"`).
  - `test_playground_choices_include_starters_and_active_mixes`: `_legacy_voice_choices("kokoro", KOKORO_VOICES)`
    contains `("Grace · starter", "mix:starter-grace")` and `("Narrator · mix", <id>)`,
    and not "Old".
  - `test_audiobook_and_character_pickers_list_all_voices_and_mixes`: mount
    `CharacterVoiceWidget` in a minimal `App` (`app.run_test()`) with provider `kokoro`.
    The options contain all 54 `KOKORO_VOICES` plus the starters and "Narrator".
    `@private_profile_test` if it reads config.
  - `test_settings_default_voice_lists_mixes_before_custom`: `_legacy_voice_options("kokoro")`
    ends with `(..., "mix:<id>")` followed by `("Custom…", _CUSTOM_ID_SENTINEL)`.
  - `test_blend_selection_translates_to_mix`: `normalize_provider_voice_selection("kokoro", legacy_blend_selection("blend:Duet"), ids)`
    gives Duet's `mix:` ID. The playground's `_retain_or_first` path also keeps a stored
    `"blend:Duet"` selection as Duet's `mix:` ID instead of resetting it.
  - `test_effective_settings_accepts_kokoro_mix_and_recipe`: Kokoro effective settings
    built with voice `"mix:starter-grace"` and with `"af_nicole+af_aoede(0.2)"` keep
    that voice. Use the builder the existing `effective_settings` tests use.
  - `test_mix_ids_and_recipes_are_kokoro_only`: `normalize_provider_voice_selection("openai", "mix:starter-grace", ("alloy",)) == "alloy"`,
    and likewise for a recipe.
  - `test_studio_exact_mix_voice_needs_kokoro`: the Studio pane validation rejects
    `voice_id="mix:starter-grace"` with provider `openai`, showing the error copy above.
  - `test_new_mix_visible_after_view_switch`: in the `STTS_Window` harness that
    `Tests/UI/test_speech_profile_navigation.py` uses, save a mix through
    `save_mix_store`, then `request_view("playground")`. The playground voice select
    offers it.
- [ ] **Step 2: Run and confirm failure:** `$PT $WT Tests/UI/test_kokoro_mix_pickers.py -q -n auto`.
- [ ] **Step 3: Implement** the edits listed under Files.
- [ ] **Step 4: Run** `$PT $WT Tests/UI/test_kokoro_mix_pickers.py Tests/UI/test_stts_profile_library.py Tests/UI/test_speech_kokoro_defaults.py Tests/UI/test_speech_profile_navigation.py -q -n auto`,
  plus the panel's own tests (`git grep -l speech_tts_settings_panel -- Tests`).
  Expected: pass.
- [ ] **Step 5: Commit**, message `feat(speech): list Kokoro mixes in every Kokoro voice picker`.

---

### Task 7: Voice Mixer view (replaces Voice Blends pane and dialog)

**Files:**
- Create: `tldw_chatbook/UI/Speech/voice_mixer_model.py` (pure draft logic).
- Create: `tldw_chatbook/UI/Speech/voice_mixer_pane.py` (`VoiceMixerPane`).
- Modify: `tldw_chatbook/UI/Speech/speech_settings_pane.py`. Delete `VoiceBlendsPane`
  (~233–273) and `VOICE_BLEND_ACTIONS` (~107–123), and their `__all__` rows.
- Modify: `tldw_chatbook/UI/Speech/speech_settings_mixin.py`. Delete
  `_load_kokoro_voice_blends`, `_show_add_voice_blend_dialog`, `_import_voice_blends`,
  `_export_voice_blends`, their button branches (~409–416) and the `VoiceBlendDialog` /
  blend-path imports.
- Delete: `tldw_chatbook/Widgets/voice_blend_dialog.py` and
  `Tests/UI/test_voice_blend_dialog.py`.
- Modify: `tldw_chatbook/UI/STTS_Window.py`. The `blends` view (~2083) mounts
  `VoiceMixerPane(id="speech-voice-mixer-pane")`, and `editor_pane()` (~2164) maps
  `"blends"` to `VoiceMixerPane`.
- Modify: `tldw_chatbook/Backup_Recovery/unsaved_editors.py` `_editor` (~579–610). Add
  a branch for `_exact(owner, "UI.Speech.voice_mixer_pane", "VoiceMixerPane")` with
  label `"Voice Mixer"` and `dirty = owner.has_unsaved_editor_state()`. Without it, any
  backup or maintenance started while the mixer is open is refused as
  `unknown-editor-state`; today's Voice Blends view has the same problem.
- Modify: `tldw_chatbook/UI/Wizards/first_run_voice_step_state.py:555`. Move the body of
  `run_omnivoice_sample` into a provider-neutral
  `synthesize_wav_sample(*, provider_id, model_id, voice, text, speed, provider_label, extra_params=None, service=None, max_response_bytes=8 * 1024 * 1024) -> VoiceSampleResult`
  in the same module. It keeps the `validate_voice_sample_text`, size cap and
  RIFF/WAVE checks. Its error reads `f"{provider_label} returned audio that could not be played."`,
  so the OmniVoice text is unchanged. `run_omnivoice_sample` becomes a call to it, and
  its existing tests must still pass unchanged.
- Remove the old blend controls' bookkeeping:
  - `UI/Speech/speech_settings_contracts.py` ~481–484: the ownership rows for
    `add-voice-blend-btn`, `kokoro-voice-blends-list` and any other blend button ID
    that `git grep "voice-blend"` finds there;
  - `UI/Speech/speech_settings_model.py:146,160`;
  - `UI/Speech/speech_settings_group.py:351` (the `kokoro-voice-blends-list` label);
  - `scripts/markup_interpolation_census.tsv` rows for
    `SpeechSettingsMixin._export_voice_blends`, `._import_voice_blends`,
    `._show_add_voice_blend_dialog` and `VoiceBlendDialog.save_blend`;
  - the diagnostic inventory row for the "Saved Kokoro voice blends could not be
    loaded" warning deleted with `_kokoro_blend_choices` in Task 6, if preflight
    reports it.

  Their tests: `Tests/UI/test_speech_settings_contracts.py:113,116,199` and
  `Tests/UI/test_speech_settings_completeness.py:84`.
- Derived artifacts:
  - regenerate the CSS bundles with `python tldw_chatbook/css/build_css.py` (including
    `widget_defaults_*` if the pane has `BUNDLED_CSS`);
  - update `Tests/UI/modal_wide_tier_registry.py:77` (drop `VoiceBlendDialog`);
  - update `Tests/Performance/boot_budget_snapshots/{preimport_payload,boot_css_bytes}.json`
    the way their tests instruct;
  - add any new log sites to the persistent-diagnostic inventory, read before `--write`.
- Test: `Tests/UI/test_voice_mixer_model.py`, `Tests/UI/test_voice_mixer_pane.py`, and a
  Voice Mixer case in `Tests/Backup_Recovery/test_unsaved_editors.py`. Update
  `Tests/UI/test_speech_settings_completeness.py:24,81-94`.

**Interfaces:**
- Consumes: Task 1 (`MixTerm`, `parse_recipe`, `format_recipe`, `STARTER_MIXES`,
  `starter_by_id`, `KOKORO_MIX_VOICES`, `voice_language`, `KokoroMixError`) and Task 2
  (`load_mix_store`, `save_mix_store`, `upsert_mix`, `soft_delete_mix`, `new_mix_id`,
  `unique_mix_name`, `SavedMix`, `KokoroMixStoreError`). Also `FileOutputSurface`
  (`tldw_chatbook/UI/file_output_attempt.py`), `ConfirmationDialog`
  (`tldw_chatbook/Widgets/confirmation_dialog.py`), `synthesize_wav_sample` (above),
  `speech_local_dependency_availability()` (`UI/Lab_Modules/lab_speech_status.py`) and
  `get_tts_service().get_catalog("kokoro")`.
- Produces:
  - In `voice_mixer_model.py`:
    - `WEIGHT_MIN = 0.05`, `WEIGHT_MAX = 1.0`, `WEIGHT_STEP = 0.05`
    - `SPEED_MIN = 0.6`, `SPEED_MAX = 1.3`, `SPEED_STEP = 0.05`, `SPEED_DEFAULT = 0.9`
    - `@dataclass(frozen=True) class MixerDraft: terms: tuple[MixTerm, ...] = (); speed: float = 0.9; name: str = ""; mix_id: str | None = None`,
      with property `recipe`
    - `draft_from_recipe(recipe: str, *, speed: float = 0.9, name: str = "", mix_id: str | None = None) -> MixerDraft`
      (parses, then rescales by the largest weight)
    - `shares(terms: Sequence[MixTerm]) -> tuple[int, ...]` (largest-remainder
      percentages, summing to 100)
    - `add_voice(draft, voice_id) -> MixerDraft` (weight 1.0; `KokoroMixError` at 5 voices
      or on a duplicate)
    - `remove_voice(draft, index) -> MixerDraft`
    - `make_base(draft, index) -> MixerDraft` (moves the term to index 0)
    - `step_weight(draft, index, steps: int) -> MixerDraft` (clamped to
      `[0.05, 1.0]`, rounded to 2 decimals)
    - `step_speed(draft, steps: int) -> MixerDraft`
    - `language_group(voice_id) -> str` (`"en"` for the `a`/`b` prefixes, else
      `voice_language`)
    - `surprise(rng: random.Random, base_voice: str | None) -> MixerDraft`: 2–3 distinct
      voices from `base_voice`'s language group (English when `None`), with weights
      drawn from `{0.20, 0.25, …, 1.00}`.
  - `class VoiceMixerPane(Vertical)` (layout per spec §5). Widget IDs used by tests:
    - `#voice-mixer-name` (Input)
    - per row `i`: `#voice-mixer-voice-{i}` (Select), `#voice-mixer-minus-{i}`,
      `#voice-mixer-weight-{i}` (focusable bar; `left`/`right` bindings step the weight
      by −1/+1), `#voice-mixer-plus-{i}`, `#voice-mixer-base-{i}`,
      `#voice-mixer-remove-{i}`, `#voice-mixer-share-{i}` (Static)
    - `#voice-mixer-add`, `#voice-mixer-surprise`
    - `#voice-mixer-speed-minus`, `#voice-mixer-speed-plus`, `#voice-mixer-speed-value`
    - `#voice-mixer-recipe` (Input), `#voice-mixer-recipe-error`
    - `#voice-mixer-sample` (Input)
    - `#voice-mixer-preview`, `#voice-mixer-save`, `#voice-mixer-save-new`
    - `#voice-mixer-starter-select`, `#voice-mixer-starter-use`,
      `#voice-mixer-starter-duplicate`
    - `#voice-mixer-mine-select`, `#voice-mixer-mine-use`, `#voice-mixer-mine-edit`,
      `#voice-mixer-mine-delete`

    Delete lives in the "My mixes" row only and acts on the selected mix. The editor's
    Delete in the spec sketch is folded into it.
    Also `VoiceMixerPane.has_unsaved_editor_state() -> bool`: true when the draft
    (terms, speed, name) differs from the mix it was loaded from, or from the empty
    draft for a new one.
  - `class KokoroMixUseRequested(Message)` with `voice_id: str`. Posted by both Use
    buttons; Task 8 handles it.

- [ ] **Step 1: Write the model tests** `Tests/UI/test_voice_mixer_model.py`:
  - `shares([MixTerm("af_a", 1), MixTerm("af_b", 0.2)]) == (83, 17)`
  - three equal weights give `(34, 33, 33)`; any draft's shares sum to 100
  - `draft_from_recipe("af_bella(2)+af_sky(1)").recipe == "af_bella+af_sky(0.5)"`
  - `add_voice` past 5 raises; a duplicate raises
  - `remove_voice(d, 0)` promotes the old index 1 to base
  - `make_base(d, 2)` moves term 2 to the front and keeps the others' order
  - `step_weight` clamps at 0.05 and 1.0; `step_speed` clamps at 0.6 and 1.3
  - `surprise(random.Random(7), "jf_alpha")`: every voice starts with `"j"`, and there
    are 2–3 voices
  - `surprise(random.Random(7), None)`: every voice starts with `"a"` or `"b"`
  - every `surprise` result passes `validate_mix`
- [ ] **Step 2: Run and confirm failure;** implement `voice_mixer_model.py`; run again.
  Expected: pass.
- [ ] **Step 3: Write the pane tests** `Tests/UI/test_voice_mixer_pane.py`. Mount
  `VoiceMixerPane` in a minimal `App` (`app.run_test()`, `@private_profile_test` where a
  config read happens). Point the store at `tmp_path` by monkeypatching
  `kokoro_voice_mix_store.kokoro_ui_blend_file` / `write_kokoro_ui_blends`.
  - `test_add_remove_and_base_promotion_update_shares`
  - `test_weight_buttons_and_arrow_keys_step_weight`. `+`/`−` and, with
    `#voice-mixer-weight-0` focused, `right`/`left` each move the weight by 0.05 and
    update `#voice-mixer-share-*` and `#voice-mixer-recipe`.
  - `test_choosing_starter_fills_sample_line`. Selecting Emily in
    `#voice-mixer-starter-select` sets `#voice-mixer-sample` to Emily's `sample_text`.
  - `test_surprise_me_stays_in_base_language`. With a `jf_alpha` base, Surprise me
    gives rows whose voices all start with `"j"`.
  - `test_recipe_paste_valid_and_invalid`. A valid paste replaces the rows. An invalid
    one (`af_bella+af_bella`) shows `#voice-mixer-recipe-error` naming
    `"Duplicate voice 'af_bella'"` and leaves the rows unchanged.
  - `test_save_new_then_edit_then_save`. Save as new writes one mix; editing and Save
    updates the same ID; Save as new creates a second ID.
  - `test_duplicate_starter_creates_copy`. Duplicate on Grace gives a saved mix named
    `"Grace copy"` with the Grace recipe. A second Duplicate gives `"Grace copy (2)"`
    (via `unique_mix_name`).
  - `test_save_as_new_with_taken_name_shows_error`. Save as new with an active mix's
    name shows an inline error naming the clash and writes nothing.
  - `test_save_write_failure_is_shown`. `write_kokoro_ui_blends` raising
    `PrivatePathError` (an `OSError`) shows the error inline and in a
    `notify(..., markup=False)`, and the draft is kept.
  - `test_unsaved_state_tracks_draft`. A freshly loaded mix reports
    `has_unsaved_editor_state() is False`; a weight step makes it `True`; Save makes it
    `False` again.
  - `test_delete_confirms_with_spec_copy_and_soft_deletes`. The confirmation message
    equals the spec §5 text exactly. After confirming, the mix is gone from
    `#voice-mixer-mine-select` and still resolves.
  - `test_markup_name_round_trips_through_mixer`. A name `"[b]x[/]"` saves, lists and
    notifies without `MarkupError`.
  - `test_preview_disabled_when_kokoro_not_ready`. With
    `speech_local_dependency_availability` faked to `kokoro=False`,
    `#voice-mixer-preview.disabled` is true and its tooltip contains
    `"tldw_chatbook[local_tts]"`. With dependencies present but `get_catalog` raising,
    the tooltip is `"The TTS service is unavailable"`.
  - `test_preview_plays_in_mixer_and_refuses_overlap`.
    - Fake `get_tts_service` to yield a tiny WAV, and fake
      `FileOutputSurface.play` to record calls.
    - Press Preview twice quickly: exactly one synthesis runs.
    - The request's `voice == draft.recipe` and `speed == draft.speed`.
    - The pane is still mounted.
  - `test_unreadable_store_blocks_save`. With `store.error` set, Save shows the error
    and the file is unchanged.
  - `test_use_posts_message`. Mine-Use and Starter-Use post `KokoroMixUseRequested`
    with the right `voice_id`.
- [ ] **Step 4: Run and confirm failure;** implement `VoiceMixerPane`.
  - **Preview:** `build_legacy_speech_request(provider_id="kokoro", model_id=<model id from Readiness below>, voice=draft.recipe, text=sample, response_format="wav", speed=draft.speed)`.
    This is its own path on purpose: `STTSPlaygroundGenerateEvent` results are
    delivered only to a mounted playground (`stts_events.py`
    `_deliver_generation_success` returns early otherwise), so a Preview sent through
    it would be silently dropped while the mixer is open.
    Call `synthesize_wav_sample(provider_id="kokoro", model_id=…, voice=draft.recipe, text=sample, speed=draft.speed, provider_label="Kokoro")`,
    write the WAV to a temp file, and play it with a `FileOutputSurface` owned by the
    pane. This is the pattern in `UI/Wizards/first_run_voice_omnivoice.py::_play_sample`
    (~83–145). Run it in an exclusive worker, show a synthesis error inline, and stop the
    surface on unmount.
  - **Readiness:** the playground's `_generation_readiness_error`
    (`speech_synthesis_mixin.py:238`) depends on that pane's own catalog state, so the
    mixer can't call it. Kokoro's legacy catalog is static (`legacy_bridge.py:808`
    returns a fixed object), so it is not a readiness signal on its own. The mixer
    uses the facts the playground's status rows use:
    - `speech_local_dependency_availability().kokoro` is false → Preview disabled,
      tooltip `"Local Kokoro isn't installed (tldw_chatbook[local_tts])"`, the same extra
      the playground's "Local Kokoro" status row names (`speech_runtime_status.py:~146`).
    - Otherwise a mount worker runs
      `catalog = await (await get_tts_service()).get_catalog("kokoro")`. If it raises, the
      tooltip is `"The TTS service is unavailable"`. If `catalog.health.state != "available"`,
      the tooltip is `escape_markup(catalog.health.diagnostic or "Kokoro is not ready")`.
    - The Preview model ID is `catalog.models[0].model_id`, falling back to
      `LEGACY_DEFAULT_MODELS["kokoro"]` (`TTS/legacy_catalogs.py`).
    - Missing model files surface as a synthesis error at Preview time, shown inline,
      as they do in the playground.
  - **Save errors:** catch `KokoroMixError` (inline, by the field it names),
    `KokoroMixStoreError` and `OSError`, which covers `PrivatePathError` (inline plus
    `notify(..., markup=False)`). The draft is never discarded on failure.
- [ ] **Step 5: Remove the old pane, dialog and mixin code;** wire the `blends` view to
  `VoiceMixerPane`; update `test_speech_settings_completeness.py`.
- [ ] **Step 6: Regenerate and update the derived artifacts** (Files). Then run
  `cd $WT && ./scripts/preflight.sh`. Expected: all checks pass. Read any drift before
  regenerating.
- [ ] **Step 7: Run** `$PT $WT Tests/UI/test_voice_mixer_model.py Tests/UI/test_voice_mixer_pane.py Tests/UI/test_speech_settings_completeness.py Tests/UI/test_speech_settings_contracts.py Tests/UI/test_speech_profile_navigation.py Tests/Backup_Recovery/test_unsaved_editors.py Tests/Performance -q -n auto`,
  plus the wizard's sample tests (`git grep -l run_omnivoice_sample -- Tests`).
  Then `python scripts/check_markup_interpolation.py`. Expected: pass.
- [ ] **Step 8: Commit**, message
  `feat(speech): replace Voice Blends with the Kokoro Voice Mixer view`.

---

### Task 8: Navigation — sidebar row, Voice tools button, playground link, Use

**Files:**
- Modify: `tldw_chatbook/UI/Screens/stts_screen.py:48-65`. Add `("blends", "🎛️ Voice Mixer")`
  to "Additional features" directly after `("voice-cloning", …)`.
- Modify: `tldw_chatbook/UI/STTS_Window.py`.
  - `_SPEECH_NAVIGATION_DESTINATIONS["voice-blends"]` gets the label `"Voice Mixer"`.
  - `on_speech_destination_requested`: for `"voice-blends"`, call
    `request_view("blends")` directly **without** setting `_voice_tool_origin`.
  - Remove `"blends"` from the voice-tool sets at ~1867, ~1917 and ~2463.
  - Add a `KokoroMixUseRequested` handler. It sets
    `self._playground_axis_values["tts-provider-select"] = "kokoro"` and
    `["tts-voice-select"] = message.voice_id`, pops `"tts-model-select"` (a
    model ID from the previous provider must not stick), then runs `request_view("playground")`
    in a worker.
- Modify: `tldw_chatbook/UI/Speech/speech_settings_pane.py:94-105,~593`. The
  `voice-blends` action label becomes `"Voice Mixer"`, with tooltip
  `"Blend Kokoro voices into your own voice"`. The helper copy becomes
  `"Open provider-neutral Voice Profiles or the Kokoro Voice Mixer."`.
- Modify: `tldw_chatbook/UI/Speech/speech_settings_group.py:353`. The `"voice-blends"`
  label becomes `"Voice Mixer"`.
- Modify: `tldw_chatbook/UI/Speech/speech_playground_pane.py` `_compose_voice_source`
  (~2860). When `self.provider == "kokoro"`, yield a
  `Horizontal(id="kokoro-mixer-row", classes="speech-source-row")` holding a
  `SpeechActionStrip` with
  `WorkbenchAction(id="tts-open-voice-mixer-btn", label="Mix a voice", tooltip="Blend Kokoro voices into your own voice")`.
  Its press posts `SpeechDestinationRequested("voice-blends")`.
  - Build the row by construction (`Horizontal(SpeechActionStrip(...), id=..., classes=...)`),
    never with `with Horizontal(...)`: `_reconcile_provider_regions` (~1300) calls
    `_compose_voice_source` outside `compose()` when the provider changes, and the
    `with` idiom raises `IndexError` there (see the method's docstring).
  - The `speech-source-row` class is what makes the row come and go when the provider
    changes (`_show_provider_specific_controls` removes every `.speech-source-row` and
    re-composes). The row sits under the text box with the Chatterbox reference-clip and
    Higgs voice-upload rows, the existing home for voice-source controls, rather than
    inside `SpeechAxisRow` beside the voice select.
- Test: update `Tests/UI/test_speech_profile_navigation.py:39,54-61,423-440` and
  `Tests/UI/test_studio_tts_preferences.py:207` (the button label); add
  `Tests/UI/test_voice_mixer_navigation.py`.

**Interfaces:**
- Consumes: Task 7 (`VoiceMixerPane`, `KokoroMixUseRequested`).
- Produces: none.

- [ ] **Step 1: Write the failing tests** `Tests/UI/test_voice_mixer_navigation.py`, in the
  harness used by `test_speech_profile_navigation.py`. For the rail row, copy the
  pattern of `Tests/UI/test_speech_voice_cloning_view.py:26-52`, which finds the rail
  button by `lab_view_key` and asserts `stts_window.current_view`:
  - `test_rail_row_opens_mixer`: press `#lab-speech-row-blends`; one
    `#speech-voice-mixer-pane` is mounted; no `#speech-destination-back` button.
  - `test_voice_tools_button_opens_mixer_without_back`: from the Studio preferences view,
    press the `voice-blends` action; the mixer is mounted, and `_voice_tool_origin is None`.
  - `test_profiles_after_mixer_has_no_stale_back`: open the mixer via Voice tools, then
    the rail's Voice Profiles; no `#speech-destination-back` button.
  - `test_playground_link_only_for_kokoro`: `#tts-open-voice-mixer-btn` is present with
    provider `kokoro` and absent with `openai`. Switching the provider select from
    `openai` to `kokoro` inside a mounted playground makes it appear, and switching back
    removes it. Pressing it mounts the mixer.
  - `test_use_selects_mix_in_playground`: post `KokoroMixUseRequested("mix:starter-grace")`.
    The playground mounts with provider `kokoro`, and `#tts-voice-select` value is
    `"mix:starter-grace"`.
  - Update `test_voice_blends_are_labeled_and_scoped_to_kokoro` (the label is
    "Voice Mixer") and `test_voice_blends_opens_kokoro_tool_and_returns_to_origin` (now
    no Back; rename it to match).
- [ ] **Step 2: Run and confirm failure;** implement; run
  `$PT $WT Tests/UI/test_voice_mixer_navigation.py Tests/UI/test_speech_profile_navigation.py Tests/UI/test_speech_settings_completeness.py -q -n auto`.
  Expected: pass. If the seeded axis value is not honoured for Kokoro on mount, fall back
  to seeding `playground._pending_voice_selections["kokoro"]` in
  `_apply_pending_playground_navigation`, and keep the test unchanged.
- [ ] **Step 3: Commit**, message
  `feat(speech): Voice Mixer sidebar row, playground link and Use`.

---

### Task 9: Docs, full verification, live check, task notes

**Files:**
- Modify: `Docs/User_Guide/lab.md`. Add a section "Speech: Kokoro voice mixer" after the
  OmniVoice section, covering:
  - how to open the mixer (sidebar, Voice tools, "Mix a voice");
  - building a mix: base voice, shares, speed, Surprise me, Preview;
  - recipe syntax, with examples `af_nicole+af_aoede(0.2)` and `af_bella(2)+af_sky(1)`;
  - `mix:` IDs, and that recipes also work in tldw_server;
  - the 7 starters, credited to soundglade/kokoro-voice-mixer (MIT);
  - delete behaviour (the spec §5 confirmation text);
  - old blends were converted automatically.

  No "Verified against" paragraph.
- Modify: `Docs/Development/TTS/TTS-Implementation-Summary.md`. Every blend passage is
  stale: ~23–30, ~136–141, ~170, ~225–236, the "Voice Blends (Kokoro)" usage section
  ~311–332, ~390, ~408 and ~415. Replace the usage section with the mixer steps; delete
  or redirect the rest to the spec.
- Modify: `Docs/Development/TTS/TTS_MODULE_GUIDE.md`.
  - ~838: "Voice mixing capabilities (planned)" becomes shipped.
  - ~846–848: drop the sentence about voice mixing's per-voice duration limit and
    running mix; that audio-layering path is gone.
  - ~1225–1230: "Voice Mixing (Kokoro)" shows the recipe grammar and `mix:` IDs instead
    of `"af_bella:0.6,af_sarah:0.4"`.
- Modify: the backlog task file for TASK-45821. Tick the ACs, and add the Implementation
  Notes (what changed, the decisions, the files, and what was verified with branch and
  date) via `backlog-py task edit 45821 --notes ...`.

- [ ] **Step 1: Write the docs.**
- [ ] **Step 2: Run the covering suites in one parallel pass:**
  `$PT $WT Tests/TTS Tests/UI/test_kokoro_mix_pickers.py Tests/UI/test_voice_mixer_model.py Tests/UI/test_voice_mixer_pane.py Tests/UI/test_voice_mixer_navigation.py Tests/UI/test_speech_profile_navigation.py Tests/UI/test_speech_settings_completeness.py Tests/UI/test_speech_settings_contracts.py Tests/UI/test_stts_profile_library.py Tests/UI/test_speech_kokoro_defaults.py Tests/Backup_Recovery Tests/Performance -q -n auto`.
  Then compare any failure against a detached `origin/dev` worktree running the same node
  IDs. Expected: no failures that dev doesn't also have.
- [ ] **Step 3: Run the static gates:** `cd $WT && ./scripts/preflight.sh`,
  `ruff check --select F <changed .py files>`, `python Tests/lint/ruff_gate.py`
  and `python scripts/check_markup_interpolation.py`. Expected: clean.
- [ ] **Step 4: Live check** with the `verify` skill, using a scratch profile (never the
  real one) and the real ONNX model paths from Task 3:
  - open Lab ▸ Speech ▸ Voice Mixer;
  - Duplicate Grace, change a share, Preview (audio plays), Save;
  - go to the playground, confirm the mix is listed, and Generate.

  Record what was seen in the task notes.
- [ ] **Step 5: Commit** the docs and the task file, message
  `docs(speech): document the Kokoro voice mixer; close TASK-45821 notes`. Leave the
  task's status for the finishing step.
