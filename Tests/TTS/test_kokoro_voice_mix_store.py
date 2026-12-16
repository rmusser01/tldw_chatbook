"""Tests for the Kokoro mix store (file format, old-blend migration, resolution)."""

import hashlib
import json
from pathlib import Path

import pytest
from loguru import logger

from tldw_chatbook.TTS import kokoro_voice_mix_store as store_mod
from tldw_chatbook.TTS.kokoro_voice_mix import STARTER_MIXES, KokoroMixError, MixTerm
from tldw_chatbook.TTS.kokoro_voice_mix_store import (
    KokoroMixStoreError,
    MixStore,
    SavedMix,
    kokoro_mix_choices,
    legacy_blend_selection,
    load_mix_store,
    new_mix_id,
    resolve_mix_voice,
    save_mix_store,
    soft_delete_mix,
    unique_mix_name,
    upsert_mix,
)
from tldw_chatbook.Utils.input_validation import escape_markup

OLD = {
    "Duet": {
        "name": "Duet",
        "description": "d",
        "voices": [["af_bella", 0.6], ["af_sarah", 0.4]],
    }
}


@pytest.fixture
def p(tmp_path: Path) -> Path:
    return tmp_path / "kokoro_voice_blends.json"


def _mix(name="Narrator", speed=0.9):
    return SavedMix(new_mix_id(), name, (MixTerm("af_nicole", 1), MixTerm("af_aoede", 0.2)), speed)


def test_missing_file_is_empty_store(p):
    assert load_mix_store(p) == MixStore()


def test_save_and_reload_round_trip(p):
    mix = _mix()
    save_mix_store(upsert_mix(MixStore(), mix), p)
    data = json.loads(p.read_text())
    assert data["format"] == "kokoro_voice_mixes" and data["version"] == 1
    assert data["mixes"][0]["voices"] == [
        {"id": "af_nicole", "weight": 1.0},
        {"id": "af_aoede", "weight": 0.2},
    ]
    assert load_mix_store(p).mixes == (mix,)


def test_name_rules():
    s = upsert_mix(MixStore(), _mix("Grace copy"))
    for bad in ("  ", "x" * 81, "GRACE COPY"):
        with pytest.raises(KokoroMixError):
            upsert_mix(s, _mix(bad))
    gone = soft_delete_mix(s, s.mixes[0].id)
    upsert_mix(gone, _mix("grace copy"))


def test_rename_to_own_name_case_ok():
    m = _mix("Grace")
    s = upsert_mix(MixStore(), m)
    s = upsert_mix(s, SavedMix(m.id, "GRACE", m.terms, m.speed))
    assert s.mixes[0].name == "GRACE" and len(s.mixes) == 1


def test_soft_delete_keeps_resolving():
    m = _mix()
    s = soft_delete_mix(upsert_mix(MixStore(), m), m.id)
    assert s.active() == ()
    assert resolve_mix_voice(m.voice_id, s) == m.recipe


def test_resolve_starter_without_file(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("no file read for starters")

    monkeypatch.setattr(store_mod, "load_mix_store", boom)
    assert resolve_mix_voice("mix:starter-grace") == "af_nicole+af_aoede(0.2)"


def test_resolve_is_case_insensitive():
    m = _mix()
    s = upsert_mix(MixStore(), m)
    assert resolve_mix_voice(m.voice_id.upper(), s) == m.recipe


@pytest.mark.parametrize("v", ["mix:nope", "mix:../x", "blend:nope", "mix:starter-zzz"])
def test_resolve_unknown_raises(v):
    with pytest.raises(KokoroMixError, match="not found"):
        resolve_mix_voice(v, MixStore())


def test_legacy_file_converted_in_memory(p):
    p.write_text(json.dumps(OLD))
    before = p.read_bytes()
    s = load_mix_store(p)
    assert p.read_bytes() == before
    (m,) = s.mixes
    assert m.name == "Duet" and m.legacy_key == "Duet" and m.speed == 1.0
    assert m.terms == (MixTerm("af_bella", 0.6), MixTerm("af_sarah", 0.4))
    assert s.legacy_blends == OLD
    assert resolve_mix_voice("blend:duet", s) == m.recipe
    assert legacy_blend_selection("blend:Duet", s) == m.voice_id
    assert legacy_blend_selection("af_bella", s) == "af_bella"
    assert legacy_blend_selection(None, s) is None


def test_legacy_ids_are_stable(p):
    p.write_text(json.dumps(OLD))
    a, b = load_mix_store(p), load_mix_store(p)
    assert a.mixes[0].id == b.mixes[0].id == hashlib.sha1(b"Duet").hexdigest()[:12]


def test_legacy_names_dedupe_and_trim(p):
    v = [["af_bella", 1.0]]
    long = "L" * 90
    p.write_text(json.dumps({
        "Duet": {"voices": v}, "duet": {"voices": v}, long: {"voices": v},
        "bad": {"voices": [["zz_bad", 1.0]]},
    }))
    names = [m.name for m in load_mix_store(p).mixes]
    assert names == ["Duet", "duet (2)", "L" * 80]


def test_first_save_preserves_legacy_raw(p):
    p.write_text(json.dumps(OLD))
    save_mix_store(upsert_mix(load_mix_store(p), _mix()), p)
    data = json.loads(p.read_text())
    assert data["legacy_blends"] == OLD
    assert any(m.get("legacy_key") == "Duet" for m in data["mixes"])
    save_mix_store(upsert_mix(load_mix_store(p), _mix("Other")), p)
    data2 = json.loads(p.read_text())
    assert data2["legacy_blends"] == OLD and len(data2["mixes"]) == 3


def test_legacy_entry_with_only_voices(p):
    p.write_text(json.dumps({"first": {"voices": [["af_bella", 1.0]]}}))
    assert load_mix_store(p).mixes[0].name == "first"


def _profile(tmp_path, name, body):
    cfg = tmp_path / name / "config.toml"
    cfg.parent.mkdir(mode=0o700)
    (cfg.parent / "kokoro_voice_blends.json").write_text(json.dumps(body))
    return cfg


def test_choices_follow_active_profile_and_ignore_home_decoy(monkeypatch, tmp_path):
    first = _profile(tmp_path, "first", {"first": {"voices": [["af_bella", 1.0]]}})
    second = _profile(tmp_path, "second", {"second": {"voices": [["af_sarah", 1.0]]}})
    decoy = tmp_path / "home" / ".config" / "tldw_cli" / "kokoro_voice_blends.json"
    decoy.parent.mkdir(parents=True)
    decoy.write_text(json.dumps({"legacy": {"voices": [["af_bella", 1.0]]}}))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    n = len(STARTER_MIXES)
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(first))
    assert [c[0] for c in kokoro_mix_choices()[n:]] == ["first · mix"]
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(second))
    assert [c[0] for c in kokoro_mix_choices()[n:]] == ["second · mix"]


@pytest.mark.parametrize("bad", ["starter-grace", "ABCDEF012345", "abc"])
def test_upsert_rejects_foreign_ids(bad):
    m = _mix()
    with pytest.raises(KokoroMixError):
        upsert_mix(MixStore(), SavedMix(bad, m.name, m.terms, m.speed))


def test_unique_mix_name():
    s = upsert_mix(MixStore(), _mix("Grace copy"))
    assert unique_mix_name(s, "Grace copy") == "Grace copy (2)"
    assert unique_mix_name(MixStore(), "x" * 90) == "x" * 80
    assert len(unique_mix_name(upsert_mix(MixStore(), _mix("x" * 80)), "x" * 80)) == 80
    gone = soft_delete_mix(s, s.mixes[0].id)
    assert unique_mix_name(gone, "Grace copy") == "Grace copy"


def test_saved_mix_with_unreadable_file_names_problem():
    with pytest.raises(KokoroMixError, match="can't be read"):
        resolve_mix_voice("mix:0123456789ab", MixStore(error="bad"))


def test_oversized_file_is_unreadable(p):
    valid = json.dumps({"format": "kokoro_voice_mixes", "version": 1, "mixes": []})
    p.write_text(valid + " " * (1024 * 1024))
    assert "size limit" in load_mix_store(p).error
    p.write_text(valid)
    assert load_mix_store(p).error is None


def test_deeply_nested_file_is_unreadable_not_a_crash(p):
    p.write_text("[" * 100000)
    assert load_mix_store(p).error


V = [{"id": "af_bella", "weight": 1}]


@pytest.mark.parametrize("bad", [
    {"id": "nothex", "name": "A", "speed": 1, "voices": V},
    {"id": "0123456789ab", "name": "A", "speed": 1, "voices": V, "legacy_key": 5},
    {"id": "0123456789ab", "name": "  ", "speed": 1, "voices": V},
    {"id": "0123456789ab", "name": "A", "speed": 1, "voices": V, "deleted": "no"},
])
def test_v1_mix_shape_is_validated(p, bad):
    p.write_text(json.dumps({"format": "kokoro_voice_mixes", "version": 1, "mixes": [bad]}))
    assert load_mix_store(p).error


def test_missing_field_error_is_readable(p):
    p.write_text(json.dumps({"format": "kokoro_voice_mixes", "version": 1}))
    assert load_mix_store(p).error == "missing field 'mixes'"


def test_legacy_keys_differing_by_case_resolve_exactly(p):
    v = [["af_bella", 1.0]]
    p.write_text(json.dumps({"Duet": {"voices": v}, "duet": {"voices": [["af_sarah", 1.0]]}}))
    s = load_mix_store(p)
    assert legacy_blend_selection("blend:Duet", s) == s.mixes[0].voice_id
    assert legacy_blend_selection("blend:duet", s) == s.mixes[1].voice_id
    assert legacy_blend_selection("blend:DUET", s) == s.mixes[0].voice_id
    assert resolve_mix_voice("blend:duet", s) == "af_sarah"


def test_blank_legacy_key_gets_untitled_name(p):
    v = [["af_bella", 1.0]]
    p.write_text(json.dumps({"": {"voices": v}, "  ": {"voices": v}}))
    s = load_mix_store(p)
    assert [m.name for m in s.mixes] == ["Untitled blend", "Untitled blend (2)"]
    assert [m.legacy_key for m in s.mixes] == ["", "  "]
    save_mix_store(s, p)
    again = load_mix_store(p)
    assert [m.legacy_key for m in again.mixes] == ["", "  "]


def test_rename_keeps_legacy_key(p):
    p.write_text(json.dumps(OLD))
    s = load_mix_store(p)
    m = s.mixes[0]
    s = upsert_mix(s, SavedMix(m.id, "Renamed", m.terms, m.speed))
    assert s.mixes[0].legacy_key == "Duet"
    assert legacy_blend_selection("blend:Duet", s) == m.voice_id


def test_deleted_flag_round_trips(p):
    m = _mix()
    save_mix_store(soft_delete_mix(upsert_mix(MixStore(), m), m.id), p)
    assert load_mix_store(p).mixes[0].deleted is True


@pytest.mark.parametrize("body", [
    "{not json", "[]",
    json.dumps({"format": "kokoro_voice_mixes", "version": 1, "mixes": [5]}),
])
def test_unreadable_file_lists_only_starters(p, body):
    p.write_text(body)
    s = load_mix_store(p)
    assert s.error and s.mixes == ()
    assert [c[1] for c in kokoro_mix_choices(s)] == [f"mix:starter-{m.slug}" for m in STARTER_MIXES]
    assert len(kokoro_mix_choices(s)) == 7
    before = p.read_bytes()
    with pytest.raises(KokoroMixStoreError):
        save_mix_store(s, p)
    assert p.read_bytes() == before


def test_choice_labels_and_order():
    a, b, c = _mix("Zed"), _mix("alpha"), _mix("Gone")
    s = MixStore()
    for m in (a, b, c):
        s = upsert_mix(s, m)
    s = soft_delete_mix(s, c.id)
    ch = kokoro_mix_choices(s)
    assert ch[0] == ("Grace · starter", "mix:starter-grace")
    assert ch[len(STARTER_MIXES):] == [("alpha · mix", b.voice_id), ("Zed · mix", a.voice_id)]


def test_choice_labels_escape_markup():
    s = upsert_mix(MixStore(), _mix("[b]Loud[/b]"))
    assert kokoro_mix_choices(s)[-1][0] == escape_markup("[b]Loud[/b]") + " · mix"


def test_legacy_long_key_cut_at_space_is_trimmed_and_round_trips(p):
    v = [["af_bella", 1.0]]
    k1 = "a" * 79 + " " + "b" * 20
    k2 = "a" * 79 + " " + "c" * 20
    p.write_text(json.dumps({k1: {"voices": v}, k2: {"voices": v}}))
    s = load_mix_store(p)
    assert [m.name for m in s.mixes] == ["a" * 79, "a" * 76 + " (2)"]
    save_mix_store(s, p)
    again = load_mix_store(p)
    assert again.error is None and again.mixes == s.mixes


def test_legacy_suffix_cut_at_space_has_no_double_space(p):
    v = [["af_bella", 1.0]]
    k1 = "a" * 75 + " " + "b" * 10 + "x"
    k2 = "a" * 75 + " " + "b" * 10 + "y"
    p.write_text(json.dumps({k1: {"voices": v}, k2: {"voices": v}}))
    s = load_mix_store(p)
    assert s.mixes[1].name == "a" * 75 + " (2)"
    save_mix_store(s, p)
    assert load_mix_store(p).error is None


def test_unique_mix_name_long_base_cut_at_space_is_trimmed():
    base = "a" * 79 + " " + "b" * 20
    name = unique_mix_name(MixStore(), base)
    assert name == "a" * 79
    s = upsert_mix(MixStore(), _mix(name))
    assert unique_mix_name(s, base) == "a" * 76 + " (2)"
    assert upsert_mix(s, _mix(unique_mix_name(s, base))).mixes[-1].name == "a" * 76 + " (2)"


def test_legacy_blend_whose_recipe_would_not_parse_is_skipped(p):
    tiny = {"voices": [["af_bella", 1.0], ["af_sky", 0.00001]]}
    p.write_text(json.dumps({"Tiny": tiny, **OLD}))
    warnings: list[str] = []
    sink = logger.add(lambda message: warnings.append(str(message)), level="WARNING")
    try:
        s = load_mix_store(p)
    finally:
        logger.remove(sink)
    assert s.error is None
    assert [m.legacy_key for m in s.mixes] == ["Duet"]
    assert any("Skipping old Kokoro blend 'Tiny'" in line for line in warnings)


HUGE = 10**400  # a JSON integer too large for a float: float() raises OverflowError


@pytest.mark.parametrize("field", ["weight", "speed"])
def test_v1_number_too_large_for_a_float_is_unreadable_not_a_crash(p, field):
    mix = {"id": "0123456789ab", "name": "A", "speed": 1, "voices": [{"id": "af_bella", "weight": 1}]}
    if field == "weight":
        mix["voices"][0]["weight"] = HUGE
    else:
        mix["speed"] = HUGE
    p.write_text(json.dumps({"format": "kokoro_voice_mixes", "version": 1, "mixes": [mix]}))
    s = load_mix_store(p)
    assert s.error and s.mixes == ()


def test_legacy_weight_too_large_for_a_float_skips_only_that_blend(p):
    p.write_text(json.dumps({"Huge": {"voices": [["af_bella", HUGE]]}, **OLD}))
    s = load_mix_store(p)
    assert s.error is None
    assert [m.legacy_key for m in s.mixes] == ["Duet"]


def test_legacy_blend_named_format_still_migrates(p):
    p.write_text(json.dumps({"format": {"voices": [["af_bella", 1.0]]}, **OLD}))
    s = load_mix_store(p)
    assert s.error is None
    assert [m.name for m in s.mixes] == ["format", "Duet"]


@pytest.mark.parametrize("blank", ["", "   "])
def test_unique_mix_name_never_returns_a_blank_name(blank):
    assert unique_mix_name(MixStore(), blank) == "Untitled mix"
    taken = upsert_mix(MixStore(), _mix("Untitled mix"))
    assert unique_mix_name(taken, blank) == "Untitled mix (2)"
