"""Pure draft logic behind the Kokoro Voice Mixer view."""

from __future__ import annotations

import random

import pytest

from tldw_chatbook.TTS.kokoro_voice_mix import (
    KOKORO_MIX_VOICES,
    KokoroMixError,
    MixTerm,
    validate_mix,
)
from tldw_chatbook.UI.Speech.voice_mixer_model import (
    SPEED_DEFAULT,
    SPEED_MAX,
    SPEED_MIN,
    WEIGHT_MAX,
    WEIGHT_MIN,
    MixerDraft,
    add_voice,
    draft_from_recipe,
    language_group,
    make_base,
    remove_voice,
    shares,
    step_speed,
    step_weight,
    surprise,
)


def _draft(*voices: str) -> MixerDraft:
    return MixerDraft(terms=tuple(MixTerm(v, 1.0) for v in voices))


def test_shares_use_largest_remainder() -> None:
    assert shares([MixTerm("af_a", 1), MixTerm("af_b", 0.2)]) == (83, 17)
    assert shares([MixTerm("af_a", 1), MixTerm("af_b", 1), MixTerm("af_c", 1)]) == (34, 33, 33)
    assert shares([]) == ()


@pytest.mark.parametrize("seed", range(40))
def test_any_drafts_shares_sum_to_100(seed: int) -> None:
    rng = random.Random(seed)
    terms = [MixTerm(f"af_{i}", rng.choice([0.05, 0.1, 0.35, 0.7, 1.0])) for i in range(rng.randint(1, 5))]
    assert sum(shares(terms)) == 100


def test_draft_from_recipe_rescales_by_largest_weight() -> None:
    draft = draft_from_recipe("af_bella(2)+af_sky(1)", name="N", mix_id="abc")
    assert draft.recipe == "af_bella+af_sky(0.5)"
    assert (draft.speed, draft.name, draft.mix_id) == (SPEED_DEFAULT, "N", "abc")
    with pytest.raises(KokoroMixError, match="Duplicate voice 'af_bella'"):
        draft_from_recipe("af_bella+af_bella")
    with pytest.raises(KokoroMixError, match="Unknown voice"):
        draft_from_recipe("af_nobody")


def test_add_voice_caps_at_five_and_refuses_duplicates() -> None:
    draft = MixerDraft()
    for voice in KOKORO_MIX_VOICES[:5]:
        draft = add_voice(draft, voice)
    assert [t.weight for t in draft.terms] == [1.0] * 5
    with pytest.raises(KokoroMixError):
        add_voice(draft, KOKORO_MIX_VOICES[5])
    with pytest.raises(KokoroMixError, match="Duplicate"):
        add_voice(_draft("af_bella"), "af_bella")


def test_remove_base_promotes_next_voice() -> None:
    draft = remove_voice(_draft("af_bella", "af_sky", "am_adam"), 0)
    assert [t.voice_id for t in draft.terms] == ["af_sky", "am_adam"]


def test_make_base_moves_term_to_front_keeping_order() -> None:
    draft = make_base(_draft("af_bella", "af_sky", "am_adam", "am_echo"), 2)
    assert [t.voice_id for t in draft.terms] == ["am_adam", "af_bella", "af_sky", "am_echo"]


def test_steps_clamp_and_round() -> None:
    draft = MixerDraft(terms=(MixTerm("af_bella", 0.1),), speed=0.65)
    assert step_weight(draft, 0, -1).terms[0].weight == WEIGHT_MIN
    assert step_weight(draft, 0, -5).terms[0].weight == WEIGHT_MIN
    assert step_weight(draft, 0, 1).terms[0].weight == 0.15
    assert step_weight(draft, 0, 40).terms[0].weight == WEIGHT_MAX
    assert step_speed(draft, -1).speed == SPEED_MIN
    assert step_speed(draft, -3).speed == SPEED_MIN
    assert step_speed(draft, 1).speed == 0.7
    assert step_speed(draft, 40).speed == SPEED_MAX


@pytest.mark.parametrize(
    ("recipe", "up", "down"),
    [
        # 0.333... sits between grid points: each press takes the next one that way.
        ("af_bella(3)+af_sky(1)", 0.35, 0.3),
        # 0.01 is below the 0.05 floor: + goes up to it, - never raises it.
        ("af_bella(100)+af_sky(1)", 0.05, 0.01),
    ],
)
def test_weight_steps_move_to_the_next_grid_point_the_way_pressed(recipe, up, down) -> None:
    draft = draft_from_recipe(recipe)
    assert step_weight(draft, 1, 1).terms[1].weight == up
    assert step_weight(draft, 1, -1).terms[1].weight == down


@pytest.mark.parametrize(
    ("speed", "steps", "expected"),
    [
        (0.875, 1, 0.9),  # off the grid: the nearest grid point that way, no skip
        (0.875, -1, 0.85),
        (0.925, 1, 0.95),
        (0.925, -1, 0.9),
        (0.93, 1, 0.95),
        (0.93, -1, 0.9),
        (0.9, 1, 0.95),  # on the grid: one step
        (0.9, -1, 0.85),
        (0.5, -1, 0.5),  # a stored speed below the range: Slower never speeds up
        (0.5, 1, 0.6),
        (2.0, 1, 2.0),  # above the range: Faster never slows down
        (2.0, -1, 1.3),
    ],
)
def test_speed_steps_move_only_the_way_pressed(speed, steps, expected) -> None:
    assert step_speed(MixerDraft(speed=speed), steps).speed == expected


def test_language_group_merges_english() -> None:
    assert language_group("af_bella") == language_group("bm_lewis") == "en"
    assert language_group("jf_alpha") == "ja"


def test_surprise_stays_in_base_language() -> None:
    draft = surprise(random.Random(7), "jf_alpha")
    assert 2 <= len(draft.terms) <= 3
    assert all(t.voice_id.startswith("j") for t in draft.terms)
    english = surprise(random.Random(7), None)
    assert all(t.voice_id[0] in "ab" for t in english.terms)


@pytest.mark.parametrize("base", [None, *KOKORO_MIX_VOICES])
def test_every_surprise_is_a_valid_mix(base: str | None) -> None:
    for seed in range(5):
        draft = surprise(random.Random(seed), base)
        validate_mix(draft.terms, draft.speed)
        assert len({t.voice_id for t in draft.terms}) == len(draft.terms)
        assert all(0.2 <= t.weight <= 1.0 for t in draft.terms)
