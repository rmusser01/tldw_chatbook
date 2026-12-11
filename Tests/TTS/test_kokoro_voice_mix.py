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

def test_error_names_offending_term():
    with pytest.raises(m.KokoroMixError, match="af_nobody"):
        m.parse_recipe("af_nobody", m.KOKORO_MIX_VOICES)
