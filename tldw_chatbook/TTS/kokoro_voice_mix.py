"""Kokoro voice-mix recipe grammar, style blending and starter mixes.

A recipe is ``voice[(weight)]`` terms joined by ``+``, e.g.
``af_nicole+af_aoede(0.2)``. A term without a weight has weight 1. The first
term is the base voice and decides language.

Kept free of numpy/torch imports: ``blend_styles`` uses only arithmetic on
whatever the ``load_style`` callable returns.

Idea, recipe format and starter mix credit: soundglade/kokoro-voice-mixer (MIT).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import TypeVar

from tldw_chatbook.TTS.legacy_catalogs import KOKORO_VOICES

T = TypeVar("T")


class KokoroMixError(ValueError):
    """Invalid voice mix; the message names the offending term."""


KOKORO_MIX_VOICES: tuple[str, ...] = KOKORO_VOICES

# All generation paths infer the same language from official voice prefixes.
KOKORO_VOICE_LANGUAGES = {
    "a": "en-us",
    "b": "en-gb",
    "j": "ja",
    "z": "zh",
    "e": "es",
    "f": "fr",
    "h": "hi",
    "i": "it",
    "p": "pt-br",
}

MAX_MIX_VOICES = 5
MIX_WEIGHT_MAX = 100.0  # keeps format_recipe's "{w:g}" out of exponent form
MIX_SPEED_MIN = 0.5
MIX_SPEED_MAX = 2.0
MIX_NAME_MAX = 80
_TERM = r"[a-z]{2}_[a-z]+(?:\(\d+(?:\.\d+)?\))?"
RECIPE_SYNTAX_RE = re.compile(rf"^{_TERM}(?:\+{_TERM}){{0,{MAX_MIX_VOICES - 1}}}$")
MIX_ID_RE = re.compile(r"^mix:[A-Za-z0-9_-]{1,100}$")
_TERM_RE = re.compile(r"^([a-z]{2}_[a-z]+)(?:\((\d+(?:\.\d+)?)\))?$")
STARTER_PREFIX = "mix:starter-"


@dataclass(frozen=True)
class MixTerm:
    voice_id: str
    weight: float


def is_recipe(voice: str) -> bool:
    """True when the voice string looks like a recipe rather than a plain voice ID."""
    return "+" in voice or "(" in voice


def parse_recipe(recipe: str, known_voice_ids: Collection[str] | None = None) -> list[MixTerm]:
    """Parse and validate a recipe; raises KokoroMixError naming the offender."""
    parts = recipe.split("+")
    if len(parts) > MAX_MIX_VOICES:
        raise KokoroMixError(f"Voice mix '{recipe}' has more than {MAX_MIX_VOICES} voices")
    terms: list[MixTerm] = []
    for part in parts:
        m = _TERM_RE.match(part)
        if not m:
            raise KokoroMixError(f"Invalid voice mix term '{part}' in '{recipe}'")
        voice_id = m.group(1)
        weight = float(m.group(2)) if m.group(2) is not None else 1.0
        if not math.isfinite(weight) or weight <= 0:
            raise KokoroMixError(f"Weight for voice '{voice_id}' must be a positive number")
        if known_voice_ids is not None and voice_id not in known_voice_ids:
            raise KokoroMixError(f"Unknown voice '{voice_id}' in voice mix")
        if any(t.voice_id == voice_id for t in terms):
            raise KokoroMixError(f"Duplicate voice '{voice_id}' in voice mix")
        terms.append(MixTerm(voice_id, weight))
    return terms


def format_recipe(terms: Sequence[MixTerm]) -> str:
    """Render terms back to recipe syntax, omitting weights equal to 1."""
    return "+".join(
        t.voice_id if t.weight == 1 else f"{t.voice_id}({t.weight:g})" for t in terms
    )


def blend_styles(terms: Sequence[MixTerm], load_style: Callable[[str], T]) -> T:
    """Weighted mean of style arrays (numpy or torch); callers cast the result."""
    peak = max(t.weight for t in terms)  # normalize so huge weights can't overflow the sum
    weights = [t.weight / peak for t in terms]
    total = sum(weights)
    return sum(w * load_style(t.voice_id) for w, t in zip(weights, terms)) / total  # type: ignore[return-value]


def validate_mix(terms: Sequence[MixTerm], speed: float) -> tuple[tuple[MixTerm, ...], float]:
    """Validate saved-mix terms and speed; raises KokoroMixError."""
    if not 1 <= len(terms) <= MAX_MIX_VOICES:
        raise KokoroMixError(f"A voice mix needs 1 to {MAX_MIX_VOICES} voices")
    for t in terms:
        if not isinstance(t.weight, (int, float)) or isinstance(t.weight, bool) or not math.isfinite(t.weight):
            raise KokoroMixError(f"Weight for voice '{t.voice_id}' must be a finite number")
        if not 0 < t.weight <= MIX_WEIGHT_MAX:
            raise KokoroMixError(
                f"Weight for voice '{t.voice_id}' must be above 0 and at most {MIX_WEIGHT_MAX:g}"
            )
    seen: set[str] = set()
    for t in terms:
        if t.voice_id not in KOKORO_MIX_VOICES:
            raise KokoroMixError(f"Unknown voice '{t.voice_id}' in voice mix")
        if t.voice_id in seen:
            raise KokoroMixError(f"Duplicate voice '{t.voice_id}' in voice mix")
        seen.add(t.voice_id)
    # As the server's normalize_voice_mix_config: every reader re-parses the
    # formatted recipe, and "{w:g}" writes a weight below 1e-4 in exponent form.
    parse_recipe(format_recipe(terms), KOKORO_MIX_VOICES)
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not math.isfinite(speed):
        raise KokoroMixError("speed must be a finite number")
    if not MIX_SPEED_MIN <= speed <= MIX_SPEED_MAX:
        raise KokoroMixError(f"speed must be between {MIX_SPEED_MIN:g} and {MIX_SPEED_MAX:g}")
    return tuple(terms), float(speed)


def voice_language(voice_id: str) -> str:
    """Language code from the voice's first letter (default en-us)."""
    return KOKORO_VOICE_LANGUAGES.get(voice_id[:1], "en-us")


@dataclass(frozen=True)
class StarterMix:
    slug: str
    name: str
    recipe: str
    speed: float
    sample_text: str


STARTER_MIXES: tuple[StarterMix, ...] = (
    StarterMix(
        "grace", "Grace", "af_nicole+af_aoede(0.2)", 0.9,
        "Hi, I'm Grace. Today we're making pasta with fresh basil, oregano, and a very ripe tomato. "
        "Don't tell anyone, but I can't cook at all.",
    ),
    StarterMix(
        "kate", "Kate", "af_nicole+af_aoede", 0.85,
        "Hey, it's Kate. I took the long route past the zoo, and a zebra winked at me. "
        "Nobody believes me, but I know what I saw.",
    ),
    StarterMix(
        "emily", "Emily", "bf_lily+af_nicole(0.3)", 0.85,
        "Hello, Emily here. I've had a bath, a banana, and a cup of tea, and I'm rather proud of myself. "
        "That counts as a productive afternoon.",
    ),
    StarterMix(
        "james", "James", "bm_lewis+am_onyx(0.2)+af_aoede(0.2)", 0.85,
        "Good evening, this is James. Tonight's programme: a slow walk to the garage, a short laugh, "
        "and absolutely no work. You can thank me later.",
    ),
    StarterMix(
        "matthew", "Matthew", "am_michael+af_aoede(0.5)", 0.85,
        "Hey there, Matthew speaking. My doctor says I need more vitamins and fewer pizzas. "
        "We're still negotiating.",
    ),
    StarterMix(
        "ben", "Ben", "am_echo", 0.85,
        "This is Ben. I've read the whole schedule, and the only thing on it is a nap. Either way, I'm in.",
    ),
    StarterMix(
        "santa", "Santa", "am_santa", 0.9,
        "Ho, ho, ho! Santa here, and I've checked my list twice. Leave the cookies and a glass of water "
        "by the tree, and go to sleep. The reindeer can't land while you're watching.",
    ),
)


def starter_by_id(mix_id: str) -> StarterMix | None:
    """Look up a starter by ``mix:starter-<slug>`` (case-insensitive)."""
    slug = mix_id.lower().removeprefix(STARTER_PREFIX)
    return next((s for s in STARTER_MIXES if s.slug == slug), None)
