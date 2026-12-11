"""Pure draft logic for the Kokoro Voice Mixer view (no Textual, no I/O).

Weights are edited in steps of 0.05 between 0.05 and 1; the share column is
derived from them. Every function returns a new ``MixerDraft``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, replace

from tldw_chatbook.TTS.kokoro_voice_mix import (
    KOKORO_MIX_VOICES,
    MAX_MIX_VOICES,
    KokoroMixError,
    MixTerm,
    format_recipe,
    parse_recipe,
    voice_language,
)

WEIGHT_MIN = 0.05
WEIGHT_MAX = 1.0
WEIGHT_STEP = 0.05
SPEED_MIN = 0.6
SPEED_MAX = 1.3
SPEED_STEP = 0.05
SPEED_DEFAULT = 0.9
_SURPRISE_WEIGHTS = tuple(round(0.2 + 0.05 * i, 2) for i in range(17))  # 0.20 .. 1.00


@dataclass(frozen=True)
class MixerDraft:
    """The mix being edited; ``mix_id`` is set once it is saved."""

    terms: tuple[MixTerm, ...] = ()
    speed: float = SPEED_DEFAULT
    name: str = ""
    mix_id: str | None = None

    @property
    def recipe(self) -> str:
        return format_recipe(self.terms)


def draft_from_recipe(
    recipe: str, *, speed: float = SPEED_DEFAULT, name: str = "", mix_id: str | None = None
) -> MixerDraft:
    """Parse a recipe and rescale it by its largest weight (same voice).

    Raises:
        KokoroMixError: The recipe is invalid; the message names the bad term.
    """
    terms = parse_recipe(recipe, KOKORO_MIX_VOICES)
    peak = max(t.weight for t in terms)
    return MixerDraft(tuple(MixTerm(t.voice_id, t.weight / peak) for t in terms), speed, name, mix_id)


def shares(terms: Sequence[MixTerm]) -> tuple[int, ...]:
    """Percent of ``w / sum(w)`` per term, largest-remainder rounded to total 100."""
    if not terms:
        return ()
    total = sum(t.weight for t in terms)
    raw = [t.weight * 100 / total for t in terms]
    out = [math.floor(r) for r in raw]
    by_remainder = sorted(range(len(raw)), key=lambda i: raw[i] - out[i], reverse=True)
    for i in by_remainder[: 100 - sum(out)]:
        out[i] += 1
    return tuple(out)


def add_voice(draft: MixerDraft, voice_id: str) -> MixerDraft:
    """Append a voice at weight 1.

    Raises:
        KokoroMixError: Already five voices, a duplicate, or an unknown voice.
    """
    if len(draft.terms) >= MAX_MIX_VOICES:
        raise KokoroMixError(f"A voice mix can have at most {MAX_MIX_VOICES} voices")
    if voice_id not in KOKORO_MIX_VOICES:
        raise KokoroMixError(f"Unknown voice '{voice_id}' in voice mix")
    if any(t.voice_id == voice_id for t in draft.terms):
        raise KokoroMixError(f"Duplicate voice '{voice_id}' in voice mix")
    return replace(draft, terms=(*draft.terms, MixTerm(voice_id, 1.0)))


def remove_voice(draft: MixerDraft, index: int) -> MixerDraft:
    return replace(draft, terms=draft.terms[:index] + draft.terms[index + 1 :])


def make_base(draft: MixerDraft, index: int) -> MixerDraft:
    rest = draft.terms[:index] + draft.terms[index + 1 :]
    return replace(draft, terms=(draft.terms[index], *rest))


def _step(value: float, steps: int, step: float, low: float, high: float) -> float:
    """Move ``steps`` grid points the way pressed, clamped to ``[low, high]``.

    Loaded values can sit off the grid (``a(3)+b(1)`` gives 0.333...) or
    outside the range (a stored speed of 2.0); the first step goes to the
    nearest grid point that way. A press never moves against its direction:
    with no grid point that way inside the range, the value stays.
    """
    grid = value / step
    n = (math.floor(grid + 1e-9) if steps > 0 else math.ceil(grid - 1e-9)) + steps
    moved = round(min(max(n * step, low), high), 2)
    return moved if (moved - value) * steps > 0 else value


def step_weight(draft: MixerDraft, index: int, steps: int) -> MixerDraft:
    term = draft.terms[index]
    terms = list(draft.terms)
    terms[index] = MixTerm(term.voice_id, _step(term.weight, steps, WEIGHT_STEP, WEIGHT_MIN, WEIGHT_MAX))
    return replace(draft, terms=tuple(terms))


def step_speed(draft: MixerDraft, steps: int) -> MixerDraft:
    return replace(draft, speed=_step(draft.speed, steps, SPEED_STEP, SPEED_MIN, SPEED_MAX))


def language_group(voice_id: str) -> str:
    """US and UK English share a group; otherwise the voice's language."""
    return "en" if voice_id[:1] in {"a", "b"} else voice_language(voice_id)


def surprise(rng: random.Random, base_voice: str | None) -> MixerDraft:
    """2-3 distinct random voices in the base voice's language (English if none).

    A language with a single voice (French) gives a one-voice mix.
    """
    group = language_group(base_voice) if base_voice else "en"
    pool = [v for v in KOKORO_MIX_VOICES if language_group(v) == group]
    voices = rng.sample(pool, min(rng.randint(2, 3), len(pool)))
    return MixerDraft(tuple(MixTerm(v, rng.choice(_SURPRISE_WEIGHTS)) for v in voices))
