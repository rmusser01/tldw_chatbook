"""Exercise each affected preset across its complete configured startup interval."""

import random
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from textual.content import Content

from tldw_chatbook.UI.Splash_Screens import EFFECTS_REGISTRY, load_all_effects
from tldw_chatbook.UI.Splash_Screens.base_effect import BaseEffect
from tldw_chatbook.UI.Splash_Screens.card_definitions import get_all_card_definitions


@pytest.mark.parametrize(
    "card_name",
    [
        "world_map",
        "typewriter_news",
        "cyberpunk_glitch",
        "hypno_swirl",
        "phonebooths",
        "deep_dream",
        "quantum_tunnel",
        "emoji_face",
        "bookshelf_browser",
    ],
)
@pytest.mark.parametrize(("width", "height"), [(80, 24), (60, 18)])
def test_registered_card_keeps_animating_for_seven_seconds(card_name, width, height):
    load_all_effects()
    card = get_all_card_definitions()[card_name]
    host = SimpleNamespace(
        width=width,
        height=height,
        progress=0.25,
        progress_text="Loading",
        app=SimpleNamespace(),
    )
    previous_random = random.getstate()
    try:
        random.seed(134)
        with patch("time.time", return_value=100.0):
            effect = EFFECTS_REGISTRY[card["effect"]](
                host, width=width, height=height, **card
            )
            first = None
            changed = False
            visible_late = False
            for tick in range(1, 141):
                effect.start_time = (
                    100.0 - (1 if effect.FRAME_DELTA_CLOCK else tick) * 0.05
                )
                frame = effect.update()
                assert frame, f"{card_name} produced no frame at tick {tick}"
                rendered = Content.from_markup(frame)
                assert rendered.plain.strip(), (card_name, tick)
                if first is None:
                    first = frame
                changed |= first != frame
                if tick >= 100 and rendered.plain.strip():
                    visible_late = True
            assert changed and visible_late
    finally:
        random.setstate(previous_random)


def test_grid_preserves_literal_brackets_and_backslash_next_to_styles():
    effect = BaseEffect(None)
    row = ["[", "X", "]", "\\", "["]
    parsed = Content.from_markup(
        effect._grid_to_string([row], [["bold red", None, None, "blue", "green"]])
    )
    assert parsed.plain == "".join(row)
    assert parsed.spans[0].start == 0 and parsed.spans[0].end >= 1
