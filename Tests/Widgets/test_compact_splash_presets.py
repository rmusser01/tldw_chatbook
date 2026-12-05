"""Registered splash presets must fit inside both supported test viewports."""

import random
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from textual.content import Content

from tldw_chatbook.UI.Splash_Screens import EFFECTS_REGISTRY, load_all_effects
from tldw_chatbook.UI.Splash_Screens.card_definitions import get_all_card_definitions


@pytest.mark.parametrize(
    "name", ["circuit_trace", "train_journey", "neon_sign_flicker"]
)
@pytest.mark.parametrize(("width", "height"), [(60, 18), (80, 24)])
def test_preset_draws_inside_its_requested_grid_at_each_phase(name, width, height):
    load_all_effects()
    card = get_all_card_definitions()[name]
    host = SimpleNamespace(
        width=width,
        height=height,
        progress=0.25,
        progress_text="Loading",
        app=SimpleNamespace(),
    )
    prior = random.getstate()
    try:
        random.seed(134)
        with patch("time.time", return_value=100.0):
            effect = EFFECTS_REGISTRY[card["effect"]](
                host, width=width, height=height, **card
            )
            for elapsed in (0.05, 0.1, 1.5, 3.0, 5.0, 7.0):
                effect.start_time = 100.0 - elapsed
                frame = Content.from_markup(effect.update()).plain
                assert frame.strip(), (name, elapsed)
                assert len(frame.splitlines()) == height
                assert all(len(line) == width for line in frame.splitlines())
    finally:
        random.setstate(prior)
