"""A source checkout can register the shipped standalone splash example."""

from pathlib import Path
import importlib
import sys
from types import SimpleNamespace
from unittest.mock import patch

from rich.text import Text
from textual.content import Content

from tldw_chatbook.UI.Splash_Screens import EFFECTS_REGISTRY, get_effect_class


def test_documented_example_registers_and_delivers_frames():
    root = Path(__file__).resolve().parents[2]
    relative = "Helper_Scripts/Examples/custom_splash_cards"
    for guide in ("AGENTS.md", "Docs/Architecture/app-shell.md"):
        assert relative in (root / guide).read_text(encoding="utf-8")
    with patch.dict(EFFECTS_REGISTRY), patch.dict(sys.modules):
        module = importlib.import_module(
            "Helper_Scripts.Examples.custom_splash_cards.custom_animation_effect"
        )
        for key, name in (
            ("example_fire", "FireEffect"),
            ("example_rainbow_wave", "RainbowWaveEffect"),
            ("example_particles", "ParticleEffect"),
        ):
            effect_type = get_effect_class(key)
            assert effect_type is getattr(module, name)
            for width, height in ((60, 18), (80, 24)):
                host = SimpleNamespace(width=width, height=height, progress=0.25)
                effect = effect_type(
                    host, content="Chatbook", width=width, height=height
                )
                frame = effect.update()
                visible = (
                    frame.plain
                    if isinstance(frame, Text)
                    else Content.from_markup(frame).plain
                )
                assert visible.strip()
