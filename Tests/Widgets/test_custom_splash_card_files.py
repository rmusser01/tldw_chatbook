"""Load the shipped custom-card examples via the startup widget."""
import shutil
import tomllib
from pathlib import Path

import pytest
from textual.app import App
from textual.widgets import Static

from tldw_chatbook.Widgets import splash_screen

EXAMPLES = Path(__file__).resolve().parents[2] / "Helper_Scripts/Examples/custom_splash_cards"


@pytest.mark.parametrize("source", sorted(EXAMPLES.glob("*.toml")), ids=lambda source: source.stem)
def test_shipped_splash_card_parses(source):
    document = tomllib.loads(source.read_text(encoding="utf-8"))
    if source.name == "config_examples.toml":
        assert "splash_screen_professional" in document
        return
    card = document.get("card", document)
    assert card["type"] in {"static", "animated"}
    if source.stem == "simple_static":
        assert "effect" not in card
        assert "WELCOME TO MY CUSTOM APP" in card["content"]
    elif source.stem == "msdos_boot_card":
        assert "\nC:\\>MEM\n" in card["content"]
    elif source.stem == "regex_madness_card":
        assert r"(?:\." in card["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", ["simple_static", "random"])
async def test_selected_custom_card_renders_from_profile(tmp_path, monkeypatch, selection):
    root = tmp_path / "profile"
    cards = root / "splash_cards"
    cards.mkdir(parents=True)
    shutil.copyfile(EXAMPLES / "simple_static.toml", cards / "simple_static.toml")
    monkeypatch.setenv("TLDW_CONFIG_PATH", str(root / "config.toml"))
    settings = {"card_selection": selection, "active_cards": ["simple_static"]}
    monkeypatch.setattr(splash_screen, "get_cli_setting",
                        lambda section, *args, **kwargs: settings if section == "splash_screen" else "")

    class Host(App):
        def compose(self):
            yield splash_screen.SplashScreen(show_progress=False, duration=30)

    app = Host()
    async with app.run_test() as pilot:
        await pilot.pause()
        chosen = app.query_one(splash_screen.SplashScreen)
        assert chosen.card_name == "simple_static"
        assert "WELCOME TO MY CUSTOM APP" in str(chosen.query_one("#splash-display", Static).renderable)
    assert splash_screen.SplashScreen(card_name="missing").card_data == splash_screen.SplashScreen(card_name="default").card_data
