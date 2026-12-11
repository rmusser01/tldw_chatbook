"""Load the shipped custom-card examples via the startup widget."""
import shutil
import tomllib
from pathlib import Path

import pytest
from textual.app import App
from textual.widgets import Static

from Tests.Backup_Recovery.config_test_support import select_config_source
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
    # A real profile config (TASK-34100.43): a fake that answered a section
    # read with the table hid that the widget's real section read returned
    # {} and never saw active_cards.
    root = tmp_path / "profile"
    cards = root / "splash_cards"
    cards.mkdir(parents=True, mode=0o700)
    root.chmod(0o700)
    shutil.copyfile(EXAMPLES / "simple_static.toml", cards / "simple_static.toml")
    target = root / "config.toml"
    target.write_text(
        f'[splash_screen]\ncard_selection = "{selection}"\nactive_cards = ["simple_static"]\n',
        encoding="utf-8",
    )
    target.chmod(0o600)
    select_config_source(monkeypatch, target, splash_screen.__dict__)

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
