"""The splash widget reads the saved ``[splash_screen]`` table (TASK-34100.43 AC#2/#3).

``SplashScreen._load_splash_config`` read its section with
``get_cli_setting("splash_screen", default={})``. That shape has no key, so it
returns the default and ignores the file: the widget kept every built-in
default, including the 79-card random pool, and a profile card listed in
``active_cards`` never loaded. These tests write a real config file into an
isolated ``TLDW_CONFIG_PATH`` and read it through the real ``get_cli_setting``.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from Tests.Backup_Recovery.config_test_support import select_config_source
from tldw_chatbook.Widgets import splash_screen

EXAMPLES = Path(__file__).resolve().parents[2] / "Helper_Scripts/Examples/custom_splash_cards"

SAVED = """\
[splash_screen]
enabled = false
duration = 2.5
skip_on_keypress = false
show_progress = false
card_selection = "random"
active_cards = ["matrix"]

[splash_screen.effects]
animation_speed = 1.75
fade_in_duration = 0.9
"""


def _profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str) -> Path:
    """Write ``text`` as the selected profile's config.toml; return its folder."""
    root = tmp_path / "profile"
    root.mkdir(mode=0o700)
    target = root / "config.toml"
    target.write_text(text, encoding="utf-8")
    target.chmod(0o600)
    select_config_source(monkeypatch, target, splash_screen.__dict__)
    return root


def test_the_widget_reads_every_saved_splash_value(tmp_path, monkeypatch):
    _profile(tmp_path, monkeypatch, SAVED)

    config = splash_screen.SplashScreen._load_splash_config(object())

    assert {
        key: config[key]
        for key in (
            "enabled",
            "duration",
            "skip_on_keypress",
            "show_progress",
            "card_selection",
            "active_cards",
            "animation_speed",
            "fade_in_duration",
        )
    } == {
        "enabled": False,
        "duration": 2.5,
        "skip_on_keypress": False,
        "show_progress": False,
        "card_selection": "random",
        "active_cards": ["matrix"],
        "animation_speed": 1.75,
        "fade_in_duration": 0.9,
    }
    # A key the file leaves out keeps its built-in default.
    assert config["fade_out_duration"] == 0.2


def test_a_random_pick_comes_from_the_saved_active_cards(tmp_path, monkeypatch):
    _profile(tmp_path, monkeypatch, SAVED)

    picks = {splash_screen.SplashScreen().card_name for _ in range(5)}

    assert picks == {"matrix"}


def test_a_saved_card_selection_names_the_card(tmp_path, monkeypatch):
    """``neural_network`` is a registered card outside the built-in random
    pool, so the old section read (which kept ``card_selection = "random"``)
    could never pick it: the RED is certain, not 61 in 62 as with ``glitch``
    (review r1)."""
    _profile(
        tmp_path,
        monkeypatch,
        SAVED.replace('card_selection = "random"', 'card_selection = "neural_network"'),
    )

    assert splash_screen.SplashScreen._load_splash_config(object())["card_selection"] == (
        "neural_network"
    )
    assert splash_screen.SplashScreen().card_name == "neural_network"


@pytest.mark.parametrize("selection", ["random", "g20card"])
def test_a_profile_card_listed_in_the_saved_table_loads(tmp_path, monkeypatch, selection):
    """3460c83d5e loads ``<profile>/splash_cards/<name>.toml`` for the names in
    ``active_cards`` (or the named selection); with the section read returning
    ``{}`` the saved names never reached it."""
    root = _profile(
        tmp_path,
        monkeypatch,
        SAVED.replace('active_cards = ["matrix"]', 'active_cards = ["g20card"]').replace(
            'card_selection = "random"', f'card_selection = "{selection}"'
        ),
    )
    cards = root / "splash_cards"
    cards.mkdir(mode=0o700)
    shutil.copyfile(EXAMPLES / "simple_static.toml", cards / "g20card.toml")

    chosen = splash_screen.SplashScreen()

    assert chosen.card_name == "g20card"
    assert "WELCOME TO MY CUSTOM APP" in chosen.card_data["content"]


def test_the_config_is_read_one_key_at_a_time(tmp_path, monkeypatch):
    """Replaces TASK-32804.8's one-section-read pin: that read was the bug.

    Warm ``get_cli_setting`` reads are lock-free (TASK-32804.1, PERF-06), so
    the loader reads each key it uses once, and never asks for a section.
    """
    _profile(tmp_path, monkeypatch, SAVED)
    real = splash_screen.get_cli_setting
    calls = []

    def recording(section, key=None, *args, **kwargs):
        calls.append((section, key))
        return real(section, key, *args, **kwargs)

    monkeypatch.setattr(splash_screen, "get_cli_setting", recording)

    config = splash_screen.SplashScreen._load_splash_config(object())

    assert all(key is not None for _, key in calls), calls
    assert sorted(key for _, key in calls) == sorted(config)
    assert {section for section, _ in calls} == {"splash_screen", "splash_screen.effects"}


@pytest.mark.parametrize(
    ("table", "selection", "active"),
    [
        pytest.param(
            'card_selection = []\nactive_cards = ["matrix"]\n',
            "random",
            ["matrix"],
            id="selection_is_a_list",
        ),
        pytest.param(
            'card_selection = "random"\nactive_cards = [["glitch"], "matrix"]\n',
            "random",
            ["matrix"],
            id="a_card_is_a_list",
        ),
        pytest.param(
            'card_selection = "random"\nactive_cards = [{ name = "glitch" }, "matrix", 7]\n',
            "random",
            ["matrix"],
            id="a_card_is_a_table_or_number",
        ),
        pytest.param(
            'card_selection = 7\nactive_cards = "matrix"\n',
            "random",
            None,
            id="selection_is_a_number_and_cards_a_string",
        ),
    ],
)
def test_malformed_saved_values_fall_back_and_the_splash_still_starts(
    tmp_path, monkeypatch, table, selection, active
):
    """Review r2 (g20-r2-B): the widget now honours the saved table, so a hand
    edit with the wrong type reached it. An unhashable ``card_selection`` or
    ``active_cards`` entry raised TypeError in ``SplashScreen.__init__`` and
    the app did not launch; dev never read these values. A selection that is
    not a string is ``random``; ``active_cards`` keeps only its strings, and
    anything but a list is the built-in pool."""
    _profile(tmp_path, monkeypatch, "[splash_screen]\nenabled = true\n" + table)

    widget = splash_screen.SplashScreen()  # as the app builds it at launch

    assert widget.config["card_selection"] == selection
    if active is None:
        cards = widget.config["active_cards"]
        assert isinstance(cards, list) and len(cards) > 1
        assert all(isinstance(card, str) for card in cards)
    else:
        assert widget.config["active_cards"] == active
        assert widget.card_name == "matrix"
    assert isinstance(widget.card_name, str) and widget.card_name in widget._cards
