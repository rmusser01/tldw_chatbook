"""Regression tests for Batch 5 P1-13b and P1-13d wiring fixes."""

from __future__ import annotations

import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from Tests.Backup_Recovery.config_test_support import select_config_source


@contextmanager
def _scoped_config(
    monkeypatch: pytest.MonkeyPatch, config_path: Path, *consumers
):
    """Select ``config_path`` for the block and restore the session config source on exit."""
    own_config = os.environ.get("TLDW_CONFIG_PATH")
    with monkeypatch.context() as scoped:
        config_mod = select_config_source(scoped, config_path, *consumers)
        yield config_mod
    select_config_source(monkeypatch, own_config, *consumers)


# ---------------------------------------------------------------------------
# P1-13b: app_entry shared startup (config migration + metrics) & docstring
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("runner_name", ["_run_module_main", "main_cli_runner"])
def test_both_entry_points_run_config_migration_and_metrics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, runner_name: str
):
    """Both _run_module_main and main_cli_runner run config migration + metrics init."""
    import atexit
    import signal

    import tldw_chatbook.app_entry as app_entry
    import tldw_chatbook.config as config_mod
    from tldw_chatbook.Web_Server import serve

    calls: list[str] = []

    monkeypatch.setattr(
        config_mod,
        "migrate_config_file_if_needed",
        lambda: calls.append("migrate"),
    )
    monkeypatch.setattr(
        app_entry,
        "init_metrics_server",
        lambda: calls.append("prom"),
    )
    monkeypatch.setattr(
        app_entry,
        "init_otel_metrics",
        lambda: calls.append("otel"),
    )
    monkeypatch.setattr(app_entry, "initialize_early_logging", lambda: object())
    monkeypatch.setattr(app_entry, "load_cli_config_and_ensure_existence", lambda: {})
    monkeypatch.setattr(app_entry, "supports_emoji", lambda: False)
    monkeypatch.setattr(app_entry, "get_char", lambda _e, fallback: fallback)
    monkeypatch.setattr(app_entry, "_is_source_tree", lambda _p: False)
    monkeypatch.setattr(app_entry, "install_termination_handlers", lambda: None)
    monkeypatch.setattr(atexit, "register", lambda *_a, **_kw: None)
    monkeypatch.setattr(signal, "signal", lambda *_a, **_kw: None)
    monkeypatch.setattr(serve, "check_web_server_available", lambda: False)
    monkeypatch.setattr(sys, "argv", ["tldw-cli", "--serve"])

    runner = getattr(app_entry, runner_name)
    if runner_name == "_run_module_main":
        with pytest.raises(SystemExit) as exc:
            runner()
        assert exc.value.code == 1
    else:
        assert runner() == 1

    assert calls == ["migrate", "prom", "otel"]


def test_main_cli_runner_docstring_names_tldw_cli():
    """main_cli_runner docstring references tldw-cli, not stale tldw-chatbook."""
    from tldw_chatbook import app_entry

    doc = app_entry.main_cli_runner.__doc__ or ""
    assert "tldw-cli" in doc
    assert "tldw-chatbook" not in doc


# ---------------------------------------------------------------------------
# P1-13d: splash_screen custom_image_path, animation_speed, sequential mode
# ---------------------------------------------------------------------------


def test_splash_custom_image_path_reads_effects_section_and_legacy_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """custom_image_path is read from [splash_screen.effects] with legacy fallback."""
    from tldw_chatbook.Widgets import splash_screen

    root = tmp_path / "profile"
    root.mkdir(mode=0o700)
    cfg = root / "config.toml"
    cfg.write_text(
        '[splash_screen.effects]\ncustom_image_path = "/tmp/from-effects.png"\n',
        encoding="utf-8",
    )
    cfg.chmod(0o600)
    with _scoped_config(monkeypatch, cfg, splash_screen.__dict__) as config_mod:
        widget = splash_screen.SplashScreen.__new__(splash_screen.SplashScreen)
        cards = widget._get_predefined_cards()
        assert cards["custom_image"]["image_path"] == "/tmp/from-effects.png"

        # Legacy [splash_screen] custom_image_path still works when effects key is unset.
        cfg.write_text(
            '[splash_screen]\ncustom_image_path = "/tmp/from-legacy.png"\n',
            encoding="utf-8",
        )
        config_mod.load_cli_config_and_ensure_existence(force_reload=True)
        cards_legacy = widget._get_predefined_cards()
        assert cards_legacy["custom_image"]["image_path"] == "/tmp/from-legacy.png"


@pytest.mark.asyncio
async def test_splash_animation_speed_multiplier_scales_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """[splash_screen.effects] animation_speed scales the card frame interval."""
    from textual.app import App, ComposeResult
    from tldw_chatbook.Widgets import splash_screen

    root = tmp_path / "profile"
    root.mkdir(mode=0o700)
    cfg = root / "config.toml"
    cfg.write_text(
        "[splash_screen]\n"
        'card_selection = "typewriter"\n'
        "[splash_screen.effects]\n"
        "animation_speed = 2.0\n",
        encoding="utf-8",
    )
    cfg.chmod(0o600)
    with _scoped_config(monkeypatch, cfg, splash_screen.__dict__):
        card = {
            "type": "animated",
            "effect": "typewriter",
            "content": "hello world",
            "animation_speed": 0.10,
        }
        monkeypatch.setattr(
            splash_screen.SplashScreen, "_load_card", lambda self, _name: dict(card)
        )

        class _Host(App[None]):
            def __init__(self):
                super().__init__()
                self.splash = None

            def compose(self) -> ComposeResult:
                self.splash = splash_screen.SplashScreen(
                    card_name="typewriter", duration=30.0, show_progress=False
                )
                yield self.splash

        app = _Host()
        async with app.run_test():
            assert app.splash is not None
            # Base 0.10s divided by 2.0x speed multiplier -> 0.05s
            assert app.splash._animation_interval == pytest.approx(0.05)


def test_splash_sequential_selection_cycles_active_cards_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """card_selection='sequential' cycles active_cards in deterministic order."""
    from tldw_chatbook.Widgets import splash_screen

    root = tmp_path / "profile"
    root.mkdir(mode=0o700)
    cfg = root / "config.toml"
    cfg.write_text(
        "[splash_screen]\n"
        'card_selection = "sequential"\n'
        'active_cards = ["default", "matrix", "glitch"]\n',
        encoding="utf-8",
    )
    cfg.chmod(0o600)
    with _scoped_config(monkeypatch, cfg, splash_screen.__dict__):
        monkeypatch.setattr(
            splash_screen.random,
            "choice",
            lambda _seq: pytest.fail("sequential mode must not call random.choice"),
        )

        picks = [splash_screen.SplashScreen().card_name for _ in range(4)]
        expected_cycle = ["default", "matrix", "glitch"]
        start = expected_cycle.index(picks[0])
        expected = [expected_cycle[(start + i) % len(expected_cycle)] for i in range(4)]
        assert picks == expected


# ---------------------------------------------------------------------------
# P1-13d: [general] palette_theme_limit wired into ThemeProvider
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_theme_provider_honors_palette_theme_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """ThemeProvider caps yielded switch hits to palette_theme_limit when > 0."""
    from textual.fuzzy import Matcher

    import tldw_chatbook.app_command_providers as providers_mod

    root = tmp_path / "profile"
    root.mkdir(mode=0o700)
    cfg = root / "config.toml"
    cfg.write_text("[general]\npalette_theme_limit = 2\n", encoding="utf-8")
    cfg.chmod(0o600)
    with _scoped_config(monkeypatch, cfg, providers_mod.__dict__) as config_mod:
        app = MagicMock()
        app.available_themes = {}
        screen = MagicMock()
        screen.app = app
        provider = providers_mod.ThemeProvider(screen=screen)
        provider.matcher = lambda q: Matcher(q)

        limited_hits = [hit async for hit in provider.search("theme")]
        switch_hits = [
            h
            for h in limited_hits
            if "Switch to" in str(getattr(h.match_display, "plain", h.match_display))
        ]
        assert len(switch_hits) == 2

        # 0 means show all matching themes.
        cfg.write_text("[general]\npalette_theme_limit = 0\n", encoding="utf-8")
        config_mod.load_cli_config_and_ensure_existence(force_reload=True)
        all_hits = [hit async for hit in provider.search("theme")]
        all_switch_hits = [
            h
            for h in all_hits
            if "Switch to" in str(getattr(h.match_display, "plain", h.match_display))
        ]
        assert len(all_switch_hits) > 2


# ---------------------------------------------------------------------------
# P1-13d: [database] USER_DB_BASE_DIR fallback when [paths] data_dir unset
# ---------------------------------------------------------------------------


def test_user_db_base_dir_used_as_fallback_when_paths_data_dir_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """[database] USER_DB_BASE_DIR acts as fallback when [paths] data_dir is unset."""
    from tldw_chatbook.Backup_Recovery import profile_paths

    custom_base = tmp_path / "custom_db_base"
    custom_base.mkdir(mode=0o700)

    # 1. profile_paths.data_dir_setting / data_base
    cfg_fallback = {"database": {"USER_DB_BASE_DIR": str(custom_base)}}
    assert profile_paths.data_dir_setting(cfg_fallback) == str(custom_base)
    assert profile_paths.data_base(cfg_fallback) == custom_base.resolve()

    # 2. [paths] data_dir wins over USER_DB_BASE_DIR
    explicit_paths = tmp_path / "explicit_paths"
    explicit_paths.mkdir(mode=0o700)
    cfg_both = {
        "paths": {"data_dir": str(explicit_paths)},
        "database": {"USER_DB_BASE_DIR": str(custom_base)},
    }
    assert profile_paths.data_dir_setting(cfg_both) == str(explicit_paths)

    # 3. Shipped sentinel default is NOT treated as an explicit override
    cfg_sentinel = {"database": {"USER_DB_BASE_DIR": "~/.local/share/tldw_cli/"}}
    assert profile_paths.data_dir_setting(cfg_sentinel) is None

    # 4. End-to-end config.get_user_data_dir() honors USER_DB_BASE_DIR fallback
    profile_root = tmp_path / "profile"
    profile_root.mkdir(mode=0o700)
    cfg_path = profile_root / "config.toml"
    cfg_path.write_text(
        f'[general]\nusers_name = "alice"\n[database]\nUSER_DB_BASE_DIR = "{custom_base}"\n',
        encoding="utf-8",
    )
    cfg_path.chmod(0o600)
    with _scoped_config(monkeypatch, cfg_path) as config_mod:
        resolved = config_mod.get_user_data_dir()
        assert resolved == custom_base / "alice"


# ---------------------------------------------------------------------------
# P1-13d: [web_server] enabled = false blocks run_web_server
# ---------------------------------------------------------------------------


def test_run_web_server_refuses_when_disabled_in_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """run_web_server() exits non-zero when [web_server] enabled = false."""
    from tldw_chatbook.Web_Server import serve

    root = tmp_path / "profile"
    root.mkdir(mode=0o700)
    cfg = root / "config.toml"
    cfg.write_text("[web_server]\nenabled = false\n", encoding="utf-8")
    cfg.chmod(0o600)
    with _scoped_config(monkeypatch, cfg, serve.__dict__):
        monkeypatch.setattr(serve, "check_web_server_available", lambda: True)
        monkeypatch.setattr(
            serve,
            "create_server",
            lambda **_kw: pytest.fail("create_server must not run when disabled"),
        )

        with pytest.raises(SystemExit) as exc:
            serve.run_web_server()
        assert exc.value.code == 1


# ---------------------------------------------------------------------------
# P1-13d: UX_Interop.__all__ ruff PLE0605 cleanliness
# ---------------------------------------------------------------------------


def test_ux_interop_dunder_all_matches_exports_and_passes_ruff():
    """UX_Interop.__all__ is a tuple/list matching _EXPORTS and passes PLE0605."""
    import tldw_chatbook.UX_Interop as ux_interop

    assert isinstance(ux_interop.__all__, (tuple, list))
    assert sorted(ux_interop.__all__) == sorted(ux_interop._EXPORTS)

    ruff = Path(sys.executable).with_name("ruff")
    proc = subprocess.run(
        [str(ruff), "check", "--select", "PLE0605", str(Path(ux_interop.__file__))],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
