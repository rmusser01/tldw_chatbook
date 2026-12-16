"""Put a spike child in a private profile, before Chatbook reads any configuration.

``enter`` must run before the first import that loads Chatbook configuration.
It refuses to go on if a profile path still resolves outside the profile (the
check ``Helper_Scripts/library_probe_sandbox.py`` makes).
"""

from __future__ import annotations

import json
import os
from pathlib import Path


def enter(profile: Path) -> Path:
    """Point HOME, the config path and the data paths into ``profile``."""
    from tldw_chatbook.Utils import platform_files

    profile = profile.resolve()
    home = profile / "home"
    config = profile / "config" / "config.toml"
    data = profile / "data"
    for folder in (profile, home, config.parent, data):
        if not folder.exists():
            platform_files.os.mkdir(folder, 0o700)
    os.environ.update(
        HOME=str(home),
        USERPROFILE=str(home),
        XDG_CONFIG_HOME=str(config.parent),
        XDG_DATA_HOME=str(data),
        TLDW_CONFIG_PATH=str(config),
        PYTHON_KEYRING_BACKEND="keyring.backends.null.Keyring",
    )
    for name in ("XDG_CACHE_HOME", "XDG_STATE_HOME", "LLAMA_CPP_API_KEY"):
        os.environ.pop(name, None)

    from tldw_chatbook.Backup_Recovery import profile_paths

    for path in (
        Path.home(),
        profile_paths.effective_config_path(),
        profile_paths.default_config_path(),
        profile_paths.selected_default_base_data_dir(),
    ):
        if not path.resolve().is_relative_to(profile):
            raise SystemExit(f"refusing to run: {path} is outside the private profile")
    return profile


def save_settings(provider_url: str, model: str, extra: list[str]) -> tuple[bool, list[str]]:
    """Save the few settings the runs need, through the app's own config writer.

    Only what a user could set: setup marked complete, the splash off, and the
    llama.cpp provider pointed at the loopback stand-in. ``extra`` items are
    ``SECTION:KEY=JSON``.
    """
    from tldw_chatbook import config

    config.load_cli_config_and_ensure_existence()
    settings: dict[str, dict[str, object]] = {
        "first_run": {"setup_completed": True},
        "splash_screen": {"enabled": False},
        "api_settings.llama_cpp": {"api_url": provider_url, "model": model, "streaming": True},
        "chat_defaults": {"provider": "llama_cpp", "model": model, "streaming": True},
    }
    for item in extra:
        target, _, value = item.partition("=")
        section, _, key = target.rpartition(":")
        settings.setdefault(section, {})[key] = json.loads(value)
    return bool(config.save_settings_to_cli_config(settings)), sorted(settings)
