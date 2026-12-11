"""Setup's palette commands load on first palette use (TASK-34100.20 AC#7).

``SetupWizardProvider`` ("Setup: Run setup wizard…") lives in
``UI/setup_command_provider.py``. ``TldwCli.COMMANDS`` names a factory for it
(Textual 8 accepts a callable that returns a Provider class, "lazy loaded
providers"), so the module stays out of the app import and the ui-ready
window: both are ADR-097 boot ratchets, and the owner ruled against raising
them (2026-11-23). On dev 967ed291ad the class sat in app_command_providers
and app.py imported it eagerly.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from textual.command import Provider

REPO_ROOT = Path(__file__).resolve().parents[2]

_PROBE = r"""
import json, sys
import tldw_chatbook.app
print("PROBE:" + json.dumps({"loaded": sys.argv[1] in sys.modules}))
"""


def _provider_module() -> str:
    from tldw_chatbook.app import SetupWizardProvider

    return SetupWizardProvider.__module__


def test_importing_the_app_does_not_load_the_setup_palette_module():
    module = _provider_module()
    # Inherit os.environ: the scratch HOME/XDG/TLDW_CONFIG_PATH must reach the child.
    result = subprocess.run(
        [sys.executable, "-c", _PROBE, module],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        cwd=REPO_ROOT,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    payload = [line for line in result.stdout.splitlines() if line.startswith("PROBE:")]
    assert payload, result.stdout[-2000:]
    assert json.loads(payload[-1][len("PROBE:") :]) == {"loaded": False}, (
        f"`import tldw_chatbook.app` loaded {module}; register it lazily"
    )


def test_the_app_registers_the_setup_provider_through_a_factory():
    from tldw_chatbook.app import SetupWizardProvider, TldwCli

    assert SetupWizardProvider not in TldwCli.COMMANDS
    factories = [
        command
        for command in TldwCli.COMMANDS
        if not isinstance(command, type) and callable(command)
    ]
    resolved = [factory() for factory in factories]
    assert resolved.count(SetupWizardProvider) == 1
    assert issubclass(SetupWizardProvider, Provider)


def _hit_owner(command: object) -> type:
    """The class of the provider whose bound handler a palette hit calls."""
    func = getattr(command, "func", command)  # a functools.partial, or not
    return type(getattr(func, "__self__", None))


async def test_textuals_palette_loads_the_factory_and_finds_the_setup_command():
    """Review g08-r1 F3: drive Textual's own CommandPalette over
    ``TldwCli.COMMANDS``, so its lazy-provider path (a callable in COMMANDS)
    turns the factory into the provider, rather than a test calling it."""
    from textual.app import App
    from textual.command import CommandList, CommandPalette

    from tldw_chatbook.app import SetupWizardProvider, TldwCli

    class _PaletteHost(App):
        COMMANDS = TldwCli.COMMANDS

    app = _PaletteHost()
    async with app.run_test(size=(120, 40)) as pilot:
        app.action_command_palette()
        await pilot.pause()
        palette = app.screen
        assert isinstance(palette, CommandPalette)
        assert SetupWizardProvider in palette._provider_classes

        await pilot.press(*"run setup wizard")
        setup_hits: list[str] = []
        for _ in range(200):  # the search runs in a worker; poll up to ~10 s
            await pilot.pause(0.05)
            commands = palette.query_one(CommandList)
            setup_hits = [
                str(option.hit.text)
                for option in (
                    commands.get_option_at_index(index)
                    for index in range(commands.option_count)
                )
                if _hit_owner(option.hit.command) is SetupWizardProvider
            ]
            if setup_hits:
                break
        assert setup_hits == ["Setup: Run setup wizard…"]


def test_the_provider_lives_in_its_own_setup_palette_module():
    from tldw_chatbook import app_command_providers

    assert _provider_module() == "tldw_chatbook.UI.setup_command_provider"
    assert not hasattr(app_command_providers, "SetupWizardProvider")
