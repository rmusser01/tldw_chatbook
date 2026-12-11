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


def test_the_provider_lives_in_its_own_setup_palette_module():
    from tldw_chatbook import app_command_providers

    assert _provider_module() == "tldw_chatbook.UI.setup_command_provider"
    assert not hasattr(app_command_providers, "SetupWizardProvider")
