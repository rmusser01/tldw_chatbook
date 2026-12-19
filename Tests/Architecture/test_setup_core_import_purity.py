"""The setup core imports without Textual (TASK-34100.20 AC#2).

Plain-text setup (``tldw-cli setup --plain``) and every non-Textual reader of
setup state need the tracks, the draft and the entry predicates without paying
for Textual. On dev 967ed291ad they lived in ``UI/Wizards/first_run_setup_state.py``,
and importing that module loaded Textual through ``UI/__init__.py``'s
compatibility shims (0.52 s, 53 tldw modules).

The probe finds the core through ``SetupDraft.__module__`` rather than naming
``tldw_chatbook.Setup``: before the move that resolves to the UI module, so the
test fails because Textual loads, not because an import is missing. It then
calls the two entry reads on the shipped template, so a lazy UI import at call
time fails it too.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SETUP_PACKAGE = REPO_ROOT / "tldw_chatbook" / "Setup"

_PROBE = r"""
import importlib, json, pkgutil, sys, time

owner_name = sys.argv[1]
started = time.perf_counter()
owner = importlib.import_module(owner_name)
imported = [owner_name]
try:
    package = importlib.import_module("tldw_chatbook.Setup")
except ModuleNotFoundError:
    package = None
if package is not None:
    for info in pkgutil.walk_packages(package.__path__, "tldw_chatbook.Setup."):
        importlib.import_module(info.name)
        imported.append(info.name)
elapsed = time.perf_counter() - started


def textual_modules():
    return sorted(m for m in sys.modules if m == "textual" or m.startswith("textual."))


after_import = textual_modules()
tldw_count = sum(1 for m in sys.modules if m == "tldw_chatbook" or m.startswith("tldw_chatbook."))
after_calls = None
if not after_import:
    from tldw_chatbook.config import DEFAULT_CONFIG_FROM_TOML

    owner.read_setup_draft(DEFAULT_CONFIG_FROM_TOML)
    owner.has_usable_chat_provider(DEFAULT_CONFIG_FROM_TOML, {})
    # The Summary's one-provider question calls Console readiness itself.
    for provider in ("llama_cpp", "OpenAI", "anthropic", "custom-ep:probe"):
        owner.has_usable_chat_provider(DEFAULT_CONFIG_FROM_TOML, {}, provider=provider)
    after_calls = textual_modules()
print("PROBE:" + json.dumps({
    "owner": owner_name,
    "imported": imported,
    "seconds": round(elapsed, 3),
    "tldw_modules": tldw_count,
    "textual_after_import": len(after_import),
    "textual_after_calls": None if after_calls is None else len(after_calls),
}))
"""


def _setup_core_owner() -> str:
    """The module that defines the setup draft, wherever it lives today."""
    from tldw_chatbook.UI.Wizards import first_run_setup_state

    return first_run_setup_state.SetupDraft.__module__


def _run_probe(owner: str) -> dict[str, object]:
    # Inherit os.environ: the scratch HOME/XDG/TLDW_CONFIG_PATH must reach the child.
    result = subprocess.run(
        [sys.executable, "-c", _PROBE, owner],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        cwd=REPO_ROOT,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    payloads = [
        line[len("PROBE:") :]
        for line in result.stdout.splitlines()
        if line.startswith("PROBE:")
    ]
    assert payloads, result.stdout[-2000:]
    return json.loads(payloads[-1])


def test_the_setup_core_imports_and_runs_without_textual() -> None:
    owner = _setup_core_owner()
    report = _run_probe(owner)

    assert report["textual_after_import"] == 0, (
        f"importing the setup core ({owner} and every tldw_chatbook.Setup module) "
        f"loaded {report['textual_after_import']} textual modules: {report}"
    )
    assert report["textual_after_calls"] == 0, (
        f"read_setup_draft / has_usable_chat_provider loaded textual: {report}"
    )


def test_the_setup_draft_lives_in_the_setup_package() -> None:
    """The draft's owner is a Setup module, not the UI re-export shim."""
    assert _setup_core_owner().startswith("tldw_chatbook.Setup."), _setup_core_owner()
    assert SETUP_PACKAGE.is_dir()


def test_the_setup_package_init_imports_no_submodule() -> None:
    """Boot budget (ADR-097): importing the package alone loads no Setup module."""
    probe = (
        "import sys, tldw_chatbook.Setup\n"
        "loaded = sorted(m for m in sys.modules if m.startswith('tldw_chatbook.Setup.'))\n"
        "assert not loaded, loaded\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=dict(os.environ),
        cwd=REPO_ROOT,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr[-2000:]
