"""No ``get_cli_setting`` call asks for a whole section (TASK-34100.43 AC#2).

``get_cli_setting`` has no whole-section form. A call whose first argument is
an undotted section name and which passes no key returns the caller's default
and ignores the file. TASK-32804.8 moved the splash widget and its Settings
viewer to ``get_cli_setting("splash_screen", default={})``, and both then read
built-in defaults over what setup had saved. ``Web_Server/serve.py`` read
``[web_server]`` the same way (``host``/``port`` were never honoured) and
``TTS/backends/openai.py`` read ``[app_tts]`` with ``get_cli_setting("app_tts")``,
which returns None, so the TTS-only key fallback was dead.

This scan fails on that shape wherever it appears: a bare ``get_cli_setting``,
an attribute call such as ``config.get_cli_setting``, or a from-import alias.
A second positional argument that is a literal non-string (``{}``, ``[]``,
``0``) is the same mistake: keys are always strings, so it is a default in the
key slot. Read one key at a time instead.
"""

from __future__ import annotations

import ast
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCANNED_ROOTS = ("tldw_chatbook", "Helper_Scripts", "scripts")
FUNCTION = "get_cli_setting"


def _aliases(tree: ast.AST) -> set[str]:
    """Every local name ``get_cli_setting`` is imported under in one module."""
    names = {FUNCTION}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == FUNCTION and alias.asname:
                    names.add(alias.asname)
    return names


def _called_name(call: ast.Call) -> str | None:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _is_literal_non_string(node: ast.AST) -> bool:
    if isinstance(node, (ast.Dict, ast.List, ast.Tuple, ast.Set)):
        return True
    return isinstance(node, ast.Constant) and not isinstance(node.value, str)


def section_only_calls(source: str, filename: str) -> list[str]:
    """Return ``line: call`` for each no-key, undotted-section call in ``source``.

    Args:
        source: Python source text.
        filename: Name used in parse errors.

    Returns:
        One entry per offending call, in source order.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(source, filename=filename)
    names = _aliases(tree)
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _called_name(node) not in names:
            continue
        if not node.args:
            continue
        section = node.args[0]
        if not (
            isinstance(section, ast.Constant)
            and isinstance(section.value, str)
            and "." not in section.value
        ):
            continue
        keywords = {keyword.arg: keyword.value for keyword in node.keywords}
        key = node.args[1] if len(node.args) > 1 else keywords.get("key")
        no_key = key is None or (
            isinstance(key, ast.Constant) and key.value is None
        )
        if no_key or _is_literal_non_string(key):
            found.append(f"{node.lineno}: {ast.unparse(node)}")
    return sorted(found, key=lambda entry: int(entry.split(":", 1)[0]))


def _census() -> list[str]:
    offenders = []
    for root in SCANNED_ROOTS:
        for path in sorted((REPO_ROOT / root).rglob("*.py")):
            source = path.read_text(encoding="utf-8")
            if FUNCTION not in source:
                continue  # every spelling, an alias's import included, names it
            relative = path.relative_to(REPO_ROOT).as_posix()
            offenders.extend(
                f"{relative}:{entry}" for entry in section_only_calls(source, relative)
            )
    return offenders


def test_no_get_cli_setting_call_asks_for_a_whole_section() -> None:
    offenders = _census()
    assert not offenders, (
        "get_cli_setting has no whole-section form: these calls return their "
        "default and ignore the config file. Read each key with "
        "get_cli_setting(section, key, default):\n  " + "\n  ".join(offenders)
    )


def test_a_section_only_call_warns_at_runtime(tmp_path, monkeypatch) -> None:
    """A call the scan cannot see (a computed section) is not silent either."""
    from loguru import logger

    from Tests.Backup_Recovery.config_test_support import select_config_source

    target = tmp_path / "config.toml"
    target.write_text('[general]\nusers_name = "fixture"\n', encoding="utf-8")
    target.chmod(0o600)
    config = select_config_source(monkeypatch, target)
    messages: list[str] = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        assert config.get_cli_setting("general", default="fallback") == "fallback"
    finally:
        logger.remove(sink)

    assert [m for m in messages if "get_cli_setting('general') has no key" in m]


def test_the_scan_sees_every_spelling_of_the_shape() -> None:
    """Negative control: each spelling of the bad shape is reported, and none of
    the working shapes is."""
    source = (
        "from tldw_chatbook.config import get_cli_setting\n"
        "from tldw_chatbook.config import get_cli_setting as read_setting\n"
        "from tldw_chatbook import config\n"
        "get_cli_setting('splash_screen', default={})\n"
        "get_cli_setting('app_tts')\n"
        "config.get_cli_setting('web_server', default={})\n"
        "read_setting('general')\n"
        "get_cli_setting('database', {})\n"
        "get_cli_setting('general', key=None)\n"
        # Working shapes, never reported.
        "get_cli_setting('general', 'users_name', 'x')\n"
        "get_cli_setting('splash_screen', key='enabled', default=True)\n"
        "get_cli_setting('splash_screen.effects', 'animation_speed', 1.0)\n"
        "get_cli_setting('chat_defaults.provider', 'openai')\n"
        "get_cli_setting('chat_defaults.provider')\n"
        "get_cli_setting(section, key)\n"
    )
    assert section_only_calls(source, "<probe>") == [
        "4: get_cli_setting('splash_screen', default={})",
        "5: get_cli_setting('app_tts')",
        "6: config.get_cli_setting('web_server', default={})",
        "7: read_setting('general')",
        "8: get_cli_setting('database', {})",
        "9: get_cli_setting('general', key=None)",
    ]
