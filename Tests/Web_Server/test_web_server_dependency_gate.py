from pathlib import Path

import pytest

from tldw_chatbook.Web_Server import serve


def test_check_web_server_available_refreshes_lazy_dependency_state(monkeypatch):
    """The web server gate must not trust the lazy default False cache.

    Args:
        monkeypatch: Pytest fixture for replacing dependency-gate state.
    """
    calls = []

    def fake_check_web_server_deps() -> bool:
        calls.append("checked")
        serve.DEPENDENCIES_AVAILABLE["web"] = True
        return True

    monkeypatch.setitem(serve.DEPENDENCIES_AVAILABLE, "web", False)
    monkeypatch.setattr(
        serve,
        "check_web_server_deps",
        fake_check_web_server_deps,
        raising=False,
    )

    assert serve.check_web_server_available() is True
    assert calls == ["checked"]


def test_check_web_server_available_handles_probe_exceptions(monkeypatch):
    """The availability gate must fail closed when dependency probing crashes.

    Args:
        monkeypatch: Pytest fixture for replacing dependency-gate state.
    """

    def broken_check_web_server_deps() -> bool:
        raise RuntimeError("broken optional dependency import")

    monkeypatch.setitem(serve.DEPENDENCIES_AVAILABLE, "web", False)
    monkeypatch.setitem(serve.DEPENDENCIES_AVAILABLE, "textual_serve", True)
    monkeypatch.setattr(
        serve,
        "check_web_server_deps",
        broken_check_web_server_deps,
        raising=False,
    )

    assert serve.check_web_server_available() is False
    assert serve.DEPENDENCIES_AVAILABLE["web"] is False
    assert serve.DEPENDENCIES_AVAILABLE["textual_serve"] is False


@pytest.mark.parametrize('available', [True, False])
def test_main_cli_runner_serve_uses_web_dependency_gate(monkeypatch, tmp_path, available):
    """The installed CLI serve flag must use the refreshed web dependency gate.

    Args:
        monkeypatch: Pytest fixture for replacing app startup dependencies.
        tmp_path: Pytest fixture for creating isolated package/config files.
    """
    import atexit
    import signal
    import subprocess
    import sys

    from tldw_chatbook import Logging_Config
    from tldw_chatbook import app_entry as app_module

    # The serve branch marks the console as a server's (TASK-34100.44), a
    # one-way flag; monkeypatch restores it so later tests do not inherit it.
    monkeypatch.setattr(Logging_Config, "_server_console", False)
    package_root = tmp_path / "installed" / "tldw_chatbook"
    css_dir = package_root / "css"
    css_dir.mkdir(parents=True)
    (css_dir / "build_css.py").write_text("", encoding="utf-8")

    run_calls = []

    def fake_run_web_server(**kwargs):
        run_calls.append(kwargs)

    monkeypatch.setattr(app_module, "__file__", str(package_root / "app_entry.py"))
    monkeypatch.setattr(app_module, "initialize_early_logging", lambda: object())
    monkeypatch.setattr(app_module, "supports_emoji", lambda: False)
    monkeypatch.setattr(app_module, "get_char", lambda _emoji, fallback: fallback)
    monkeypatch.setattr(atexit, "register", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(signal, "signal", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("installed CSS build attempted"),
    )
    monkeypatch.setattr(serve, "check_web_server_available", lambda: available)
    monkeypatch.setattr(serve, "run_web_server", fake_run_web_server)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tldw-cli",
            "--serve",
            "--host",
            "127.0.0.1",
            "--port",
            "8941",
            "--web-title",
            "Test Title",
            "--debug",
        ],
    )

    result = app_module.main_cli_runner()
    # Only a server that will start marks the console as a server's.
    assert Logging_Config._server_console is available
    if not available:
        assert result == 1
        assert not run_calls
        return

    assert run_calls == [
        {
            "host": "127.0.0.1",
            "port": 8941,
            "title": "Test Title",
            "debug": True,
        }
    ]


def test_source_tree_requires_adjacent_pyproject(tmp_path):
    from tldw_chatbook import app_entry as app_module

    package_root = tmp_path / "checkout" / "tldw_chatbook"
    package_root.mkdir(parents=True)
    assert app_module._is_source_tree(package_root) is False

    (package_root.parent / "pyproject.toml").write_text("", encoding="utf-8")
    assert app_module._is_source_tree(package_root) is True


def test_get_app_does_not_build_css_outside_source_tree(monkeypatch, tmp_path):
    import subprocess
    from tldw_chatbook import app_entry as app_module

    package_root = tmp_path / "installed" / "tldw_chatbook"
    css_dir = package_root / "css"
    css_dir.mkdir(parents=True)
    (css_dir / "build_css.py").write_text("", encoding="utf-8")
    expected = object()

    monkeypatch.setattr(app_module, "__file__", str(package_root / "app_entry.py"))
    monkeypatch.setattr(app_module, "TldwCli", lambda: expected)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("installed CSS build attempted"),
    )

    assert app_module.get_app() is expected


def test_all_css_bootstrap_sites_use_source_tree_guard() -> None:
    # TASK-33011: all three CSS bootstrap sites (`python -m`, `get_app`,
    # `main_cli_runner`) moved to app_entry.py.
    from tldw_chatbook import app_entry as app_module

    source = Path(app_module.__file__).read_text(encoding="utf-8")
    assert source.count("if _is_source_tree(package_root):") == 3
