"""``tldw-serve`` binds where ``[web_server]`` says (TASK-34100.43 AC#2/#3).

``run_web_server`` read its section with ``get_cli_setting("web_server",
default={})``. That shape has no key, so it returns the default and ignores
the file: without ``--host``/``--port`` the server always bound
localhost:8000, although Docs/User_Guide/console.md says the configured port
is used. These tests write a real config file into an isolated
``TLDW_CONFIG_PATH`` and read it through the real ``get_cli_setting``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from Tests.Backup_Recovery.config_test_support import select_config_source
from tldw_chatbook.Canvas.web_auth import WEB_ACCESS_TOKEN_ENV, BindPolicyError
from tldw_chatbook.Web_Server import serve


def _select(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, web_server: str) -> None:
    root = tmp_path / "profile"
    root.mkdir(mode=0o700)
    target = root / "config.toml"
    target.write_text("[web_server]\n" + web_server, encoding="utf-8")
    target.chmod(0o600)
    select_config_source(monkeypatch, target, serve.__dict__)


@pytest.fixture
def served(monkeypatch):
    """Run ``run_web_server`` up to the listener, never binding a socket.

    The composition-root installs and the one-time tools-upgrade check are
    process-wide and unrelated to the bind address, so they are no-ops here.
    """
    from tldw_chatbook.Agents import full_agent_tools_upgrade
    from tldw_chatbook.Chat import console_semantic_revision
    from tldw_chatbook.DB import transaction_observer
    from tldw_chatbook.Sync_Interop import chat_sync_source

    monkeypatch.delenv(WEB_ACCESS_TOKEN_ENV, raising=False)
    monkeypatch.setattr(serve, "check_web_server_available", lambda: True)
    monkeypatch.setattr(console_semantic_revision, "install_semantic_coordination", lambda: None)
    monkeypatch.setattr(chat_sync_source, "install_chat_sync_hashing", lambda: None)
    monkeypatch.setattr(transaction_observer, "install_safe_capture_trimmer", lambda trim: None)
    monkeypatch.setattr(full_agent_tools_upgrade, "run_for_served_profile", lambda: None)
    return monkeypatch


class _Listener:
    def __init__(self) -> None:
        self.served = False

    def serve(self, debug: bool = False) -> None:
        self.served = True


def _capture_create_server(monkeypatch) -> dict:
    received: dict = {}
    listener = _Listener()

    def create_server(**kwargs):
        received.update(kwargs)
        return listener

    monkeypatch.setattr(serve, "create_server", create_server)
    received["_listener"] = listener
    return received


def test_the_configured_host_and_port_reach_the_server(tmp_path, served):
    _select(tmp_path, served, 'host = "127.0.0.1"\nport = 8797\ntitle = "g20 served"\n')
    received = _capture_create_server(served)

    serve.run_web_server()

    assert (received["host"], received["port"], received["title"]) == (
        "127.0.0.1",
        8797,
        "g20 served",
    )
    assert received["_listener"].served


def test_command_line_values_still_win_over_the_config(tmp_path, served):
    _select(tmp_path, served, 'host = "127.0.0.1"\nport = 8797\n')
    received = _capture_create_server(served)

    serve.run_web_server(host="localhost", port=8801)

    assert (received["host"], received["port"]) == ("localhost", 8801)


def test_an_unconfigured_profile_keeps_localhost_8000(tmp_path, served):
    _select(tmp_path, served, "")
    received = _capture_create_server(served)

    serve.run_web_server()

    assert (received["host"], received["port"]) == ("localhost", 8000)


def test_a_configured_remote_host_is_refused_like_the_host_flag(tmp_path, served):
    """Now that a configured host is honoured it must meet the same bind
    policy as ``--host``: a non-loopback bind with no web access token is
    refused before anything listens."""
    _select(tmp_path, served, 'host = "192.0.2.10"\nport = 8797\n')

    def past_the_bind_check(**kwargs):
        raise AssertionError("the bind policy let this host through")

    served.setattr(serve, "_load_textual_serve_server_class", lambda: object)
    served.setattr(serve, "_load_textual_serve_app_service_class", lambda: object)
    served.setattr(serve, "build_chatbook_web_server_class", lambda *_: object)
    # The first step after build_web_auth_policy; a refused bind never gets here.
    served.setattr(serve, "get_canvas_config_policy", past_the_bind_check)

    with pytest.raises(BindPolicyError) as from_config:
        serve.run_web_server()
    with pytest.raises(BindPolicyError) as from_flag:
        serve.run_web_server(host="192.0.2.10", port=8797)

    assert str(from_config.value) == str(from_flag.value)
    assert "non-loopback bind requires a Chatbook web access token" in str(from_config.value)


@pytest.mark.parametrize(
    ("web_server", "expected"),
    [
        # Review r1 (F4): the file is hand-edited, so its values are checked
        # here, at the boundary, as argparse checks --port.
        ('host = 5\nport = "8797"\n', ("localhost", 8797, False)),
        ('host = "  "\nport = 0\n', ("localhost", 8000, False)),
        ('host = " 127.0.0.1 "\nport = 70000\n', ("127.0.0.1", 8000, False)),
        ('port = true\ndebug = "false"\n', ("localhost", 8000, False)),
        ('port = "eighty"\ndebug = "yes"\n', ("localhost", 8000, True)),
    ],
)
def test_an_unusable_configured_bind_falls_back_to_the_defaults(
    tmp_path, served, web_server, expected
):
    """A host that is not a non-empty string, a port outside 1-65535 or not a
    whole number, and a debug flag written as a string never reach the
    server as they are: ``debug = "false"`` was truthy, and a non-string host
    raised inside the bind policy."""
    _select(tmp_path, served, web_server)
    received = _capture_create_server(served)

    serve.run_web_server()

    assert (received["host"], received["port"], received["debug"]) == expected


@pytest.mark.parametrize(
    ("web_server", "expected"),
    [
        ('title = 5\n', "tldw chatbook"),
        ('title = ["g20"]\n', "tldw chatbook"),
        ('title = "   "\n', "tldw chatbook"),
        ('title = " g20 served "\n', "g20 served"),
    ],
)
def test_an_unusable_configured_title_falls_back_to_the_default(
    tmp_path, served, web_server, expected
):
    """Code review (Minor 4): the title is checked like host, port and debug.
    A hand-edited ``title = 5`` or a list reached ``create_server`` as it was."""
    _select(tmp_path, served, web_server)
    received = _capture_create_server(served)

    serve.run_web_server()

    assert received["title"] == expected


@pytest.mark.parametrize("entry", ["tldw-serve", "--serve"])
@pytest.mark.parametrize(
    ("web_server", "argv", "expected"),
    [
        pytest.param("debug = true\n", [], True, id="configured"),
        pytest.param("debug = false\n", ["--debug"], True, id="flag_wins"),
        pytest.param("", [], False, id="unset"),
    ],
)
def test_each_entry_point_takes_the_configured_debug_without_the_flag(
    tmp_path, served, entry, web_server, argv, expected
):
    """PR #4198 review r1 (Minor 1): both ``--debug`` flags were ``store_true``,
    so their absence parsed as False, never None, and ``[web_server] debug``
    was never read from ``tldw-serve`` or ``--serve``. Each entry point's own
    parser now leaves an absent flag to the config."""
    from tldw_chatbook.Utils.launch_options import build_launch_parser

    _select(tmp_path, served, web_server)
    received = _capture_create_server(served)
    if entry == "tldw-serve":
        served.setattr(serve.sys, "argv", ["tldw-serve", *argv])
        served.setattr(serve, "apply_config_eager_flags", lambda: None)
        serve.main()
    else:  # as app_entry routes --serve
        args = build_launch_parser().parse_args(["--serve", *argv])
        serve.run_web_server(
            host=args.host, port=args.port, title=args.web_title, debug=args.debug
        )

    assert received["debug"] is expected
