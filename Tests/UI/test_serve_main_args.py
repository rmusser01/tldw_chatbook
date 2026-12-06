"""task-18908: `python -m tldw_chatbook.app --serve --port N` must route
host/port/title/debug into run_web_server instead of ignoring them."""

from unittest.mock import patch

from tldw_chatbook.app import _build_arg_parser


def test_serve_flags_parse_on_shared_parser():
    # Both entry points share _build_arg_parser; serve flags must exist.
    args = _build_arg_parser().parse_args(
        ["--serve", "--port", "8765", "--host", "0.0.0.0"]
    )
    assert args.serve is True
    assert args.port == 8765
    assert args.host == "0.0.0.0"


def test_main_module_routes_serve_args(monkeypatch):
    """The __main__ serve branch must pass parsed args to run_web_server.

    Runs the module's __main__ block via runpy with the serve flags; the
    real run_web_server is patched so the test asserts the routing, not a
    real bind. runpy with run_name="__main__" executes the whole module
    (imports, early logging) the same way `python -m` does.
    """
    import runpy
    import sys

    from tldw_chatbook import Logging_Config

    # The serve branch marks the console as a server's, a one-way flag for a
    # real server process (TASK-34100.44); monkeypatch restores it afterwards
    # so later tests on this worker do not inherit it.
    monkeypatch.setattr(Logging_Config, "_server_console", False)
    # Startup logging has its own admitted-profile tests. This node runs inside
    # the pytest process and exercises only argparse-to-server dispatch.
    monkeypatch.setattr("tldw_chatbook.app_entry.initialize_early_logging", lambda: object())
    captured = {}

    def _fake_run_web_server(host=None, port=None, title=None, debug=None):
        # Stands in for the whole serve loop; recording the routed kwargs
        # IS the assertion surface (a real bind is covered by the live
        # check in the task's AC).
        captured.update(host=host, port=port, title=title, debug=debug)

    def _fake_check():
        return True

    monkeypatch.setattr(
        "tldw_chatbook.Web_Server.serve.run_web_server", _fake_run_web_server
    )
    monkeypatch.setattr(
        "tldw_chatbook.Web_Server.serve.check_web_server_available", _fake_check
    )
    monkeypatch.setattr(sys, "argv", ["tldw-cli", "--serve", "--port", "8765"])

    # The module entry point may decide generated CSS is stale. Do not let
    # this routing test rewrite shared tracked stylesheets while xdist peers
    # are reading them; CSS rebuilding has its own dedicated tests.
    with patch("subprocess.run") as subprocess_run:
        subprocess_run.return_value.returncode = 0
        subprocess_run.return_value.stderr = ""
        try:
            runpy.run_module("tldw_chatbook.app", run_name="__main__", alter_sys=True)
        except SystemExit as exc:
            # The serve branch exits 0 after the (patched) server returns.
            assert exc.code in (0, None)

    assert captured.get("port") == 8765, captured
    assert Logging_Config._server_console is True


def test_serve_routing_leaves_the_server_console_flag_unset():
    """TASK-34100.44 re-review: the ``--serve`` branch marks the console as a
    server's (``Logging_Config._server_console``, one-way by design for a real
    server process). Run in-process, the routing test above must not leave it
    set for later tests on the same worker, which would then print their
    worker-thread ERRORs. RED on fc9f7382b8, where the flag stayed True."""
    import pytest

    from tldw_chatbook import Logging_Config

    with pytest.MonkeyPatch.context() as monkeypatch:
        test_main_module_routes_serve_args(monkeypatch)
    assert Logging_Config._server_console is False
