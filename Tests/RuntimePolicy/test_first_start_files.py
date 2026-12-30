"""Two processes that write the start-up files of a new profile (TASK-68377).

``runtime_policy.json`` and ``mcp_server_targets.json`` are read, and written
when they are missing. Two starts used to do that at once, and the second
refused to start. The rival here is a process that follows the same rule: it
writes only while it holds the config write lock.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import portalocker
import pytest

from tldw_chatbook import app_service_wiring, config
from tldw_chatbook.Backup_Recovery import mcp_source_participants
from tldw_chatbook.runtime_policy import bootstrap, source_state

pytestmark = pytest.mark.unit


def _write_policy() -> None:
    bootstrap._prepare_runtime_policy_context(
        app_config=config.load_settings(), publish=lambda state: None
    )


def _write_targets() -> None:
    app_service_wiring.ServiceWiringMixin._wire_server_context_provider(
        SimpleNamespace(
            app_config=config.load_settings(),
            runtime_policy=None,
            server_credential_store=None,
        )
    )


def _start_up_file(name: str):
    """The file, what writes it, the module that locks and the reader."""
    if name == "policy":
        return (
            bootstrap.default_runtime_policy_path(),
            _write_policy,
            bootstrap,
            (source_state, "open_private_binary"),
        )
    return (
        config.get_user_data_dir() / "mcp_server_targets.json",
        _write_targets,
        app_service_wiring,
        (mcp_source_participants, "reader"),
    )


def _rival_writes(path: Path, content: str) -> None:
    with open(f"{config.get_cli_config_path()}.lock", "ab") as stream:
        try:
            portalocker.lock(stream, portalocker.LOCK_EX | portalocker.LOCK_NB)
        except portalocker.exceptions.AlreadyLocked:
            return  # The rival waits, as this start would.
        temporary = path.with_name(f"rival-{path.name}")
        temporary.write_text(content, encoding="utf-8")
        temporary.chmod(0o600)
        os.replace(temporary, path)


@pytest.mark.parametrize("name", ["policy", "targets"])
@pytest.mark.parametrize("moment", ["after_the_look", "before_the_lock"])
def test_a_rival_start_does_not_refuse_this_one(
    monkeypatch: pytest.MonkeyPatch, name: str, moment: str
) -> None:
    path, write, locker, (module, reader) = _start_up_file(name)
    path.unlink(missing_ok=True)
    write()
    # Told apart from what this start writes, and equal for the program.
    content = path.read_text(encoding="utf-8") + "\n\n"
    path.unlink()
    rivals = []

    def rival() -> None:
        if not rivals:
            rivals.append(moment)
            _rival_writes(path, content)

    if moment == "after_the_look":
        real_reader = getattr(module, reader)

        @contextmanager
        def looked(*args, **kwargs):
            try:
                with real_reader(*args, **kwargs) as opened:
                    yield opened
            except FileNotFoundError:
                rival()
                raise

        monkeypatch.setattr(module, reader, looked)
    else:
        real_lock = locker._config_write_lock

        def locked(config_path):
            rival()
            return real_lock(config_path)

        monkeypatch.setattr(locker, "_config_write_lock", locked)

    write()

    assert rivals == [moment]
    taken = path.read_text(encoding="utf-8") == content
    assert taken is (moment == "before_the_lock")


@pytest.mark.parametrize("name", ["policy", "targets"])
def test_a_later_start_takes_no_lock(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    _path, write, locker, _reader = _start_up_file(name)
    write()
    monkeypatch.setattr(
        locker, "_config_write_lock", lambda path: pytest.fail("locked")
    )
    write()
