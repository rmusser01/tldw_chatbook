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
from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.runtime_policy import bootstrap, source_state
from tldw_chatbook.Utils.private_paths import (
    PrivatePathError,
    PrivatePathResult,
    PrivatePathStatus,
)

pytestmark = pytest.mark.unit

_NO_SERVER = {"tldw_api": {"base_url": ""}}


def _write_policy(app_config=None) -> None:
    bootstrap._prepare_runtime_policy_context(
        app_config=app_config or config.load_settings(), publish=lambda state: None
    )


def _write_targets(app_config=None) -> None:
    app_service_wiring.ServiceWiringMixin._wire_server_context_provider(
        SimpleNamespace(
            app_config=app_config or config.load_settings(),
            runtime_policy=None,
            server_credential_store=None,
        )
    )


def _start_up_file(name: str):
    """The file, what writes it, and the reader that finds it missing."""
    if name == "policy":
        path = bootstrap.default_runtime_policy_path()
        parts = (path, _write_policy, source_state, "open_private_binary")
    else:
        path = config.get_user_data_dir() / "mcp_server_targets.json"
        parts = (path, _write_targets, mcp_source_participants, "reader")
    path.unlink(missing_ok=True)
    return parts


def _rival_writes(path: Path, content: str) -> bool:
    """Write as another start would; False when this start shuts it out."""
    with open(f"{config.get_cli_config_path()}.lock", "ab") as stream:
        try:
            portalocker.lock(stream, portalocker.LOCK_EX | portalocker.LOCK_NB)
        except portalocker.exceptions.AlreadyLocked:
            return False
        temporary = path.with_name(f"rival-{path.name}")
        temporary.write_text(content, encoding="utf-8")
        temporary.chmod(0o600)
        os.replace(temporary, path)
        return True


@pytest.mark.parametrize("name", ["policy", "targets"])
@pytest.mark.parametrize("moment", ["first_look", "before_the_lock", "last_look"])
def test_what_a_rival_start_writes_is_never_lost_or_refused(
    monkeypatch: pytest.MonkeyPatch, name: str, moment: str
) -> None:
    path, write, module, reader = _start_up_file(name)
    write()
    # Told apart from what this start writes, and equal for the program.
    content = path.read_text(encoding="utf-8") + "\n\n"
    path.unlink()
    wrote: list[bool] = []
    held = False
    real_reader = getattr(module, reader)
    real_lock = config._config_write_lock

    def rival(when: bool) -> None:
        if when and not wrote:
            wrote.append(_rival_writes(path, content))

    @contextmanager
    def looked(*args, **kwargs):
        try:
            with real_reader(*args, **kwargs) as opened:
                yield opened
        except FileNotFoundError:
            rival(moment == "first_look" or (moment == "last_look" and held))
            raise

    @contextmanager
    def locked(config_path):
        nonlocal held
        rival(moment == "before_the_lock")
        with real_lock(config_path):
            held = True
            yield

    monkeypatch.setattr(module, reader, looked)
    monkeypatch.setattr(bootstrap, "_config_write_lock", locked, raising=False)

    write()

    assert len(wrote) == 1
    assert (path.read_text(encoding="utf-8") == content) is wrote[0]
    if moment != "first_look":
        assert wrote == [moment == "before_the_lock"]


@pytest.mark.parametrize("name", ["policy", "targets"])
@pytest.mark.parametrize("why", ["file_is_there", "no_server_is_set"])
def test_a_start_with_nothing_to_write_takes_no_lock(
    monkeypatch: pytest.MonkeyPatch, name: str, why: str
) -> None:
    path, write, _module, _reader = _start_up_file(name)
    app_config = _NO_SERVER if why == "no_server_is_set" else None
    if app_config is None:
        write()
    monkeypatch.setattr(
        bootstrap, "_config_write_lock", lambda path: pytest.fail("locked")
    )
    write(app_config)
    assert path.exists() is (app_config is None)


@pytest.mark.parametrize("name", ["policy", "targets"])
@pytest.mark.parametrize("why", ["read_only_folder", "no_locks_there"])
def test_a_config_folder_that_cannot_hold_the_lock_does_not_stop_the_start(
    monkeypatch: pytest.MonkeyPatch, name: str, why: str
) -> None:
    path, write, _module, _reader = _start_up_file(name)
    monkeypatch.setattr(config, "_CONFIG_PERSISTENCE_ERROR", None)
    refusals = []

    @contextmanager
    def refused(config_path):
        refusals.append(config_path)
        if why == "no_locks_there":
            raise portalocker.exceptions.LockException("no locks")
        raise PrivatePathError(
            PrivatePathResult(
                config_path, PrivatePathStatus.OPERATION_FAILED, reason="read-only"
            )
        )
        yield

    monkeypatch.setattr(config, "_config_interprocess_lock", refused)
    write()
    assert path.exists() and refusals
    # The config itself is fine: a backup can still pause this start.
    assert config._CONFIG_PERSISTENCE_ERROR is None


@pytest.mark.parametrize("built", [False, True])
def test_the_watchlists_store_is_built_under_the_lock_only_when_unfinished(
    monkeypatch: pytest.MonkeyPatch, built: bool
) -> None:
    # The error raised under the lock below would leave this set for later tests.
    monkeypatch.setattr(config, "_CONFIG_PERSISTENCE_ERROR", None)
    path = config.get_subscriptions_db_path()
    path.unlink(missing_ok=True)
    if built:
        SubscriptionsDB(path, "cli").close()

    class Reached(Exception):
        pass

    def construct(*_args):
        raise Reached(bool(config._CONFIG_WRITE_LOCK_HOLDERS))

    monkeypatch.setattr(app_service_wiring, "SubscriptionsDB", construct)
    wiring = app_service_wiring.ServiceWiringMixin
    with pytest.raises(Reached) as reached:
        wiring._wire_watchlists_and_notifications_services(SimpleNamespace())
    assert reached.value.args == (not built,)
