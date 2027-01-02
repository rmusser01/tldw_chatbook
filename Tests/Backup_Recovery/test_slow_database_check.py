"""TASK-49520: a database check that runs out of time is named, not generic.

Each check starts the real helper process and gives it a limit it cannot meet, as a
very busy computer does.
"""

import os
import sqlite3
import sys
from contextlib import closing
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest

from Tests.Backup_Recovery.test_credentials import _KEY, _publish, _restore_case, _stamp
from Tests.Backup_Recovery.test_held_sqlite_rollback import replacement_case
from tldw_chatbook.Backup_Recovery import (
    bootstrap,
    crypto,
    launcher,
    publication,
    recovery_service,
    replacement,
    staging,
)
from tldw_chatbook.Backup_Recovery.recovery_service import RecoveryService, issue_code
from tldw_chatbook.DB import private_sqlite_process as process


@pytest.fixture
def _needs_the_helper():
    """Windows checks databases in the app's own process: no helper to slow down."""
    if os.name == "nt":
        pytest.skip("Windows checks databases without the helper process")


@pytest.fixture
def slow_helper(_needs_the_helper, monkeypatch):
    """While ``slow`` is set, no helper has time to answer."""
    state = SimpleNamespace(slow=False, timeouts=0)
    start = process.HelperLease.start

    def limited(request, *, operation, reservation, deadline):
        if state.slow:
            deadline = deadline.bounded(0.001)
        try:
            return start(
                request, operation=operation, reservation=reservation, deadline=deadline
            )
        except process.HelperTimeoutError:
            state.timeouts += 1
            raise

    monkeypatch.setattr(process.HelperLease, "start", staticmethod(limited))
    return state


@pytest.mark.parametrize(
    ("module", "step", "phase", "code", "says"),
    [
        (
            staging,
            "stage_restore",
            "staging",
            "database_check_timeout",
            "Nothing you have saved was changed",
        ),
        # The new data is already in place when these copies of it are checked.
        (
            publication,
            "_validate_installed_copies",
            "replacing",
            "replacement_check_timeout",
            "put your previous data back. When the computer is less busy, review",
        ),
    ],
    ids=["before_the_swap", "after_the_swap"],
)
def test_a_replace_stopped_by_a_slow_check_keeps_the_data_and_can_run_again(
    tmp_path,
    monkeypatch,
    slow_helper,
    helper_resource_root,
    module,
    step,
    phase,
    code,
    says,
):
    monkeypatch.setattr(crypto, "_package_resource_root", lambda: helper_resource_root)
    with replacement_case(tmp_path, monkeypatch, prepared=False) as case:
        _, original, _, _, source, selector = case
        service = RecoveryService(tmp_path / "control")
        try:
            inspection = service.start_inspection(
                tmp_path / "replacement.zip", password=None
            )
            assert service.wait(inspection, timeout=60)["state"] == "succeeded"

            def review():
                return service.preview_restore(
                    inspection,
                    mode="replace",
                    destinations=dict((*original.destinations, *original.selectors)),
                    target=original.target,
                    profile_names=dict(original.profile_names),
                    acknowledged_credential_issues=("credential_format_unreadable",),
                )

            plan = review()
            real = getattr(module, step)

            def slowed(*args, **options):
                slow_helper.slow = slow_helper.timeouts == 0
                try:
                    return real(*args, **options)
                finally:
                    slow_helper.slow = False

            monkeypatch.setattr(module, step, slowed)
            before = {path: path.read_bytes() for path in (source, selector)}

            stopped = service.start_restore(
                inspection, plan, rollback_password=b"rollback"
            )
            state = service.wait(stopped, timeout=120)

            assert slow_helper.timeouts == 1
            assert (state["state"], state["phase"]) == ("failed", phase)
            assert state["issues"] == (code,)
            message = recovery_service.issue_message(code)
            assert "too busy" in message and says in message
            assert not service.pending_operations()
            assert all(path.read_bytes() == data for path, data in before.items())

            if phase == "replacing":  # its data moved out and back: a new review
                plan = review()
            again = service.start_restore(
                inspection, plan, rollback_password=b"rollback"
            )
            state = service.wait(again, timeout=240)
            assert state["state"] == "succeeded", dict(state)
        finally:
            service.close()


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (process.HelperTimeoutError, "replacement_check_timeout"),
        (RuntimeError, "replacement_rolled_back"),
    ],
    ids=["check-timeout", "other-fault"],
)
def test_finishing_a_replacement_later_names_a_slow_check(
    tmp_path, monkeypatch, helper_resource_root, error, code
):
    """The app closed before the last check; Finish runs that check again."""
    monkeypatch.setattr(crypto, "_package_resource_root", lambda: helper_resource_root)
    with replacement_case(tmp_path, monkeypatch, prepared=False) as case:
        candidate, plan, _, _, source, selector = case
        plan = replace(
            plan, acknowledged_credential_issues=("credential_format_unreadable",)
        )
        before = {path: path.read_bytes() for path in (source, selector)}

        def stop_with(kind):
            def finalize(*_args, **_kwargs):
                raise kind()

            monkeypatch.setattr(publication, "finalize_candidate", finalize)

        stop_with(KeyboardInterrupt)
        with pytest.raises(KeyboardInterrupt):
            replacement.replace(
                plan,
                candidate,
                control_root=tmp_path / "control",
                rollback_password=b"rollback",
                cancel=Event(),
            )
        ((pending, *_), _) = bootstrap._records(tmp_path / "bootstrap")

        stop_with(error)
        service = RecoveryService(tmp_path / "control")
        try:
            finish = service.start_recovery(
                pending["operation_id"], action="finish", rollback_password=b"rollback"
            )
            state = service.wait(finish, timeout=120)
            # The previous data is back: nothing is left to recover.
            assert (state["state"], state["phase"]) == ("failed", "rolled_back")
            assert state["issues"] == (code,)
            assert "previous data back" in recovery_service.issue_message(code)
            assert not service.pending_operations()
        finally:
            service.close()
        assert all(path.read_bytes() == data for path, data in before.items())
        assert bootstrap.startup_permission(selector, tmp_path / "bootstrap")[0]


@pytest.mark.parametrize("failure", ["timeout", "unavailable"])
def test_a_key_check_the_helper_cannot_answer_says_it_could_not_check(
    tmp_path, monkeypatch, slow_helper, failure
):
    from tldw_chatbook.Personal_Context import recovery

    staged, _record, target, backend = _restore_case(tmp_path, monkeypatch, "named")
    _stamp(staged, target, planned=recovery.RESTORE_READABLE + ":" + _KEY)
    _publish(staged, target)
    before = dict(backend.values)

    if failure == "timeout":
        slow_helper.slow = True
    else:

        def unavailable(*_args, **_options):
            raise process.HelperUnavailableError()

        monkeypatch.setattr(process.HelperLease, "start", staticmethod(unavailable))
    assert recovery.verify_restored_key(target) == recovery.KEY_CHECK_UNAVAILABLE
    assert slow_helper.timeouts == (failure == "timeout")
    assert backend.values == before


@pytest.mark.parametrize(
    ("error", "kind", "code"),
    [
        (process.HelperPreDispatchTimeoutError(), "backup", "database_check_timeout"),
        (process.HelperTimeoutError(), "recovered_media", "database_check_timeout"),
        (process.HelperUnavailableError(), "restore", "backup_operation_failed"),
        (process.HelperProtocolError(), "restore", "backup_operation_failed"),
        (
            RuntimeError("private_sqlite_helper_timeout"),
            "restore",
            "backup_operation_failed",
        ),
        (TimeoutError(), "restore", "backup_operation_failed"),
    ],
)
def test_only_the_helpers_own_timeout_gets_the_new_code(error, kind, code):
    assert issue_code(error, kind=kind) == code


def test_a_slow_check_after_replacement_began_still_asks_for_recovery(tmp_path):
    service = RecoveryService(tmp_path / "control")

    def interrupted(operation, cancel):
        service._update(operation, phase="recovery_required")
        raise process.HelperTimeoutError()

    try:
        state = service.wait(service._start("restore", interrupted), timeout=15)
        assert state["state"] == "recovery_required"
        assert state["issues"] == ("recovery_required",)
    finally:
        service.close()


@pytest.mark.parametrize(
    "code", ["database_check_timeout", "replacement_check_timeout"]
)
def test_the_command_line_says_that_the_computer_was_too_busy(
    tmp_path, monkeypatch, capsys, code
):
    """In the status of an operation, and when a review is refused."""
    failed = {"state": "failed", "issues": (code,)}
    assert launcher._wait(SimpleNamespace(wait=lambda _id: failed), "one") is failed
    assert recovery_service.issue_message(code) in capsys.readouterr().out

    def refused(*_args, **_options):
        if code == "database_check_timeout":
            raise process.HelperTimeoutError()
        raise ValueError(code)

    monkeypatch.setattr(launcher, "_inspect", refused)
    root = str(tmp_path / "control")
    archive = str(tmp_path / "backup.zip")
    assert launcher.recovery_main(["--control-root", root, "inspect", archive]) == 1
    shown = capsys.readouterr().out
    assert f"Recovery refused: {code}\n" in shown
    assert recovery_service.issue_message(code) in shown


def _database(path):
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE placeholder(id TEXT)")
        connection.commit()
    path.chmod(0o600)
    return path


def _stored(owner_id, kind, relative_path, path):
    """An archived item of ``owner_id``, with its place in the archive."""
    metadata = SimpleNamespace(
        root_id="root", parent_id=None, relative_path=relative_path, kind=kind
    )
    item = SimpleNamespace(
        owner=owner_id,
        logical_id=f"profile:one:{owner_id}",
        path=path,
        dependencies=("profile:one:db.chachanotes.primary",),
        metadata=metadata,
    )
    return item, {item.logical_id: ("root", None, relative_path, kind)}


@pytest.mark.parametrize("check", ["speech", "artwork", "restored_artwork", "media"])
def test_a_slow_check_of_a_copied_store_is_not_a_damaged_copy(
    tmp_path, slow_helper, check
):
    from tldw_chatbook.Backup_Recovery.owner_registry import install_adapters

    owners = {owner.owner_id: owner for owner in install_adapters()}
    copy = _database(tmp_path / "copy.db")
    core = {"profile:one:db.chachanotes.primary": copy}

    def run():
        if check == "speech":
            return owners["tts.profile_store"].validate(copy)
        if check == "media":
            item, topology = _stored("recovered.media", "file", "catalog.sqlite3", copy)
            return owners["recovered.media"].validate_restore_dependencies(
                item, copy, {}, topology=topology
            )
        owner = owners["persona.assets"]
        item, topology = _stored("persona.assets", "directory", "", tmp_path)
        if check == "artwork":
            return owner.validate_dependencies(item, tmp_path, core)
        return owner.validate_restore_dependencies(
            item, tmp_path, core, topology=topology
        )

    # With enough time each of them reports the copy itself.
    assert run()
    slow_helper.slow = True
    with pytest.raises(process.HelperTimeoutError):
        run()


@pytest.fixture
def one_slow_check(_needs_the_helper, monkeypatch):
    """Record the code path of every check; ``at`` is the one that runs out of time."""
    state = SimpleNamespace(paths=[], at=None)
    start = process.HelperLease.start

    def counted(request, *, operation, reservation, deadline):
        frame, path = sys._getframe(1), []
        while frame is not None:
            if "/tldw_chatbook/" in frame.f_code.co_filename:
                path.append(f"{frame.f_code.co_filename}:{frame.f_lineno}")
            frame = frame.f_back
        if len(state.paths) == state.at:
            deadline = deadline.bounded(0.001)
        state.paths.append(tuple(path))
        return start(
            request, operation=operation, reservation=reservation, deadline=deadline
        )

    monkeypatch.setattr(process.HelperLease, "start", staticmethod(counted))
    return state


def test_no_database_check_of_a_review_hides_that_it_ran_out_of_time(
    tmp_path, monkeypatch, one_slow_check
):
    """A hidden timeout reads as unavailable or changed data. One check per code path.

    A backup lists the data the same way, twice, once it has started.
    """
    from Tests.Backup_Recovery.test_capture_service import (
        _populate_required_dependencies,
    )
    from tldw_chatbook.Backup_Recovery import bootstrap, owner_registry
    from tldw_chatbook.Backup_Recovery.capture_service import preview_capture

    source = tmp_path / "source" / "config.toml"
    source.parent.mkdir(mode=0o700)
    source.write_text(
        f'[general]\nusers_name="fixture"\n[paths]\ndata_dir="{(tmp_path / "data").as_posix()}"\n'
    )
    source.chmod(0o600)
    root = tmp_path / "bootstrap"
    monkeypatch.setattr(bootstrap, "default_bootstrap_root", lambda: root)
    monkeypatch.setattr(owner_registry, "_adapters", {})
    options = {"allow_partial": True, "staging_parent": tmp_path}
    _populate_required_dependencies(preview_capture((source,), options=options))

    def run():
        one_slow_check.paths = []
        return preview_capture((source,), options=options)

    run()
    first = {}
    for index, path in enumerate(one_slow_check.paths):
        first.setdefault(path, index)
    assert first
    hidden = {}
    for path, index in first.items():
        one_slow_check.at = index
        try:
            run()
        except process.HelperTimeoutError:
            continue
        except Exception as error:  # noqa: BLE001 - every other ending is the finding
            hidden[index] = (repr(error), path[:12])
        else:
            hidden[index] = ("finished", path[:12])
    assert not hidden, "\n".join(f"{key}: {value}" for key, value in hidden.items())
