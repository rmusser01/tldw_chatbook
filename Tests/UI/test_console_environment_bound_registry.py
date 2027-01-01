"""TASK-33620.15.1.6: the Environment panel's worker root reads go through the real registry.

The panel now reads the workspace root on workers -- the automatic refresh's
read, and the stale-scope guard's re-check after each gather -- instead of on
the UI loop. Those reads reach the real Change Review consent service and the
workspace registry database from a worker thread, where a failure is silent:
``capture_change_review_admission`` turns it into "no roots", and a bound
workspace would read as unbound or never land at all. This binds a folder to
a named workspace with Change Review consent through the real registry and
consent service, and checks the panel lands that folder with no consent read
on the UI loop.

It also pins that each worker read retires the registry connection it
opened (the reads run as finite local workers). The consent-revoked-in-the-
hop journey is ``test_console_environment_consent_revoked_hop.py``.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

import tldw_chatbook.Workspaces.environment_status as env_mod
from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_console_environment_root_reads import _environment_entry
from Tests.UI.test_console_native_chat_flow import _configure_native_ready_console
from Tests.UI.test_console_session_admitted_roots import (
    _isolate_shadow_git_config,
    _original_consent_reads,
)
from Tests.UI.test_destination_shells import _wait_for_selector
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Backup_Recovery import storage_admission as storage
from tldw_chatbook.Chat.console_environment_state import (
    EnvSourceAvailability,
    GitEnvState,
    PrEnvState,
    TasksEnvState,
)
from tldw_chatbook.config import get_user_data_dir

# Writes a named workspace, a folder binding and consent into the registry:
# a private profile keeps them out of every other test's database.
pytestmark = pytest.mark.ui

_WORKSPACE = "ws-environment-bound"


def _canned_gatherers(monkeypatch) -> None:
    monkeypatch.setattr(
        env_mod,
        "gather_git_env",
        lambda path, *, previous=None: GitEnvState(
            availability=EnvSourceAvailability.OK, root=str(path), branch="main"
        ),
    )
    monkeypatch.setattr(
        env_mod,
        "gather_pr_env",
        lambda path, branch, *, previous=None: PrEnvState(
            availability=EnvSourceAvailability.NOT_APPLICABLE
        ),
    )
    monkeypatch.setattr(
        env_mod.BacklogTaskScanner,
        "scan",
        lambda self, workspace_root, branch: TasksEnvState(),
    )


async def _until(pilot, predicate, what: str) -> None:
    for _ in range(250):
        if predicate():
            return
        await pilot.pause(0.02)
    raise AssertionError(f"timed out waiting for {what}")


@private_profile_test
async def test_a_bound_workspace_lands_through_the_real_consent_service(
    request, monkeypatch, tmp_path: Path
):
    monkeypatch.setenv("TLDW_CHANGE_REVIEW_ENABLED", "1")
    _isolate_shadow_git_config(monkeypatch)
    _canned_gatherers(monkeypatch)
    app = _build_test_app(user_data_dir=get_user_data_dir())
    _configure_native_ready_console(app)
    registry = app.workspace_registry_service
    consent = app.change_review_consent_service
    root = (tmp_path / "repo").resolve()
    root.mkdir()
    registry.create_workspace(workspace_id=_WORKSPACE, name="Environment bound")
    registry.add_folder_binding(_WORKSPACE, root)
    registry.set_change_review_enabled(_WORKSPACE, True)
    registry.set_active_workspace(_WORKSPACE)

    main = threading.main_thread().ident
    reads: list[tuple[str, tuple]] = []
    read_leases: set[storage.StorageLease] = set()

    def recording_admit_turn(name, workspace_id, admission, worker):
        if name == "admit_turn" and _environment_entry() is not None:
            thread = "ui" if worker.ident == main else "worker"
            reads.append((thread, tuple(admission.ready_roots)))
            if thread == "worker":
                with storage._lock:
                    read_leases.update(
                        lease
                        for lease in storage._live_leases
                        if lease.resource_thread is worker
                    )

    host = ConsoleHarness(app)
    async with host.run_test(size=(160, 45)) as pilot:
        screen = host.screen_stack[-1]
        await _wait_for_selector(screen, pilot, "#console-native-composer")
        await pilot.pause(0.2)
        chat = screen._ensure_console_chat_controller()
        session_id = chat.store.active_session_id
        assert chat.store.session_workspace_id(session_id) == _WORKSPACE, (
            "harness precondition: the Console session is in the bound workspace"
        )
        # The first admission schedules root preparation; wait until ready.
        await _until(
            pilot,
            lambda: consent.admit_turn(_WORKSPACE).ready_roots == (str(root),),
            "the consent service to admit the bound folder",
        )
        controller = screen._console_environment
        # The 10-second poll reads the root too. On a slow machine a tick lands
        # among the reads counted below, or holds a connection at the last check.
        screen._console_environment_poll_timer.pause()
        reads.clear()

        with _original_consent_reads(consent, recording_admit_turn):
            await screen.action_toggle_console_inspector_rail()
            await _until(
                pilot,
                lambda: (
                    controller._landed_root == str(root)
                    and controller.snapshot.pr.availability
                    is EnvSourceAvailability.NOT_APPLICABLE
                ),
                "the bound folder's local and net landings",
            )

        # No UI-loop read: the rail open's root read and the guard's
        # re-checks of the local and net landings all ran on workers, through
        # the real registry, and saw the bound folder.
        assert [roots for thread, roots in reads if thread == "ui"] == []
        worker = [roots for thread, roots in reads if thread == "worker"]
        assert worker == [(str(root),)] * 3, reads
        assert controller.snapshot.git.root == str(root)
        assert controller.snapshot.git.availability is EnvSourceAvailability.OK

        # Each worker read opened that thread's own registry connection; as a
        # finite local worker operation it is retired again, so a connection
        # still open when the read returned closes soon after; a leaked one
        # stays. Only the reads' own connections count: the shared pool threads
        # also run other short reads, such as the Access row's twice a second
        # (TASK-54461).
        def retired() -> bool:
            with storage._lock:
                return read_leases.isdisjoint(storage._live_leases)

        await _until(pilot, retired, "the root reads to close their connections")
