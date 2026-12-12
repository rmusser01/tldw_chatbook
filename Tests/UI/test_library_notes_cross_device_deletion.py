"""A single Library Trash decision covers the accepted Note and returning replicas."""

from types import SimpleNamespace

import pytest

from Tests.UI.test_library_notes_riders_trash import _purge_press_fake, _press_event
from tldw_chatbook.UI.Library_Modules.library_notes_controller import (
    LibraryNotesController,
)


def test_empty_trash_with_a_receipt_keeps_a_way_to_check_remote_devices():
    from tldw_chatbook.Library.library_notes_state import LibraryNotesTrashState
    from tldw_chatbook.Widgets.Library.library_notes_canvas import LibraryNotesCanvas

    from dataclasses import replace

    state = LibraryNotesTrashState()
    assert not list(
        LibraryNotesCanvas._compose_trash_opener(SimpleNamespace(trash=state))
    )
    state = replace(
        state, deletion_status="The home accepted deletion. 1 pending or offline."
    )
    (opener,) = LibraryNotesCanvas._compose_trash_opener(SimpleNamespace(trash=state))
    assert str(opener.label) == "Cross-device deletion status"


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_trash_can_revisit_an_earlier_deletion_with_an_unverified_device(
    tmp_path,
):
    from Tests.UI.test_library_notes_trash_pages_and_purges import (
        WIDE,
        _mounted,
        _painted,
        _until,
    )
    from Tests.UI.test_library_notes_trash_pages_and_purges_extended import _open_trash
    from Tests.UI.test_library_shell import _active_library_screen

    host, _ = _mounted(tmp_path, count=1)
    async with host.run_test(size=WIDE) as pilot:
        screen = _active_library_screen(host)

        async def read_status(db, *, barrier_sequence=None):
            sequence = 2 if barrier_sequence is None else barrier_sequence
            return {
                "state": "accepted",
                "barrier_sequence": sequence,
                "older_sequence": 1 if sequence == 2 else None,
                "newer_sequence": 2 if sequence == 1 else None,
                "status": {
                    "peers": [
                        {
                            "state": "owner_applied"
                            if sequence == 2
                            else "revoked_unverified"
                        }
                    ],
                    "server_cleanup": "complete",
                },
            }

        screen.app_instance.server_sync_service = SimpleNamespace(
            latest_library_note_purge=read_status
        )
        await _open_trash(host, pilot, count=1)
        await _until(
            pilot, lambda: "Earlier deletion" in _painted(host), "earlier receipt"
        )
        await pilot.click("#library-notes-deletion-older")
        await _until(
            pilot,
            lambda: "revoked and unverified" in _painted(host),
            "unverified replica",
        )
        assert await pilot.click("#library-notes-deletion-newer")
        await _until(
            pilot,
            lambda: "Deletion 2" in _painted(host),
            lambda: f"newer receipt\n{_painted(host)}",
        )
        await pilot.click("#library-notes-deletion-latest")
        await _until(
            pilot,
            lambda: "Latest deletion" not in _painted(host),
            "following the latest deletion",
        )


@pytest.mark.asyncio
async def test_switching_from_enrolled_trash_during_preview_cancels_the_dialog():
    fake, dialogs, _, notices = _purge_press_fake()
    work = []
    fake.run_worker = lambda job, **_: work.append(job)
    fake._library_notes_view = "trash"
    fake._library_notes_trash = SimpleNamespace(
        enrolled_server=True, enrolled_target=("home",)
    )
    fake.app_instance.chachanotes_db = object()

    async def preview(*_, **kwargs):
        assert kwargs["expected_target"] == ("home",)
        fake._library_notes_trash = SimpleNamespace(enrolled_server=False)
        return None

    fake.app_instance.server_sync_service = SimpleNamespace(
        prepare_library_note_purge=preview
    )
    button = SimpleNamespace(
        id="library-notes-trash-delete-0",
        note_id="same-id",
        note_title="Private",
        note_version=1,
    )
    LibraryNotesController.handle_library_notes_trash_delete(fake, _press_event(button))
    await work.pop()
    assert not dialogs
    assert notices


@pytest.mark.asyncio
async def test_enrolled_trash_waits_for_preview_and_opens_one_confirmation():
    fake, dialogs, _, notices = _purge_press_fake()
    work = []
    fake.run_worker = lambda job, **_: work.append(job)
    offer = SimpleNamespace(
        plan={
            "scope": {"authority_id": "my-home", "owner_id": "my-account"},
            "backups": [
                {
                    "class": "managed_snapshot",
                    "state": "retained_policy",
                    "expires_by": "2030-01-31",
                },
                {
                    "class": "external_export",
                    "state": "external_unmanaged",
                    "expires_by": None,
                },
            ],
            "dependent_counts": {},
        },
        owner=object(),
    )

    row = SimpleNamespace(note_id="note", version=5)
    fake._library_notes_trash = SimpleNamespace(
        enrolled_server=True, enrolled_target=("home",), rows=(row,)
    )

    async def preview(db, note, version, *, expected_target):
        assert (db, note, version) == ("notes", "note", 5)
        assert expected_target == ("home",)
        # Deletion progress may repaint an unchanged row during the request.
        fake._library_notes_trash = SimpleNamespace(enrolled_server=True, enrolled_target=("home",), rows=(row,))
        return offer

    fake.app_instance.chachanotes_db = "notes"
    fake.app_instance.server_sync_service = SimpleNamespace(
        prepare_library_note_purge=preview
    )
    fake._library_notes_view = "trash"
    button = SimpleNamespace(
        id="library-notes-trash-delete-0",
        note_id="note",
        note_title="Study notes",
        note_version=5,
    )
    LibraryNotesController.handle_library_notes_trash_delete(fake, _press_event(button))
    assert not dialogs and len(work) == 1
    await work.pop()
    assert len(dialogs) == 1 and not notices
    dialog, answer = dialogs[0]
    assert all(
        s in dialog.message
        for s in ("Study notes", "my-home", "my-account", "offline", "2030-01-31")
    )
    answer(True)
    assert len(work) == 1 and len(dialogs) == 1
    committing = work.pop()
    try:
        assert committing.cr_frame.f_locals.get("offer") is offer
    finally:
        committing.close()


@pytest.mark.asyncio
async def test_returning_replica_retries_and_refreshes_visible_deleted_note():
    from tldw_chatbook.app_lifecycle import LifecycleMixin

    jobs, refreshed = [], []
    rounds = iter([OSError("offline"), ("deleted-note",)])

    async def receive(db):
        result = next(rounds)
        if isinstance(result, Exception):
            raise result
        return result

    screen = SimpleNamespace(on_enrolled_notes_purged=refreshed.append)
    app = SimpleNamespace(
        chachanotes_db=object(),
        screen_stack=[screen],
        server_sync_service=SimpleNamespace(reconcile_library_note_purges=receive),
        run_worker=lambda job, **_: jobs.append(job),
    )
    for _ in range(2):
        LifecycleMixin._poll_enrolled_notes_deletions(app)
        LifecycleMixin._poll_enrolled_notes_deletions(app)
        assert len(jobs) == 1
        await jobs.pop()
    assert refreshed == [("deleted-note",)]
