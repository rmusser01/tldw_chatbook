"""Screen-side review-set walker (task-28241).

Drives ``LibraryScreen._walk_active_review_set`` with a SimpleNamespace fake so
the walk logic is exercised without a live app: a real ReviewSetService over a
tmp DB provides the set, an injected liveness set stands in for the Media DB,
and the per-item actuator is recorded rather than mounting a Reader.
"""

from __future__ import annotations

import asyncio
import itertools
from types import MethodType, SimpleNamespace

import pytest

from tldw_chatbook.DB.Library_Collections_DB import LibraryCollectionsDB
from tldw_chatbook.Library.review_set_service import ReviewSetService
from tldw_chatbook.UI.Library_Modules.library_media_controller import (
    LibraryMediaController,
)
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from Tests.UI.library_media_rows import summary_row


def _service(tmp_path) -> ReviewSetService:
    db = LibraryCollectionsDB(tmp_path / "collections.db")
    counter = itertools.count(1)
    return ReviewSetService(
        db,
        id_factory=lambda: f"set-{next(counter)}",
        now=lambda: "2026-09-02T00:00:00Z",
    )


def _active_review_set_snapshot(fake):
    """``LibraryScreen._active_review_set_snapshot`` for a fake, without its cache.

    TASK-32804.4 routed the review-set readers (progress, at-last, banner,
    active check) through that ``(review_set, live_ids)`` snapshot. The fakes
    carry this stand-in instead of binding the screen's method, which
    ``_LIBRARY_UNBOUND_TEST_CALLS`` counts; the revision cache is pinned by
    ``Tests/Library/test_review_set_snapshot_cache.py``. It reads the fake's
    service and liveness seams at call time, so per-test overrides apply.
    """
    service = fake._review_set_service()
    if service is None:
        return None
    review_set = service.get_active_review_set()
    if review_set is None:
        return None
    return review_set, fake._review_set_live_ids(
        item.backing_media_id for item in review_set.items
    )


def _walker_fake(
    service: ReviewSetService, *, live_ids=None, loaded=None
) -> SimpleNamespace:
    """Fake screen for the walker.

    ``loaded`` is the backing id the Reader is currently showing (Qodo #2333:
    the walk marks/advances from the DISPLAYED item, not the persisted cursor).
    """
    calls: list[tuple[str, str]] = []
    notices: list[tuple[str, str]] = []
    syncs: list[bool] = []
    fake = SimpleNamespace(
        _review_set_service=lambda: service,
        _review_set_live_ids=(
            (lambda ids: {int(i) for i in ids})
            if live_ids is None
            else (lambda ids: set(live_ids))
        ),
        _select_library_media_reader_row=(
            lambda media_id, title, **_kwargs: calls.append((media_id, title))
        ),
        _media_state=SimpleNamespace(
            reader_session=SimpleNamespace(loaded_backing_id=loaded),
        ),
        _notify_review_set=(
            lambda message, severity="information": notices.append(
                (message, severity)
            )
        ),
        _sync_library_media_viewer_or_recompose=lambda: syncs.append(True),
    )
    # The screen formats the progress line from the measured seam, so the
    # fake carries both (task-31271 seam (c)).
    fake._active_review_progress = MethodType(
        LibraryScreen._active_review_progress, fake
    )
    # task-31635 item 10: the progress ordinal resolves through the shared
    # "what is the Reader showing" seam, so the fake carries the real one.
    fake._review_cursor_for_display = MethodType(
        LibraryScreen._review_cursor_for_display, fake
    )
    fake._active_review_set_snapshot = lambda: _active_review_set_snapshot(fake)
    fake._select_calls = calls
    fake._notices = notices
    fake._syncs = syncs
    for name in (
        "_walk_active_review_set_unguarded",
        "_toggle_reviewed_unguarded",
    ):
        setattr(fake, name, MethodType(getattr(LibraryScreen, name), fake))
    return fake


def test_walk_forward_advances_marks_left_done_and_loads_next(tmp_path):
    service = _service(tmp_path)
    set_id = service.create_review_set(
        "X", origin="browse", items=[(10, "A"), (11, "B"), (12, "C")]
    )
    fake = _walker_fake(service, loaded=10)

    handled = LibraryScreen._walk_active_review_set(fake, 1)

    assert handled is True
    review_set = service.get_review_set(set_id)
    assert review_set.cursor == 1
    assert review_set.items[0].done is True  # the item we left
    assert review_set.items[1].done is False
    assert fake._select_calls == [("local:media:11", "B")]


def test_walk_back_moves_without_marking(tmp_path):
    service = _service(tmp_path)
    set_id = service.create_review_set(
        "X", origin="browse", items=[(10, "A"), (11, "B"), (12, "C")]
    )
    service.set_cursor(set_id, 2)
    fake = _walker_fake(service, loaded=12)

    LibraryScreen._walk_active_review_set(fake, -1)

    review_set = service.get_review_set(set_id)
    assert review_set.cursor == 1
    assert all(item.done is False for item in review_set.items)  # Prev never marks
    assert fake._select_calls == [("local:media:11", "B")]


def test_walk_forward_skips_a_tombstoned_target(tmp_path):
    service = _service(tmp_path)
    set_id = service.create_review_set(
        "X", origin="browse", items=[(10, "A"), (11, "B"), (12, "C")]
    )
    # id 11 is deleted -> forward from 0 lands on 12.
    fake = _walker_fake(service, live_ids={10, 12}, loaded=10)

    LibraryScreen._walk_active_review_set(fake, 1)

    assert service.get_review_set(set_id).cursor == 2
    assert fake._select_calls == [("local:media:12", "C")]


def test_walk_forward_on_last_item_completes_without_reloading(tmp_path):
    service = _service(tmp_path)
    set_id = service.create_review_set(
        "X", origin="browse", items=[(10, "A"), (11, "B")]
    )
    # The user has already reviewed the first item and is on the last.
    service.mark_item_done(set_id, backing_media_id=10, done=True)
    service.set_cursor(set_id, 1)
    fake = _walker_fake(service, loaded=11)

    LibraryScreen._walk_active_review_set(fake, 1)

    review_set = service.get_review_set(set_id)
    assert review_set.cursor == 1  # clamped
    assert review_set.items[1].done is True  # completion gesture marks the last
    assert review_set.completed_at is not None  # every live item done
    assert fake._select_calls == []  # nothing new to load


def test_walk_resumes_at_cursor_without_marking_when_reader_is_off_set(tmp_path):
    # Qodo #2333: if the Reader is showing a non-set item (fresh entry, or a
    # browse item), the first ] must NOT mark an unseen item -- it resumes the
    # set at its cursor.
    service = _service(tmp_path)
    set_id = service.create_review_set(
        "X", origin="browse", items=[(10, "A"), (11, "B"), (12, "C")]
    )
    service.set_cursor(set_id, 1)
    fake = _walker_fake(service, loaded=999)  # 999 is not in the set

    LibraryScreen._walk_active_review_set(fake, 1)

    review_set = service.get_review_set(set_id)
    assert all(item.done is False for item in review_set.items)  # nothing marked
    assert fake._select_calls == [("local:media:11", "B")]  # loaded the cursor item
    assert review_set.cursor == 1  # unchanged (already a live position)


# --- the finish line (task-30041, critique 2026-09-03) -----------------------


def test_check_action_enables_walk_keys_whenever_a_set_is_active(tmp_path):
    """]/[ must gate on the ACTIVE SET, not browse-row adjacency.

    Critique P1: at the last browse row _library_media_adjacent_row returns
    None, which disabled the documented final-] completion gesture at the
    binding layer (and misfired whenever set order diverged from browse
    order). With a set active the walk clamps safely, so the keys stay live.
    """
    fake = SimpleNamespace(
        _library_media_item_traversal_active=lambda: True,
        _review_set_active=lambda: True,
        _library_media_adjacent_row=lambda direction: None,  # last browse row
    )
    assert (
        LibraryScreen.check_action(fake, "library_media_next_item", ()) is True
    )
    assert (
        LibraryScreen.check_action(fake, "library_media_prev_item", ()) is True
    )

    fake._review_set_active = lambda: False
    assert (
        LibraryScreen.check_action(fake, "library_media_next_item", ()) is False
    )


def test_check_action_fails_closed_when_storage_errors(tmp_path):
    """A storage error in the binding gate degrades to browse, never crashes.

    Qodo #2346: check_action runs on every key resolution and footer render,
    so an exception here would crash-loop the screen. The gate fails closed
    (browse adjacency), and the explicit gesture paths carry the notices.
    """

    class _Boom:
        def get_active_review_set(self):
            raise RuntimeError("db gone")

    fake = SimpleNamespace(
        _library_media_item_traversal_active=lambda: True,
        _review_set_service=lambda: _Boom(),
        _library_media_adjacent_row=lambda direction: None,
    )
    fake._review_set_active = MethodType(LibraryScreen._review_set_active, fake)

    assert (
        LibraryScreen.check_action(fake, "library_media_next_item", ()) is False
    )


def test_walk_final_forward_syncs_the_footer_and_notifies_completion(tmp_path):
    """The completion gesture refreshes the chrome and gets a real moment.

    Critique P1: the clamp branch marked the last item and refreshed
    completion but skipped the viewer sync, so the footer stayed stale at
    exactly the finish; and completing a set had no acknowledgment at all.
    """
    service = _service(tmp_path)
    set_id = service.create_review_set(
        "X", origin="browse", items=[(10, "A"), (11, "B")]
    )
    service.mark_item_done(set_id, backing_media_id=10, done=True)
    service.set_cursor(set_id, 1)
    fake = _walker_fake(service, loaded=11)

    LibraryScreen._walk_active_review_set(fake, 1)

    review_set = service.get_review_set(set_id)
    assert review_set.completed_at is not None
    assert fake._syncs == [True]  # footer refreshed at the finish
    assert any("All 2 reviewed" in message for message, _sev in fake._notices)


def test_walk_completion_notice_fires_only_on_the_completing_walk(tmp_path):
    """A ] pressed after completion must not re-announce."""
    service = _service(tmp_path)
    set_id = service.create_review_set(
        "X", origin="browse", items=[(10, "A"), (11, "B")]
    )
    service.mark_item_done(set_id, backing_media_id=10, done=True)
    service.set_cursor(set_id, 1)
    fake = _walker_fake(service, loaded=11)

    LibraryScreen._walk_active_review_set(fake, 1)  # completes
    LibraryScreen._walk_active_review_set(fake, 1)  # idempotent extra press

    completion_notices = [
        message for message, _sev in fake._notices if "All 2 reviewed" in message
    ]
    assert len(completion_notices) == 1


# --- no silent failures (task-30042, critique 2026-09-03) --------------------


def test_walk_failure_notifies_and_consumes_instead_of_raising(tmp_path):
    """Storage exploding mid-walk surfaces an error, never a crash."""

    class _Boom:
        def get_active_review_set(self):
            raise RuntimeError("db gone")

    fake = _walker_fake(_service(tmp_path))
    fake._review_set_service = lambda: _Boom()

    handled = LibraryScreen._walk_active_review_set(fake, 1)

    assert handled is True  # consumed; no browse fallback double-action
    assert any(severity == "error" for _msg, severity in fake._notices)


def test_toggle_reviewed_failure_notifies(tmp_path):
    class _Boom:
        def get_active_review_set(self):
            raise RuntimeError("db gone")

    fake = _walker_fake(_service(tmp_path))
    fake._review_set_service = lambda: _Boom()
    fake._library_media_item_traversal_active = lambda: True

    LibraryMediaController.action_library_media_toggle_reviewed(fake)  # must not raise

    assert any(severity == "error" for _msg, severity in fake._notices)


def test_walk_returns_false_when_no_set_is_active(tmp_path):
    service = _service(tmp_path)  # no set created
    fake = _walker_fake(service)

    assert LibraryScreen._walk_active_review_set(fake, 1) is False
    assert fake._select_calls == []


def test_walk_returns_false_when_service_is_absent():
    fake = SimpleNamespace(_review_set_service=lambda: None, _select_calls=[])
    assert LibraryScreen._walk_active_review_set(fake, 1) is False


def test_exit_review_deactivates_but_keeps_the_set(tmp_path):
    service = _service(tmp_path)
    set_id = service.create_review_set("X", origin="browse", items=[(1, "a")])
    fake = _walker_fake(service)
    fake._library_media_item_traversal_active = lambda: True
    fake._sync_library_media_viewer_or_recompose = lambda: None

    LibraryMediaController.action_library_media_exit_review(fake)

    assert service.get_active_review_set() is None
    assert [rs.set_id for rs in service.list_review_sets()] == [set_id]  # not deleted


def test_toggle_reviewed_marks_and_unmarks_the_loaded_item(tmp_path):
    service = _service(tmp_path)
    set_id = service.create_review_set(
        "X", origin="browse", items=[(10, "A"), (11, "B")]
    )
    fake = _walker_fake(service)
    fake._library_media_item_traversal_active = lambda: True
    fake._sync_library_media_viewer_or_recompose = lambda: None
    fake._media_state.reader_session = SimpleNamespace(loaded_backing_id=10)

    LibraryMediaController.action_library_media_toggle_reviewed(fake)
    assert service.get_review_set(set_id).items[0].done is True

    LibraryMediaController.action_library_media_toggle_reviewed(fake)
    assert service.get_review_set(set_id).items[0].done is False


def test_review_set_live_ids_filters_deleted_and_trashed(tmp_path):
    # Qodo #2333: exercise the REAL Media-DB liveness query (parameter binding,
    # deleted/is_trash filtering, an unknown id), not the injected fake.
    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase

    media_db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="t")
    ids = []
    for index in range(3):
        media_id, _uuid, _msg = media_db.add_media_with_keywords(
            title=f"Item {index}",
            media_type="video",
            content=f"content {index}",
            url=f"http://example/{index}",
        )
        ids.append(media_id)
    media_db.soft_delete_media(ids[1])  # deleted = 1
    media_db.mark_as_trash(ids[2])  # is_trash = 1

    fake = SimpleNamespace(
        app_instance=SimpleNamespace(media_db=media_db),
        _REVIEW_SET_LIVENESS_BATCH=LibraryScreen._REVIEW_SET_LIVENESS_BATCH,
    )
    live = LibraryScreen._review_set_live_ids(fake, ids + [999_999])

    assert live == {ids[0]}  # only the live item; deleted/trashed/unknown excluded


def test_review_set_live_ids_treats_ids_live_when_media_db_absent():
    fake = SimpleNamespace(
        app_instance=SimpleNamespace(media_db=None),
        _REVIEW_SET_LIVENESS_BATCH=LibraryScreen._REVIEW_SET_LIVENESS_BATCH,
    )
    assert LibraryScreen._review_set_live_ids(fake, [1, 2, 3]) == {1, 2, 3}


def _entry_fake(service):
    opened: list[str] = []
    notices: list[tuple[str, str]] = []
    fake = SimpleNamespace(
        # wave-7 task 3: the media fields these handlers read/write live on
        # `screen._media_state` now, so a fake screen needs the nested object
        # (a flat `_library_media_*` attribute is no longer read by anything).
        _media_state=SimpleNamespace(),
        _review_set_service=lambda: service,
        _open_library_media_viewer=lambda media_id: opened.append(media_id),
        app_instance=SimpleNamespace(
            notify=lambda message, severity="information": notices.append(
                (message, severity)
            ),
            # TASK-34000.36 pre-PR (TASK-36942.4 census): Library reads the
            # app's typed ``media_db`` directly; the real app's is ``None``
            # until the Media DB opens, and so is this fake's.
            media_db=None,
        ),
    )
    fake._notify_review_set = MethodType(
        LibraryScreen._notify_review_set, fake
    )
    fake._REVIEW_SET_STORAGE_UNAVAILABLE = (
        LibraryScreen._REVIEW_SET_STORAGE_UNAVAILABLE
    )
    # task-31635 item 17: the create asks whether the Reader banner will
    # carry the same fact before it toasts it, so the fake carries the real
    # banner builder and the two state reads it needs.
    # (wave-7 merge) `_review_cursor_for_display` reads the session off
    # `_media_state` now -- the flat screen attribute was deleted by the
    # media cleanup PR.
    fake._media_state = SimpleNamespace(
        reader_session=SimpleNamespace(loaded_backing_id=None)
    )
    fake._review_set_live_ids = lambda ids: {int(i) for i in ids}
    fake._review_cursor_for_display = MethodType(
        LibraryScreen._review_cursor_for_display, fake
    )
    fake._active_review_set_banner = MethodType(
        LibraryScreen._active_review_set_banner, fake
    )
    fake._active_review_set_snapshot = lambda: _active_review_set_snapshot(fake)
    fake._opened = opened
    fake._notices = notices
    return fake


def test_create_and_open_review_set_creates_activates_and_lands(tmp_path):
    service = _service(tmp_path)
    fake = _entry_fake(service)

    LibraryScreen._create_and_open_review_set(
        fake, "Talks", "browse", [(10, "A"), (11, "B")]
    )

    review_set = service.get_active_review_set()
    assert review_set is not None
    assert [item.backing_media_id for item in review_set.items] == [10, 11]
    assert fake._opened == ["local:media:10"]  # landed on the first item


def test_create_and_open_review_set_empty_notifies_and_makes_no_set(tmp_path):
    service = _service(tmp_path)
    fake = _entry_fake(service)

    LibraryScreen._create_and_open_review_set(fake, "X", "browse", [])

    assert service.get_active_review_set() is None
    assert fake._opened == []
    assert fake._notices and fake._notices[0][1] == "warning"


def test_create_and_open_review_set_warns_on_truncation(tmp_path):
    service = _service(tmp_path)
    fake = _entry_fake(service)

    LibraryScreen._create_and_open_review_set(
        fake, "X", "browse", [(index, f"t{index}") for index in range(600)]
    )

    review_set = service.get_active_review_set()
    assert len(review_set.items) == 500
    assert any(severity == "warning" for _msg, severity in fake._notices)


def test_create_notifies_when_it_pauses_an_in_progress_active_set(tmp_path):
    """task-31238: creating a set silently deactivated the active one.

    A walk in progress just stopped being resumable-by-] with no
    acknowledgment. The create now names the paused set and its live
    progress, and points at the resume path.
    """
    service = _service(tmp_path)
    old = service.create_review_set(
        "Read later", origin="read_later", items=[(10, "A"), (11, "B")]
    )
    service.mark_item_done(old, 10, True)
    service.set_cursor(old, 1)
    fake = _entry_fake(service)
    fake._review_set_live_ids = lambda ids: {int(i) for i in ids}

    LibraryScreen._create_and_open_review_set(
        fake, "New", "browse", [(20, "C")]
    )

    assert any(
        "Paused" in message
        and "Read later" in message
        and "2 of 2 · 1 reviewed" in message
        for message, _severity in fake._notices
    )


def test_create_stays_quiet_when_no_active_set_was_displaced(tmp_path):
    """task-31238 AC#3: no pause notice when nothing was displaced."""
    fake = _entry_fake(_service(tmp_path))

    LibraryScreen._create_and_open_review_set(
        fake, "New", "browse", [(20, "C")]
    )

    assert not any("Paused" in message for message, _severity in fake._notices)


def test_create_stays_quiet_when_the_displaced_set_was_complete(tmp_path):
    """A finished set being displaced loses nothing — no pause notice."""
    service = _service(tmp_path)
    old = service.create_review_set("Done", origin="browse", items=[(10, "A")])
    service.mark_item_done(old, 10, True)
    service.refresh_completion(old, lambda _id: True)
    fake = _entry_fake(service)
    fake._review_set_live_ids = lambda ids: {int(i) for i in ids}

    LibraryScreen._create_and_open_review_set(
        fake, "New", "browse", [(20, "C")]
    )

    assert not any("Paused" in message for message, _severity in fake._notices)


def test_create_from_selection_exits_select_mode_before_landing(
    tmp_path, monkeypatch
):
    """task-31233: the Select-path create leaves select mode, then lands.

    Critique #3 P1: "Review selected" toasted "Reviewing 2 items." but left
    the user in select mode with a blank reader — the viewer open at the end
    of _create_and_open_review_set never surfaced because select mode was
    still armed (it is cleared only by Done/bulk-delete). The exit must come
    BEFORE the open, sync the CANVAS (the viewer open syncs only the viewer
    in place — live-verified stale select toolbar without it), and not
    announce a discard — the selection was consumed, not thrown away.
    """
    import tldw_chatbook.UI.Screens.library_screen as screen_module

    service = _service(tmp_path)
    fake = _entry_fake(service)
    fake._media_state.select_mode = True
    events: list[object] = []
    fake._exit_library_media_select_mode = (
        lambda *, announce_discard: events.append(("exit", announce_discard))
    )
    monkeypatch.setattr(
        screen_module,
        "_sync_library_canvas",
        lambda _screen, kind, **_kw: events.append(("canvas_sync", kind)),
    )
    fake._open_library_media_viewer = lambda media_id: events.append(
        ("open", media_id)
    )

    LibraryScreen._create_and_open_review_set(
        fake, "2 selected items", "selection", [(10, "A"), (11, "B")]
    )

    assert events == [
        ("exit", False),
        ("canvas_sync", "media"),
        ("open", "local:media:10"),
    ]


def _worker_fake(service, *, search_media, scope=None):
    """Fake screen for the entry-point workers, wiring the real methods."""
    fake = _entry_fake(service)
    fake._library_media_browse_controller = SimpleNamespace(applied_scope=scope)
    fake.app_instance.media_reading_scope_service = SimpleNamespace(
        search_media=search_media
    )

    async def run_call(call, *args, isolate_in_worker=False, **kwargs):
        return await call(*args, **kwargs)

    fake._run_library_service_call = run_call
    for name in (
        "_collect_review_pairs_from_scope",
        "_order_selected_review_pairs",
        "_create_and_open_review_set",
        "_review_these_worker",
        "_review_selected_worker",
    ):
        setattr(fake, name, MethodType(getattr(LibraryScreen, name), fake))
    fake._review_these_name = LibraryScreen._review_these_name
    return fake


@pytest.mark.asyncio
async def test_review_these_worker_pages_the_whole_result_and_lands(tmp_path):
    service = _service(tmp_path)
    pages = {
        0: [
            {"backing_media_id": 10, "title": "A"},
            {"backing_media_id": 11, "title": "B"},
        ],
        2: [{"backing_media_id": 12, "title": "C"}],
    }

    async def search_media(*, offset=0, **_kwargs):
        return {"items": pages.get(offset, []), "total": 3}

    scope = SimpleNamespace(
        query="", media_type=None, sort_by="last_modified_desc", page_size=2
    )
    fake = _worker_fake(service, search_media=search_media, scope=scope)

    await fake._review_these_worker()

    review_set = service.get_active_review_set()
    assert [item.backing_media_id for item in review_set.items] == [10, 11, 12]
    assert review_set.origin == "browse"
    assert fake._opened == ["local:media:10"]


@pytest.mark.asyncio
async def test_review_selected_worker_orders_via_the_id_allowlist(tmp_path):
    service = _service(tmp_path)
    seen_kwargs = {}

    async def search_media(**kwargs):
        seen_kwargs.update(kwargs)
        # the service returns the allowlist in browse order (newest first).
        return {
            "items": [
                {"backing_media_id": 30, "title": "Z"},
                {"backing_media_id": 20, "title": "Y"},
            ],
            "total": 2,
        }

    fake = _worker_fake(service, search_media=search_media, scope=None)

    await fake._review_selected_worker((20, 30))

    review_set = service.get_active_review_set()
    assert [item.backing_media_id for item in review_set.items] == [20, 30]  # TASK-34000.32 (ADR-067 amendment, ruling R4): selection order
    assert review_set.origin == "selection"
    assert seen_kwargs["id_allowlist"] == [20, 30]  # bounded allowlist passed


@pytest.mark.asyncio
async def test_review_these_worker_notifies_on_failure(tmp_path):
    service = _service(tmp_path)

    async def search_media(**_kwargs):
        raise RuntimeError("db exploded")

    scope = SimpleNamespace(
        query="", media_type=None, sort_by="last_modified_desc", page_size=2
    )
    fake = _worker_fake(service, search_media=search_media, scope=scope)

    await fake._review_these_worker()  # must not raise

    assert service.get_active_review_set() is None
    assert any(severity == "error" for _msg, severity in fake._notices)


def _picker_fake(service, *, decision, live_ids=None):
    """Fake screen for the set-picker worker (task-28243).

    ``decision`` is what the (stubbed) modal resolves to; the real service,
    row collector, and activation run against the tmp DB.
    """
    fake = _entry_fake(service)
    fake._review_set_live_ids = (
        (lambda ids: {int(i) for i in ids})
        if live_ids is None
        else (lambda ids: set(live_ids))
    )
    # TASK-34000.36 final review (I1): the Read later door opens only while
    # the user is still where it started -- the same navigation, the Media
    # row, the same Reader item and no unsaved form. Here nothing moves.
    fake._library_navigation_context_generation = 0
    fake._library_selected_row_id = "browse-media"
    fake._media_state.reader_session.selected_id = None
    fake._library_media_editor_dirty = lambda: ""
    # The Read later door (``library_read_later_door``) arms the landing
    # focus on the opened item (TASK-38981); here it is recorded.
    landings: list[tuple[str, str]] = []
    fake._arm_stage_pick_landing = lambda destination, item_id: landings.append(
        (destination, str(item_id))
    )
    fake._landings = landings

    async def run_call(call, *args, isolate_in_worker=False, **kwargs):
        result = call(*args, **kwargs)
        return await result if hasattr(result, "__await__") else result

    fake._run_library_service_call = run_call
    pushed: list = []
    pushed_kwargs: list[dict] = []

    async def push(rows, **kwargs):
        pushed.append(rows)
        pushed_kwargs.append(kwargs)
        return decision

    fake._push_review_set_picker = push
    fake._pushed = pushed
    fake._pushed_kwargs = pushed_kwargs

    # TASK-34000.36 L-34: the picker's read-later count is the media
    # controller's real counter, reached at call time so the old nodes still
    # run on code that never asks for it.
    async def read_later_count():
        return await LibraryMediaController._library_read_later_count(fake)

    fake._media_controller = SimpleNamespace(_library_read_later_count=read_later_count)
    syncs: list[bool] = []
    fake._sync_library_media_viewer_or_recompose = lambda: syncs.append(True)
    fake._syncs = syncs
    for name in (
        "_review_set_picker_worker",
        "_collect_review_set_picker_rows",
        "_activate_review_set",
    ):
        setattr(fake, name, MethodType(getattr(LibraryScreen, name), fake))
    return fake


@pytest.mark.asyncio
async def test_picker_worker_lists_rows_and_opens_the_chosen_set(tmp_path):
    service = _service(tmp_path)
    first = service.create_review_set("First", origin="browse", items=[(10, "A")])
    second = service.create_review_set(
        "Second", origin="browse", items=[(20, "B"), (21, "C")]
    )
    fake = _picker_fake(service, decision=("open", first))

    await fake._review_set_picker_worker()

    rows = fake._pushed[0]
    assert {row[0] for row in rows} == {first, second}
    by_id = {row[0]: row for row in rows}
    assert by_id[second][3] is True  # newest set was the active one
    # task-31238: the detail label carries the created date after progress.
    assert by_id[first][2] == "1 of 1 · 0 reviewed · 2026-09-02 00:00"
    active = service.get_active_review_set()
    assert active is not None and active.set_id == first  # switched (one-active)
    assert fake._opened == ["local:media:10"]  # landed at its cursor


@pytest.mark.asyncio
async def test_picker_worker_open_reopens_a_completed_set(tmp_path):
    service = _service(tmp_path)
    done_set = service.create_review_set("Done", origin="browse", items=[(10, "A")])
    service.mark_item_done(done_set, 10, True)
    service.refresh_completion(done_set, lambda _id: True)
    service.create_review_set("Other", origin="browse", items=[(20, "B")])
    fake = _picker_fake(service, decision=("open", done_set))

    await fake._review_set_picker_worker()

    reopened = service.get_review_set(done_set)
    assert reopened.completed_at is None  # AC#2: reopened
    assert reopened.active is True
    assert fake._opened == ["local:media:10"]


@pytest.mark.asyncio
async def test_picker_worker_open_persists_a_resolved_tombstoned_cursor(tmp_path):
    # Qodo #2337: the cursor sat on a tombstone; opening resolves to the next
    # live item AND persists that position, so a later restore of the deleted
    # item cannot yank a subsequent resume back to the stale cursor.
    service = _service(tmp_path)
    set_id = service.create_review_set(
        "X", origin="browse", items=[(10, "A"), (11, "B")]
    )
    service.create_review_set("Other", origin="browse", items=[(20, "C")])
    fake = _picker_fake(service, decision=("open", set_id), live_ids={11, 20})

    await fake._review_set_picker_worker()

    assert fake._opened == ["local:media:11"]
    assert service.get_review_set(set_id).cursor == 1  # persisted resolve


@pytest.mark.asyncio
async def test_picker_worker_dismiss_soft_deletes_and_arms_the_undo_receipt(
    tmp_path, monkeypatch
):
    import tldw_chatbook.UI.Screens.library_screen as screen_module

    service = _service(tmp_path)
    set_id = service.create_review_set("X", origin="browse", items=[(10, "A")])
    fake = _picker_fake(service, decision=("dismiss", set_id))
    canvas_syncs: list[str] = []
    monkeypatch.setattr(
        screen_module,
        "_sync_library_canvas",
        lambda _screen, kind, **_kw: canvas_syncs.append(kind),
    )

    await fake._review_set_picker_worker()

    assert service.list_review_sets() == ()
    assert fake._opened == []
    # task-31236: the confirmation is the undo receipt, not a toast -- a
    # one-click dismissal of a mid-walk set must be recoverable in place.
    # (set_id, name, was_active) so Undo can restore the activation too.
    assert fake._media_state.review_dismiss_receipt == (set_id, "X", True)
    # Dismissing the ACTIVE set must refresh the Reader chrome -- the footer
    # kept advertising "] next in set · 1 of 3" after a live dismissal
    # (live-verified 2026-09-02). The CANVAS sync is separate and required:
    # the viewer seam updates only the viewer in place, so the receipt row
    # never mounted without it (live-verified 2026-09-04).
    assert fake._syncs == [True]
    assert canvas_syncs == ["media"]


@pytest.mark.asyncio
async def test_dismiss_undo_worker_restores_the_set(tmp_path, monkeypatch):
    """task-31236 AC#2: Undo brings the set back — marks, cursor, active."""
    import tldw_chatbook.UI.Screens.library_screen as screen_module

    monkeypatch.setattr(
        screen_module, "_sync_library_canvas", lambda *_a, **_kw: None
    )
    service = _service(tmp_path)
    set_id = service.create_review_set(
        "X", origin="browse", items=[(10, "A"), (11, "B")]
    )
    service.mark_item_done(set_id, 10, True)
    service.set_cursor(set_id, 1)
    fake = _picker_fake(service, decision=("dismiss", set_id))
    await fake._review_set_picker_worker()
    assert service.list_review_sets() == ()

    fake._review_dismiss_undo_worker = MethodType(
        LibraryScreen._review_dismiss_undo_worker, fake
    )
    await fake._review_dismiss_undo_worker(
        fake._media_state.review_dismiss_receipt
    )

    restored = service.get_active_review_set()
    assert restored is not None and restored.set_id == set_id
    assert restored.cursor == 1
    assert [item.done for item in restored.items] == [True, False]
    assert fake._media_state.review_dismiss_receipt is None
    assert fake._syncs == [True, True]  # chrome refreshed after the restore


def test_dismiss_undo_and_receipt_close_cannot_race(tmp_path):
    """Qodo on #2366: one in-flight undo owns the receipt until it settles.

    Without the guard, Dismiss could clear the receipt while the undo's DB
    call was pending (the worker then restored a set whose receipt was
    already gone), and a second Undo press would CANCEL the first through
    the exclusive worker group.
    """
    scheduled: list = []
    fake = SimpleNamespace(
        _media_state=SimpleNamespace(
            review_dismiss_receipt=("set-1", "X", True),
        ),
        _review_dismiss_undo_in_flight=False,
        run_worker=lambda coro, **_kw: (scheduled.append(coro), coro.close()),
        _review_dismiss_undo_worker=lambda receipt: (None for _ in ()),
    )
    event = SimpleNamespace(stop=lambda: None)

    LibraryMediaController.handle_library_media_review_dismiss_undo(fake, event)
    assert fake._review_dismiss_undo_in_flight is True

    # A second Undo press while in flight schedules nothing (it would
    # cancel the first via the exclusive group).
    LibraryMediaController.handle_library_media_review_dismiss_undo(fake, event)
    assert len(scheduled) == 1

    # Receipt-close while in flight is refused: the receipt still stands.
    LibraryMediaController.handle_library_media_review_dismiss_receipt_close(
        fake, event
    )
    assert fake._media_state.review_dismiss_receipt == ("set-1", "X", True)


@pytest.mark.asyncio
async def test_dismiss_undo_worker_clears_the_in_flight_flag(
    tmp_path, monkeypatch
):
    """The flag drops on success AND on failure (finally)."""
    import tldw_chatbook.UI.Screens.library_screen as screen_module

    monkeypatch.setattr(
        screen_module, "_sync_library_canvas", lambda *_a, **_kw: None
    )
    service = _service(tmp_path)
    set_id = service.create_review_set("X", origin="browse", items=[(10, "A")])
    fake = _picker_fake(service, decision=None)
    fake._review_dismiss_undo_in_flight = True
    fake._review_dismiss_undo_worker = MethodType(
        LibraryScreen._review_dismiss_undo_worker, fake
    )
    fake._media_state.review_dismiss_receipt = (set_id, "X", True)

    await fake._review_dismiss_undo_worker((set_id, "X", True))
    assert fake._review_dismiss_undo_in_flight is False

    fake._review_dismiss_undo_in_flight = True

    def boom(*_args, **_kwargs):
        raise RuntimeError("db gone")

    fake._review_set_service = boom
    await fake._review_dismiss_undo_worker((set_id, "X", True))  # no raise
    assert fake._review_dismiss_undo_in_flight is False


@pytest.mark.asyncio
async def test_dismiss_undo_worker_failure_notifies(tmp_path):
    service = _service(tmp_path)
    fake = _picker_fake(service, decision=None)
    fake._review_dismiss_undo_worker = MethodType(
        LibraryScreen._review_dismiss_undo_worker, fake
    )

    def boom(*_args, **_kwargs):
        raise RuntimeError("db gone")

    fake._review_set_service = boom

    await fake._review_dismiss_undo_worker(("set-1", "X", True))  # no raise

    assert any(severity == "error" for _msg, severity in fake._notices)


@pytest.mark.asyncio
async def test_picker_worker_cancel_changes_nothing(tmp_path):
    service = _service(tmp_path)
    set_id = service.create_review_set("X", origin="browse", items=[(10, "A")])
    fake = _picker_fake(service, decision=None)

    await fake._review_set_picker_worker()

    active = service.get_active_review_set()
    assert active is not None and active.set_id == set_id
    assert fake._opened == [] and fake._notices == []


@pytest.mark.asyncio
async def test_picker_worker_open_all_tombstoned_notifies_without_activating(
    tmp_path,
):
    service = _service(tmp_path)
    gone = service.create_review_set("Gone", origin="browse", items=[(10, "A")])
    keep = service.create_review_set("Keep", origin="browse", items=[(20, "B")])
    fake = _picker_fake(service, decision=("open", gone), live_ids={20})

    await fake._review_set_picker_worker()

    active = service.get_active_review_set()
    assert active is not None and active.set_id == keep  # unchanged
    assert fake._opened == []
    assert any(severity == "warning" for _msg, severity in fake._notices)


@pytest.mark.asyncio
async def test_picker_worker_read_later_builds_a_set_in_saved_order(tmp_path):
    """The read-later decision pins the queue in saved order (task-28244).

    Ids come from ``list_read_it_later_media_ids`` (saved_at DESC); titles
    come from the bounded allowlist query, whose browse-sort order is then
    discarded in favor of the saved order.

    TASK-34000.36 review r1 M5: with no Read later set yet there is nothing
    to resume, so the titles are looked up once, for the build. RED before
    that fix: the resume looked the same titles up first -- two searches.
    """
    service = _service(tmp_path)
    fake = _picker_fake(service, decision=("read_later", ""))
    fake.app_instance.media_db = SimpleNamespace(
        list_read_it_later_media_ids=lambda **_kwargs: [30, 10, 20]
    )

    searches: list[list[int]] = []

    async def search_media(**kwargs):
        assert kwargs["id_allowlist"] == [30, 10, 20]
        searches.append(list(kwargs["id_allowlist"]))
        return {
            "items": [  # browse order differs from saved order on purpose
                {"backing_media_id": 10, "title": "A"},
                {"backing_media_id": 20, "title": "B"},
                {"backing_media_id": 30, "title": "C"},
            ],
            "total": 3,
        }

    fake.app_instance.media_reading_scope_service = SimpleNamespace(
        search_media=search_media
    )
    fake._library_media_browse_controller = SimpleNamespace(applied_scope=None)
    for name in (
        "_order_selected_review_pairs",
        "_review_read_later_pairs",
        "_create_and_open_review_set",
    ):
        setattr(fake, name, MethodType(getattr(LibraryScreen, name), fake))

    await fake._review_set_picker_worker()

    review_set = service.get_active_review_set()
    assert review_set is not None
    assert review_set.origin == "read_later"
    assert [item.backing_media_id for item in review_set.items] == [30, 10, 20]
    assert fake._opened == ["local:media:30"]
    assert fake._landings == [("media", "local:media:30")]
    assert searches == [[30, 10, 20]]


@pytest.mark.asyncio
async def test_picker_worker_read_later_empty_notifies_without_a_set(tmp_path):
    """An empty read-later queue notices instead of creating an empty set."""
    service = _service(tmp_path)
    fake = _picker_fake(service, decision=("read_later", ""))
    fake.app_instance.media_db = SimpleNamespace(
        list_read_it_later_media_ids=lambda **_kwargs: []
    )
    for name in (
        "_order_selected_review_pairs",
        "_review_read_later_pairs",
        "_create_and_open_review_set",
    ):
        setattr(fake, name, MethodType(getattr(LibraryScreen, name), fake))

    await fake._review_set_picker_worker()

    assert service.get_active_review_set() is None
    assert fake._opened == []
    assert any(severity == "warning" for _msg, severity in fake._notices)


def test_list_read_it_later_media_ids_honors_the_limit(tmp_path):
    """The real DB lister bounds its query when a limit is passed (Qodo #2340)."""
    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase

    media_db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="t")
    ids = []
    for index in range(3):
        media_id, _uuid, _msg = media_db.add_media_with_keywords(
            title=f"Item {index}", media_type="document", content=f"c{index}"
        )
        ids.append(media_id)
        media_db.save_media_to_read_it_later(media_id)

    bounded = media_db.list_read_it_later_media_ids(limit=2)
    # Same-second saves tie-break by media_id DESC: the two newest rows.
    assert bounded == [ids[2], ids[1]]
    assert media_db.list_read_it_later_media_ids() == [ids[2], ids[1], ids[0]]


@pytest.mark.asyncio
async def test_read_later_pairs_run_against_the_real_media_db(tmp_path):
    """The worker seam reads a REAL Media DB's read-later order end to end.

    Qodo #2340: only the (remote-shaped) search service is stubbed -- the
    lister runs the real query with the worker's real kwargs, so a bad limit
    kwarg or a broken ordering would fail here, not just against a fake.
    """
    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase

    media_db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="t")
    ids = []
    for index in range(3):
        media_id, _uuid, _msg = media_db.add_media_with_keywords(
            title=f"Doc {index}", media_type="document", content=f"c{index}"
        )
        ids.append(media_id)
    media_db.save_media_to_read_it_later(ids[0])
    media_db.save_media_to_read_it_later(ids[2])

    service = _service(tmp_path)
    fake = _picker_fake(service, decision=("read_later", ""))
    fake.app_instance.media_db = media_db

    async def search_media(**kwargs):
        titles = {ids[0]: "Doc 0", ids[2]: "Doc 2"}
        return {
            "items": [
                {"backing_media_id": bid, "title": titles[bid]}
                for bid in sorted(kwargs["id_allowlist"])  # browse order differs
            ],
            "total": len(kwargs["id_allowlist"]),
        }

    fake.app_instance.media_reading_scope_service = SimpleNamespace(
        search_media=search_media
    )
    fake._library_media_browse_controller = SimpleNamespace(applied_scope=None)
    for name in (
        "_order_selected_review_pairs",
        "_review_read_later_pairs",
        "_create_and_open_review_set",
    ):
        setattr(fake, name, MethodType(getattr(LibraryScreen, name), fake))

    await fake._review_set_picker_worker()

    review_set = service.get_active_review_set()
    # saved_at DESC with same-second tie-break by media_id DESC -> [ids2, ids0]
    assert [item.backing_media_id for item in review_set.items] == [
        ids[2],
        ids[0],
    ]
    assert fake._opened == [f"local:media:{ids[2]}"]


@pytest.mark.asyncio
async def test_picker_press_with_unavailable_storage_notifies(tmp_path):
    """Pressing Sets with no storage must say so, never silently no-op.

    task-30042 (critique P1 + user ruling: silent failure is never
    acceptable): a dead button is indistinguishable from the feature not
    existing.
    """
    fake = _picker_fake(_service(tmp_path), decision=None)
    fake._review_set_service = lambda: None

    await fake._review_set_picker_worker()

    assert any(
        "storage" in message.lower() and severity == "error"
        for message, severity in fake._notices
    )


def test_create_with_unavailable_storage_notifies(tmp_path):
    """A build that resolved items but has no storage must not vanish."""
    fake = _entry_fake(_service(tmp_path))
    fake._review_set_service = lambda: None

    LibraryScreen._create_and_open_review_set(
        fake, "Talks", "browse", [(10, "A")]
    )

    assert fake._opened == []
    assert any(
        "storage" in message.lower() and severity == "error"
        for message, severity in fake._notices
    )


@pytest.mark.asyncio
async def test_auto_resume_failure_notifies(tmp_path):
    """Auto-resume exceptions surface an error instead of the old silence."""
    service = _service(tmp_path)
    service.create_review_set("X", origin="browse", items=[(10, "A")])
    fake = _auto_resume_fake(service)

    def boom():
        raise RuntimeError("db gone")

    fake._resolve_active_review_set_landing = boom

    await fake._auto_resume_review_set_worker()  # must not raise

    assert any(severity == "error" for _msg, severity in fake._notices)


@pytest.mark.asyncio
async def test_auto_resume_with_unavailable_storage_warns_once(tmp_path):
    """Missing storage on media entry warns once per session, not per visit."""
    fake = _auto_resume_fake(_service(tmp_path))
    fake._review_set_service = lambda: None

    await fake._auto_resume_review_set_worker()
    await fake._auto_resume_review_set_worker()

    warnings = [
        message
        for message, severity in fake._notices
        if severity == "warning" and "storage" in message.lower()
    ]
    assert len(warnings) == 1


@pytest.mark.asyncio
async def test_picker_worker_failure_notifies(tmp_path):
    service = _service(tmp_path)
    fake = _picker_fake(service, decision=None)

    def boom(*_args, **_kwargs):
        raise RuntimeError("db exploded")

    fake._collect_review_set_picker_rows = boom

    await fake._review_set_picker_worker()  # must not raise

    assert any(severity == "error" for _msg, severity in fake._notices)


def _auto_resume_fake(service, *, live_ids=None):
    """Fake screen for the auto-resume worker (task-28245)."""
    fake = _entry_fake(service)
    fake._review_set_live_ids = (
        (lambda ids: {int(i) for i in ids})
        if live_ids is None
        else (lambda ids: set(live_ids))
    )

    async def run_call(call, *args, isolate_in_worker=False, **kwargs):
        result = call(*args, **kwargs)
        return await result if hasattr(result, "__await__") else result

    fake._run_library_service_call = run_call
    fake._library_selected_row_id = "browse-media"
    fake._media_state.view = "list"
    fake.is_current = True
    # TASK-34000.22 fix round 2 (R2-1): the ambient resume is gated on the
    # Media authoring forms' dirty predicate; "" = no form holds text.
    fake._library_media_editor_dirty = lambda: ""
    for name in (
        "_auto_resume_review_set_worker",
        "_resolve_active_review_set_landing",
    ):
        setattr(fake, name, MethodType(getattr(LibraryScreen, name), fake))
    return fake


@pytest.mark.asyncio
async def test_auto_resume_opens_the_cursor_item_on_every_entry(tmp_path):
    # task-31234 (SUPERSEDES task-28245's once-per-set AC — user ruling at
    # the critique #3 close): EVERY entry to the media area with an active
    # set lands on its cursor item. The once-per-set gate re-armed the
    # banner over whatever document was showing on re-entry — the frame
    # restored, the item not, and the first ] became a silent sync.
    service = _service(tmp_path)
    set_id = service.create_review_set(
        "X", origin="browse", items=[(10, "A"), (11, "B")]
    )
    service.set_cursor(set_id, 1)
    fake = _auto_resume_fake(service)

    await fake._auto_resume_review_set_worker()
    assert fake._opened == ["local:media:11"]

    await fake._auto_resume_review_set_worker()
    assert fake._opened == ["local:media:11", "local:media:11"]  # every entry


def test_auto_resume_runs_in_its_own_worker_group():
    """Auto-resume must not share the exclusive creation group (Qodo #2342).

    ``library_review_set`` is the exclusive group the entry-point build
    workers run in; if auto-resume joined it, clicking the Media rail while
    "Review these" was still paging would CANCEL the set creation.
    """

    async def noop():
        return None

    recorded: dict = {}

    def run_worker(coro, **kwargs):
        recorded.update(kwargs)
        coro.close()

    fake = SimpleNamespace(
        run_worker=run_worker, _auto_resume_review_set_worker=noop
    )
    LibraryScreen._maybe_auto_resume_review_set(fake)

    assert recorded["group"] != "library_review_set"
    assert recorded["exclusive"] is True  # still debounces its own re-entries


@pytest.mark.asyncio
async def test_auto_resume_persists_a_resolved_tombstoned_cursor(tmp_path):
    # Qodo on #2366 (the Qodo #2337 pattern, third path): the landing
    # resolver opened the item resolved from a tombstoned cursor without
    # persisting that position — a later restore of the deleted media could
    # yank a subsequent entry backward to the stale cursor.
    service = _service(tmp_path)
    set_id = service.create_review_set(
        "X", origin="browse", items=[(10, "A"), (11, "B")]
    )
    fake = _auto_resume_fake(service, live_ids={11})

    await fake._auto_resume_review_set_worker()

    assert fake._opened == ["local:media:11"]
    assert service.get_review_set(set_id).cursor == 1  # persisted resolve


@pytest.mark.asyncio
async def test_auto_resume_is_a_no_op_without_an_active_set(tmp_path):
    fake = _auto_resume_fake(_service(tmp_path))
    await fake._auto_resume_review_set_worker()
    assert fake._opened == [] and fake._notices == []


@pytest.mark.asyncio
async def test_auto_resume_aborts_when_the_user_moved_away(tmp_path):
    # task-28245 AC#3: if the initial-tab switch (or the user) yanked the
    # screen off the media list before the resolve finished, do not open.
    service = _service(tmp_path)
    service.create_review_set("X", origin="browse", items=[(10, "A")])
    fake = _auto_resume_fake(service)
    fake._media_state.view = "viewer"

    await fake._auto_resume_review_set_worker()
    assert fake._opened == []


@pytest.mark.asyncio
async def test_auto_resume_skips_an_all_tombstoned_set_quietly(tmp_path):
    service = _service(tmp_path)
    service.create_review_set("X", origin="browse", items=[(10, "A")])
    fake = _auto_resume_fake(service, live_ids=set())

    await fake._auto_resume_review_set_worker()
    assert fake._opened == [] and fake._notices == []  # convenience, no nag


def test_review_these_name_from_scope():
    assert (
        LibraryScreen._review_these_name(
            SimpleNamespace(query="cats", media_type=None)
        )
        == 'Search: "cats"'
    )
    assert (
        LibraryScreen._review_these_name(
            SimpleNamespace(query="", media_type="video")
        )
        == "video items"
    )
    assert (
        LibraryScreen._review_these_name(
            SimpleNamespace(query="", media_type=None)
        )
        == "All media"
    )


def test_review_set_active_reflects_the_service(tmp_path):
    service = _service(tmp_path)
    fake = _walker_fake(service)
    assert LibraryScreen._review_set_active(fake) is False
    service.create_review_set("X", origin="browse", items=[(1, "a")])
    assert LibraryScreen._review_set_active(fake) is True


def test_cancel_pending_resume_targets_the_resume_worker_group():
    """task-31273: explicit opens cancel an in-flight auto-resume so the
    landing worker cannot yank the Reader away from what the user chose."""
    calls = []
    fake = SimpleNamespace(
        workers=SimpleNamespace(cancel_group=lambda owner, group: calls.append(group))
    )
    LibraryScreen._cancel_pending_review_set_resume(fake)
    assert calls == ["library_review_set_resume"]


def test_row_press_and_open_by_id_cancel_a_pending_resume():
    """The two explicit-open seams both route through the cancel helper --
    pinned at the source level because the handlers need a live screen."""
    import inspect

    row_src = inspect.getsource(LibraryMediaController.handle_library_media_row)
    open_src = inspect.getsource(LibraryScreen._open_library_item_by_id)
    assert "_cancel_pending_review_set_resume()" in row_src
    assert "_cancel_pending_review_set_resume()" in open_src


def test_review_footer_names_the_completion_gesture_on_the_last_item():
    """task-31271 seam (c): on the last item ] FINISHES the set (B cap_50).

    The final forward press marks the item done in place rather than
    walking anywhere (``plan_walk``'s completion gesture), so
    "] next in set" promised a next item that does not exist.
    """
    at_last = LibraryScreen._review_footer_entries(
        "6 of 6 · 5 reviewed", at_last=True
    )
    assert at_last[0] == ("]", "finish review")
    assert ("[", "prev in set") in at_last
    assert ("", "6 of 6 · 5 reviewed") in at_last

    # task-31635 item 9: the mid-set label now admits to the auto-mark.
    mid_set = LibraryScreen._review_footer_entries("2 of 6 · 1 reviewed")
    assert mid_set[0] == ("]", "next (marks reviewed)")

    # A complete set keeps task-31225's shape (no ]/[ at all).
    complete = LibraryScreen._review_footer_entries("All 6 reviewed", at_last=True)
    assert [key for key, _label in complete] == ["m", "R", ""]


def test_review_footer_at_last_follows_the_loaded_item_not_the_cursor(tmp_path):
    """Qodo on #2386: ] only RESUMES the set while an off-set item is loaded.

    The cursor sitting on the last item is necessary but not sufficient --
    the walk measures from the DISPLAYED item (Qodo #2333), so the chip
    that names it has to as well.
    """
    import inspect

    service = _service(tmp_path)
    set_id = service.create_review_set(
        "X", origin="browse", items=[(10, "A"), (11, "B"), (12, "C")]
    )
    service.set_cursor(set_id, 2)  # cursor ON the last item

    off_set = _walker_fake(service, loaded=99)
    assert LibraryScreen._active_review_loaded_at_last(off_set) is False
    assert LibraryScreen._review_footer_entries("3 of 3 · 0 reviewed")[0] == (
        "]",
        "next (marks reviewed)",
    )

    mid_set = _walker_fake(service, loaded=11)
    assert LibraryScreen._active_review_loaded_at_last(mid_set) is False

    on_last = _walker_fake(service, loaded=12)
    assert LibraryScreen._active_review_loaded_at_last(on_last) is True
    assert LibraryScreen._review_footer_entries(
        "3 of 3 · 0 reviewed", at_last=True
    )[0] == ("]", "finish review")

    # A tombstoned tail moves "last" back to the newest LIVE item.
    live_only = _walker_fake(service, live_ids={10, 11}, loaded=11)
    assert LibraryScreen._active_review_loaded_at_last(live_only) is True

    # ...and the footer genuinely composes the two (source-level pin, the
    # idiom this file already uses for screen-only seams).
    footer_src = inspect.getsource(
        LibraryScreen._library_route_shortcuts_for_current_state
    )
    assert "_active_review_loaded_at_last()" in footer_src


def test_active_review_progress_exposes_the_live_index_and_total(tmp_path):
    """The footer's ``at_last`` comes from live index/total, not the string."""
    service = _service(tmp_path)
    set_id = service.create_review_set(
        "X", origin="browse", items=[(10, "A"), (11, "B"), (12, "C")]
    )
    service.set_cursor(set_id, 2)  # third (0-based) item = the last one
    fake = _walker_fake(service)

    progress = LibraryScreen._active_review_progress(fake)

    assert (progress.index, progress.total) == (3, 3)
    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    empty = _walker_fake(_service(empty_root))
    assert LibraryScreen._active_review_progress(empty) is None


# ---------------------------------------------------------------------------
# task-28009: browse rows carry the active set's reviewed marks
# ---------------------------------------------------------------------------


def _row(backing_id: int) -> dict:
    """One browse row as the Media projection hands it over (reviewed=None)."""
    return summary_row(id=backing_id)


def test_browse_rows_carry_the_active_sets_reviewed_marks(tmp_path):
    """In-set rows carry True/False; rows outside the set stay ``None``."""
    service = _service(tmp_path)
    set_id = service.create_review_set(
        "X", origin="browse", items=[(10, "A"), (11, "B")]
    )
    service.mark_item_done(set_id, backing_media_id=10, done=True)
    fake = _walker_fake(service)

    rows = LibraryMediaController._decorate_library_media_reviewed(
        fake, (_row(10), _row(11), _row(12))
    )

    assert [row["reviewed"] for row in rows] == [True, False, None]


def test_browse_rows_carry_no_marks_without_an_active_set(tmp_path):
    """No active set means no state slot on any row."""
    service = _service(tmp_path)
    service.create_review_set("X", origin="browse", items=[(10, "A")])
    service.deactivate_active()
    fake = _walker_fake(service)

    rows = LibraryMediaController._decorate_library_media_reviewed(fake, (_row(10),))

    assert [row["reviewed"] for row in rows] == [None]


def test_marking_the_loaded_item_done_flips_its_browse_row(tmp_path):
    """The `m` gesture's seam re-decorates: the row flips False -> True."""
    service = _service(tmp_path)
    service.create_review_set("X", origin="browse", items=[(10, "A"), (11, "B")])
    fake = _walker_fake(service, loaded=10)

    before = LibraryMediaController._decorate_library_media_reviewed(fake, (_row(10),))
    assert before[0]["reviewed"] is False

    fake._toggle_reviewed_unguarded(service)

    after = LibraryMediaController._decorate_library_media_reviewed(fake, (_row(10),))
    assert after[0]["reviewed"] is True


def test_decoration_fails_open_on_a_storage_error(tmp_path):
    """A collections-DB failure leaves the rows undecorated, never raises."""

    class _Boom:
        def get_active_review_set(self):
            raise RuntimeError("db gone")

    fake = _walker_fake(_service(tmp_path))
    fake._review_set_service = lambda: _Boom()

    rows = LibraryMediaController._decorate_library_media_reviewed(fake, (_row(10),))

    assert [row["reviewed"] for row in rows] == [None]


@pytest.mark.asyncio
async def test_review_set_enumeration_never_asks_for_the_keyword_reason_probe(
    tmp_path,
):
    """Qodo on #2475 (item 20): the enumeration pages, it does not decorate.

    Both entry-point workers page the same library-summary scope the browse
    list does, and both throw ``match_reasons`` away. The probe is one extra
    SELECT per page, so neither may ask for it -- the browse controller's own
    page fetch is the single opt-in caller (pinned in
    Tests/UI/test_library_media_browse_controller.py).
    """
    service = _service(tmp_path)
    calls: list[dict] = []

    async def search_media(**kwargs):
        calls.append(kwargs)
        offset = kwargs.get("offset", 0)
        return {
            "items": [{"backing_media_id": 10 + offset, "title": "A"}],
            "total": 1,
        }

    scope = SimpleNamespace(
        query="needle", media_type=None, sort_by="last_modified_desc", page_size=2
    )
    fake = _worker_fake(service, search_media=search_media, scope=scope)
    await fake._review_these_worker()
    await fake._review_selected_worker((10,))

    assert calls, "the enumeration never called search_media"
    assert all(call.get("library_summary") is True for call in calls), calls
    assert all("match_reasons" not in call for call in calls), calls


def test_create_drops_the_reviewing_toast_the_banner_already_carries(tmp_path):
    """Item 17 (ruling): no toast while the banner says the same thing.

    At 100x30 the "Reviewing N items." toast landed over the Reader's own
    border, and the Reader it covered was already painting
    "Reviewing: <name> — 1 of N · 0 reviewed" -- strictly more than the
    toast said. So the toast is dropped whenever that banner will paint,
    and kept as the fallback when it will not.
    """
    fake = _entry_fake(_service(tmp_path))

    LibraryScreen._create_and_open_review_set(
        fake, "Talks", "browse", [(10, "A"), (11, "B")]
    )

    assert fake._opened == ["local:media:10"]
    assert not [
        message for message, _severity in fake._notices if "Reviewing" in message
    ], fake._notices


def test_create_still_announces_when_no_banner_can_carry_it(tmp_path):
    """The fallback: a Reader with no banner still gets told."""
    fake = _entry_fake(_service(tmp_path))
    fake._active_review_set_banner = lambda: None

    LibraryScreen._create_and_open_review_set(
        fake, "Talks", "browse", [(10, "A"), (11, "B")]
    )

    assert ("Reviewing 2 items.", "information") in fake._notices


def test_create_keeps_the_cap_warning_the_banner_cannot_carry(tmp_path):
    """Truncation is not in the banner, so it stays a notice."""
    from tldw_chatbook.Library.review_set_state import REVIEW_SET_CAP

    fake = _entry_fake(_service(tmp_path))
    pairs = [(index, f"Item {index}") for index in range(1, REVIEW_SET_CAP + 3)]

    LibraryScreen._create_and_open_review_set(fake, "Big", "browse", pairs)

    assert any(
        "capped at the first" in message for message, _severity in fake._notices
    ), fake._notices


# ---------------------------------------------------------------------------
# task-31962: the "Review selected" handler shares the ONE id coercion
# ---------------------------------------------------------------------------


class _ReviewSelectedControllerFake:
    """The controller seam the "Review selected" tests call directly.

    (wave-7 round-2 merge) ``handle_library_media_review_selected`` lives on
    ``LibraryMediaController``. The screen's one-line delegator is gone
    (Phase C task 3 moved the ``@on`` row to ``LibraryMediaCanvas``). The
    controller reaches the two state fields through its GENERATED shims, the
    worker through a group-(e) late-binding property, and ``run_worker`` as a
    framework service -- all three reproduced here so the REAL controller body
    runs against this file's own fakes. Same disposition as the round-1
    ``_MoreHandlerControllerFake`` (see TASK-32013): retarget the fixture
    rather than revert a mover from inside a merge commit.
    """

    def __init__(self, screen) -> None:
        self._screen = screen

    @property
    def _library_media_bulk_delete_in_flight(self):
        return self._screen._media_state.bulk_delete_in_flight

    @property
    def _library_media_row_selection(self):
        return self._screen._media_state.row_selection

    @property
    def _review_selected_worker(self):
        return self._screen._review_selected_worker

    # TASK-34000.22 fix round 1 (C-1 audit): the handler refuses while a
    # Media authoring form holds unsaved text; "" = clean, so the real body
    # runs on to the id coercion these tests pin.
    def _library_media_editor_dirty(self):
        return ""

    @property
    def run_worker(self):
        return self._screen.run_worker

    def handle_library_media_review_selected(self, event) -> None:
        # Phase C task 3: the two callers below enter through this fake
        # controller rather than `LibraryScreen`, because the screen's
        # delegator is gone -- the `@on` row now lives on
        # `LibraryMediaCanvas`, which forwards to this same controller
        # method. An attribute-path retarget; every assertion is unchanged.
        return LibraryMediaController.handle_library_media_review_selected(
            self, event
        )

    # TASK-34000.32 (ADR-067 amendment point 4): the press hands the basket
    # to a worker that resolves it first. The REAL worker and resolve run;
    # the fake screen supplies the read, and records what was dropped.
    @property
    def app_instance(self):
        return self._screen.app_instance

    @staticmethod
    async def _run_library_service_call(call, *args, isolate_in_worker=False, **kwargs):
        return await call(*args, **kwargs)

    def _review_library_media_basket(self, canonical_ids):
        return LibraryMediaController._review_library_media_basket(self, canonical_ids)

    def _resolve_library_media_basket(self, canonical_ids):
        return LibraryMediaController._resolve_library_media_basket(self, canonical_ids)

    async def _drop_unresolved_library_media_selection(self, canonical_ids, *, action):
        self._screen.dropped.append((tuple(canonical_ids), action))


def _every_id_resolves(reads: list[list[int]]):
    """A scope service whose allowlist read returns every id it is asked for."""

    async def search_media(**kwargs):
        ids = list(kwargs["id_allowlist"])
        reads.append(ids)
        return {"items": [summary_row(id=backing_id) for backing_id in ids]}

    return SimpleNamespace(media_reading_scope_service=SimpleNamespace(search_media=search_media))


def test_review_selected_handler_shares_the_one_id_coercion():
    """Every shape the handler's own inline ``rsplit`` used to handle.

    A prefixed display id and a bare int both convert; a legacy ``media-<n>``
    row id is skipped rather than raising. ``local:media:0`` is skipped too
    -- the shared helper refuses non-positive ids, and no media row has one.
    TASK-34000.32 (ADR-067 amendment point 4): the coercion now runs inside
    the basket resolve, so the two skipped ids are also reported and dropped.
    """
    captured: dict[str, object] = {}

    async def worker(backing_ids):
        captured["ids"] = backing_ids

    started: list[dict] = []
    reads: list[list[int]] = []
    fake = SimpleNamespace(
        app_instance=_every_id_resolves(reads),
        dropped=[],
        # (wave-7 merge) both fields are `LibraryMediaState` fields now.
        _media_state=SimpleNamespace(
            bulk_delete_in_flight=False,
            # TASK-34000.32 (ADR-067 amendment): the handler reads the
            # basket in selection order.
            row_selection=SimpleNamespace(
                count=4,
                ordered_ids=("local:media:7", "3", "media-9", "local:media:0"),
            ),
        ),
        _review_selected_worker=worker,
        run_worker=lambda work, **kwargs: started.append({"work": work, **kwargs}),
    )
    # TASK-36952.2: the controller seam is called directly, not through an
    # attribute on the fake screen.
    controller = _ReviewSelectedControllerFake(fake)

    controller.handle_library_media_review_selected(SimpleNamespace(stop=lambda: None))

    assert len(started) == 1, started
    assert started[0]["group"] == "library_review_set"
    asyncio.run(started[0]["work"])
    assert reads == [[7, 3]]
    assert captured["ids"] == (7, 3)
    assert fake.dropped == [(("media-9", "local:media:0"), "Review")]


def test_review_selected_handler_builds_nothing_when_no_id_coerces():
    """All-junk selection: no set is built, rather than an empty review set.

    TASK-34000.32 (ADR-067 amendment point 4): the basket worker runs, finds
    nothing to read, and reports and drops both ids; the set worker never
    starts.
    """
    started: list[dict] = []
    reads: list[list[int]] = []
    fake = SimpleNamespace(
        app_instance=_every_id_resolves(reads),
        dropped=[],
        # (wave-7 merge) both fields are `LibraryMediaState` fields now.
        _media_state=SimpleNamespace(
            bulk_delete_in_flight=False,
            # TASK-34000.32: the handler reads ``ordered_ids``.
            row_selection=SimpleNamespace(
                count=2, ordered_ids=("media-9", "local:media:abc")
            ),
        ),
        _review_selected_worker=lambda backing_ids: pytest.fail("no set to build"),
        run_worker=lambda work, **kwargs: started.append({"work": work, **kwargs}),
    )
    # TASK-36952.2: the controller seam is called directly, not through an
    # attribute on the fake screen.
    controller = _ReviewSelectedControllerFake(fake)

    controller.handle_library_media_review_selected(SimpleNamespace(stop=lambda: None))

    [only] = started
    asyncio.run(only["work"])
    assert reads == []
    assert fake.dropped == [(("media-9", "local:media:abc"), "Review")]


# --- TASK-34000.36 (L-34): the picker is handed the read-later count -------


@pytest.mark.asyncio
async def test_picker_worker_hands_the_picker_the_read_later_count(tmp_path):
    """AC#6b: the count is Home's counter over the real Media DB, so a trashed
    saved item is not counted. RED on 5f89b829c1: the push carries no keywords."""
    from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase

    media_db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="t")
    ids = []
    for index in range(3):
        media_id, _uuid, _msg = media_db.add_media_with_keywords(
            title=f"Later {index}", media_type="document", content=f"c{index}"
        )
        ids.append(media_id)
        media_db.save_media_to_read_it_later(media_id)
    media_db.mark_as_trash(ids[1])
    fake = _picker_fake(_service(tmp_path), decision=None)
    fake.app_instance.media_db = media_db

    await fake._review_set_picker_worker()

    assert fake._pushed_kwargs == [{"read_later_count": 2}]


@pytest.mark.asyncio
async def test_picker_worker_passes_no_count_without_a_media_db(tmp_path):
    """No counter, no number: the picker keeps its plain label."""
    fake = _picker_fake(_service(tmp_path), decision=None)

    await fake._review_set_picker_worker()

    assert fake._pushed_kwargs == [{"read_later_count": None}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("count", "expected"),
    [
        (0, "Saved for later · find it in Media ▸ Sets ▸ Review read-later."),
        (3, "Saved for later · find it in Media ▸ Sets ▸ Review read-later (3)."),
    ],
)
async def test_read_later_save_notice_drops_a_zero_count(count, expected):
    """Ruling R4: a count of 0 right after a successful save means the counter
    reads another store, so the notice leaves the number out rather than
    saying "(0)". Any other count is quoted as is."""
    notices: list[tuple[str, dict]] = []
    saves: list[int] = []

    async def run_call(call, *args, isolate_in_worker=False, **kwargs):
        return call(*args, **kwargs)

    async def refresh(_media_id):
        return None

    fake = SimpleNamespace(
        app_instance=SimpleNamespace(
            media_reading_scope_service=SimpleNamespace(
                save_to_read_it_later=lambda *, mode, media_id: saves.append(media_id)
            ),
            media_db=SimpleNamespace(count_read_it_later_media=lambda: count),
            notify=lambda message, **kwargs: notices.append((str(message), kwargs)),
        ),
        _run_library_service_call=run_call,
        _refresh_library_media_detail=refresh,
    )
    for name in (
        "_library_media_backing_id",
        "_library_read_later_count",
        "_notify_library_media_read_later_warning",
    ):
        setattr(fake, name, MethodType(getattr(LibraryMediaController, name), fake))

    await LibraryMediaController._toggle_library_media_read_later(
        fake, "local:media:7", currently_saved=False
    )

    assert saves == [7]
    assert notices == [(expected, {"markup": False})]
