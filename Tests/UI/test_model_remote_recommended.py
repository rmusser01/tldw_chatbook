"""Recommended Models in the Remote Models screen (TASK-48371).

These run the real Hugging Face adapter against an in-memory transport, so the
request count and the parsing of auxiliary files and shards are the real ones.
"""

from __future__ import annotations

import re
import threading
from unittest.mock import MagicMock

import httpx
import pytest
from textual.widgets import Button, Input

from Tests.UI.test_model_remote_view import (
    _Resolver,
    _RemoteApp,
    _submit,
    _text,
    _view,
)
from tldw_chatbook.Model_Artifacts.model_browser_state import format_mib
from tldw_chatbook.Model_Artifacts.recommended_models import RECOMMENDED_MODELS
from tldw_chatbook.Model_Artifacts.remote_huggingface import (
    HuggingFaceRemoteAdapter,
    build_remote_catalog,
)
from tldw_chatbook.Model_Artifacts.service import ArtifactRef

_STARTING_PICK = RECOMMENDED_MODELS[0]
_SHARDED = next(entry for entry in RECOMMENDED_MODELS if len(entry.files) > 1)


class _Hub:
    """An in-memory Hugging Face API that records each metadata request."""

    def __init__(self, *, offline: bool = False, drop: tuple[str, ...] = ()) -> None:
        self.offline = offline
        self.drop = drop
        self.requests: list[str] = []

    def _handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/api/models").strip("/")
        self.requests.append(path)
        if self.offline:
            raise httpx.ConnectError("offline", request=request)
        if not path:
            return httpx.Response(
                200,
                json=[{"id": "owner/found", "private": False, "gated": False}],
            )
        entry = next((e for e in RECOMMENDED_MODELS if e.repository == path), None)
        names = entry.files if entry is not None else ("found-Q4_0.gguf",)
        # Auxiliary files, and a smaller variant that sorts before the main file.
        main = re.sub(r"-00001-of-\d{5}", "", names[0])
        siblings = [f"mmproj-{main}", f"mtp-{main}", "a-Q2_K.gguf", *names]
        return httpx.Response(
            200,
            json={
                "sha": "a" * 40,
                "cardData": {"license": "apache-2.0"},
                "siblings": [
                    {"rfilename": name, "lfs": {"size": 1024, "sha256": "b" * 64}}
                    for name in siblings
                    if name not in self.drop
                ],
            },
        )

    def adapter(self) -> HuggingFaceRemoteAdapter:
        transport = httpx.MockTransport(self._handle)
        return HuggingFaceRemoteAdapter(
            client_factory=lambda: httpx.AsyncClient(transport=transport)
        )


def _hub_app(hub: _Hub):
    view = _view(adapter_factory=hub.adapter, resolver_factory=lambda: _Resolver([]))
    posted: list[object] = []
    original = view.post_message

    def record(message):
        posted.append(message)
        return original(message)

    view.post_message = record
    return view, _RemoteApp(view), posted


def _card(view, repository: str) -> Button:
    return next(
        button
        for button in view.query(".remote-result").results(Button)
        if button.repository == repository
    )


async def _choose(app, pilot, repository: str) -> None:
    _card(app.view, repository).press()
    await pilot.pause()
    await app.workers.wait_for_complete()
    await pilot.pause()


async def _wait_for_focus(app, pilot, repository: str) -> None:
    """Focus lands after a refresh, so a fixed number of pauses can read early."""
    for _ in range(100):
        if getattr(app.focused, "repository", None) == repository:
            break
        await pilot.pause(0.05)
    assert app.focused is _card(app.view, repository)


def _selected_files(view) -> tuple[str, ...]:
    candidate = view._selected_candidate
    return tuple(item.upstream_path for item in candidate.files) if candidate else ()


@pytest.mark.asyncio
async def test_cards_are_shown_without_any_request() -> None:
    hub = _Hub()
    adapter_factory = MagicMock(side_effect=hub.adapter)
    view = _view(adapter_factory=adapter_factory)
    app = _RemoteApp(view)
    async with app.run_test(size=(120, 60)) as pilot:
        await pilot.pause()
        text = _text(view)
        assert "Recommended Models" in text
        for entry in RECOMMENDED_MODELS:
            for shown in (entry.slot, entry.title, entry.reason, entry.repository):
                assert shown in text
            assert f"{format_mib(entry.total_bytes)} · {entry.quantization}" in text
            assert entry.license_label in text
        assert "3 files" in text
    adapter_factory.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", RECOMMENDED_MODELS, ids=lambda e: e.repository)
async def test_card_opens_inspection_with_the_exact_files_selected(entry) -> None:
    hub = _Hub()
    view, app, posted = _hub_app(hub)
    async with app.run_test(size=(120, 60)) as pilot:
        await pilot.pause()
        card = _card(view, entry.repository)
        card.focus()
        await _choose(app, pilot, entry.repository)

        assert hub.requests == [entry.repository]
        assert _selected_files(view) == entry.files
        # The recommended set leads the list and is the only marked row.
        rows = list(view.query(".remote-candidate-row"))
        assert len(rows) == 4
        assert rows[0].query(".remote-recommended-marker")
        assert len(view.query(".remote-recommended-marker")) == 1
        assert str(rows[0].query_one(Button).label) == "Selected variant"
        # The install stays a separate, explicit choice.
        assert view.query_one("#remote-model-install", Button).disabled is False
        assert not [m for m in posted if isinstance(m, view.InstallRequested)]
        # The chosen card keeps its place, highlight and keyboard focus.
        assert _card(view, entry.repository) is card
        assert card.variant == "primary"
        assert app.focused is card


@pytest.mark.asyncio
async def test_missing_shard_is_reported_and_nothing_is_selected() -> None:
    hub = _Hub(drop=(_SHARDED.files[1],))
    view, app, _ = _hub_app(hub)
    async with app.run_test(size=(120, 60)) as pilot:
        await pilot.pause()
        await _choose(app, pilot, _SHARDED.repository)
        assert _selected_files(view) == ()
        assert not view.query(".remote-recommended-marker")
        assert "recommends were not found" in _text(view)
        assert view.query_one("#remote-model-install", Button).disabled is True


@pytest.mark.asyncio
async def test_offline_choice_keeps_the_cards_and_can_be_retried() -> None:
    hub = _Hub(offline=True)
    view, app, _ = _hub_app(hub)
    async with app.run_test(size=(120, 60)) as pilot:
        await pilot.pause()
        await _choose(app, pilot, _STARTING_PICK.repository)
        assert "Remote request failed. Retry." in _text(view)
        assert _card(view, _STARTING_PICK.repository).disabled is False
        assert view.query_one("#remote-model-search", Button).disabled is False

        hub.offline = False
        await _choose(app, pilot, _STARTING_PICK.repository)
        assert _selected_files(view) == _STARTING_PICK.files


@pytest.mark.asyncio
async def test_card_works_while_another_repository_id_is_typed() -> None:
    view, app, _ = _hub_app(_Hub())
    async with app.run_test(size=(120, 60)) as pilot:
        await pilot.pause()
        view.query_one("#remote-model-query", Input).value = "owner/other"
        await _choose(app, pilot, _STARTING_PICK.repository)
        assert _selected_files(view) == _STARTING_PICK.files


class _SlowHub(_Hub):
    """Holds requests for one path until the test releases them."""

    def __init__(self, slow_path: str) -> None:
        super().__init__()
        self.slow_path = slow_path
        self.entered = threading.Event()
        self.release = threading.Event()

    def _handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/api/models").strip("/")
        if path == self.slow_path:
            self.entered.set()
            assert self.release.wait(60)
        return super()._handle(request)


async def _wait_until(pilot, predicate) -> None:
    for _ in range(200):
        if predicate():
            return
        await pilot.pause(0.05)
    assert predicate()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "slow_path"), [("found", ""), ("owner/slow", "owner/slow")]
)
async def test_choosing_a_card_supersedes_a_running_request(query, slow_path) -> None:
    hub = _SlowHub(slow_path)
    view, app, _ = _hub_app(hub)
    async with app.run_test(size=(120, 60)) as pilot:
        await pilot.pause()
        try:
            view.query_one("#remote-model-query", Input).value = query
            view.query_one("#remote-model-search", Button).press()
            await _wait_until(pilot, hub.entered.is_set)
            _card(view, _STARTING_PICK.repository).press()
            await _wait_until(pilot, lambda: view._resolved is not None)
        finally:
            hub.release.set()
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert _selected_files(view) == _STARTING_PICK.files
        assert view._results == ()
        assert view.query_one("#remote-model-search", Button).disabled is False


@pytest.mark.asyncio
async def test_show_recommended_is_disabled_while_a_repository_is_inspected() -> None:
    hub = _SlowHub("owner/found")
    view, app, _ = _hub_app(hub)
    async with app.run_test(size=(120, 60)) as pilot:
        await _submit(app, pilot, "found")
        try:
            _card(view, "owner/found").press()
            await _wait_until(pilot, hub.entered.is_set)
            await pilot.pause()
            assert view.query_one(".remote-show-recommended", Button).disabled is True
        finally:
            hub.release.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert view.query_one(".remote-show-recommended", Button).disabled is False


@pytest.mark.asyncio
async def test_recommendations_return_after_a_search_without_a_request() -> None:
    hub = _Hub()
    view, app, _ = _hub_app(hub)
    async with app.run_test(size=(120, 60)) as pilot:
        await _submit(app, pilot, "found")
        assert "Recommended Models" not in _text(view)
        await _choose(app, pilot, "owner/found")
        requests = list(hub.requests)

        show = view.query_one(".remote-show-recommended", Button)
        show.focus()
        show.press()
        await pilot.pause()
        await pilot.pause()

        assert hub.requests == requests
        await _wait_for_focus(app, pilot, _STARTING_PICK.repository)
        # The repository already open on the right stays open.
        assert view._resolved.repository == "owner/found"


@pytest.mark.asyncio
async def test_another_card_after_an_install_offers_its_own_install() -> None:
    view, app, posted = _hub_app(_Hub())
    async with app.run_test(size=(120, 60)) as pilot:
        await pilot.pause()
        await _choose(app, pilot, _STARTING_PICK.repository)
        view.finish_install(
            "done", completed_reference=ArtifactRef("model", "a" * 40, "q4_0")
        )
        await pilot.pause()
        assert view.query("#remote-model-open-installed")

        await _choose(app, pilot, _SHARDED.repository)
        await pilot.pause()

        assert not view.query("#remote-model-open-installed")
        assert view.query_one("#remote-model-install", Button).disabled is False
        assert _selected_files(view) == _SHARDED.files
        # The host must also forget the finished install, or a remount restores it.
        assert [m for m in posted if isinstance(m, view.DiscoveryStarted)]
        await _wait_for_focus(app, pilot, _SHARDED.repository)


@pytest.mark.asyncio
async def test_host_can_restore_an_install_started_from_search_results() -> None:
    """The host calls this before the review opens; raising here strands its lock."""
    view, app, _ = _hub_app(_Hub())
    async with app.run_test(size=(120, 60)) as pilot:
        await _submit(app, pilot, "found")
        await _choose(app, pilot, "owner/found")
        assert len(view._resolved.candidates) > 1
        candidate = view._resolved.candidates[0]
        catalog = build_remote_catalog(view._resolved, candidate)

        assert view.restore_install_context(catalog, candidate) is True
        await pilot.pause()

        assert _card(view, "owner/found").disabled is True
        assert len(view.query(".remote-show-recommended")) == 1


@pytest.mark.asyncio
async def test_cards_are_disabled_when_a_remount_restores_a_running_install() -> None:
    view, app, _ = _hub_app(_Hub())
    async with app.run_test(size=(120, 60)) as pilot:
        await pilot.pause()
        await _choose(app, pilot, _SHARDED.repository)
        candidate = view._selected_candidate
        catalog = build_remote_catalog(view._resolved, candidate)
        fresh = _view(adapter_factory=MagicMock())
        await view.remove()
        await app.mount(fresh)
        assert fresh.restore_install_context(catalog, candidate) is True
        await pilot.pause()
        assert all(
            _card(fresh, entry.repository).disabled for entry in RECOMMENDED_MODELS
        )


@pytest.mark.asyncio
async def test_recommended_files_lead_every_sort_and_obey_the_filter() -> None:
    view, app, _ = _hub_app(_Hub())
    async with app.run_test(size=(120, 60)) as pilot:
        await pilot.pause()
        await _choose(app, pilot, _STARTING_PICK.repository)
        candidates = view._resolved.candidates
        for order in ("source", "size-asc", "size-desc", "quantization"):
            view._variant_sort = order
            first = view._variant_guidance_rows(view._resolved)[0]
            assert candidates[first.source_index] == view._selected_candidate

        view._variant_filter = "Q2_K"
        view._apply_variant_filter()
        await pilot.pause()
        assert _selected_files(view) == ()
        assert not view.query(".remote-recommended-marker")
        assert view.query_one("#remote-model-install", Button).disabled is True


@pytest.mark.asyncio
async def test_variant_controls_after_an_install_leave_the_result_alone() -> None:
    view, app, _ = _hub_app(_Hub())
    async with app.run_test(size=(120, 60)) as pilot:
        await pilot.pause()
        await _choose(app, pilot, _STARTING_PICK.repository)
        view.finish_install(
            "done", completed_reference=ArtifactRef("model", "a" * 40, "q4_0")
        )
        await pilot.pause()
        # Selecting has no effect until a repository is reopened, so do not offer it.
        assert all(b.disabled for b in view.query(".remote-candidate").results(Button))
        view._variant_filter = "Q2_K"
        view._apply_variant_filter()
        await pilot.pause()
        assert all(b.disabled for b in view.query(".remote-candidate").results(Button))
        assert view.query("#remote-model-open-installed")
        assert _selected_files(view) == _STARTING_PICK.files


@pytest.mark.asyncio
async def test_narrow_cards_open_the_model_and_show_a_failed_search() -> None:
    hub = _Hub()
    view, app, _ = _hub_app(hub)
    async with app.run_test(size=(71, 40)) as pilot:
        await pilot.pause()
        await _choose(app, pilot, _STARTING_PICK.repository)
        assert view.query_one(".remote-results-pane").display is False
        view.query_one("#remote-back-to-results", Button).press()
        await pilot.pause()
        await _wait_for_focus(app, pilot, _STARTING_PICK.repository)

        hub.offline = True
        await _submit(app, pilot, "found")
        pane = view.query_one(".remote-results-pane")
        assert pane.display is True
        assert "Remote request failed. Retry." in _text(pane)

        # A card that then works must not leave the old failure behind.
        hub.offline = False
        await _choose(app, pilot, _STARTING_PICK.repository)
        assert _selected_files(view) == _STARTING_PICK.files
        assert "Remote request failed. Retry." not in _text(pane)


@pytest.mark.asyncio
@pytest.mark.parametrize("after_install", [False, True])
async def test_narrow_card_moves_focus_to_the_open_model(after_install) -> None:
    """The pressed card is hidden, so focus must not stay behind or vanish."""
    view, app, _ = _hub_app(_Hub())
    async with app.run_test(size=(71, 40)) as pilot:
        await pilot.pause()
        if after_install:
            await _choose(app, pilot, _SHARDED.repository)
            view.finish_install(
                "done", completed_reference=ArtifactRef("model", "a" * 40, "q4_0")
            )
            await pilot.pause()
            view.query_one("#remote-back-to-results", Button).press()
            await pilot.pause()
        _card(view, _STARTING_PICK.repository).focus()
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        await app.workers.wait_for_complete()
        await _wait_until(
            pilot,
            lambda: getattr(app.focused, "id", None) == "remote-back-to-results",
        )
        await pilot.pause(0.2)
        assert app.focused is view.query_one("#remote-back-to-results", Button)
