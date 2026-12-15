"""Settings ▸ Overview's "tldw server" row (TASK-34100.18).

The only runtime-source control sat inside "Advanced / Diagnostics", which
starts collapsed, and nothing on Overview's main body said whether chatbook
used a server. Spec D3 part 5 moves the control into a "tldw server" row.
Every test here was RED on the stack base 32ef765495 (no such row, the
button inside the collapsible), except the 120x40 fit, which also needs the
row and failed on the missing widget.

The row's words come from ``runtime_policy.server_row`` (the presenter the
setup Summary paints too), read from the runtime-source owner at each paint.
A server in use reads "checking…" until the capability refresh answers; the
tests replace that service with one that commits the answer a real refresh
would, through the real ``RuntimePolicyContext``.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import datetime, timezone

import pytest
from textual.widgets import Button, Collapsible, Static

from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import set_runtime_source_state, swap_app_aliases
from Tests.UI.consolidated_css import APP_STYLESHEETS
from Tests.UI.test_destination_shells import (
    DestinationHarness,
    _active_destination_screen,
    _build_test_app,
    _static_text,
)
from tldw_chatbook.runtime_policy.server_row import SERVER_ROW_LABEL
from tldw_chatbook.runtime_policy.types import RuntimeSourceState

SERVER = "http://127.0.0.1:18110"
HOST = "127.0.0.1:18110"
ROW = "#settings-overview-tldw-server"
BUTTON = "#settings-switch-runtime-source"
NONE_TEXT = "tldw server: none — Library and notes stay on this computer"


class _StyledSettings(DestinationHarness):
    """Settings under the real app stylesheet (a bare harness paints Settings'
    buttons as two border rows with no label, so a fit check passes on a
    broken layout: lessons-textual-ui-verification.md, TASK-34100.3.1)."""

    CSS_PATH = [str(path) for path in APP_STYLESHEETS]


class _CapabilityRefresh:
    """Commits what the real refresh commits for a server that answers (or not).

    ``hold`` keeps the answer back until released, so a test can read the
    "checking…" state first.
    """

    def __init__(self, app, *, reachability: str = "reachable") -> None:
        self.app = app
        self.reachability = reachability
        self.calls = 0
        self.hold: asyncio.Event | None = None

    async def refresh(self) -> dict:
        self.calls += 1
        if self.hold is not None:
            await self.hold.wait()
        context = self.app.runtime_policy
        state, revision = context.snapshot()
        now = datetime.now(timezone.utc)
        context.commit_state(
            replace(
                state,
                server_reachability=self.reachability,
                server_reachability_checked_at=now,
                server_auth_state="authenticated",
                server_auth_checked_at=now,
            ),
            expected_revision=revision,
        )
        return {}


def _bind_server(app, **state_fields) -> None:
    """Configure a real (non-template) server and commit a state for it."""
    app.app_config["tldw_api"] = {"base_url": SERVER, "auth_token": "real-key"}
    set_runtime_source_state(
        app,
        RuntimeSourceState(
            active_source="server",
            active_server_id=SERVER,
            server_configured=True,
            last_known_server_label=HOST,
            **state_fields,
        ),
    )


async def _settle(pilot) -> None:
    await pilot.app.workers.wait_for_complete()
    await pilot.pause()


async def _wait_for(pilot, predicate, message: str) -> None:
    for _ in range(250):
        if predicate():
            return
        await pilot.pause(0.02)
    raise AssertionError(message)


def _row_text(screen) -> str:
    return _static_text(screen.query_one(ROW, Static))


def _painted(screen, widget) -> str:
    strips = screen._compositor.render_strips()
    region = widget.region
    return " ".join(
        "".join(segment.text for segment in strips[y])[region.x : region.right]
        for y in range(max(region.y, 0), min(region.bottom, len(strips)))
    ).strip()


@pytest.mark.asyncio
@private_profile_test
async def test_overview_main_body_has_the_row_and_its_connect_button(request):
    """AC#1/AC#2: a fresh profile (the shipped [tldw_api] template, which the
    runtime state calls configured) reads "none", with [Connect a tldw
    server…], in Overview's primary list, never inside a collapsible."""
    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(180, 50)) as pilot:
        await _settle(pilot)
        screen = _active_destination_screen(host)
        primary = screen.query_one("#settings-overview-primary")
        row = primary.query_one(ROW, Static)
        button = primary.query_one(BUTTON, Button)
        assert _static_text(row) == NONE_TEXT
        assert str(button.label) == "Connect a tldw server…"
        for widget in (row, button):
            assert not any(isinstance(node, Collapsible) for node in widget.ancestors)
            assert widget.region.height > 0


@pytest.mark.asyncio
@private_profile_test
async def test_the_switch_button_moved_out_of_advanced_diagnostics(request):
    """AC#3: one control, not two. Advanced keeps its diagnostic rows and the
    manual-sync region; the moved button keeps its id and opens the same
    ServerSwitchModal."""
    from tldw_chatbook.Widgets.Settings_Widgets.server_switch_modal import (
        ServerSwitchModal,
    )

    app = _build_test_app()
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(180, 50)) as pilot:
        await _settle(pilot)
        screen = _active_destination_screen(host)
        advanced = screen.query_one("#settings-overview-sync-details", Collapsible)
        assert advanced.title == "Advanced / Diagnostics"
        assert not advanced.query(BUTTON)
        assert len(screen.query(BUTTON)) == 1
        assert advanced.query("#settings-overview-runtime-ownership")
        assert advanced.query("#settings-overview-server-binding")
        assert advanced.query("#settings-overview-manual-sync-rows")
        screen.query_one(BUTTON, Button).press()
        await _wait_for(
            pilot,
            lambda: isinstance(host.screen, ServerSwitchModal),
            "the moved button did not open ServerSwitchModal",
        )


@pytest.mark.asyncio
@private_profile_test
async def test_a_server_in_use_reads_checking_then_connected(request):
    """AC#1: "<host> — checking…" until the capability refresh answers, then
    "<host> — connected" with [Switch source…], repainted in place."""
    app = _build_test_app()
    _bind_server(app)
    refresh = _CapabilityRefresh(app)
    refresh.hold = asyncio.Event()
    swap_app_aliases(app, active_server_capability_service=refresh)
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for(pilot, lambda: bool(screen.query(ROW)), "no tldw server row")
        row = screen.query_one(ROW, Static)
        button = screen.query_one(BUTTON, Button)
        await _wait_for(pilot, lambda: refresh.calls == 1, "the check never ran")
        assert _row_text(screen) == f"{SERVER_ROW_LABEL}: {HOST} — checking…"
        assert str(button.label) == "Switch source…"
        refresh.hold.set()
        await _wait_for(
            pilot,
            lambda: _row_text(screen).endswith("— connected"),
            f"never connected: {_row_text(screen)!r}",
        )
        assert _row_text(screen) == f"tldw server: {HOST} — connected"
        assert screen.query_one(ROW, Static) is row
        assert screen.query_one(BUTTON, Button) is button
        assert refresh.calls == 1


@pytest.mark.asyncio
@private_profile_test
async def test_a_server_that_did_not_answer_reads_not_reachable_now(request):
    app = _build_test_app()
    _bind_server(app)
    refresh = _CapabilityRefresh(app, reachability="unreachable")
    swap_app_aliases(app, active_server_capability_service=refresh)
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for(
            pilot,
            lambda: bool(screen.query(ROW)) and "not reachable" in _row_text(screen),
            "never read not reachable",
        )
        assert _row_text(screen) == f"tldw server: {HOST} — not reachable now"
        assert str(screen.query_one(BUTTON, Button).label) == "Switch source…"


@pytest.mark.asyncio
@private_profile_test
async def test_every_switch_repaints_the_row_in_place(request):
    """AC#4: back to local, then to the server again, without reopening.

    Each step does what ``app.handle_runtime_backend_changed`` does for every
    committed switch (Settings', the palette's, later g18's coordinator):
    commit through ``set_authoritative_runtime_source``, then await the
    active screen's ``handle_runtime_backend_changed``. The row and its
    button are the same widgets throughout.
    """
    from tldw_chatbook.runtime_policy.bootstrap import (
        set_authoritative_runtime_source,
    )

    app = _build_test_app()
    _bind_server(app)
    refresh = _CapabilityRefresh(app)
    swap_app_aliases(app, active_server_capability_service=refresh)
    host = DestinationHarness(app, "settings")
    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for(
            pilot,
            lambda: bool(screen.query(ROW)) and _row_text(screen).endswith("connected"),
            "never connected",
        )
        row = screen.query_one(ROW, Static)
        button = screen.query_one(BUTTON, Button)

        set_authoritative_runtime_source(
            app.runtime_policy, "local", app_config=app.app_config
        )
        await screen.handle_runtime_backend_changed("local")
        assert _row_text(screen) == (
            f"tldw server: none in use — {HOST} is set up but off"
        )
        assert str(button.label) == "Connect a tldw server…"

        calls = refresh.calls
        set_authoritative_runtime_source(
            app.runtime_policy, "server", app_config=app.app_config
        )
        await screen.handle_runtime_backend_changed("server")
        await _wait_for(
            pilot,
            lambda: _row_text(screen).endswith("connected")
            and refresh.calls == calls + 1,
            f"the bind was not rechecked: {_row_text(screen)!r}",
        )
        assert str(button.label) == "Switch source…"
        assert screen.query_one(ROW, Static) is row
        assert screen.query_one(BUTTON, Button) is button


@pytest.mark.asyncio
@private_profile_test
async def test_the_button_label_is_painted_whole_after_a_switch(request):
    """AC#4/AC#5: the repainted label is never cut to the old one's width.

    Live (2026-12-15, 120x40): after Use Local the button kept the width of
    "Switch source…" and painted "Connect a tldw"; Button does not re-measure
    itself when only its label changes.
    """
    from tldw_chatbook.runtime_policy.bootstrap import (
        set_authoritative_runtime_source,
    )

    app = _build_test_app()
    _bind_server(app)
    swap_app_aliases(app, active_server_capability_service=_CapabilityRefresh(app))
    host = _StyledSettings(app, "settings")
    async with host.run_test(size=(120, 40)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for(
            pilot,
            lambda: bool(screen.query(ROW)) and _row_text(screen).endswith("connected"),
            "never connected",
        )
        button = screen.query_one(BUTTON, Button)
        for source, label in (
            ("local", "Connect a tldw server…"),
            ("server", "Switch source…"),
        ):
            set_authoritative_runtime_source(
                app.runtime_policy, source, app_config=app.app_config
            )
            await screen.handle_runtime_backend_changed(source)
            await _settle(pilot)
            button.scroll_visible(animate=False)
            await pilot.pause()
            assert str(button.label) == label
            assert label in _painted(screen, button), (
                f"{source}: painted {_painted(screen, button)!r} at {button.region}"
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("size", ((80, 24), (120, 40)), ids=("80x24", "120x40"))
@private_profile_test
async def test_the_row_and_its_button_fit(request, size):
    """AC#5: at 80x24 (Overview showing beside the rail) and 120x40 the row's
    words and its whole button are painted inside the detail pane once
    scrolled to, and the state is words, not colour."""
    app = _build_test_app()
    _bind_server(app)
    swap_app_aliases(
        app,
        active_server_capability_service=_CapabilityRefresh(
            app, reachability="unreachable"
        ),
    )
    host = _StyledSettings(app, "settings")
    async with host.run_test(size=size) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for(
            pilot,
            lambda: bool(screen.query(ROW)) and "not reachable" in _row_text(screen),
            "never read not reachable",
        )
        row = screen.query_one(ROW, Static)
        button = screen.query_one(BUTTON, Button)
        button.scroll_visible(animate=False)
        await pilot.pause()
        await pilot.pause()
        pane = screen.query_one("#settings-detail-pane-body")
        for widget in (row, button):
            assert pane.region.contains_region(widget.region), (
                f"{size}: {widget.id} at {widget.region} outside {pane.region}"
            )
        # The region is as tall as its row and button: a Vertical's default
        # 1fr height took the rest of the pane live, and Storage & privacy,
        # Sync and Advanced went below an empty band (120x40, 2026-12-15).
        region = screen.query_one("#settings-overview-tldw-server-row")
        storage = screen.query_one("#settings-overview-storage-privacy", Static)
        assert storage.region.y - button.region.bottom <= 1, (
            f"{size}: a gap of {storage.region.y - button.region.bottom} rows "
            f"under the button {button.region} (region {region.region})"
        )
        painted_row = " ".join(_painted(screen, row).split())
        assert f"{HOST} — not reachable now" in painted_row, painted_row
        strips = screen._compositor.render_strips()
        dump = "\n".join(
            f"{y:02d}|" + "".join(s.text for s in strips[y])
            for y in range(max(0, button.region.y - 6), min(len(strips), button.region.bottom + 2))
        )
        assert "Switch source…" in _painted(screen, button), f"{button.region}\n{dump}"
