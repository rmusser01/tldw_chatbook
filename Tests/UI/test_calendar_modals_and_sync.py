"""Pilot tests for Calendar safe modals and CalDAV Sync view."""

from __future__ import annotations

import pytest
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.widgets import Button, Input, Select, Static, TextArea

from Tests.Calendar.fixtures.pr3019_responses import (
    CALENDAR_RESPONSE,
    CALENDAR_VIEW_RESPONSE,
    EXTERNAL_ACCOUNT_RESPONSE,
    EXTERNAL_BINDING_RESPONSE,
    SYNC_EVENT_RESPONSE,
)
from Tests.UI.consolidated_css import CSS_DIR, ConsolidatedCSSApp
import tldw_chatbook.Widgets.confirmation_dialog as confirmation_dialog
from tldw_chatbook.UI.Calendar.calendar_modals import (
    _CalendarSafeModal,
    CalDavAccountModal,
    CalDavBindingModal,
    CalendarAnnotationModal,
    CalendarCreateModal,
    CalendarItemModal,
    CalendarLinksModal,
    CalendarOccurrenceScopeModal,
    CalendarReminderModal,
    CalendarTagsModal,
)
from tldw_chatbook.UI.Calendar.calendar_sync_view import (
    AccountActionRequested,
    AddAccountRequested,
    BindRemoteCalendarRequested,
    BindingActionRequested,
    CalendarSyncView,
)
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.tldw_api.calendar_schemas import (
    CalendarAnnotationCreateRequest,
    CalendarCreateRequest,
    CalendarItemCreateRequest,
    CalendarItemUpdateRequest,
    CalendarLinkCreateRequest,
    CalendarLinkResponse,
    CalendarReminderCreateRequest,
    CalendarResponse,
    CalendarSyncEventResponse,
    CalendarViewItemResponse,
    CalendarViewResponse,
    ExternalCalendarAccountCreateRequest,
    ExternalCalendarAccountResponse,
    ExternalCalendarBindingCreateRequest,
    ExternalCalendarBindingResponse,
    ExternalCalendarDiscoveryItem,
)


class _ModalHostApp(App):
    def compose(self) -> ComposeResult:
        yield Static("host")


class _StyledCalendarModalHostApp(ConsolidatedCSSApp):
    CSS_PATH = [
        str(CSS_DIR / "tldw_cli_modular.tcss"),
        str(CSS_DIR / "screen_feature_calendar.tcss"),
    ]
    BINDINGS = [Binding("ctrl+q", "quit_walk", "Quit", priority=True)]

    def __init__(self) -> None:
        super().__init__()
        self.walks: list[bool] = []
        self.results: list[object] = []

    def compose(self) -> ComposeResult:
        yield Static("host")

    def action_quit_walk(self) -> None:
        self.run_worker(self._walk(), group="quit-walk")

    async def _walk(self) -> None:
        screens = confirmation_dialog.quit_confirmation_screens(self)
        self.walks.append(await confirmation_dialog.confirm_quit_screens(screens))


async def _submit_modal(pilot, modal) -> None:
    btn = modal.query_one(f"#{modal._save_button_id}", Button)
    if btn.has_class("-active"):
        await pilot.pause(0.25)
    btn.scroll_visible(animate=False)
    await pilot.pause()
    await pilot.click(f"#{modal._save_button_id}")
    await pilot.pause()


@pytest.mark.asyncio
async def test_occurrence_edit_modal_locks_time_and_kind_and_saves_sparse_text():
    view = CalendarViewResponse.model_validate(CALENDAR_VIEW_RESPONSE)
    cal = CalendarResponse.model_validate(CALENDAR_RESPONSE)
    occurrence = view.items[0]  # occurrence_index == 0
    results = []

    app = _ModalHostApp()
    async with app.run_test() as pilot:
        modal = CalendarItemModal(calendars=[cal], editing_item=occurrence)
        app.push_screen(modal, callback=results.append)
        await pilot.pause()

        start_input = modal.query_one("#calendar-item-start", Input)
        end_input = modal.query_one("#calendar-item-end", Input)
        due_input = modal.query_one("#calendar-item-due", Input)
        kind_select = modal.query_one("#calendar-item-kind", Select)
        all_day_cb = modal.query_one("#calendar-item-all-day")
        assert start_input.disabled is True
        assert end_input.disabled is True
        assert due_input.disabled is True
        assert kind_select.disabled is True
        assert all_day_cb.disabled is True
        assert start_input.has_class("calendar-readonly-field")
        assert kind_select.has_class("calendar-readonly-field")
        assert modal.query_one("#calendar-item-occurrence-banner", Static) is not None

        title_input = modal.query_one("#calendar-item-title", Input)
        title_input.value = "Updated Series Title"
        await _submit_modal(pilot, modal)

    assert len(results) == 1
    patch = results[0]
    assert isinstance(patch, CalendarItemUpdateRequest)
    dumped = patch.model_dump(exclude_unset=True)
    assert dumped["title"] == "Updated Series Title"
    assert "start_at" not in dumped
    assert "kind" not in dumped
    assert "recurrence" not in dumped


@pytest.mark.asyncio
async def test_item_modal_normal_edit_hydrates_metadata_and_emits_sparse_patch_preserving_recurrence():
    cal = CalendarResponse.model_validate(CALENDAR_RESPONSE)
    editable_item = CalendarViewItemResponse.model_validate(
        {
            "id": "calendar_item:42",
            "title": "Architecture Sync",
            "kind": "event",
            "source_owner": "tldw",
            "start_at": "2026-12-09T15:00:00+00:00",
            "end_at": "2026-12-09T16:00:00+00:00",
            "due_at": None,
            "calendar_id": 1,
            "calendar_item_id": 42,
            "description": "Weekly sync",
            "location": "Room 4",
            "all_day": False,
            "status": "confirmed",
            "local_tags": ["arch"],
            "read_only_reason": None,
            "recurrence_id": 3,
            "occurrence_index": None,
            "link": None,
            "links": [],
            "metadata": {
                "timezone": "America/Los_Angeles",
                "item_start_at": "2026-12-09T14:00:00+00:00",
            },
        }
    )
    results = []
    app = _ModalHostApp()
    async with app.run_test() as pilot:
        modal = CalendarItemModal(calendars=[cal], editing_item=editable_item)
        app.push_screen(modal, callback=results.append)
        await pilot.pause()

        assert modal.query_one("#calendar-item-start", Input).disabled is False
        assert modal.query_one("#calendar-item-kind", Select).disabled is False
        assert modal.query_one("#calendar-item-start", Input).value == "2026-12-09T14:00:00+00:00"
        assert modal.query_one("#calendar-item-timezone", Input).value == "America/Los_Angeles"

        loc = modal.query_one("#calendar-item-location", Input)
        loc.value = "Room 9"
        await _submit_modal(pilot, modal)

    assert len(results) == 1
    patch = results[0]
    assert isinstance(patch, CalendarItemUpdateRequest)
    dumped = patch.model_dump(exclude_unset=True)
    assert dumped == {"location": "Room 9"}
    assert "recurrence" not in dumped


@pytest.mark.asyncio
async def test_item_modal_create_mode_validates_and_submits_create_request():
    cal = CalendarResponse.model_validate(CALENDAR_RESPONSE)
    results = []
    app = _ModalHostApp()
    async with app.run_test() as pilot:
        modal = CalendarItemModal(calendars=[cal])
        app.push_screen(modal, callback=results.append)
        await pilot.pause()

        title_input = modal.query_one("#calendar-item-title", Input)
        await _submit_modal(pilot, modal)
        # Blank title/start_at refused inline; modal remains open
        assert results == []
        assert app.screen is modal
        assert str(modal.query_one("#calendar-item-error", Static).render()).strip() != ""

        title_input.value = "Quarterly Planning"
        modal.query_one("#calendar-item-start", Input).value = "2026-12-10T10:00:00+00:00"
        modal.query_one("#calendar-item-tags", Input).value = "q4, planning"
        modal.query_one("#calendar-item-rrule", Input).value = "FREQ=WEEKLY;BYDAY=TH"
        await _submit_modal(pilot, modal)

    assert len(results) == 1
    created = results[0]
    assert isinstance(created, CalendarItemCreateRequest)
    assert created.calendar_id == cal.id
    assert created.title == "Quarterly Planning"
    assert created.local_tags == ["q4", "planning"]
    assert created.recurrence is not None
    assert created.recurrence.rrule == "FREQ=WEEKLY;BYDAY=TH"


@pytest.mark.asyncio
async def test_caldav_account_modal_rejects_http_server_url_locally_and_masks_secret():
    results = []
    app = _ModalHostApp()
    async with app.run_test() as pilot:
        modal = CalDavAccountModal(server_base_url="https://tldw.example.com")
        app.push_screen(modal, callback=results.append)
        await pilot.pause()

        pw = modal.query_one("#calendar-caldav-password", Input)
        token = modal.query_one("#calendar-caldav-token", Input)
        assert pw.password is True
        assert token.password is True
        assert len(modal.query("#calendar-caldav-transport-warning")) == 0

        name_input = modal.query_one("#calendar-caldav-name", Input)
        url_input = modal.query_one("#calendar-caldav-url", Input)
        name_input.value = "Fastmail"
        url_input.value = "http://insecure.example.com/dav/"
        pw.value = "app-pass"
        await _submit_modal(pilot, modal)
        # Refused locally — modal remains open
        assert results == []
        assert app.screen is modal
        assert "https://" in str(modal.query_one("#calendar-caldav-error", Static).render()).lower()

        await pilot.press("escape")
        await pilot.pause()

    assert results == [None]
    assert pw.value == ""
    assert token.value == ""


@pytest.mark.asyncio
async def test_caldav_account_modal_warns_non_loopback_http_and_clears_secrets_on_save():
    # Loopback HTTP should not show non-loopback warning
    app_local = _ModalHostApp()
    async with app_local.run_test() as pilot:
        modal_local = CalDavAccountModal(server_base_url="http://127.0.0.1:8000")
        app_local.push_screen(modal_local)
        await pilot.pause()
        assert len(modal_local.query("#calendar-caldav-transport-warning")) == 0

    results = []
    app = _ModalHostApp()
    async with app.run_test() as pilot:
        modal = CalDavAccountModal(server_base_url="http://remote-server.example.com:8000")
        app.push_screen(modal, callback=results.append)
        await pilot.pause()

        warning = modal.query_one("#calendar-caldav-transport-warning", Static)
        assert "http" in str(warning.render()).lower()

        modal.query_one("#calendar-caldav-name", Input).value = "Fastmail"
        modal.query_one("#calendar-caldav-url", Input).value = "https://caldav.fastmail.com/dav/"
        modal.query_one("#calendar-caldav-username", Input).value = "me@fastmail.com"
        pw = modal.query_one("#calendar-caldav-password", Input)
        token = modal.query_one("#calendar-caldav-token", Input)
        pw.value = "super-secret-password"
        token.value = "secret-bearer-token"
        await _submit_modal(pilot, modal)

    assert len(results) == 1
    req = results[0]
    assert isinstance(req, ExternalCalendarAccountCreateRequest)
    assert req.server_url == "https://caldav.fastmail.com/dav/"
    assert req.password == "super-secret-password"
    assert req.token == "secret-bearer-token"
    assert pw.value == ""
    assert token.value == ""


@pytest.mark.asyncio
async def test_remaining_calendar_modals_validate_submit_and_cancel():
    cal = CalendarResponse.model_validate(CALENDAR_RESPONSE)
    existing_link = CalendarLinkResponse.model_validate(CALENDAR_VIEW_RESPONSE["items"][0]["links"][0])

    # 1. CalendarCreateModal
    create_res = []
    app = _ModalHostApp()
    async with app.run_test() as pilot:
        m1 = CalendarCreateModal(default_timezone="UTC")
        app.push_screen(m1, callback=create_res.append)
        await pilot.pause()
        m1.query_one("#calendar-create-name", Input).value = "Work"
        m1.query_one("#calendar-create-timezone", Input).value = "Not/ATimezone"
        await _submit_modal(pilot, m1)
        assert create_res == []
        m1.query_one("#calendar-create-timezone", Input).value = "America/New_York"
        await _submit_modal(pilot, m1)
    assert isinstance(create_res[0], CalendarCreateRequest)
    assert create_res[0].name == "Work"
    assert create_res[0].timezone == "America/New_York"

    # 2. CalendarTagsModal
    tags_res = []
    app2 = _ModalHostApp()
    async with app2.run_test() as pilot:
        m2 = CalendarTagsModal(item_title="Design Review", current_tags=["alpha"])
        app2.push_screen(m2, callback=tags_res.append)
        await pilot.pause()
        m2.query_one("#calendar-tags-input", Input).value = "alpha, beta, alpha, gamma"
        await _submit_modal(pilot, m2)
    assert tags_res == [["alpha", "beta", "gamma"]]

    # 3. CalendarAnnotationModal
    ann_res = []
    app3 = _ModalHostApp()
    async with app3.run_test() as pilot:
        m3 = CalendarAnnotationModal(item_title="Design Review")
        app3.push_screen(m3, callback=ann_res.append)
        await pilot.pause()
        body = m3.query_one("#calendar-annotation-body", TextArea)
        await _submit_modal(pilot, m3)
        assert ann_res == []
        body.text = "Remember architecture notes"
        m3.query_one("#calendar-annotation-tags", Input).value = "followup"
        await _submit_modal(pilot, m3)
    assert isinstance(ann_res[0], CalendarAnnotationCreateRequest)
    assert ann_res[0].body == "Remember architecture notes"
    assert ann_res[0].tags == ["followup"]

    # 4. CalendarLinksModal (delete existing link & create valid internal link)
    link_del_res = []
    app4 = _ModalHostApp()
    async with app4.run_test() as pilot:
        m4 = CalendarLinksModal(item_title="Design Review", links=[existing_link])
        app4.push_screen(m4, callback=link_del_res.append)
        await pilot.pause()
        del_btn = m4.query_one(f"#calendar-link-delete-{existing_link.id}", Button)
        del_btn.scroll_visible(animate=False)
        await pilot.pause()
        await pilot.click(f"#calendar-link-delete-{existing_link.id}")
        for _ in range(20):
            if link_del_res:
                break
            await pilot.pause(0.02)
    assert link_del_res == [{"action": "delete", "link_id": existing_link.id}]

    link_add_res = []
    app4b = _ModalHostApp()
    async with app4b.run_test() as pilot:
        m4b = CalendarLinksModal(item_title="Design Review", links=[])
        app4b.push_screen(m4b, callback=link_add_res.append)
        await pilot.pause()
        m4b.query_one("#calendar-link-target-id", Input).value = "note-99"
        m4b.query_one("#calendar-link-url", Input).value = "https://evil.example"
        await _submit_modal(pilot, m4b)
        assert link_add_res == []
        m4b.query_one("#calendar-link-url", Input).value = "/library"
        m4b.query_one("#calendar-link-label", Input).value = "Spec Note"
        await _submit_modal(pilot, m4b)
    assert link_add_res[0]["action"] == "create"
    assert isinstance(link_add_res[0]["payload"], CalendarLinkCreateRequest)
    assert link_add_res[0]["payload"].target_id == "note-99"

    # 5. CalendarReminderModal
    rem_res = []
    app5 = _ModalHostApp()
    async with app5.run_test() as pilot:
        m5 = CalendarReminderModal(calendar_item_id=10, default_title="Prep", default_timezone="UTC")
        app5.push_screen(m5, callback=rem_res.append)
        await pilot.pause()
        m5.query_one("#calendar-reminder-run-at", Input).value = "2026-12-08T16:45:00+00:00"
        await _submit_modal(pilot, m5)
    assert isinstance(rem_res[0], CalendarReminderCreateRequest)
    assert rem_res[0].calendar_item_id == 10

    # 6. CalDavBindingModal
    bind_res = []
    app6 = _ModalHostApp()
    async with app6.run_test() as pilot:
        m6 = CalDavBindingModal(
            account_id=4,
            remote_calendar_id="https://caldav.fastmail.com/dav/default/",
            remote_display_name="Default",
            calendars=[cal],
        )
        app6.push_screen(m6, callback=bind_res.append)
        await pilot.pause()
        await _submit_modal(pilot, m6)
    assert isinstance(bind_res[0], ExternalCalendarBindingCreateRequest)
    assert bind_res[0].account_id == 4
    assert bind_res[0].calendar_id == cal.id


@pytest.mark.asyncio
async def test_dirty_modal_confirm_quit_guards_via_choke_point_and_backdrop_cancels():
    app = _StyledCalendarModalHostApp()
    async with app.run_test(size=(120, 40)) as pilot:
        modal = CalendarCreateModal(default_timezone="UTC")
        app.push_screen(modal, callback=app.results.append)
        await pilot.pause()

        # Clean form allows quit without prompt
        await pilot.press("ctrl+q")
        await pilot.pause()
        assert app.walks == [True]

        # Make form dirty -> Ctrl+Q asks via ConfirmationDialog
        name_input = modal.query_one("#calendar-create-name", Input)
        name_input.value = "Draft Calendar"
        await pilot.press("ctrl+q")
        for _ in range(25):
            if isinstance(app.screen, ConfirmationDialog):
                break
            await pilot.pause(0.02)
        assert isinstance(app.screen, ConfirmationDialog)
        # Keep editing (Escape on ConfirmationDialog)
        await pilot.press("escape")
        for _ in range(25):
            if len(app.walks) >= 2:
                break
            await pilot.pause(0.02)
        assert app.walks == [True, False]
        assert app.screen is modal

        # Form modals must not bind ctrl+s (ADR-299 / test_ctrl_s_binding_contract)
        assert all(b.key.lower() != "ctrl+s" for b in modal.BINDINGS)

        # Backdrop click at top-left (outside centered modal box) safely dismisses None
        await pilot.click(offset=(1, 1))
        await pilot.pause()
        assert app.results == [None]


@pytest.mark.asyncio
async def test_sync_view_renders_local_workbench():
    class _SyncApp(App):
        def compose(self) -> ComposeResult:
            yield CalendarSyncView(id="sync")

    app = _SyncApp()
    async with app.run_test() as pilot:
        view = app.query_one("#sync", CalendarSyncView)
        view.update_state(source_mode="local", accounts=[], bindings=[], sync_events=[])
        await pilot.pause()
        assert len(view.query("#calendar-sync-local-notice")) == 0
        headers = [str(w.render()) for w in view.query(".section-header")]
        assert any("External CalDAV Sync (Local)" in h for h in headers)
        assert len(view.query("#calendar-sync-add-account")) == 1
        assert len(view.query("#calendar-sync-auto-open-checkbox")) == 1


@pytest.mark.asyncio
async def test_sync_view_server_mode_renders_and_emits_typed_messages():
    account = ExternalCalendarAccountResponse.model_validate(
        {**EXTERNAL_ACCOUNT_RESPONSE, "display_name": "[/red][bold]Fastmail Personal[/bold]"}
    )
    binding = ExternalCalendarBindingResponse.model_validate(
        {**EXTERNAL_BINDING_RESPONSE, "last_error": "[yellow]Timeout[/yellow]"}
    )
    event = CalendarSyncEventResponse.model_validate(SYNC_EVENT_RESPONSE)
    discovered = [
        ExternalCalendarDiscoveryItem(
            remote_calendar_id="remote-cal-1",
            remote_display_name="[bold]Remote Work[/bold]",
        )
    ]

    class _ServerSyncApp(App):
        def __init__(self) -> None:
            super().__init__()
            self.messages: list[object] = []

        def compose(self) -> ComposeResult:
            yield CalendarSyncView(id="sync")

        def on_add_account_requested(self, msg: AddAccountRequested) -> None:
            self.messages.append(msg)

        def on_account_action_requested(self, msg: AccountActionRequested) -> None:
            self.messages.append(msg)

        def on_bind_remote_calendar_requested(self, msg: BindRemoteCalendarRequested) -> None:
            self.messages.append(msg)

        def on_binding_action_requested(self, msg: BindingActionRequested) -> None:
            self.messages.append(msg)

    app = _ServerSyncApp()
    async with app.run_test(size=(120, 40)) as pilot:
        view = app.query_one("#sync", CalendarSyncView)
        view.update_state(
            source_mode="server",
            accounts=[account],
            bindings=[binding],
            sync_events=[event],
            discovered_by_account={account.id: discovered},
        )
        await pilot.pause()

        assert "[/red][bold]Fastmail Personal[/bold]" in str(
            view.query_one(f"#calendar-sync-account-{account.id}-summary", Static).render()
        )
        binding_text = str(
            view.query_one(f"#calendar-sync-binding-{binding.id}-summary", Static).render()
        )
        assert "2026-12-08T12:00:00+00:00" in binding_text
        assert "[yellow]Timeout[/yellow]" in str(
            view.query_one(f"#calendar-sync-binding-{binding.id}-error", Static).render()
        )

        await pilot.click("#calendar-sync-add-account")
        await pilot.click(f"#calendar-sync-account-verify-{account.id}")
        await pilot.click(f"#calendar-sync-account-discover-{account.id}")
        await pilot.click(f"#calendar-sync-account-revoke-{account.id}")
        await pilot.click(f"#calendar-sync-account-delete-{account.id}")
        await pilot.click(f"#calendar-sync-bind-{account.id}-0")
        await pilot.click(f"#calendar-sync-binding-sync-{binding.id}")
        await pilot.click(f"#calendar-sync-binding-disable-{binding.id}")
        await pilot.click(f"#calendar-sync-binding-delete-{binding.id}")
        await pilot.pause()

        # Disabled binding shows Enable button and emits BindingActionRequested("enable", ...)
        disabled_binding = binding.model_copy(update={"sync_enabled": False})
        view.update_state(
            source_mode="server",
            accounts=[account],
            bindings=[disabled_binding],
            sync_events=[event],
        )
        await pilot.pause()
        await pilot.click(f"#calendar-sync-binding-enable-{disabled_binding.id}")
        await pilot.pause()

    assert isinstance(app.messages[0], AddAccountRequested)
    assert isinstance(app.messages[1], AccountActionRequested)
    assert (app.messages[1].action, app.messages[1].account_id) == ("verify", account.id)
    assert isinstance(app.messages[2], AccountActionRequested)
    assert (app.messages[2].action, app.messages[2].account_id) == ("discover", account.id)
    assert isinstance(app.messages[3], AccountActionRequested)
    assert (app.messages[3].action, app.messages[3].account_id) == ("revoke", account.id)
    assert isinstance(app.messages[4], AccountActionRequested)
    assert (app.messages[4].action, app.messages[4].account_id) == ("delete", account.id)
    assert isinstance(app.messages[5], BindRemoteCalendarRequested)
    assert app.messages[5].account_id == account.id
    assert app.messages[5].remote_calendar_id == "remote-cal-1"
    assert isinstance(app.messages[6], BindingActionRequested)
    assert (app.messages[6].action, app.messages[6].binding_id) == ("sync", binding.id)
    assert isinstance(app.messages[7], BindingActionRequested)
    assert (app.messages[7].action, app.messages[7].binding_id) == ("disable", binding.id)
    assert isinstance(app.messages[8], BindingActionRequested)
    assert (app.messages[8].action, app.messages[8].binding_id) == ("delete", binding.id)
    assert isinstance(app.messages[9], BindingActionRequested)
    assert (app.messages[9].action, app.messages[9].binding_id) == ("enable", disabled_binding.id)


@pytest.mark.asyncio
async def test_occurrence_scope_modal_edit_and_delete_buttons_keys_and_safe_cancel():
    assert issubclass(CalendarOccurrenceScopeModal, _CalendarSafeModal)
    assert CalendarOccurrenceScopeModal.SAFE_MODAL_CONTENT == "#calendar-scope-modal"

    # Edit mode: button clicks ("single", "following", "series", None)
    for btn_id, expected in (
        ("#calendar-scope-single", "single"),
        ("#calendar-scope-following", "following"),
        ("#calendar-scope-series", "series"),
        ("#calendar-scope-cancel", None),
    ):
        results: list[object] = []
        app = _ModalHostApp()
        async with app.run_test(size=(120, 40)) as pilot:
            modal = CalendarOccurrenceScopeModal(
                mode="edit",
                item_title="[bold]Weekly Sync[/bold]",
                occurrence_label="2026-12-15 17:00 UTC",
            )
            app.push_screen(modal, callback=results.append)
            await pilot.pause()
            assert "[bold]Weekly Sync[/bold]" in str(
                modal.query_one("#calendar-scope-item-title", Static).render()
            )
            await pilot.click(btn_id)
            await pilot.pause()
        assert results == [expected]

    # Edit mode: single-key shortcuts 1/2/3 and Escape
    for key, expected in (("1", "single"), ("2", "following"), ("3", "series"), ("escape", None)):
        results = []
        app = _ModalHostApp()
        async with app.run_test(size=(120, 40)) as pilot:
            modal = CalendarOccurrenceScopeModal(
                mode="edit",
                item_title="Weekly Sync",
                occurrence_label="2026-12-15 17:00 UTC",
            )
            app.push_screen(modal, callback=results.append)
            await pilot.pause()
            await pilot.press(key)
            await pilot.pause()
        assert results == [expected]

    # Edit mode: backdrop click safely dismisses None
    styled_app = _StyledCalendarModalHostApp()
    async with styled_app.run_test(size=(120, 40)) as pilot:
        modal = CalendarOccurrenceScopeModal(
            mode="edit",
            item_title="Weekly Sync",
            occurrence_label="2026-12-15 17:00 UTC",
        )
        styled_app.push_screen(modal, callback=styled_app.results.append)
        await pilot.pause()
        await pilot.click(offset=(1, 1))
        await pilot.pause()
    assert styled_app.results == [None]

    # Delete mode: no "following" button; 1 -> single, 2 -> series, 3 ignored, Escape -> None
    for key, expected in (("1", "single"), ("2", "series"), ("escape", None)):
        results = []
        app = _ModalHostApp()
        async with app.run_test(size=(120, 40)) as pilot:
            modal = CalendarOccurrenceScopeModal(
                mode="delete",
                item_title="Weekly Sync",
                occurrence_label="2026-12-15 17:00 UTC",
            )
            app.push_screen(modal, callback=results.append)
            await pilot.pause()
            assert len(modal.query("#calendar-scope-following")) == 0
            if key == "escape":
                await pilot.press("3")
                await pilot.pause()
                assert results == []
            await pilot.press(key)
            await pilot.pause()
        assert results == [expected]


@pytest.mark.asyncio
async def test_item_modal_single_scope_unlocks_and_prefills_clicked_occurrence():
    cal = CalendarResponse.model_validate(CALENDAR_RESPONSE)
    occurrence = CalendarViewItemResponse.model_validate(
        {
            "id": "calendar_item:10:occ:2",
            "title": "Weekly Standup",
            "kind": "event",
            "source_owner": "tldw",
            "start_at": "2026-12-15T17:00:00+00:00",
            "end_at": "2026-12-15T18:00:00+00:00",
            "due_at": None,
            "calendar_id": cal.id,
            "calendar_item_id": 10,
            "description": "Standup",
            "location": "Room 1",
            "all_day": False,
            "status": "confirmed",
            "local_tags": ["team"],
            "read_only_reason": None,
            "recurrence_id": 1,
            "occurrence_index": 2,
            "metadata": {
                "timezone": "UTC",
                "item_start_at": "2026-12-01T17:00:00+00:00",
            },
        }
    )
    results: list[object] = []
    app = _ModalHostApp()
    async with app.run_test(size=(120, 40)) as pilot:
        modal = CalendarItemModal(
            calendars=[cal],
            editing_item=occurrence,
            edit_scope="single",
        )
        app.push_screen(modal, callback=results.append)
        await pilot.pause()

        assert modal.query_one("#calendar-item-start", Input).disabled is False
        assert modal.query_one("#calendar-item-end", Input).disabled is False
        assert modal.query_one("#calendar-item-due", Input).disabled is False
        assert modal.query_one("#calendar-item-kind", Select).disabled is False
        assert modal.query_one("#calendar-item-all-day").disabled is False
        assert modal.query_one("#calendar-item-start", Input).value == "2026-12-15T17:00:00+00:00"
        assert modal.query_one("#calendar-item-end", Input).value == "2026-12-15T18:00:00+00:00"
        assert len(modal.query("#calendar-item-rrule")) == 0
        assert "Edit Single Occurrence" in str(modal.query_one(".dialog-title", Static).render())
        assert modal.query_one("#calendar-item-occurrence-banner", Static) is not None

        modal.query_one("#calendar-item-title", Input).value = "Moved Standup"
        modal.query_one("#calendar-item-start", Input).value = "2026-12-15T19:00:00+00:00"
        await _submit_modal(pilot, modal)

    assert len(results) == 1
    patch = results[0]
    assert isinstance(patch, CalendarItemUpdateRequest)
    dumped = patch.model_dump(exclude_unset=True)
    assert dumped == {
        "title": "Moved Standup",
        "start_at": "2026-12-15T19:00:00+00:00",
    }


@pytest.mark.asyncio
async def test_item_modal_following_scope_prefills_todo_occurrence_and_emits_rrule_override():
    cal = CalendarResponse.model_validate(CALENDAR_RESPONSE)
    todo_occurrence = CalendarViewItemResponse.model_validate(
        {
            "id": "calendar_item:20:occ:1",
            "title": "Submit Weekly Status",
            "kind": "todo",
            "source_owner": "tldw",
            "start_at": None,
            "end_at": None,
            "due_at": "2026-12-18T17:00:00+00:00",
            "calendar_id": cal.id,
            "calendar_item_id": 20,
            "all_day": False,
            "status": "needs_action",
            "local_tags": [],
            "recurrence_id": 2,
            "occurrence_index": 1,
            "metadata": {
                "timezone": "UTC",
                "item_due_at": "2026-12-11T17:00:00+00:00",
            },
        }
    )
    results: list[object] = []
    app = _ModalHostApp()
    async with app.run_test(size=(120, 40)) as pilot:
        modal = CalendarItemModal(
            calendars=[cal],
            editing_item=todo_occurrence,
            edit_scope="following",
        )
        app.push_screen(modal, callback=results.append)
        await pilot.pause()

        assert modal.query_one("#calendar-item-due", Input).disabled is False
        assert modal.query_one("#calendar-item-due", Input).value == "2026-12-18T17:00:00+00:00"
        assert "Edit This and Following Occurrences" in str(
            modal.query_one(".dialog-title", Static).render()
        )
        assert modal.query_one("#calendar-item-occurrence-banner", Static) is not None
        rrule_input = modal.query_one("#calendar-item-rrule", Input)
        rrule_input.value = "FREQ=WEEKLY;BYDAY=TH"
        modal.query_one("#calendar-item-due", Input).value = "2026-12-17T17:00:00+00:00"
        await _submit_modal(pilot, modal)

    assert len(results) == 1
    patch = results[0]
    assert isinstance(patch, CalendarItemUpdateRequest)
    assert patch.due_at == "2026-12-17T17:00:00+00:00"
    assert patch.recurrence is not None
    assert patch.recurrence.rrule == "FREQ=WEEKLY;BYDAY=TH"
    assert patch.recurrence.timezone == "UTC"

    # Leaving RRULE blank on following scope omits recurrence from the sparse patch
    blank_results: list[object] = []
    app_blank = _ModalHostApp()
    async with app_blank.run_test(size=(120, 40)) as pilot:
        modal = CalendarItemModal(
            calendars=[cal],
            editing_item=todo_occurrence,
            edit_scope="following",
        )
        app_blank.push_screen(modal, callback=blank_results.append)
        await pilot.pause()
        modal.query_one("#calendar-item-title", Input).value = "Submit Weekly Report"
        await _submit_modal(pilot, modal)

    assert len(blank_results) == 1
    blank_patch = blank_results[0]
    assert isinstance(blank_patch, CalendarItemUpdateRequest)
    assert blank_patch.model_dump(exclude_unset=True) == {"title": "Submit Weekly Report"}


@pytest.mark.asyncio
async def test_item_modal_series_scope_shows_capability_notice_and_stays_locked():
    view = CalendarViewResponse.model_validate(CALENDAR_VIEW_RESPONSE)
    cal = CalendarResponse.model_validate(CALENDAR_RESPONSE)
    occurrence = view.items[0]

    app = _ModalHostApp()
    async with app.run_test(size=(120, 40)) as pilot:
        modal = CalendarItemModal(
            calendars=[cal],
            editing_item=occurrence,
            edit_scope="series",
            capability_notice="Connected server supports series-level edits only.",
        )
        app.push_screen(modal)
        await pilot.pause()

        assert modal.query_one("#calendar-item-start", Input).disabled is True
        banner_text = str(modal.query_one("#calendar-item-occurrence-banner", Static).render())
        assert "Connected server supports series-level edits only." in banner_text
        assert len(modal.query("#calendar-item-rrule")) == 0


@pytest.mark.asyncio
async def test_item_modal_inline_rrule_validation_dirty_tracking_and_invalid_args():
    cal = CalendarResponse.model_validate(CALENDAR_RESPONSE)

    with pytest.raises(ValueError):
        CalendarOccurrenceScopeModal(mode="invalid", item_title="Test")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CalendarItemModal(calendars=[cal], edit_scope="invalid")  # type: ignore[arg-type]

    todo_occurrence = CalendarViewItemResponse.model_validate(
        {
            "id": "calendar_item:20:occ:1",
            "title": "Submit Weekly Status",
            "kind": "todo",
            "source_owner": "tldw",
            "start_at": None,
            "end_at": None,
            "due_at": "2026-12-18T17:00:00+00:00",
            "calendar_id": cal.id,
            "calendar_item_id": 20,
            "all_day": False,
            "status": "needs_action",
            "local_tags": [],
            "recurrence_id": 2,
            "occurrence_index": 1,
            "metadata": {"timezone": "UTC"},
        }
    )

    # Following scope: invalid & complex RRULEs fail inline without dismissing;
    # changing only RRULE marks form dirty.
    following_results: list[object] = []
    app = _ModalHostApp()
    async with app.run_test(size=(120, 40)) as pilot:
        modal = CalendarItemModal(
            calendars=[cal],
            editing_item=todo_occurrence,
            edit_scope="following",
        )
        app.push_screen(modal, callback=following_results.append)
        await pilot.pause()

        assert modal._is_dirty() is False
        rrule_input = modal.query_one("#calendar-item-rrule", Input)
        rrule_input.value = "NOT_A_VALID_RRULE"
        assert modal._is_dirty() is True
        await _submit_modal(pilot, modal)
        assert following_results == []
        assert app.screen is modal
        assert str(modal.query_one("#calendar-item-error", Static).render()).strip() != ""

        rrule_input.value = "FREQ=MONTHLY;BYSETPOS=1"
        await _submit_modal(pilot, modal)
        assert following_results == []
        assert app.screen is modal
        assert str(modal.query_one("#calendar-item-error", Static).render()).strip() != ""

        rrule_input.value = "FREQ=WEEKLY;BYDAY=FR"
        await _submit_modal(pilot, modal)

    assert len(following_results) == 1
    patch = following_results[0]
    assert isinstance(patch, CalendarItemUpdateRequest)
    assert patch.recurrence is not None
    assert patch.recurrence.rrule == "FREQ=WEEKLY;BYDAY=FR"

    # Create mode: syntactically invalid RRULE fails inline, while complex clause stays allowed
    create_results: list[object] = []
    app_create = _ModalHostApp()
    async with app_create.run_test(size=(120, 40)) as pilot:
        modal_create = CalendarItemModal(calendars=[cal])
        app_create.push_screen(modal_create, callback=create_results.append)
        await pilot.pause()

        modal_create.query_one("#calendar-item-title", Input).value = "Monthly Board"
        modal_create.query_one("#calendar-item-start", Input).value = "2026-12-10T10:00:00+00:00"
        modal_create.query_one("#calendar-item-rrule", Input).value = "NOT_A_VALID_RRULE"
        await _submit_modal(pilot, modal_create)
        assert create_results == []
        assert app_create.screen is modal_create
        assert str(modal_create.query_one("#calendar-item-error", Static).render()).strip() != ""

        modal_create.query_one("#calendar-item-rrule", Input).value = "FREQ=MONTHLY;BYSETPOS=1"
        await _submit_modal(pilot, modal_create)

    assert len(create_results) == 1
    created = create_results[0]
    assert isinstance(created, CalendarItemCreateRequest)
    assert created.recurrence is not None
    assert created.recurrence.rrule == "FREQ=MONTHLY;BYSETPOS=1"
