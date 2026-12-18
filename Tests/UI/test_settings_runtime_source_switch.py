"""Server-switch save flow writes the token to the credential store eagerly."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from textual.app import App
from textual.widgets import Button, Input, Static

from tldw_chatbook.Sync_Interop.sync_state import SyncV2EnrollmentError
from tldw_chatbook.UI.Screens import settings_screen
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.Widgets.Settings_Widgets.server_switch_modal import ServerSwitchModal
from tldw_chatbook.Widgets.state_checkbox import StateCheckbox


@pytest.fixture(autouse=True)
def _saved_server_config(monkeypatch):
    monkeypatch.setattr(settings_screen, "save_settings_to_cli_config", lambda _: True)
    monkeypatch.setattr(settings_screen, "load_settings", lambda **_: {})


def _fake_self(app, server_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        app_instance=app,
        app=app,
        _runtime_source_state=lambda: SimpleNamespace(active_server_id=server_id),
        _refresh_manual_sync_rows=lambda: None,
        _active_workspace_record=lambda: None,
        _active_sync_scope=lambda *args: {
            "server_profile_id": server_id,
            "authenticated_principal_id": "user-a",
            "workspace_scope": "workspace-default",
        },
        _manual_sync_setup_issue=None,
    )


def _fake_app(*, switched: bool = True) -> tuple:
    app = SimpleNamespace()

    async def _switch(*args, **kwargs):
        return switched

    app.handle_runtime_backend_changed = MagicMock(side_effect=_switch)
    notified: list[tuple[str, str]] = []
    app.notify = lambda message, severity="information": notified.append(
        (severity, message)
    )
    provider = MagicMock()
    provider.store_static_server_credential = MagicMock(return_value="bearer_token")
    app.server_context_provider = provider
    app.sync_scope_service = None
    return app, notified, provider


def test_switch_persists_token_to_credential_store():
    app, _notified, provider = _fake_app()
    fake = _fake_self(app, "https://server.example.com/api")

    asyncio.run(
        SettingsScreen._perform_runtime_source_switch(
            fake,
            {
                "action": "activate",
                "base_url": "https://server.example.com/api",
                "auth_token": "tok-123",
            },
        )
    )

    provider.store_static_server_credential.assert_called_once_with(
        "https://server.example.com/api", "tok-123"
    )


def test_switch_notifies_when_keyring_write_fails():
    app, notified, provider = _fake_app()
    provider.store_static_server_credential.side_effect = RuntimeError("boom")
    fake = _fake_self(app, "https://server.example.com/api")

    asyncio.run(
        SettingsScreen._perform_runtime_source_switch(
            fake,
            {
                "action": "activate",
                "base_url": "https://server.example.com/api",
                "auth_token": "tok-123",
            },
        )
    )

    assert any(
        severity == "warning" and "keyring" in message for severity, message in notified
    )


def test_switch_without_token_skips_credential_store():
    app, _notified, provider = _fake_app()
    fake = _fake_self(app, "https://server.example.com/api")

    asyncio.run(
        SettingsScreen._perform_runtime_source_switch(
            fake,
            {
                "action": "activate",
                "base_url": "https://server.example.com/api",
                "auth_token": "",
            },
        )
    )

    provider.store_static_server_credential.assert_not_called()


def test_activate_server_requires_separate_sync_consent():
    app, _notified, _provider = _fake_app()
    prepare = AsyncMock()
    app.sync_scope_service = SimpleNamespace(prepare_sync_v2_profile_mode=prepare)
    fake = _fake_self(app, "server-a")

    asyncio.run(
        SettingsScreen._perform_runtime_source_switch(
            fake,
            {"action": "activate", "base_url": "https://server.example.com"},
        )
    )

    app.handle_runtime_backend_changed.assert_called_once()
    prepare.assert_not_called()


@pytest.mark.asyncio
async def test_approved_activation_enrolls_the_same_scope_used_by_manual_sync():
    app, notified, _provider = _fake_app()
    prepare = AsyncMock()
    app.sync_scope_service = SimpleNamespace(prepare_sync_v2_profile_mode=prepare)
    fake = _fake_self(app, "server-a")

    await SettingsScreen._perform_runtime_source_switch(
        fake,
        {
            "action": "activate",
            "base_url": "https://server.example.com",
            "approve_server_trusted_sync": True,
        },
    )

    prepare.assert_awaited_once()
    for key, value in fake._active_sync_scope().items():
        assert prepare.await_args.kwargs[key] == value
    assert prepare.await_args.kwargs["encryption_policy"] == "server_trusted_v1"
    assert prepare.await_args.kwargs["enrollment_only"] is True
    assert any("preview is available" in message for _, message in notified)


@pytest.mark.asyncio
async def test_manual_sync_keeps_policy_refusal_visible_after_preview_refresh():
    app, _notified, _provider = _fake_app()
    refusal = "Manual Sync is unavailable. The server does not advertise ready server-trusted encryption."
    app.sync_scope_service = SimpleNamespace(
        prepare_sync_v2_profile_mode=AsyncMock(
            side_effect=SyncV2EnrollmentError(refusal)
        )
    )
    app.manual_sync_control_service = SimpleNamespace(
        preview=MagicMock(), run_once=AsyncMock()
    )
    fake = _fake_self(app, "server-a")
    applied_rows = []
    fake._apply_manual_sync_rows = applied_rows.append

    await SettingsScreen._perform_runtime_source_switch(
        fake,
        {
            "action": "activate",
            "base_url": "https://server.example.com",
            "approve_server_trusted_sync": True,
        },
    )

    rows = dict(SettingsScreen._manual_sync_rows(fake))
    assert rows["Manual sync status"] == "blocked"
    assert rows["Manual sync preview"] == refusal
    app.manual_sync_control_service.preview.assert_not_called()

    await SettingsScreen._run_manual_sync_once(fake)

    assert dict(applied_rows[-1])["Manual sync result"] == refusal
    app.manual_sync_control_service.run_once.assert_not_awaited()


@pytest.mark.asyncio
async def test_server_switch_modal_allows_explicit_consent_at_80_by_24():
    app = App()
    modal = ServerSwitchModal(current_base_url="https://server.example.com")
    decisions = []
    async with app.run_test(size=(80, 24)) as pilot:
        await app.push_screen(modal, decisions.append)
        consent = modal.query_one("#server-switch-sync-consent", StateCheckbox)
        assert consent.value is False
        consent.focus()
        await pilot.press("space")
        modal.query_one("#server-switch-modal").scroll_end(animate=False)
        await pilot.pause()
        modal.query_one("#server-switch-activate", Button).focus()
        await pilot.pause()
        assert await pilot.click("#server-switch-activate")
        await pilot.pause()

    assert decisions[0]["approve_server_trusted_sync"] is True


@pytest.mark.parametrize(
    "status, expected_title",
    [
        ("preview-only", None),
        ("blocked", None),
        ("setup", "Prepare Notes organization"),
    ],
)
def test_manual_sync_action_only_offers_supported_operations(status, expected_title):
    app, _notified, _provider = _fake_app()
    app.push_screen = MagicMock()
    fake = _fake_self(app, "server-a")
    fake.manual_sync_rows = (("Manual sync status", status),)
    fake._manual_sync_action = lambda: SettingsScreen._manual_sync_action(fake)

    SettingsScreen.handle_manual_sync_run(fake, MagicMock())

    if expected_title is None:
        app.push_screen.assert_not_called()
    else:
        dialog = app.push_screen.call_args.args[0]
        assert dialog.title == expected_title
        assert "adoption conflicts" in dialog.message


# --- TASK-34100.4.1 review r2, item 1: the modal never holds `enc:` ----------
#
# Settings ▸ Overview ▸ Switch Source / Server prefilled the masked API-token
# field with the raw `[tldw_api] auth_token`. With a still-encrypted saved
# token the field looked configured, Test Connection sent the ciphertext as
# `X-API-KEY`, and Activate saved it back (item 1b: a blank field now keeps
# the saved token instead of wiping it). The value is read in
# settings_screen.py and sent by server_switch_modal.py, so the AC#3 static
# check (per module) cannot see this path; these tests pin it.

_STILL_ENCRYPTED_TOKEN_COPY = (
    "Saved API key is still encrypted — enter a new one to replace it, "
    "or leave this empty to keep it."
)
_FAKE_TOKEN = "tldw-fake-token-for-tests"


def _encrypted_fake_token() -> str:
    from tldw_chatbook.Utils.config_encryption import ConfigEncryption

    return ConfigEncryption().encrypt_value(_FAKE_TOKEN, "stranded-master-pw")


def _switch_screen_self(auth_token: str) -> SimpleNamespace:
    pushed: list = []
    app = SimpleNamespace(
        app_config={
            "COMPREHENSIVE_CONFIG_RAW": {
                "tldw_api": {
                    "base_url": "http://127.0.0.1:9",
                    "auth_token": auth_token,
                }
            }
        },
        push_screen=lambda screen, callback=None: pushed.append(screen),
    )
    return SimpleNamespace(
        app_instance=app,
        app=app,
        pushed=pushed,
        _runtime_source_state=lambda: SimpleNamespace(
            active_source="local",
            last_known_server_label="",
            active_server_id="",
        ),
        _handle_runtime_source_switch_result=lambda result: None,
    )


def _open_switch_modal(auth_token: str) -> ServerSwitchModal:
    fake = _switch_screen_self(auth_token)
    SettingsScreen.handle_switch_runtime_source(fake, MagicMock())
    (modal,) = fake.pushed
    return modal


def test_switch_modal_is_not_handed_a_still_encrypted_saved_token(monkeypatch):
    from tldw_chatbook.Widgets.Settings_Widgets import server_switch_modal

    handed: list[dict] = []

    class _RecordingModal:
        def __init__(self, **kwargs):
            handed.append(kwargs)

    monkeypatch.setattr(server_switch_modal, "ServerSwitchModal", _RecordingModal)
    ciphertext = _encrypted_fake_token()
    assert ciphertext.startswith("enc:")

    SettingsScreen.handle_switch_runtime_source(
        _switch_screen_self(ciphertext), MagicMock()
    )

    (kwargs,) = handed
    assert not any("enc:" in str(value) for value in kwargs.values())
    assert kwargs["current_auth_token"] == ""
    assert kwargs["saved_auth_token_encrypted"] is True


def test_switch_modal_is_handed_a_plain_saved_token_unchanged(monkeypatch):
    from tldw_chatbook.Widgets.Settings_Widgets import server_switch_modal

    handed: list[dict] = []

    class _RecordingModal:
        def __init__(self, **kwargs):
            handed.append(kwargs)

    monkeypatch.setattr(server_switch_modal, "ServerSwitchModal", _RecordingModal)

    SettingsScreen.handle_switch_runtime_source(
        _switch_screen_self(_FAKE_TOKEN), MagicMock()
    )

    (kwargs,) = handed
    assert kwargs["current_auth_token"] == _FAKE_TOKEN
    assert kwargs.get("saved_auth_token_encrypted", False) is False


def _record_switch_modal_requests(monkeypatch) -> list[httpx.Request]:
    """Route the modal's Test Connection through a recording transport.

    The egress pre-check is bypassed so the request is captured: on this base
    `origin_set(origin_of(url))` raises AttributeError for every URL, so the
    real Test sends nothing at all (filed separately).
    """
    from tldw_chatbook.Widgets.Settings_Widgets import server_switch_modal

    sent: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200 if request.method == "GET" else 422)

    class _RecordingClient(httpx.AsyncClient):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(_handler)
            super().__init__(*args, **kwargs)

    async def _allow(*_args, **_kwargs):
        return None

    monkeypatch.setattr(
        server_switch_modal,
        "httpx",
        SimpleNamespace(AsyncClient=_RecordingClient, HTTPError=httpx.HTTPError),
    )
    monkeypatch.setattr(server_switch_modal, "origin_set", lambda *_a: frozenset())
    monkeypatch.setattr(server_switch_modal, "check_url_or_raise_async", _allow)
    return sent


async def _press_test_and_activate(modal: ServerSwitchModal) -> tuple[str, dict]:
    app = App()
    decisions: list = []
    async with app.run_test(size=(120, 40)) as pilot:
        await app.push_screen(modal, decisions.append)
        await pilot.pause()
        modal.handle_test_pressed(MagicMock())
        await app.workers.wait_for_complete()
        await pilot.pause()
        token_value = modal.query_one("#server-switch-token", Input).value
        modal.handle_activate_pressed(MagicMock())
        await pilot.pause()
    return token_value, decisions[0]


@pytest.mark.asyncio
async def test_switch_modal_never_sends_or_saves_a_still_encrypted_token(monkeypatch):
    sent = _record_switch_modal_requests(monkeypatch)
    modal = _open_switch_modal(_encrypted_fake_token())

    token_value, decision = await _press_test_and_activate(modal)

    assert sent, "Test Connection made no request; the recorder saw nothing"
    for request in sent:
        assert not any("enc:" in value for value in request.headers.values())
        assert "x-api-key" not in request.headers
    assert "auth_token" not in decision
    assert decision["keep_saved_auth_token"] is True
    assert token_value == ""


@pytest.mark.asyncio
async def test_switch_modal_shows_the_still_encrypted_copy_by_the_token_field():
    app = App()
    modal = _open_switch_modal(_encrypted_fake_token())
    async with app.run_test(size=(120, 40)) as pilot:
        await app.push_screen(modal)
        await pilot.pause()
        note = modal.query_one("#server-switch-token-note", Static)
        assert str(note.render()) == _STILL_ENCRYPTED_TOKEN_COPY
        assert modal.query_one("#server-switch-token", Input).value == ""


@pytest.mark.asyncio
async def test_switch_modal_constructed_with_ciphertext_still_holds_none():
    app = App()
    modal = ServerSwitchModal(
        current_base_url="http://127.0.0.1:9",
        current_auth_token=_encrypted_fake_token(),
    )
    async with app.run_test(size=(120, 40)) as pilot:
        await app.push_screen(modal)
        await pilot.pause()
        assert modal.query_one("#server-switch-token", Input).value == ""
        assert modal.query("#server-switch-token-note")


@pytest.mark.asyncio
async def test_switch_modal_sends_a_plain_saved_token_as_x_api_key(monkeypatch):
    # Control: the recorder does see the header, so the encrypted case's
    # "no X-API-KEY" is not vacuous. No still-encrypted note for a plain token.
    sent = _record_switch_modal_requests(monkeypatch)
    modal = _open_switch_modal(_FAKE_TOKEN)

    token_value, decision = await _press_test_and_activate(modal)

    assert token_value == _FAKE_TOKEN
    assert [r.headers.get("x-api-key") for r in sent if r.method == "POST"] == [
        _FAKE_TOKEN
    ]
    assert decision["auth_token"] == _FAKE_TOKEN
    assert "keep_saved_auth_token" not in decision
    assert not modal.query("#server-switch-token-note")


# --- TASK-34100.4.1 review r2, item 1b: a blank field keeps the saved token --
#
# The token field starts empty when the saved token is still encrypted. A user
# who opens the modal only to change the URL must not wipe that token: in a
# locked session (encryption on, never unlocked) a later unlock could still
# read it. Only a token the user types is written. These run the real config
# write against a selected scratch profile and compare the token by hash.

_NEW_FAKE_TOKEN = "tldw-fake-replacement-token"
_NEW_URL = "http://127.0.0.1:19"


def _select_server_config(tmp_path, monkeypatch, token: str, *, encryption_on: bool):
    from Tests.Backup_Recovery.config_test_support import select_config_source

    config_file = tmp_path / "config.toml"
    source = select_config_source(monkeypatch, config_file)
    seed = (
        "[tldw_api]\n"
        'base_url = "http://127.0.0.1:9"\n'
        f'auth_token = "{token}"\n'
    )
    if encryption_on:
        seed += "\n[encryption]\nenabled = true\n"
    config_file.write_text(seed, encoding="utf-8")
    source.load_settings(force_reload=True)
    monkeypatch.setattr(
        settings_screen, "save_settings_to_cli_config", source.save_settings_to_cli_config
    )
    return config_file


def _saved_tldw_api(config_file) -> tuple[str, str]:
    """Return (base_url, sha256 of auth_token) without exposing the token."""
    import hashlib
    import tomllib

    section = tomllib.loads(config_file.read_text(encoding="utf-8"))["tldw_api"]
    token = str(section.get("auth_token", ""))
    return section["base_url"], hashlib.sha256(token.encode("utf-8")).hexdigest()


async def _activate_from_modal(
    modal: ServerSwitchModal, *, url: str, token: str | None = None
) -> dict:
    app = App()
    decisions: list = []
    async with app.run_test(size=(120, 40)) as pilot:
        await app.push_screen(modal, decisions.append)
        await pilot.pause()
        modal.query_one("#server-switch-url", Input).value = url
        if token is not None:
            modal.query_one("#server-switch-token", Input).value = token
        modal.handle_activate_pressed(MagicMock())
        await pilot.pause()
    return decisions[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "encryption_on", [True, False], ids=["encryption-on-locked", "encryption-off-stranded"]
)
async def test_activate_with_a_blank_field_keeps_a_still_encrypted_saved_token(
    tmp_path, monkeypatch, encryption_on
):
    ciphertext = _encrypted_fake_token()
    config_file = _select_server_config(
        tmp_path, monkeypatch, ciphertext, encryption_on=encryption_on
    )
    _url_before, token_hash_before = _saved_tldw_api(config_file)
    app, _notified, provider = _fake_app()

    decision = await _activate_from_modal(_open_switch_modal(ciphertext), url=_NEW_URL)
    await SettingsScreen._perform_runtime_source_switch(
        _fake_self(app, "server-a"), decision
    )

    url_after, token_hash_after = _saved_tldw_api(config_file)
    assert url_after == _NEW_URL
    assert token_hash_after == token_hash_before
    provider.store_static_server_credential.assert_not_called()


@pytest.mark.asyncio
async def test_activate_with_a_typed_token_replaces_a_still_encrypted_saved_token(
    tmp_path, monkeypatch
):
    ciphertext = _encrypted_fake_token()
    config_file = _select_server_config(
        tmp_path, monkeypatch, ciphertext, encryption_on=False
    )
    app, _notified, provider = _fake_app()

    decision = await _activate_from_modal(
        _open_switch_modal(ciphertext), url=_NEW_URL, token=_NEW_FAKE_TOKEN
    )
    await SettingsScreen._perform_runtime_source_switch(
        _fake_self(app, "server-a"), decision
    )

    import hashlib

    url_after, token_hash_after = _saved_tldw_api(config_file)
    assert url_after == _NEW_URL
    assert token_hash_after == hashlib.sha256(_NEW_FAKE_TOKEN.encode()).hexdigest()
    provider.store_static_server_credential.assert_called_once_with(
        "server-a", _NEW_FAKE_TOKEN
    )
