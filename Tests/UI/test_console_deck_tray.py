"""TDD tests for priority-multiplexed ConsoleDeckTray and per-item attachment chips (ADR-376 Task 6)."""

from __future__ import annotations

import time
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from textual.app import App
from textual.widgets import Button, Static, Tooltip

from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

from Tests.UI.consolidated_css import APP_STYLESHEETS
from Tests.UI.test_console_dictation import _mounted_console, _ready_host
from Tests.UI.test_console_native_chat_flow import _select_llamacpp_console
from Tests.UI.test_product_maturity_gate1_core_loop_screen_adaptation import (
    ConsoleHarness,
)
from tldw_chatbook.Chat.attachment_core import PendingAttachment
from tldw_chatbook.Chat.citation_evidence_models import EvidenceBundle, EvidenceReference
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_dispatch_checkpoint import ConsoleDispatchCheckpointState
from tldw_chatbook.Chat.console_display_state import (
    CONSOLE_STAGED_EVIDENCE_UNSTAGE_ID,
    ConsoleAttachmentBlock,
    build_console_staged_evidence_strip_state,
)
from tldw_chatbook.Chat.console_live_work import ConsoleLiveWorkLaunch
from tldw_chatbook.Chat.console_raw_cli import RawCliRuntime
from tldw_chatbook.UI.Console_Modules.deck_tray import (
    AttachmentUndoSlot,
    ConsoleDeckTrayState,
    DeckItemKind,
    PasteChipProjection,
    derive_deck_tray_state,
    derive_raw_cli_banner_presentation,
)
from tldw_chatbook.UI.Console_Modules.dispatch_recovery import (
    DISPATCH_RECOVERY_BUSY_COPY,
    ConsoleDispatchRecoveryActionPresentation,
    ConsoleDispatchRecoveryPresentation,
)
from tldw_chatbook.UI.Console_Modules.prompt_queue import ConsolePromptQueuePresentation
from tldw_chatbook.UI.console_command_provider import ConsoleCommandProvider
from tldw_chatbook.Widgets.Console import ConsoleComposerBar
from tldw_chatbook.Widgets.Console.console_deck_tray import (
    ConsoleDeckTray,
    undo_last_deck_attachment,
)
from tldw_chatbook.Widgets.glyph_fallback import set_ascii_glyph_mode


class _CssConsoleHarness(ConsoleHarness):
    CSS_PATH = [str(path) for path in APP_STYLESHEETS]
    COMMANDS = App.COMMANDS | {ConsoleCommandProvider}


class _StandaloneTrayHost(App):
    CSS_PATH = [str(path) for path in APP_STYLESHEETS]

    def __init__(self, initial: ConsoleDeckTrayState) -> None:
        super().__init__()
        self.tray = ConsoleDeckTray(initial, id="console-deck-tray", classes="ds-panel")
        self.events: list[object] = []

    def compose(self):
        yield self.tray

    def on_console_deck_tray_deck_action_requested(self, event) -> None:
        self.events.append(event)

    def on_console_deck_tray_deck_chip_remove_requested(self, event) -> None:
        self.events.append(event)

    def on_console_deck_tray_deck_expand_toggled(self, event) -> None:
        self.events.append(event)

    def on_console_deck_tray_deck_active_item_changed(self, event) -> None:
        self.events.append(event)


def _sample_recovery_presentation(*, in_flight: bool = False) -> ConsoleDispatchRecoveryPresentation:
    return ConsoleDispatchRecoveryPresentation(
        visible=True,
        visible_copy="Interrupted turn waiting for recovery.",
        warning=DISPATCH_RECOVERY_BUSY_COPY if in_flight else "Retry response or Discard.",
        actions=(
            ConsoleDispatchRecoveryActionPresentation(
                action_id="retry_response",
                label="Retry response",
                enabled=not in_flight,
                disabled_reason="Finish current recovery" if in_flight else "",
            ),
            ConsoleDispatchRecoveryActionPresentation(
                action_id="discard",
                label="Discard",
                enabled=not in_flight,
                disabled_reason="Finish current recovery" if in_flight else "",
            ),
        ),
    )


def _sample_vision_block(model: str = "claude-2.1") -> ConsoleAttachmentBlock:
    return ConsoleAttachmentBlock(
        notice=f"{model} can't accept images",
        reason=f"Console send blocked: {model} can't accept images.",
    )


def _sample_queue_presentation(count: int = 3) -> ConsolePromptQueuePresentation:
    return ConsolePromptQueuePresentation(
        revision=2,
        count=count,
        send_label="Queue",
        send_enabled=True,
        send_tooltip="Queue this draft after the current turn.",
        shelf_visible=count > 0,
        state_label="Draining",
        paused=False,
        next_preview="follow up next",
        pause_label="Pause",
        primary_action="toggle-pause",
        pause_enabled=True,
    )


def _sample_staged_evidence(count: int = 4):
    bundle = EvidenceBundle(
        bundle_id="bundle-1",
        query="test query",
        source="Library Search/RAG",
        references=tuple(
            EvidenceReference(
                evidence_id=f"S{i}",
                source_id=f"doc-{i}",
                source_type="note",
                title=f"Source {i}",
                snippet=f"Snippet {i}",
                authority_label="local",
                status="available",
                source_owner="local",
            )
            for i in range(1, count + 1)
        ),
    )
    launch = ConsoleLiveWorkLaunch.from_values(
        source="Library Search/RAG",
        title="Library Search",
        payload={"evidence_bundle": bundle.to_payload()},
        status="staged",
    )
    return build_console_staged_evidence_strip_state(launch)


def _sample_attachment(name: str = "diagram.png", size: int = 420_000, *, att_id: str | None = None) -> PendingAttachment:
    return PendingAttachment(
        file_path=f"/tmp/{name}",
        display_name=name,
        file_type="image",
        insert_mode="attachment",
        data=b"\x89PNG-test",
        mime_type="image/png",
        original_size=size,
        processed_size=size,
        attachment_id=att_id or f"att-{name}",
    )


# ---------------------------------------------------------------------------
# Pure Multiplexer Unit Tests
# ---------------------------------------------------------------------------


def test_derive_deck_tray_empty_returns_hidden_state() -> None:
    state = derive_deck_tray_state(expanded=True)
    assert state == ConsoleDeckTrayState(
        items=(),
        active_item_id=None,
        top_priority=None,
        expanded=False,
        visible=False,
    )


def test_priority_order_promotes_dispatch_recovery_and_orders_all_7_tiers() -> None:
    raw_banner = derive_raw_cli_banner_presentation("armed", promoted=True)
    state = derive_deck_tray_state(
        dispatch_recovery=_sample_recovery_presentation(),
        attachment_block=_sample_vision_block(),
        raw_cli_banner=raw_banner,
        prompt_queue=_sample_queue_presentation(count=3),
        staged_evidence=_sample_staged_evidence(count=2),
        attachments=(
            _sample_attachment("alpha.png", 12_000),
            _sample_attachment("beta.png", 420_000),
        ),
        paste_chips=(PasteChipProjection("paste-1", "Pasted text", 861, 14),),
        active_item_id="staged-evidence",
        previous_top_priority=5,
        expanded=False,
    )

    assert state.visible is True
    assert state.top_priority == DeckItemKind.DISPATCH_RECOVERY
    assert [item.kind for item in state.items] == [
        DeckItemKind.DISPATCH_RECOVERY,
        DeckItemKind.ATTACHMENT_BLOCK,
        DeckItemKind.RAW_CLI_BANNER,
        DeckItemKind.PROMPT_QUEUE,
        DeckItemKind.STAGED_EVIDENCE,
        DeckItemKind.ATTACHMENT_CHIP,
        DeckItemKind.ATTACHMENT_CHIP,
        DeckItemKind.PASTE_CHIP,
    ]
    # Auto-promotion resets active item to priority #1 when higher severity arrives
    assert state.active_item_id == state.items[0].item_id


def test_preserves_user_selected_active_item_across_same_or_lower_priority_updates() -> None:
    first = derive_deck_tray_state(
        dispatch_recovery=_sample_recovery_presentation(),
        prompt_queue=_sample_queue_presentation(count=2),
        staged_evidence=_sample_staged_evidence(count=1),
        active_item_id="prompt-queue",
        previous_top_priority=1,
    )
    assert first.active_item_id == "prompt-queue"

    # Adding a lower-priority attachment keeps user's selected queue view
    second = derive_deck_tray_state(
        dispatch_recovery=_sample_recovery_presentation(),
        prompt_queue=_sample_queue_presentation(count=2),
        staged_evidence=_sample_staged_evidence(count=1),
        attachments=(_sample_attachment("late.png", 200),),
        active_item_id=first.active_item_id,
        previous_top_priority=first.top_priority,
    )
    assert second.active_item_id == "prompt-queue"

    # Removing the viewed item falls back to priority #1
    third = derive_deck_tray_state(
        dispatch_recovery=_sample_recovery_presentation(),
        prompt_queue=None,
        staged_evidence=_sample_staged_evidence(count=1),
        active_item_id=second.active_item_id,
        previous_top_priority=second.top_priority,
    )
    assert third.active_item_id == "dispatch-recovery"


def test_model_owned_vocabulary_and_cap_5_attachments() -> None:
    recovery = _sample_recovery_presentation(in_flight=True)
    attachments = tuple(_sample_attachment(f"img-{i}.png", 1024 * (i + 1)) for i in range(7))
    state = derive_deck_tray_state(
        dispatch_recovery=recovery,
        staged_evidence=_sample_staged_evidence(count=4),
        attachments=attachments,
    )

    rec_item = state.items[0]
    assert rec_item.kind is DeckItemKind.DISPATCH_RECOVERY
    assert DISPATCH_RECOVERY_BUSY_COPY in rec_item.summary_full
    assert [a.button_id for a in rec_item.actions] == [
        "console-dispatch-recovery-retry_response",
        "console-dispatch-recovery-discard",
    ]
    assert all(not a.enabled for a in rec_item.actions)
    assert rec_item.actions[0].disabled_reason == "Finish current recovery"

    ev_item = next(i for i in state.items if i.kind is DeckItemKind.STAGED_EVIDENCE)
    assert ev_item.actions[0].button_id == CONSOLE_STAGED_EVIDENCE_UNSTAGE_ID

    chips = [i for i in state.items if i.kind is DeckItemKind.ATTACHMENT_CHIP]
    assert len(chips) == 7
    assert all(
        any(a.action_id == "remove_attachment" for a in chip.actions) for chip in chips
    )


def test_raw_cli_banner_presentation_variants() -> None:
    armed = derive_raw_cli_banner_presentation("armed", promoted=True)
    unarmed = derive_raw_cli_banner_presentation("unarmed", promoted=True)
    locked = derive_raw_cli_banner_presentation("locked", promoted=True)
    hidden = derive_raw_cli_banner_presentation("armed", promoted=False)

    assert armed.visible is True and "ARMED" in armed.summary_full and armed.action_id is None
    assert unarmed.visible is True and unarmed.action_id == "raw_cli_arm" and "Arm" in unarmed.action_label
    assert locked.visible is True and locked.action_id == "raw_cli_settings" and "Settings" in locked.action_label
    assert hidden.visible is False


def test_attachment_undo_slot_5s_window_and_expiry() -> None:
    slot = AttachmentUndoSlot()
    att = _sample_attachment("alpha.png", 120)
    slot.record("s1", att, now=100.0)

    assert slot.peek("s2", now=102.0) is None
    restored = slot.take("s1", now=104.9)
    assert restored is not None and restored.attachment is att
    assert slot.peek("s1", now=104.9) is None  # single-shot

    slot.record("s1", att, now=200.0)
    assert slot.take("s1", now=205.1) is None


# ---------------------------------------------------------------------------
# Widget Unit Tests (0 / 1 / >=2 items, cycling, pills, equality guard)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_widget_zero_one_multiplexed_and_equality_guard(monkeypatch) -> None:
    empty_state = derive_deck_tray_state()
    host = _StandaloneTrayHost(empty_state)

    async with host.run_test(size=(140, 24)) as pilot:
        tray = host.tray
        await pilot.pause()
        assert tray.display is False

        # Equality-guarded no-op sync
        recompose_calls = []
        orig_refresh = tray.refresh

        def spy_refresh(*args, **kwargs):
            if kwargs.get("recompose"):
                recompose_calls.append(kwargs)
            return orig_refresh(*args, **kwargs)

        monkeypatch.setattr(tray, "refresh", spy_refresh)
        assert tray.sync_state(empty_state) is False
        assert recompose_calls == []

        # 1 item: renders directly without mux chrome (Next / Expand)
        single = derive_deck_tray_state(attachments=(_sample_attachment("solo.png", 12),))
        assert tray.sync_state(single) is True
        await pilot.pause()
        assert tray.display is True
        assert tray.region.height == 1
        assert list(tray.query("#console-deck-tray-next")) == []
        assert list(tray.query("#console-deck-tray-expand")) == []

        # Exact same state does not recompose
        recompose_calls.clear()
        assert tray.sync_state(single) is False
        assert recompose_calls == []

        # >= 2 items: collapsed 1-row mux with Next, Expand, and wide pills
        multi = derive_deck_tray_state(
            prompt_queue=_sample_queue_presentation(count=2),
            attachments=(
                _sample_attachment("first.png", 512),
                _sample_attachment("second.png", 2048),
            ),
        )
        tray.sync_state(multi)
        await pilot.pause()
        assert tray.region.height == 1
        assert len(tray.query("#console-deck-tray-next")) == 1
        assert len(tray.query("#console-deck-tray-expand")) == 1
        assert len(tray.query(".console-deck-tray-pill")) >= 1

        # Next cycles active item and posts DeckActiveItemChanged
        first_active = tray.state.active_item_id
        tray.query_one("#console-deck-tray-next", Button).press()
        await pilot.pause()
        assert tray.state.active_item_id != first_active


# ---------------------------------------------------------------------------
# Mounted ChatScreen Integration Tests
# ---------------------------------------------------------------------------


def _populate_worst_case_deck(console, composer) -> str:
    controller = console._ensure_console_chat_controller()
    store = controller.store
    session = store.create_session(ephemeral=True, activate=True)
    session_id = session.id

    user = store.append_message(session_id, role=ConsoleMessageRole.USER, content="lost turn", persist=False)
    assistant = store.append_message(session_id, role=ConsoleMessageRole.ASSISTANT, content="", persist=False)
    from Tests.Chat.test_console_dispatch_queue_recovery import _authority, _destination, _truth

    store.register_ephemeral_dispatch_recovery(
        session_id,
        user_message_id=user.id,
        assistant_message_id=assistant.id,
        preparation_id="prep-worst",
        attempt_id="att-worst",
        checkpoint_state=ConsoleDispatchCheckpointState.ACCEPTED,
        origin="manual",
        queue_entry_id=None,
        frozen_authority=_authority(),
        resolved_destination=_destination(),
        reconstructability=_truth(),
        runtime_active=True,
    )
    store.mark_dispatch_recovery_needed(session_id, assistant.id)

    snapshot = controller.prompt_queue_registry.snapshot(session_id)
    begun = controller.prompt_queue_registry.begin_chain(session_id, context_epoch=0, expected_revision=snapshot.revision)
    controller.prompt_queue_registry.admit(session_id, text="queued prompt 1", expected_revision=begun.snapshot.revision)

    console._pending_console_launch_context = ConsoleLiveWorkLaunch.from_values(
        source="Library Search/RAG",
        title="Worst Case Evidence",
        payload={"evidence_bundle": EvidenceBundle(
            bundle_id="b-worst",
            query="q",
            source="Library Search/RAG",
            references=tuple(
                EvidenceReference(
                    evidence_id=f"S{i}",
                    source_id=f"n{i}",
                    source_type="note",
                    title=f"Doc {i}",
                    snippet="body",
                    authority_label="local",
                    status="available",
                    source_owner="local",
                )
                for i in range(1, 5)
            ),
        ).to_payload()},
        status="staged",
    )
    store.add_pending_attachment(session_id, _sample_attachment("alpha.png", 42_000))
    store.add_pending_attachment(session_id, _sample_attachment("beta.png", 84_000))
    composer.load_draft("\n".join(f"line {i}" for i in range(1, 7)))
    console._sync_console_pending_launch_surfaces()
    console._sync_console_control_bar()
    return session_id


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_worst_case_deck_at_80x24_keeps_composer_onscreen_and_transcript_at_least_10_rows(
    monkeypatch,
) -> None:
    import tldw_chatbook.Chat.attachment_core as attachment_core

    monkeypatch.setattr(attachment_core, "is_vision_capable", lambda _p, _m: False)
    _app, host = _ready_host()
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=(80, 24)) as pilot:
        console = await _mounted_console(css_host, pilot)
        await _select_llamacpp_console(console)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        console._console_attachment_blocked_reason = lambda: "llama_cpp can't accept images."
        _populate_worst_case_deck(console, composer)
        await pilot.pause(0.15)

        tray = console.query_one("#console-deck-tray", ConsoleDeckTray)
        transcript = console.query_one("#console-transcript-surface")
        footer = console.query_one(AppFooterStatus)

        assert tray.display is True
        assert tray.region.height == 1
        assert composer.region.height > 0
        assert composer.region.bottom <= footer.region.y, (composer.region, footer.region)
        assert transcript.region.height >= 10, transcript.region
        # Retired competing mounts must not be present in ChatScreen
        for retired_id in (
            "#console-staged-evidence-strip",
            "#console-dispatch-recovery",
            "#console-prompt-queue",
            "#console-attachment-block",
        ):
            assert list(console.query(retired_id)) == [], retired_id


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_alt_d_expands_respects_height_caps_and_esc_collapse_first_ladder() -> None:
    _app, host = _ready_host()
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=(80, 24)) as pilot:
        console = await _mounted_console(css_host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()
        sid = store.ensure_session().id
        store.add_pending_attachment(sid, _sample_attachment("a.png", 100))
        store.add_pending_attachment(sid, _sample_attachment("b.png", 200))
        console._pending_console_launch_context = ConsoleLiveWorkLaunch.from_values(
            source="Library Search/RAG",
            title="Staged Doc",
            payload={"source_id": "n-1"},
            status="staged",
        )
        console._sync_console_pending_launch_surfaces()
        console._sync_console_control_bar()
        await pilot.pause(0.1)

        tray = console.query_one("#console-deck-tray", ConsoleDeckTray)
        assert tray.state.expanded is False
        assert tray.region.height == 1

        await pilot.press("alt+d")
        await pilot.pause(0.1)
        assert tray.state.expanded is True
        assert tray.region.height <= 4
        assert len(tray.query("#console-deck-tray-scroll")) == 1

        # Esc collapse-first ladder: focus inside expanded tray collapses on first Esc, returns to composer on second
        collapse_btn = tray.query_one("#console-deck-tray-collapse", Button)
        collapse_btn.focus()
        await pilot.pause()
        assert tray in css_host.focused.ancestors_with_self

        await pilot.press("escape")
        await pilot.pause(0.1)
        assert tray.state.expanded is False
        assert tray.region.height == 1
        assert tray in css_host.focused.ancestors_with_self

        await pilot.press("escape")
        await pilot.pause(0.1)
        assert css_host.focused is composer

        # Widen to 120x40 and expand again -> max-height <= 8
        await pilot.resize_terminal(120, 40)
        await pilot.press("alt+d")
        await pilot.pause(0.1)
        assert tray.state.expanded is True
        assert tray.region.height <= 8

        labels = {label for label, _, _ in ConsoleCommandProvider._commands(None, console)}
        assert any("deck tray" in label.lower() for label in labels)


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_per_item_attachment_remove_and_5s_undo_retires_bulk_clear(monkeypatch) -> None:
    _app, host = _ready_host()
    notices: list[str] = []
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=(140, 40), notifications=True) as pilot:
        console = await _mounted_console(css_host, pilot)
        monkeypatch.setattr(
            console.app_instance,
            "notify",
            lambda msg, *a, **kw: notices.append(str(msg)),
        )
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()
        sid = store.ensure_session().id
        alpha = _sample_attachment("alpha.png", 120, att_id="att-alpha")
        beta = _sample_attachment("beta.png", 240, att_id="att-beta")
        assert store.add_pending_attachment(sid, alpha)
        assert store.add_pending_attachment(sid, beta)
        console._sync_console_control_bar()
        await pilot.pause(0.1)

        # Retired bulk clear button & hidden duplicate inline indicator
        assert list(composer.query("#console-clear-attachment")) == []
        assert not composer.query_one("#console-attachment-indicator").display

        tray = console.query_one("#console-deck-tray", ConsoleDeckTray)
        assert tray.display is True
        # Expand to access both per-item attachment [x] buttons
        await pilot.press("alt+d")
        await pilot.pause(0.1)
        remove_buttons = [
            btn for btn in tray.query(Button) if (btn.id or "").startswith("console-deck-remove-attachment-")
        ]
        assert len(remove_buttons) == 2
        remove_buttons[0].press()
        await pilot.pause(0.1)

        assert [p.display_name for p in store.pending_attachments(sid)] == ["beta.png"]
        assert any("Removed alpha.png" in n and "Undo" in n for n in notices), notices

        # Ctrl+Z / undo within 5s restores exact PendingAttachment
        await pilot.press("ctrl+z")
        await pilot.pause(0.1)
        assert [p.display_name for p in store.pending_attachments(sid)] == ["beta.png", "alpha.png"]

        # Tray remains expanded -> remove again and expire undo slot -> undo must not restore after 5s
        assert tray.state.expanded is True
        remove_buttons = [
            btn for btn in tray.query(Button) if (btn.id or "").startswith("console-deck-remove-attachment-")
        ]
        remove_buttons[0].press()
        await pilot.pause(0.1)
        assert [p.display_name for p in store.pending_attachments(sid)] == ["alpha.png"]
        console._console_deck_undo_slot._record = replace(
            console._console_deck_undo_slot._record,
            expires_at=0.0,
        )
        assert undo_last_deck_attachment(console) is False
        assert [p.display_name for p in store.pending_attachments(sid)] == ["alpha.png"]


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_narrow_raw_cli_promotes_banner_to_deck_tray_and_restores_inline_on_widen() -> None:
    _app, host = _ready_host()
    runtime = RawCliRuntime(lambda: True)
    runtime.arm()
    host.app_instance.raw_cli_runtime = runtime
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=(80, 24)) as pilot:
        console = await _mounted_console(css_host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        composer.load_draft("")
        await pilot.pause()

        for key, char in (("exclamation_mark", "!"), ("space", " "), ("l", "l"), ("s", "s")):
            composer.handle_console_key(SimpleNamespace(key=key, character=char, is_printable=True, stop=lambda: None, prevent_default=lambda: None))
        await pilot.pause(0.1)

        tray = console.query_one("#console-deck-tray", ConsoleDeckTray)
        raw_status = composer.query_one("#console-raw-cli-status", Static)
        draft = composer.query_one("#console-command-visible-text", Static)

        assert composer.has_class("console-raw-cli-danger")
        assert not raw_status.display
        assert tray.display is True
        assert any(i.kind is DeckItemKind.RAW_CLI_BANNER for i in tray.state.items)
        assert draft.content_region.width >= 32

        # Widening to 120x40 restores inline Raw CLI status and drops promoted tray banner
        await pilot.resize_terminal(120, 40)
        await pilot.pause(0.1)
        assert raw_status.display is True
        assert not any(i.kind is DeckItemKind.RAW_CLI_BANNER for i in tray.state.items)


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_control_deck_tab_order_has_zero_container_stops_and_f6_reaches_5_panes() -> None:
    _app, host = _ready_host()
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=(160, 48)) as pilot:
        console = await _mounted_console(css_host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()
        sid = store.ensure_session().id
        store.add_pending_attachment(sid, _sample_attachment("tab-test.png", 500))
        console._sync_console_control_bar()
        tray = console.query_one("#console-deck-tray", ConsoleDeckTray)
        for _ in range(40):
            if tray.display:
                break
            await pilot.pause(0.05)
        assert tray.display is True
        assert tray not in console.focus_chain

        composer.focus()
        await pilot.pause()
        visited_ids = []
        visited_tray_button = False
        for _ in range(15):
            await pilot.press("tab")
            await pilot.pause(0.03)
            focused = css_host.focused
            assert focused is not tray
            if focused.id:
                visited_ids.append(focused.id)
                assert not focused.id.startswith("nav-")
            if tray in focused.ancestors:
                visited_tray_button = True
            if focused is composer:
                break
        assert visited_tray_button is True
        assert "console-status-text" in visited_ids

        # F6 cycles 5 reading-order regions cleanly
        panes = []
        for _ in range(5):
            await pilot.press("f6")
            await pilot.pause(0.03)
            panes.append(console._console_workbench_focus_id_for_widget(css_host.focused))
        assert panes == [
            "console-top-bar",
            "console-left-rail",
            "console-transcript-surface",
            "console-right-rail",
            "console-native-composer",
        ]


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_narrow_raw_cli_arm_button_and_resume_refresh_promoted_deck_banner() -> None:
    """Clicking #console-deck-raw-cli-arm, _raw_cli_authority_changed, and on_screen_resume refresh <110-col banner."""
    from tldw_chatbook.UI.Console_Modules.wiring import _raw_cli_authority_changed

    _app, host = _ready_host()
    runtime = RawCliRuntime(lambda: True)
    host.app_instance.raw_cli_runtime = runtime
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=(95, 24)) as pilot:
        console = await _mounted_console(css_host, pilot)
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        composer.focus()
        composer.load_draft("")
        await pilot.pause()

        for key, char in (("exclamation_mark", "!"), ("space", " "), ("l", "l"), ("s", "s")):
            composer.handle_console_key(
                SimpleNamespace(
                    key=key,
                    character=char,
                    is_printable=True,
                    stop=lambda: None,
                    prevent_default=lambda: None,
                )
            )
        await pilot.pause(0.1)

        tray = console.query_one("#console-deck-tray", ConsoleDeckTray)
        arm_btn = tray.query_one("#console-deck-raw-cli-arm", Button)
        assert any(
            i.kind is DeckItemKind.RAW_CLI_BANNER and "NOT ARMED" in i.summary_full
            for i in tray.state.items
        )

        # Click [Arm...] inside #console-deck-tray and confirm modal -> immediate ARMED update (no extra keystroke)
        arm_btn.press()
        deadline = time.monotonic() + 5.0
        while (
            not (isinstance(css_host.screen, ConfirmationDialog) and css_host.screen.query("#confirm-button"))
            and time.monotonic() < deadline
        ):
            await pilot.pause(0.02)
        assert isinstance(css_host.screen, ConfirmationDialog)
        css_host.screen.query_one("#confirm-button", Button).press()
        deadline = time.monotonic() + 5.0
        while (not runtime.armed or isinstance(css_host.screen, ConfirmationDialog)) and time.monotonic() < deadline:
            await pilot.pause(0.02)
        await pilot.pause(0.1)

        assert runtime.armed is True
        assert any(
            i.kind is DeckItemKind.RAW_CLI_BANNER and "ARMED" in i.summary_full and "NOT ARMED" not in i.summary_full
            for i in tray.state.items
        )
        assert list(tray.query("#console-deck-raw-cli-arm")) == []

        # _raw_cli_authority_changed alone (e.g. disarming without modal resume or keystroke) refreshes tray
        runtime.disarm()
        _raw_cli_authority_changed(console)
        await pilot.pause(0.05)
        assert any(
            i.kind is DeckItemKind.RAW_CLI_BANNER and "NOT ARMED" in i.summary_full
            for i in tray.state.items
        )
        assert len(tray.query("#console-deck-raw-cli-arm")) == 1

        # on_screen_resume (returning from Settings) refreshes LOCKED -> ARMED immediately
        console.app_instance.raw_cli_runtime = RawCliRuntime(lambda: False)
        _raw_cli_authority_changed(console)
        await pilot.pause(0.05)
        assert any(
            i.kind is DeckItemKind.RAW_CLI_BANNER and "LOCKED" in i.summary_full
            for i in tray.state.items
        )
        assert len(tray.query("#console-deck-raw-cli-settings")) == 1

        unlocked_armed = RawCliRuntime(lambda: True)
        unlocked_armed.arm()
        console.app_instance.raw_cli_runtime = unlocked_armed
        console.on_screen_resume()
        await pilot.pause(0.1)
        assert any(
            i.kind is DeckItemKind.RAW_CLI_BANNER and "ARMED" in i.summary_full and "NOT ARMED" not in i.summary_full
            for i in tray.state.items
        )
        assert list(tray.query("#console-deck-raw-cli-settings")) == []


@pytest.mark.asyncio
async def test_deck_tray_button_tooltips_and_pills_escape_rich_markup() -> None:
    """User-supplied [tag] strings in filenames/paste labels are escaped in tooltips and safe in pills."""
    evil_name = "[red]evil[/].png"
    evil_paste = "[blue]snippet[/]"
    att = _sample_attachment(evil_name, 512, att_id="att-evil")
    paste = PasteChipProjection("p-evil", evil_paste, 320, 4, origin="paste")

    # 1) Attachment active -> remove button tooltip escapes [red]evil[/] cleanly
    state_att_active = derive_deck_tray_state(
        prompt_queue=_sample_queue_presentation(count=2),
        attachments=(att,),
        paste_chips=(paste,),
        active_item_id="attachment:att-evil",
    )
    host = _StandaloneTrayHost(state_att_active)
    async with host.run_test(size=(160, 24)) as pilot:
        tray = host.tray
        await pilot.pause()

        remove_btn = tray.query_one("#console-deck-remove-attachment-att-evil-0", Button)
        assert remove_btn.tooltip is not None
        rendered_remove = Tooltip(remove_btn.tooltip).render()
        assert str(rendered_remove) == f"Remove {evil_name}"
        assert getattr(rendered_remove, "spans", []) == []

        # 2) Queue active -> attachment and paste appear as clickable wide pills; tooltips & labels preserve literal tags
        state_queue_active = derive_deck_tray_state(
            prompt_queue=_sample_queue_presentation(count=2),
            attachments=(att,),
            paste_chips=(paste,),
            active_item_id="prompt-queue",
        )
        tray.sync_state(state_queue_active)
        await pilot.pause()

        pills = list(tray.query(".console-deck-tray-pill"))
        assert len(pills) == 2
        att_pill, paste_pill = pills[0], pills[1]
        assert att_pill.tooltip is not None and paste_pill.tooltip is not None

        rendered_att_tip = Tooltip(att_pill.tooltip).render()
        assert evil_name in str(rendered_att_tip)
        assert getattr(rendered_att_tip, "spans", []) == []

        rendered_paste_tip = Tooltip(paste_pill.tooltip).render()
        assert evil_paste in str(rendered_paste_tip)
        assert getattr(rendered_paste_tip, "spans", []) == []

        assert evil_name in str(att_pill.label)
        assert evil_paste in str(paste_pill.label)


@pytest.mark.asyncio
async def test_ascii_mode_deck_tray_chrome_pure_ascii_and_preserves_filenames() -> None:
    set_ascii_glyph_mode(True)
    try:
        # Active attachment preserves arbitrary user punctuation verbatim; inactive long pill & file paste stay pure ASCII
        filename = "report…·—_[red].png"
        long_filename = "very_long_attachment_filename_over_18.png"
        state = derive_deck_tray_state(
            attachments=(
                _sample_attachment(filename, 512, att_id="att-short"),
                _sample_attachment(long_filename, 512, att_id="att-long"),
            ),
            paste_chips=(
                PasteChipProjection("p1", "run_script.py", 900, 12, origin="file"),
            ),
            active_item_id="attachment:att-short",
            expanded=False,
        )
        host = _StandaloneTrayHost(state)
        async with host.run_test(size=(160, 24)) as pilot:
            await pilot.pause()
            tray = host.tray
            # Every button label (including >18-char truncated pill & origin="file" paste pill) is pure ASCII
            pill_labels = [str(btn.label) for btn in tray.query(".console-deck-tray-pill")]
            assert len(pill_labels) == 2
            for btn in tray.query(Button):
                plain = str(btn.label)
                assert plain.isascii(), f"Non-ASCII chrome button label: {plain!r}"
            assert any("..." in lbl and "…" not in lbl for lbl in pill_labels), pill_labels
            assert any("[F] " in lbl and "📄" not in lbl for lbl in pill_labels), pill_labels

            # Header prefix & chrome separators are pure ASCII while user filename stays verbatim
            all_statics = [str(st.render()) for st in tray.query(Static) if st.display]
            joined = " ".join(all_statics)
            assert filename in joined
            assert not any(g in joined for g in ("▲", "▸", "▾", "▴", "📎", "📋", "📄", "✕"))

            # Activate file-paste item -> active summary emits [F] rather than 📄; also check raw banner + clipboard paste
            state_with_clipboard = derive_deck_tray_state(
                raw_cli_banner=derive_raw_cli_banner_presentation("armed", promoted=True),
                staged_evidence=_sample_staged_evidence(count=2),
                paste_chips=(
                    PasteChipProjection("p1", "run_script.py", 900, 12, origin="file"),
                    PasteChipProjection("p2", "Pasted text", 400, 5, origin="paste"),
                ),
                active_item_id="paste:p1",
                expanded=False,
            )
            tray.sync_state(state_with_clipboard)
            await pilot.pause()
            for btn in tray.query(Button):
                plain = str(btn.label)
                assert plain.isascii(), f"Non-ASCII chrome button label: {plain!r}"
            active_statics = " ".join(str(st.render()) for st in tray.query(Static) if st.display)
            assert "[F] run_script.py" in active_statics
            assert "📄" not in active_statics
    finally:
        set_ascii_glyph_mode(False)


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_esc_collapses_expanded_deck_tray_before_exiting_hands_free() -> None:
    """Important 4: Active Hands-free + focused expanded #console-deck-tray collapses tray first."""
    _app, host = _ready_host()
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=(120, 40)) as pilot:
        console = await _mounted_console(css_host, pilot)
        store = console._ensure_console_chat_store()
        sid = store.ensure_session().id
        store.add_pending_attachment(sid, _sample_attachment("a.png", 100))
        store.add_pending_attachment(sid, _sample_attachment("b.png", 200))
        console._sync_console_control_bar()
        await pilot.pause(0.1)

        tray = console.query_one("#console-deck-tray", ConsoleDeckTray)
        await pilot.press("alt+d")
        await pilot.pause(0.05)
        assert tray.state.expanded is True
        tray.query_one("#console-deck-tray-collapse", Button).focus()
        await pilot.pause()

        exit_calls: list[bool] = []
        console._console_hands_free = SimpleNamespace(
            tick_timer=None,
            controller=SimpleNamespace(
                on_exit_request=lambda: exit_calls.append(True),
                on_composer_key=lambda: None,
            ),
            session=SimpleNamespace(state="listening"),
        )
        console._hands_free._active_check = lambda: True
        try:
            await pilot.press("escape")
            await pilot.pause(0.05)
            assert tray.state.expanded is False
            assert exit_calls == []

            await pilot.press("escape")
            await pilot.pause(0.05)
            assert exit_calls == [True]
        finally:
            console._console_hands_free = None


@pytest.mark.bootstrap_profile
@pytest.mark.asyncio
async def test_deck_tray_sync_after_click_non_revert_resize_handoff_and_ascii_toast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Important 5: sync after Next/Expand never reverts before pump drain, <120 resize hands
    focused wide pill back to composer, and ASCII undo toast avoids Unicode em-dash."""
    from tldw_chatbook.Widgets.Console.console_deck_tray import sync_console_deck_tray

    _app, host = _ready_host()
    notices: list[str] = []
    css_host = _CssConsoleHarness(host.app_instance)

    async with css_host.run_test(size=(140, 40), notifications=True) as pilot:
        console = await _mounted_console(css_host, pilot)
        monkeypatch.setattr(
            console.app_instance,
            "notify",
            lambda msg, *a, **kw: notices.append(str(msg)),
        )
        composer = console.query_one("#console-native-composer", ConsoleComposerBar)
        store = console._ensure_console_chat_store()
        sid = store.ensure_session().id
        store.add_pending_attachment(
            sid,
            replace(
                _sample_attachment("first.txt", 100, att_id="att-1"),
                file_type="text",
                mime_type="text/plain",
            ),
        )
        store.add_pending_attachment(
            sid,
            replace(
                _sample_attachment("second.txt", 200, att_id="att-2"),
                file_type="text",
                mime_type="text/plain",
            ),
        )
        console._sync_console_control_bar()
        await pilot.pause(0.1)

        tray = console.query_one("#console-deck-tray", ConsoleDeckTray)
        assert tray.state.active_item_id == "attachment:att-1"

        # 1) Synchronous sync immediately after _cycle_next_item / toggle_expanded before message pump drains
        tray._cycle_next_item()
        assert tray.state.active_item_id == "attachment:att-2"
        sync_console_deck_tray(console)
        assert tray.state.active_item_id == "attachment:att-2"
        await pilot.pause(0.05)
        assert tray.state.active_item_id == "attachment:att-2"

        tray.toggle_expanded()
        assert tray.state.expanded is True
        sync_console_deck_tray(console)
        assert tray.state.expanded is True
        await pilot.pause(0.05)
        assert tray.state.expanded is True
        tray.toggle_expanded()
        await pilot.pause(0.05)
        assert tray.state.expanded is False

        # 2) Focus wide pill at >=120 cols, resize <120 -> composer receives focus cleanly (not stranded)
        pill = next(iter(tray.query(".console-deck-tray-pill")))
        pill.focus()
        await pilot.pause()
        assert css_host.focused is pill
        await pilot.resize_terminal(100, 30)
        await pilot.pause(0.1)
        assert list(tray.query(".console-deck-tray-pill")) == []
        assert css_host.focused is composer

        # 3) ASCII undo toast emits pure ASCII dash
        set_ascii_glyph_mode(True)
        try:
            await pilot.click(".console-deck-tray-action")
            await pilot.pause(0.1)
            assert notices, "Expected removal undo toast"
            assert notices[-1].isascii(), f"Non-ASCII undo toast: {notices[-1]!r}"
            assert " - Undo" in notices[-1], notices[-1]
        finally:
            set_ascii_glyph_mode(False)


@pytest.mark.asyncio
async def test_deck_tray_keeps_over_five_attachments_handles_paste_actions_and_guards_stale_undo() -> None:
    """Qodo threads 1, 2, 5: >5 attachments stay removable, paste events dispatch, stale undo is refused."""
    from tldw_chatbook.Widgets.Console.console_deck_tray import (
        clear_deck_attachment_undo,
        handle_console_deck_tray_event,
        undo_last_deck_attachment,
    )

    # Thread 2: >5 attachments must all remain individually removable (no silent truncation)
    seven = tuple(_sample_attachment(f"doc-{i}.txt", 100 + i, att_id=f"att-{i}") for i in range(7))
    state = derive_deck_tray_state(attachments=seven)
    att_items = [item for item in state.items if item.kind is DeckItemKind.ATTACHMENT_CHIP]
    assert len(att_items) == 7
    assert [item.undo_token for item in att_items] == [f"att-{i}" for i in range(7)]

    # Thread 1: PASTE_CHIP remove_paste and expand_paste events dispatch to composer
    expanded: list[str] = []
    removed: list[str] = []
    synced: list[bool] = []
    fake_composer = SimpleNamespace(
        expand_paste_chip=lambda cid: expanded.append(cid),
        remove_paste_chip=lambda cid: removed.append(cid),
        draft_text=lambda: "",
        _undo_stack=(),
    )
    fake_session = SimpleNamespace(id="s1", attachment_revision=1)
    pending_list = [seven[0]]

    def _consume(sid: str, aid: str) -> bool:
        for i, item in enumerate(pending_list):
            if item.attachment_id == aid:
                pending_list.pop(i)
                fake_session.attachment_revision += 1
                return True
        return False

    def _add(sid: str, att: Any) -> bool:
        pending_list.append(att)
        fake_session.attachment_revision += 1
        return True

    fake_store = SimpleNamespace(
        active_session_id="s1",
        get_session=lambda sid: fake_session if sid == "s1" else None,
        pending_attachments=lambda sid: list(pending_list),
        consume_pending_attachment=_consume,
        add_pending_attachment=_add,
    )
    fake_screen = SimpleNamespace(
        _console_composer_or_none=lambda: fake_composer,
        _ensure_console_chat_store=lambda: fake_store,
        _console_chat_store=fake_store,
        _sync_console_control_bar=lambda: synced.append(True),
        app_instance=SimpleNamespace(notify=lambda *a, **kw: None),
    )

    await handle_console_deck_tray_event(
        fake_screen,
        ConsoleDeckTray.DeckActionRequested(
            item_id="paste:p1",
            kind=DeckItemKind.PASTE_CHIP,
            action_id="expand_paste",
            button_id="btn-exp",
            metadata={"chip_id": "p1"},
        ),
    )
    await handle_console_deck_tray_event(
        fake_screen,
        ConsoleDeckTray.DeckChipRemoveRequested(
            item_id="paste:p1",
            kind=DeckItemKind.PASTE_CHIP,
            undo_token="p1",
        ),
    )
    assert expanded == ["p1"]
    assert removed == ["p1"]

    # Thread 5: revision advancement refuses stale undo; clear_deck_attachment_undo clears slot
    await handle_console_deck_tray_event(
        fake_screen,
        ConsoleDeckTray.DeckChipRemoveRequested(
            item_id="attachment:att-0",
            kind=DeckItemKind.ATTACHMENT_CHIP,
            undo_token="att-0",
        ),
    )
    assert pending_list == []
    # Simulate another attachment mutation advancing attachment_revision
    fake_session.attachment_revision += 1
    assert undo_last_deck_attachment(fake_screen) is False
    assert pending_list == []

    # Now re-stage, remove, clear_deck_attachment_undo -> undo refuses
    pending_list.append(seven[0])
    await handle_console_deck_tray_event(
        fake_screen,
        ConsoleDeckTray.DeckChipRemoveRequested(
            item_id="attachment:att-0",
            kind=DeckItemKind.ATTACHMENT_CHIP,
            undo_token="att-0",
        ),
    )
    clear_deck_attachment_undo(fake_screen, session_id="s1")
    assert undo_last_deck_attachment(fake_screen) is False
