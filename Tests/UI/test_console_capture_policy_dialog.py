"""Shared Console capture-policy dialog behavior and compact geometry."""

from __future__ import annotations

from dataclasses import replace

import pytest
from textual.app import ComposeResult
from textual.widgets import Button, Checkbox, RadioButton, Static

from Tests.UI.consolidated_css import ConsolidatedCSSApp
from tldw_chatbook.Chat.console_chat_controller import (
    CapturePolicyMutationResult,
    CapturePolicyMutationStatus,
    CapturePolicySnapshot,
    CapturePurgeAvailability,
    CapturePurgeResult,
)
from tldw_chatbook.Chat.console_exchange_capture import (
    CaptureDetail,
    CapturePolicyResolution,
    CapturePolicySource,
)
from tldw_chatbook.Widgets.Console.console_capture_policy_dialog import (
    CapturePolicyBindings,
    CaptureScope,
    ConsoleCapturePolicyDialog,
    ConsoleTracePrivacyDialog,
    GlobalFullCaptureConfirmation,
)
from tldw_chatbook.UI.Console_Modules.capture_policy_bindings import (
    build_capture_policy_bindings,
)


def _snapshot(**changes: object) -> CapturePolicySnapshot:
    base = CapturePolicySnapshot(
        session_id="session-a",
        conversation_id="conversation-a",
        conversation_title="Pinned chat",
        enabled=True,
        next_detail=None,
        conversation_detail=CaptureDetail.SAFE,
        global_detail=CaptureDetail.SAFE,
        effective=CapturePolicyResolution(
            True, CaptureDetail.SAFE, CapturePolicySource.CONVERSATION, ()
        ),
        policy_revision=3,
        config_generation=4,
        capture_revision=5,
        active_run_detail=None,
        queued_consumer=False,
        save_pending=False,
        error_code=None,
    )
    return replace(base, **changes)


@pytest.mark.asyncio
async def test_trace_privacy_dialog_separates_capture_pii_and_viewer() -> None:
    snapshot = _snapshot(
        effective_capture_enabled=True,
        pii_redaction_enabled=False,
        conversation_capture_enabled=None,
        conversation_pii_redaction_enabled=True,
    )
    host = _PolicyHost(snapshot)
    calls: list[tuple[bool | None, bool | None, int]] = []

    async def conversation_privacy(
        capture: bool | None, pii: bool | None, revision: int
    ) -> CapturePolicyMutationResult:
        calls.append((capture, pii, revision))
        updated = replace(
            snapshot,
            conversation_capture_enabled=capture,
            conversation_pii_redaction_enabled=pii,
            effective_capture_enabled=bool(capture),
            pii_redaction_enabled=bool(pii),
            policy_revision=revision + 1,
        )
        return CapturePolicyMutationResult(
            CapturePolicyMutationStatus.APPLIED, updated, False, None
        )

    bindings = replace(
        host.bindings(),
        apply_conversation_privacy=conversation_privacy,
    )
    app = _Harness()
    async with app.run_test() as pilot:
        dialog = ConsoleTracePrivacyDialog(bindings)
        await app.push_screen(dialog)
        await pilot.pause()

        help_text = str(dialog.query_one("#trace-privacy-help", Static).render())
        assert "independent" in help_text
        assert "does not alter the saved conversation" in help_text
        assert "Safe/Full" in help_text
        assert dialog.query_one("#trace-privacy-capture-inherit", RadioButton).value
        assert dialog.query_one("#trace-privacy-pii-on", RadioButton).value

        dialog.selected_capture = False
        dialog.selected_pii = True
        result = await dialog.apply_privacy()

        assert result is not None
        assert calls == [(False, True, snapshot.policy_revision)]


@pytest.mark.asyncio
async def test_trace_privacy_global_scope_requires_explicit_values() -> None:
    host = _PolicyHost(_snapshot())
    app = _Harness()
    async with app.run_test() as pilot:
        dialog = ConsoleTracePrivacyDialog(host.bindings())
        await app.push_screen(dialog)
        await pilot.pause()

        await pilot.click("#trace-privacy-scope-global")
        await pilot.pause()

        assert dialog.query_one("#trace-privacy-capture-inherit", RadioButton).disabled
        assert dialog.query_one("#trace-privacy-pii-inherit", RadioButton).disabled


@pytest.mark.asyncio
async def test_trace_privacy_surfaces_temporary_disclosure_and_full_capture_purge() -> (
    None
):
    temp_host = _PolicyHost(_snapshot(conversation_id=None))
    temp_bindings = replace(temp_host.bindings(), target_conversation_id=None)
    app = _Harness()
    async with app.run_test(size=(80, 24)) as pilot:
        dialog = ConsoleTracePrivacyDialog(temp_bindings, ephemeral=True)
        await app.push_screen(dialog)
        await pilot.pause()

        guidance = str(
            dialog.query_one("#trace-privacy-temporary-guidance", Static).render()
        )
        assert "Temporary chat: no traces are recorded" in guidance

    host = _PolicyHost(_snapshot())
    app2 = _Harness()
    async with app2.run_test(size=(80, 24)) as pilot:
        dialog = ConsoleTracePrivacyDialog(host.bindings())
        await app2.push_screen(dialog)
        await pilot.pause()

        count_text = str(dialog.query_one("#trace-privacy-count", Static).render())
        assert "Stored Full captures: 2" in count_text
        purge_btn = dialog.query_one("#trace-privacy-purge", Button)
        assert str(purge_btn.label) == "Delete stored Full captures…"
        assert purge_btn.disabled is False

        messages: list[str] = []

        async def confirm(message: str, **_kwargs: str) -> bool:
            messages.append(message)
            return True

        dialog._confirm = confirm
        result = await dialog.delete_full_captures()
        assert result is not None and result.removed_count == 2
        assert "2 stored Full captures" in messages[0]
        assert "Deleted 2" in dialog.status_text
        assert dialog.query_one("#trace-privacy-purge", Button).disabled is True


class _Harness(ConsolidatedCSSApp):
    def compose(self) -> ComposeResult:
        yield Static("opener", id="opener")


class _PolicyHost:
    def __init__(self, snapshot: CapturePolicySnapshot) -> None:
        self.snapshot = snapshot
        self.calls: list[tuple[str, object]] = []
        self.confirmations: list[str] = []
        self.full_count = 2
        self.capture_revision = snapshot.capture_revision
        self.availability = CapturePurgeAvailability(True, None)

    def bindings(self) -> CapturePolicyBindings:
        async def conversation(
            detail: CaptureDetail | None, revision: int
        ) -> CapturePolicyMutationResult:
            self.calls.append(("conversation", detail))
            assert revision == self.snapshot.policy_revision
            self.snapshot = replace(
                self.snapshot,
                conversation_detail=detail,
                effective=CapturePolicyResolution(
                    self.snapshot.enabled,
                    detail or self.snapshot.global_detail,
                    CapturePolicySource.CONVERSATION
                    if detail is not None
                    else CapturePolicySource.GLOBAL,
                    (),
                ),
                policy_revision=revision + 1,
            )
            return CapturePolicyMutationResult(
                CapturePolicyMutationStatus.APPLIED,
                self.snapshot,
                False,
                None,
            )

        def next_send(
            detail: CaptureDetail | None, revision: int
        ) -> CapturePolicyMutationResult:
            self.calls.append(("next", detail))
            self.snapshot = replace(
                self.snapshot,
                next_detail=detail,
                policy_revision=revision + 1,
            )
            return CapturePolicyMutationResult(
                CapturePolicyMutationStatus.APPLIED,
                self.snapshot,
                False,
                None,
            )

        def global_apply(
            enabled: bool,
            detail: CaptureDetail,
            config_generation: int,
            policy_revision: int,
        ) -> CapturePolicyMutationResult:
            self.calls.append(("global", (enabled, detail)))
            self.snapshot = replace(
                self.snapshot,
                enabled=enabled,
                global_detail=detail,
                config_generation=config_generation + 1,
                policy_revision=policy_revision + 1,
                effective=CapturePolicyResolution(
                    enabled,
                    detail,
                    CapturePolicySource.GLOBAL
                    if enabled
                    else CapturePolicySource.DISABLED,
                    (),
                ),
            )
            return CapturePolicyMutationResult(
                CapturePolicyMutationStatus.APPLIED,
                self.snapshot,
                False,
                None,
            )

        async def count() -> int:
            return self.full_count

        async def purge(revision: int) -> CapturePurgeResult:
            self.calls.append(("purge", revision))
            self.full_count = 0
            self.capture_revision += 1
            return CapturePurgeResult.deleted(2, self.capture_revision)

        return CapturePolicyBindings(
            target_session_id=self.snapshot.session_id,
            target_conversation_id=self.snapshot.conversation_id,
            read=lambda: self.snapshot,
            apply_next=next_send,
            apply_conversation=conversation,
            apply_global=global_apply,
            count_full=count,
            purge_full=purge,
            capture_revision=lambda: self.capture_revision,
            purge_availability=lambda: self.availability,
        )


@pytest.mark.asyncio
async def test_apply_mutates_only_selected_scope_and_next_full_skips_confirmation() -> (
    None
):
    host = _PolicyHost(_snapshot())
    app = _Harness()
    async with app.run_test() as pilot:
        dialog = ConsoleCapturePolicyDialog(host.bindings())
        await app.push_screen(dialog)
        await pilot.pause()
        confirmations = 0

        async def confirm(_message: str, **_kwargs: str) -> bool:
            nonlocal confirmations
            confirmations += 1
            return True

        dialog._confirm = confirm
        result = await dialog.apply(CaptureScope.NEXT_SEND, CaptureDetail.FULL)

        assert (
            result is not None and result.status is CapturePolicyMutationStatus.APPLIED
        )
        assert host.calls == [("next", CaptureDetail.FULL)]
        assert confirmations == 0


@pytest.mark.asyncio
async def test_inherit_that_reveals_full_requires_confirmation() -> None:
    host = _PolicyHost(
        _snapshot(
            conversation_detail=CaptureDetail.SAFE,
            global_detail=CaptureDetail.FULL,
        )
    )
    app = _Harness()
    async with app.run_test() as pilot:
        dialog = ConsoleCapturePolicyDialog(host.bindings())
        await app.push_screen(dialog)
        await pilot.pause()
        messages: list[str] = []

        async def decline(message: str, **_kwargs: str) -> bool:
            messages.append(message)
            return False

        dialog._confirm = decline
        assert dialog.preview_for(CaptureScope.CONVERSATION, None).requires_confirmation
        assert await dialog.apply(CaptureScope.CONVERSATION, None) is None
        assert host.calls == []
        assert messages and "Full" in messages[0]


@pytest.mark.asyncio
async def test_global_full_requires_restart_aware_distinct_acknowledgement() -> None:
    app = _Harness()
    async with app.run_test(size=(80, 24)) as pilot:
        modal = GlobalFullCaptureConfirmation()
        await app.push_screen(modal)
        await pilot.pause()

        message = str(modal.query_one("#global-full-message", Static).render())
        confirm = modal.query_one("#global-full-confirm", Button)
        assert "all Console conversations" in message
        assert "survives restart" in message
        assert confirm.disabled
        assert modal.query_one("#global-full-body").region.height > 0
        actions = modal.query_one("#global-full-actions")
        assert actions.region.height > 0 and actions.region.bottom <= 24

        modal.query_one("#global-full-ack", Checkbox).value = True
        await pilot.pause()
        assert not confirm.disabled


@pytest.mark.asyncio
async def test_masked_global_full_still_requires_distinct_acknowledgement() -> None:
    host = _PolicyHost(
        _snapshot(
            conversation_detail=CaptureDetail.SAFE,
            global_detail=CaptureDetail.SAFE,
        )
    )
    app = _Harness()
    async with app.run_test() as pilot:
        dialog = ConsoleCapturePolicyDialog(host.bindings())
        await app.push_screen(dialog)
        await pilot.pause()
        requested: list[object] = []

        async def decline(screen: object) -> bool:
            requested.append(screen)
            return False

        app.push_screen_wait = decline
        result = await dialog.apply(CaptureScope.GLOBAL, CaptureDetail.FULL)

        assert result is None
        assert host.calls == []
        assert len(requested) == 1
        assert isinstance(requested[0], GlobalFullCaptureConfirmation)


@pytest.mark.asyncio
async def test_turning_off_dormant_global_full_never_opens_enable_acknowledgement() -> (
    None
):
    host = _PolicyHost(
        _snapshot(
            conversation_detail=CaptureDetail.SAFE,
            global_detail=CaptureDetail.FULL,
        )
    )
    app = _Harness()
    async with app.run_test() as pilot:
        dialog = ConsoleCapturePolicyDialog(host.bindings())
        await app.push_screen(dialog)
        await pilot.pause()
        requested: list[object] = []

        async def decline(screen: object) -> bool:
            requested.append(screen)
            return False

        app.push_screen_wait = decline
        result = await dialog.set_capture_enabled(False)

        assert result is not None
        assert result.status is CapturePolicyMutationStatus.APPLIED
        assert host.calls == [("global", (False, CaptureDetail.FULL))]
        assert requested == []


@pytest.mark.asyncio
async def test_scope_change_syncs_detail_radios_and_prospective_preview() -> None:
    host = _PolicyHost(
        _snapshot(
            next_detail=CaptureDetail.FULL,
            conversation_detail=CaptureDetail.SAFE,
            global_detail=CaptureDetail.SAFE,
        )
    )
    app = _Harness()
    async with app.run_test() as pilot:
        dialog = ConsoleCapturePolicyDialog(host.bindings())
        await app.push_screen(dialog)
        await pilot.pause()

        await pilot.click("#capture-policy-scope-next")
        await pilot.pause()

        assert dialog.query_one("#capture-policy-detail-full", RadioButton).value
        assert not dialog.query_one("#capture-policy-detail-safe", RadioButton).value
        effective = str(dialog.query_one("#capture-policy-effective", Static).render())
        assert "Prospective Full" in effective


@pytest.mark.asyncio
async def test_off_preview_resolves_dormant_one_shot_precedence() -> None:
    host = _PolicyHost(
        _snapshot(
            enabled=False,
            next_detail=CaptureDetail.FULL,
            conversation_detail=CaptureDetail.SAFE,
            global_detail=CaptureDetail.SAFE,
            effective=CapturePolicyResolution(
                False, CaptureDetail.SAFE, CapturePolicySource.DISABLED, ()
            ),
        )
    )
    app = _Harness()
    async with app.run_test() as pilot:
        dialog = ConsoleCapturePolicyDialog(host.bindings())
        await app.push_screen(dialog)
        await pilot.pause()

        effective = str(dialog.query_one("#capture-policy-effective", Static).render())
        assert "Dormant Full" in effective
        assert "next send" in effective.lower()


@pytest.mark.asyncio
async def test_off_safe_edit_previews_selected_dormant_resolution_without_mutation() -> (
    None
):
    host = _PolicyHost(
        _snapshot(
            enabled=False,
            conversation_detail=CaptureDetail.FULL,
            global_detail=CaptureDetail.SAFE,
            effective=CapturePolicyResolution(
                False, CaptureDetail.SAFE, CapturePolicySource.DISABLED, ()
            ),
        )
    )
    app = _Harness()
    async with app.run_test() as pilot:
        dialog = ConsoleCapturePolicyDialog(host.bindings())
        await app.push_screen(dialog)
        await pilot.pause()

        before = dialog.snapshot
        initial = str(dialog.query_one("#capture-policy-effective", Static).render())
        dialog.query_one("#capture-policy-detail-safe", RadioButton).value = True
        await pilot.pause()
        prospective = str(
            dialog.query_one("#capture-policy-effective", Static).render()
        )

        assert "Future exchange capture: Off" in prospective
        assert "Dormant Full" in initial
        assert "Prospective dormant Safe" in prospective
        assert dialog.snapshot == before
        assert dialog.selected_detail is CaptureDetail.SAFE
        assert dialog.query_one("#capture-policy-detail-safe", RadioButton).value
        assert not dialog.query_one("#capture-policy-detail-full", RadioButton).value


@pytest.mark.asyncio
async def test_off_blocks_full_scope_edits_and_shows_dormant_precedence() -> None:
    host = _PolicyHost(
        _snapshot(
            enabled=False,
            global_detail=CaptureDetail.FULL,
            effective=CapturePolicyResolution(
                False, CaptureDetail.SAFE, CapturePolicySource.DISABLED, ()
            ),
        )
    )
    app = _Harness()
    async with app.run_test() as pilot:
        dialog = ConsoleCapturePolicyDialog(host.bindings())
        await app.push_screen(dialog)
        await pilot.pause()

        assert await dialog.apply(CaptureScope.CONVERSATION, CaptureDetail.FULL) is None
        assert host.calls == []
        assert "Capture Off" in dialog.status_text
        assert "Dormant Safe (conversation)" in str(
            dialog.query_one("#capture-policy-effective", Static).render()
        )


@pytest.mark.asyncio
async def test_off_allows_safe_edit_and_resume_warns_once_for_dormant_conversation_full() -> (
    None
):
    host = _PolicyHost(
        _snapshot(
            enabled=False,
            conversation_detail=CaptureDetail.FULL,
            global_detail=CaptureDetail.SAFE,
            effective=CapturePolicyResolution(
                False, CaptureDetail.SAFE, CapturePolicySource.DISABLED, ()
            ),
        )
    )
    app = _Harness()
    async with app.run_test() as pilot:
        dialog = ConsoleCapturePolicyDialog(host.bindings())
        await app.push_screen(dialog)
        await pilot.pause()
        confirmations: list[str] = []

        async def confirm(message: str, **_kwargs: str) -> bool:
            confirmations.append(message)
            return True

        dialog._confirm = confirm
        assert await dialog.apply(CaptureScope.CONVERSATION, CaptureDetail.SAFE)
        host.snapshot = replace(
            host.snapshot,
            conversation_detail=CaptureDetail.FULL,
            enabled=False,
            effective=CapturePolicyResolution(
                False, CaptureDetail.SAFE, CapturePolicySource.DISABLED, ()
            ),
        )
        dialog.snapshot = host.snapshot

        assert await dialog.set_capture_enabled(True)
        assert len(confirmations) == 1
        assert "dormant Full" in confirmations[0]


@pytest.mark.asyncio
async def test_stale_and_partial_success_results_use_literal_status() -> None:
    host = _PolicyHost(_snapshot())
    bindings = host.bindings()

    def stale(
        _detail: CaptureDetail | None, _revision: int
    ) -> CapturePolicyMutationResult:
        return CapturePolicyMutationResult(
            CapturePolicyMutationStatus.STALE,
            host.snapshot,
            True,
            "stale_policy_revision",
        )

    bindings = replace(bindings, apply_next=stale)
    app = _Harness()
    async with app.run_test() as pilot:
        dialog = ConsoleCapturePolicyDialog(bindings)
        await app.push_screen(dialog)
        await pilot.pause()

        assert await dialog.apply(CaptureScope.NEXT_SEND, CaptureDetail.SAFE)
        assert dialog.status_text == "Failed — policy changed; reopen and try again"

        degraded = CapturePolicyMutationResult(
            CapturePolicyMutationStatus.APPLIED,
            host.snapshot,
            False,
            "cache_refresh_degraded",
        )
        dialog._consume_mutation(degraded)
        assert (
            dialog.status_text == "Saved and active — settings cache refresh degraded"
        )


@pytest.mark.asyncio
async def test_purge_confirmation_names_logical_deletion_wal_and_policy() -> None:
    host = _PolicyHost(_snapshot())
    app = _Harness()
    async with app.run_test() as pilot:
        dialog = ConsoleCapturePolicyDialog(host.bindings())
        await app.push_screen(dialog)
        await pilot.pause()
        messages: list[str] = []

        async def confirm(message: str, **_kwargs: str) -> bool:
            messages.append(message)
            return True

        dialog._confirm = confirm
        result = await dialog.delete_full_captures()

        assert result is not None and result.removed_count == 2, dialog.status_text
        assert "Pinned chat" in messages[0]
        assert "2 stored Full captures" in messages[0]
        assert "irreversible" in messages[0]
        assert "logical record deletion" in messages[0]
        assert "WAL" in messages[0]
        assert "capture policy remains Safe" in messages[0]
        assert "Safe captures, messages, usage, and policy are unchanged" in messages[0]
        assert "exports and backups are not deleted" in messages[0]
        assert "Deleted 2" in dialog.status_text


@pytest.mark.asyncio
async def test_purge_is_disabled_with_exact_controller_reason_at_80x24() -> None:
    host = _PolicyHost(_snapshot())
    host.availability = CapturePurgeAvailability(False, "fleet_writer_active")
    app = _Harness()
    async with app.run_test(size=(80, 24)) as pilot:
        dialog = ConsoleCapturePolicyDialog(host.bindings())
        await app.push_screen(dialog)
        await pilot.pause()

        purge = dialog.query_one("#capture-policy-purge", Button)
        reason = str(dialog.query_one("#capture-policy-reason", Static).render())
        assert purge.disabled is True
        assert "Fleet child is still able to write captures" in reason
        assert dialog.query_one("#capture-policy-reason").region.height > 0


@pytest.mark.asyncio
async def test_purge_rechecks_state_after_confirmation_before_mutation() -> None:
    host = _PolicyHost(_snapshot())
    app = _Harness()
    async with app.run_test() as pilot:
        dialog = ConsoleCapturePolicyDialog(host.bindings())
        await app.push_screen(dialog)
        await pilot.pause()

        async def confirm(_message: str, **_kwargs: str) -> bool:
            host.snapshot = replace(
                host.snapshot,
                conversation_title="Changed title",
                enabled=False,
            )
            host.full_count = 3
            host.capture_revision += 1
            host.availability = CapturePurgeAvailability(
                False,
                "primary_writer_active",
            )
            return True

        dialog._confirm = confirm
        result = await dialog.delete_full_captures()

        assert result is None
        assert not any(call[0] == "purge" for call in host.calls)
        assert dialog.status_text == (
            "Failed — Assistant response is still writing captures"
        )


@pytest.mark.asyncio
async def test_purge_rechecks_policy_revision_after_confirmation() -> None:
    host = _PolicyHost(_snapshot())
    app = _Harness()
    async with app.run_test() as pilot:
        dialog = ConsoleCapturePolicyDialog(host.bindings())
        await app.push_screen(dialog)
        await pilot.pause()

        async def confirm(_message: str, **_kwargs: str) -> bool:
            host.snapshot = replace(
                host.snapshot,
                policy_revision=host.snapshot.policy_revision + 1,
            )
            return True

        dialog._confirm = confirm
        result = await dialog.delete_full_captures()

        assert result is None
        assert not any(call[0] == "purge" for call in host.calls)
        assert dialog.status_text == (
            "Failed — capture state changed; review and confirm again"
        )


@pytest.mark.asyncio
async def test_blocked_purge_result_preserves_specific_reason() -> None:
    host = _PolicyHost(_snapshot())
    bindings = host.bindings()

    async def blocked(_revision: int) -> CapturePurgeResult:
        return CapturePurgeResult.blocked(5, "retained_signals_active")

    bindings = replace(bindings, purge_full=blocked)
    app = _Harness()
    async with app.run_test() as pilot:
        dialog = ConsoleCapturePolicyDialog(bindings)
        await app.push_screen(dialog)
        await pilot.pause()
        dialog._confirm = lambda *_args, **_kwargs: _async_true()

        result = await dialog.delete_full_captures()

        assert result is not None
        assert dialog.status_text == (
            "Failed — Provider signals can still attach captures"
        )


@pytest.mark.asyncio
async def test_global_scope_disables_inherit_and_selects_explicit_detail() -> None:
    host = _PolicyHost(_snapshot(global_detail=CaptureDetail.FULL))
    app = _Harness()
    async with app.run_test() as pilot:
        dialog = ConsoleCapturePolicyDialog(host.bindings())
        await app.push_screen(dialog)
        await pilot.pause()

        await pilot.click("#capture-policy-scope-global")
        await pilot.pause()

        inherit = dialog.query_one("#capture-policy-detail-inherit", RadioButton)
        assert inherit.disabled is True
        assert inherit.value is False
        assert dialog.query_one("#capture-policy-detail-full", RadioButton).value
        guidance = str(dialog.query_one("#capture-policy-guidance", Static).render())
        assert "Global default requires explicit Safe or Full" in guidance


@pytest.mark.asyncio
async def test_committed_purge_survives_post_commit_refresh_failure() -> None:
    host = _PolicyHost(_snapshot())
    controller = type(
        "Controller",
        (),
        {
            "store": type(
                "Store",
                (),
                {
                    "active_session_id": "session-a",
                    "stage_full_capture_purge": lambda _self, _session: type(
                        "Stage", (), {"removed_count": 2}
                    )(),
                },
            )(),
            "purge_full_captures": lambda _self, _session, _revision: (
                host.bindings().purge_full(_revision)
            ),
            "capture_revision": lambda _self, _session: 5,
            "capture_policy_snapshot": lambda _self, _session: host.snapshot,
            "capture_purge_availability": lambda _self, _session: (
                CapturePurgeAvailability(True, None)
            ),
        },
    )()

    async def refresh_failure() -> None:
        raise RuntimeError("paint failed")

    bindings = build_capture_policy_bindings(
        controller,
        "session-a",
        "conversation-a",
        purge_success=refresh_failure,
    )
    app = _Harness()
    async with app.run_test() as pilot:
        dialog = ConsoleCapturePolicyDialog(bindings)
        await app.push_screen(dialog)
        await pilot.pause()
        dialog._confirm = lambda *_args, **_kwargs: _async_true()

        result = await dialog.delete_full_captures()

        assert result is not None and result.removed_count == 2
        assert "Deleted 2" in dialog.status_text
        assert "refresh failed" in dialog.status_text


async def _async_true() -> bool:
    return True


@pytest.mark.asyncio
async def test_compact_dialog_keeps_status_and_fixed_actions_visible_and_escape_restores_focus() -> (
    None
):
    host = _PolicyHost(_snapshot(queued_consumer=True))
    app = _Harness()
    async with app.run_test(size=(80, 24)) as pilot:
        opener = app.query_one("#opener", Static)
        opener.can_focus = True
        opener.focus()
        dialog = ConsoleCapturePolicyDialog(host.bindings())
        await app.push_screen(dialog)
        await pilot.pause()

        assert "queued exchange" in str(
            dialog.query_one("#capture-policy-effective", Static).render()
        )
        assert dialog.query_one("#capture-policy-status").region.height > 0
        actions = dialog.query_one("#capture-policy-actions")
        assert actions.region.height > 0 and actions.region.bottom <= 24

        await pilot.press("escape")
        await pilot.pause()
        assert app.focused is opener
