"""Console-owned native reasoning editor wiring and disposable preview."""

from __future__ import annotations

from dataclasses import replace

from tldw_chatbook.Chat.reasoning_prefill import require_native_prefill
from tldw_chatbook.LLM_Calls.reasoning_prefill import resolve_native_prefill

def compatibility(screen, session_id: str) -> tuple[bool, str]:
    """Return structured admission capability separately from presentation text."""
    controller = screen._ensure_console_chat_controller()
    store = controller.store
    try:
        configuration = controller.resolve_turn_configuration_snapshot(session_id)
        target = controller._reasoning_prefill_target(configuration)
        if store.session_one_shot_prefill(session_id):
            target = replace(target, response_prefill=True)
        capability = getattr(
            controller.provider_gateway,
            "resolve_reasoning_prefill",
            resolve_native_prefill,
        )(target)
        try:
            require_native_prefill(target, capability)
        except ValueError:
            supported = False
            label = (
                "Unsupported"
                if capability.status == "supported"
                else capability.status.capitalize()
            )
        else:
            supported = True
            label = "Supported"
        return supported, f"{label}: {capability.reason_code}."
    except Exception:  # noqa: BLE001 - private provider errors stay out of the UI
        return False, "Unverified: current target unavailable."


def summary(screen, session_id: str) -> str:
    """Describe configured slots and exact target without retaining authored bodies."""
    controller = screen._ensure_console_chat_controller()
    store = controller.store
    state = store.reasoning_prefill_state(session_id)
    status = store.reasoning_prefill_pin_status(session_id)
    inspection = state.inspect()
    selected = state.preview_snapshot()
    parts = [f"Effective source: {selected.source if selected else 'none'}."]
    for label, value in [
        ("Next send", state.next_value),
        ("Pinned", state.pinned_value),
    ]:
        parts.append(
            f"{label}: "
            + (
                f"{'enabled' if value.enabled else 'disabled'}, {len(value.text)} characters"
                if value
                else "empty"
            )
        )
    for source in ("next_send", "pinned"):
        count = inspection[f"accepted_{source}_count"]
        if count:
            parts.append(
                f"Accepted {source}: {count} reserved input(s); slot edits do not change accepted turns."
            )
    if inspection["failed_count"] or inspection["unknown_count"]:
        parts.append(
            "Accepted input needs recovery in the run controls: retry or delete the failed response to release its input, or discard unknown delivery."
        )
    parts.append(f"Pin storage: {status.metadata_status}; {status.save_status}.")
    supported, description = compatibility(screen, session_id)
    parts.append(description)
    if not supported:
        parts.append(
            "Enabled input blocks sending. Edit, disable, or change model; tools, answer prefill and thinking mode must also be compatible."
        )
    return "\n".join(parts)


def open_editor(screen, *, session_id: str | None = None) -> None:
    """Open the shared editor with an originating owner and combined revision."""
    from tldw_chatbook.Widgets.Console.console_reasoning_prefill_modal import (
        ConsoleReasoningPrefillModal,
        ReasoningPrefillApplyResult,
    )

    controller = screen._ensure_console_chat_controller()
    store = controller.store
    session_id = session_id or store.ensure_session().id
    owner = next(
        (session for session in store.sessions() if session.id == session_id), None
    )
    if owner is None or store.active_session_id != session_id:
        return
    state = store.reasoning_prefill_state(session_id)
    status = store.reasoning_prefill_pin_status(session_id)
    recovery = status.metadata_status in {"invalid", "unknown"}

    def origin_current() -> bool:
        return (
            screen.is_mounted
            and modal.is_mounted
            and modal in screen.app.screen_stack
            and store.active_session_id == session_id
            and any(session is owner for session in store.sessions())
        )

    async def apply(edit):
        if not origin_current() or edit.session_id != session_id:
            return ReasoningPrefillApplyResult(
                False, state.editor_revision, "origin_changed"
            )
        if edit.expected_revision != state.editor_revision:
            return ReasoningPrefillApplyResult(
                False, state.editor_revision, "revision_changed"
            )
        if edit.scope == "next_send":
            state.set_next(edit.value)
            owner.has_user_work = True
            store._bump_payload_revision(session_id)
            return ReasoningPrefillApplyResult(True, state.editor_revision)
        # No await between combined validation and capture of pin-specific CAS.
        pin_revision = state.pinned_revision
        applied_revision = state.editor_revision + 1
        try:
            saved = await store.save_reasoning_prefill_pin(
                session_id,
                edit.value,
                expected_revision=pin_revision,
                reset=recovery and edit.value is None,
            )
        except Exception:  # noqa: BLE001 - authored inputs and provider errors stay private
            return ReasoningPrefillApplyResult(
                False, state.editor_revision, "save_failed"
            )
        if not origin_current() or state.editor_revision != applied_revision:
            return ReasoningPrefillApplyResult(
                False, state.editor_revision, "revision_changed"
            )
        return ReasoningPrefillApplyResult(
            saved.save_status in {"saved", "staged"},
            state.editor_revision,
            None if saved.save_status in {"saved", "staged"} else "save_failed",
        )

    async def refresh(*, durable=False):
        nonlocal recovery
        if not origin_current():
            raise ValueError("Origin changed.")
        if durable:
            await store.refresh_reasoning_prefill_pin(
                session_id,
                expected_revision=state.editor_revision,
                origin_current=origin_current,
            )
            recovery = status.metadata_status in {"invalid", "unknown"}
            modal.set_recovery(recovery)
        baselines = {"next_send": state.next_value}
        if status.save_status not in {"pending", "failed"}:
            baselines["pinned"] = state.pinned_value
        return state.editor_revision, summary(screen, session_id), baselines

    def change_model():
        if origin_current():
            from .model_switcher import _open_switcher

            _open_switcher(screen, parent_modal=modal)

    modal = ConsoleReasoningPrefillModal(
        session_id=session_id,
        revision=state.editor_revision,
        apply=apply,
        next_send=state.next_value,
        pinned=state.pinned_value,
        summary=summary(screen, session_id),
        recovery=recovery,
        refresh=refresh,
        change_model=change_model,
    )
    screen.app.push_screen(modal)


def inspector_bindings(screen, snapshot_factory) -> dict:
    """Keep exact authored preview outside serializable Context and export owners."""
    store = screen._ensure_console_chat_controller().store
    session_id = store.active_session_id
    preview = [None, ""]
    body_visible = False
    view_revision = 0

    def set_visible(visible: bool) -> None:
        nonlocal body_visible, view_revision
        if visible != body_visible:
            view_revision += 1
        body_visible = visible
        if not visible:
            preview[:] = [None, ""]

    async def snapshot():
        if session_id is None or not body_visible:
            return await snapshot_factory()
        captured_view_revision = view_revision
        state = store.reasoning_prefill_state(session_id)
        revision = state.editor_revision
        payload_revision = store.payload_revision(session_id)
        from tldw_chatbook import config

        config_generation = config.get_runtime_config_generation()
        selected = state.preview_snapshot()
        result = await snapshot_factory()
        payload = getattr(result, "snapshot", result).next_send_payload
        if not body_visible or captured_view_revision != view_revision:
            return result
        preview[:] = [None, summary(screen, session_id) if body_visible else ""]
        if (
            body_visible
            and captured_view_revision == view_revision
            and state.editor_revision == revision
            and state.preview_snapshot() == selected
            and store.payload_revision(session_id) == payload_revision
            and config.get_runtime_config_generation() == config_generation
            and selected is not None
        ):
            preview[0] = selected.value.text
        else:
            if (
                selected is not None
                or payload.get("reasoning_prefill") is not None
            ):
                payload["reasoning_prefill"] = {
                    "source": None,
                    "input_tokens": None,
                    "preview_only": True,
                    "unavailable": "Context changed during preview. Refresh before reviewing input.",
                }
        return result

    def take_preview():
        captured = tuple(preview)
        preview[:] = [None, ""]
        return captured

    return {
        "snapshot_factory": snapshot,
        "reasoning_prefill_editor": lambda: open_editor(screen, session_id=session_id),
        "reasoning_prefill_preview": take_preview,
        "reasoning_prefill_set_visible": set_visible,
    }


def inspector_rows(screen, session_id: str) -> tuple:
    """Content-free row for the serializable live Context projection."""
    from tldw_chatbook.Chat.console_display_state import ConsoleDisplayRow

    store = screen._console_chat_store
    state = store.reasoning_prefill_state(session_id)
    status = store.reasoning_prefill_pin_status(session_id)
    unsettled = status.save_status in {"pending", "failed"}
    if (
        not unsettled
        and state.next_value is None
        and state.pinned_value is None
        and status.metadata_status in {"absent", "valid"}
        and state.inspect()["reservation_count"] == 0
    ):
        return ()
    description = summary(screen, session_id)
    active = state.preview_snapshot() is not None
    blocked = (
        unsettled
        or status.metadata_status in {"invalid", "unknown", "unavailable"}
        or (
            active
            and (
                status.metadata_status == "unsupported"
                or not compatibility(screen, session_id)[0]
            )
        )
    )
    return (
        ConsoleDisplayRow(
            "Reasoning prefill",
            description.replace("\n", " · "),
            status="blocked" if blocked else "ready",
            recovery=(
                "Open /reasoning-prefill and choose Refresh / review."
                if status.save_status == "failed"
                else ""
            ),
        ),
    )
