"""The Roleplay aggregate draft guard, shared by leaving and quitting.

Leaving the Roleplay screen with unsaved drafts asks one aggregate question --
Save and continue / Discard and continue / Stay -- and a save that fails offers
Retry / Stay instead of dropping the drafts. Quitting the app leaves the screen
too, so ``PersonasScreen.confirm_quit`` asks the same question through the same
flow (TASK-33622.14); before it existed, Ctrl+Q quit straight past the drafts.

The two callers differ only in how a prompt is awaited, so the flow is handed
an ``ask`` and never pushes a screen itself. App navigation passes
``push_screen_wait``. The quit flow passes ``await_quit_prompt``, its one
choke point (TASK-33622.10): Ctrl+Q is a priority binding, so a quit prompt can
sit above a modal whose own ``dismiss()`` pops it unanswered, and a bare wait
on that prompt would hang the quit worker for the rest of the session. A
vanished prompt answers ``None``, which is Stay.

This lives outside ``personas_screen.py``, which is under the module size
ratchet, and both hooks import it lazily, so it stays off the boot path.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from loguru import logger
from textual.screen import ModalScreen

from ...Widgets.confirmation_dialog import await_quit_prompt
from ...Widgets.Persona_Widgets.persona_profile_editor_widget import (
    PersonaProfileEditorWidget,
)
from ...Widgets.Persona_Widgets.personas_character_editor_widget import (
    PersonasCharacterEditorWidget,
)
from ...Widgets.Persona_Widgets.personas_dictionary_detail import (
    DictionaryEntryAddRequested,
    DictionaryEntryUpdateRequested,
    DictionarySettingsSaveRequested,
    PersonasDictionaryDetailWidget,
)
from ...Widgets.Persona_Widgets.personas_lore_detail import (
    LoreBookSettingsSaveRequested,
    LoreEntryAddRequested,
    LoreEntryUpdateRequested,
    PersonasLoreDetailWidget,
)
from ..Navigation.character_conversation_navigation import (
    RoleplayDraftNavigationDialog,
    RoleplayDraftRecoveryDialog,
    RoleplayDraftSnapshot,
)
from .roleplay_frame_state import roleplay_has_unsaved_work
from .roleplay_work_area import aggregate_draft_snapshot

if TYPE_CHECKING:
    from ...Widgets.Persona_Widgets.personas_messages import EntryDraftAtRisk
    from ..Screens.personas_screen import PersonasScreen

logger = logger.bind(module="PersonasScreen")

#: Awaits one draft prompt and returns its answer: ``"save"``, ``"discard"``
#: or ``"retry"``, or ``None`` for Stay.
AskPrompt = Callable[[ModalScreen[str | None]], Awaitable[str | None]]


async def confirm_roleplay_quit(screen: PersonasScreen) -> bool:
    """Ask the Roleplay draft question for the app's quit flow.

    Must run inside a worker; the app's quit flow is one.

    Args:
        screen: The Roleplay screen holding the drafts.

    Returns:
        True when the quit may proceed (no drafts, or they were saved or
        discarded); False to stay, including when a prompt vanished.
    """

    async def ask(prompt: ModalScreen[str | None]) -> str | None:
        return await await_quit_prompt(screen.app, prompt, no_answer=None)

    return await confirm_roleplay_drafts(screen, ask, before="quitting")


async def confirm_roleplay_drafts(
    screen: PersonasScreen,
    ask: AskPrompt,
    *,
    before: str = "continuing",
    wait_for_generation: bool = True,
) -> bool:
    """Run the aggregate Save / Discard / Stay veto over every Roleplay draft.

    The flow first waits for in-flight Roleplay work (a save, or a reaction
    generation), so it never asks about a draft that is still changing. That
    wait can be long and repeating the action does nothing meanwhile, so it is
    announced rather than silent.

    Args:
        screen: The Roleplay screen holding the drafts.
        ask: Awaits one prompt and returns its answer (``None`` is Stay).
        before: What the wait is holding up, for its toast.
        wait_for_generation: Whether to wait for reactions and a new Actor
            Pack before asking. When False, only other saves are waited for:
            Discard cancels that work and Save waits for it.

    Returns:
        True when the drafts are clean, saved or discarded; False to stay.
    """
    snapshot = screen._aggregate_roleplay_draft_snapshot()

    async def settle(domains: tuple[str, ...]) -> RoleplayDraftSnapshot:
        if domains:
            screen.app.notify(
                f"Waiting for Roleplay work to finish before {before}: "
                f"{', '.join(domains)}.",
                markup=False,
            )
            await _await_roleplay_save_owners(screen)
        return screen._aggregate_roleplay_draft_snapshot()

    snapshot = await settle(
        snapshot.inflight_save_domains
        if wait_for_generation
        else aggregate_draft_snapshot(screen, generation=False).inflight_save_domains
    )
    if not roleplay_has_unsaved_work(snapshot):
        return True
    domains = tuple(
        dict.fromkeys(
            _aggregate_roleplay_dirty_domains(screen, snapshot)
            + snapshot.inflight_save_domains
        )
    )
    try:
        dialog = RoleplayDraftNavigationDialog(domains)
        dialog.item_name = screen.state.selected_entity_name or "New item"
        choice = await ask(dialog)
    except Exception:  # noqa: BLE001 - broken presentation fails closed
        logger.opt(exception=True).warning(
            "Could not present aggregate Roleplay navigation guard"
        )
        return False
    if choice == "save":
        snapshot = await settle(
            screen._aggregate_roleplay_draft_snapshot().inflight_save_domains
        )
        while True:
            failures = await _save_aggregate_roleplay_drafts(screen, snapshot)
            if not failures and not roleplay_has_unsaved_work(
                screen._aggregate_roleplay_draft_snapshot()
            ):
                return True
            retry = await ask(RoleplayDraftRecoveryDialog(failures))
            if retry != "retry":
                return False
            snapshot = screen._aggregate_roleplay_draft_snapshot()
    if choice == "discard":
        await screen._drain_visual_identity_authoring()
        await screen._drain_persona_shared_visual_identity_authoring()
        await screen._drain_persona_visual_authoring()
        await screen._drain_actor_pack_creation()
        if screen._pruning or screen._closing:  # TASK-47109: left during a drain.
            return False
        for editor in (
            *screen.query(PersonasCharacterEditorWidget),
            *screen.query(PersonaProfileEditorWidget),
        ):
            editor.discard_unsaved_form()
        detail = screen._selected_settings_detail()
        if detail is not None:
            detail.discard_settings()
            detail.discard_entry()
        screen.state.has_unsaved_changes = False
        left = screen._aggregate_roleplay_draft_snapshot()
        if not roleplay_has_unsaved_work(left):
            return True
        domains = dict.fromkeys(left.dirty_domains + left.inflight_save_domains)
        screen.app.notify(
            f"Could not discard everything: {', '.join(domains)}. Try again.",
            severity="warning",
            markup=False,
        )
    return False


def _form_domain(screen: PersonasScreen) -> str:
    return {
        "personas": "Persona form",
        "dictionaries": "dictionary settings",
        "lore": "lore settings",
    }.get(screen.state.active_mode, "character form")


async def _save_aggregate_roleplay_drafts(
    screen: PersonasScreen, snapshot: RoleplayDraftSnapshot
) -> tuple[str, ...]:
    """Save each incumbent owner and return exact domains still failing."""

    failures: list[str] = []
    form_domain = _form_domain(screen)
    character_visual = screen._visual_identity_authoring
    if snapshot.character_visual_dirty and character_visual is not None:
        try:
            await screen._save_visual_identity_pack(character_visual.authoritative_pack)
        except Exception:  # noqa: BLE001 - name every failed domain
            failures.append("character visuals")
    if snapshot.persona_visual_dirty:
        if screen._persona_shared_visual_identity_authoring is not None:
            try:
                await screen._save_persona_shared_visual_identity_pack()
            except Exception:  # noqa: BLE001
                failures.append("Persona visuals")
        persona_visual = screen._persona_visual_authoring
        if persona_visual is not None and persona_visual.dirty:
            try:
                await screen._save_persona_visual_pack()
            except Exception:  # noqa: BLE001
                if "Persona visuals" not in failures:
                    failures.append("Persona visuals")
    detail = screen._selected_settings_detail()
    if snapshot.form_dirty and detail is not None:
        try:
            if screen.state.selected_entity_kind == "lore":
                screen._handle_lore_settings_save(
                    LoreBookSettingsSaveRequested(detail.settings_payload())
                )
                await _await_roleplay_save_owners(screen)
            else:
                await screen._handle_dictionary_settings_save(
                    DictionarySettingsSaveRequested(detail.settings_payload())
                )
        except Exception:  # noqa: BLE001 - keep the draft on failure
            logger.opt(exception=True).warning("Could not save {}", form_domain)
            failures.append(form_domain)
    elif snapshot.form_dirty:
        try:
            prior_owners = (
                screen._character_save_worker_handle,
                screen._actor_pack_save_worker_handle,
                screen._profile_save_completion,
            )
            screen.action_personas_save()
            # The editor's button posts its save request on the next loop
            # turn. Join only the exact owner it creates: Resume is a
            # worker in the same manager and must never wait on itself.
            for _ in range(20):
                await asyncio.sleep(0)
                current_owners = (
                    screen._character_save_worker_handle,
                    screen._actor_pack_save_worker_handle,
                    screen._profile_save_completion,
                )
                if (
                    current_owners != prior_owners
                    or not screen.state.has_unsaved_changes
                ):
                    break
            await _await_roleplay_save_owners(screen)
        except Exception:  # noqa: BLE001
            failures.append(form_domain)
        if screen.state.has_unsaved_changes and form_domain not in failures:
            failures.append(form_domain)
    if (
        snapshot.entry_draft
        and detail is not None
        and detail.entry_draft  # an Add may have landed during the saves above
        and not detail.has_unsaved_settings
    ):
        # Not after refused settings: an entry's reload would clear their reason
        # and take the newer version a Retry must still conflict with. A refused
        # or invalid entry keeps its draft, which the residual names.
        try:
            await _save_entry_draft(screen, detail)
        except Exception:  # noqa: BLE001 - keep the draft on failure
            logger.opt(exception=True).warning("Could not save the entry draft")
    residual = _aggregate_roleplay_dirty_domains(
        screen, screen._aggregate_roleplay_draft_snapshot()
    )
    failures.extend(domain for domain in residual if domain not in failures)
    return tuple(failures)


async def _save_entry_draft(
    screen: PersonasScreen,
    detail: PersonasLoreDetailWidget | PersonasDictionaryDetailWidget,
) -> None:
    """Store unadded entry text through the entry form's own Add or Update."""
    request = detail.entry_draft_request()
    if isinstance(request, LoreEntryAddRequested):
        await screen._handle_lore_entry_add(request)
    elif isinstance(request, LoreEntryUpdateRequested):
        await screen._handle_lore_entry_update(request)
    elif isinstance(request, DictionaryEntryAddRequested):
        await screen._handle_dictionary_entry_add(request)
    elif isinstance(request, DictionaryEntryUpdateRequested):
        await screen._handle_dictionary_entry_update(request)


async def _entry_write_done(
    detail: PersonasLoreDetailWidget | PersonasDictionaryDetailWidget,
) -> None:
    async with detail.entry_write:
        pass


async def resolve_entry_draft(
    screen: PersonasScreen, message: EntryDraftAtRisk, ask: AskPrompt
) -> None:
    """Ask about unadded entry text, then carry out the action that would drop it.

    Only the entry form is involved: the item's settings draft stays as it is.
    Whenever the text or the action is left undone, other than by Stay, the
    status line says why.

    Args:
        screen: The Roleplay screen, whose ``_guard_active`` the caller set.
        message: The action, and the form it would replace.
        ask: Awaits one prompt and returns its answer (``None`` is Stay).
    """
    detail = message.detail

    def outdated() -> bool:
        if detail.ids_version != message.ids_version:
            # The action may name another entry now.
            detail.set_status("The entry list changed. Choose the action again.")
            return True
        # The failed reload has already said so.
        return detail.entries_stale and not message.stale

    try:
        await _entry_write_done(detail)
        if outdated():
            return
        if detail.entry_draft:
            dialog = RoleplayDraftNavigationDialog((detail.entry_draft,))
            dialog.heading = "Unadded entry text"
            dialog.item_name = screen.state.selected_entity_name
            dialog.can_save = not (message.deletes_entry and detail.draft_entry_id)
            choice = await ask(dialog)
            if choice not in ("save", "discard"):
                return
            await _entry_write_done(detail)
            if outdated():
                return
            if choice == "discard":
                detail.discard_entry()
            elif detail.entry_draft:  # another write may have stored it by now
                submitted = detail.entry_snapshot()
                await _save_entry_draft(screen, detail)
                if detail.entries_stale:
                    return  # stored but not shown: the failed reload says so
                if detail.entry_draft:
                    if detail.entry_stored(submitted):
                        detail.set_status(
                            "Saved, but not the text typed since."
                            " Choose the action again."
                        )
                    return  # otherwise refused, which gives its own reason
                if outdated():  # the reload renumbered an out-of-date list
                    return
        if detail.is_attached:
            message.proceed()
    except Exception:  # noqa: BLE001 - keep the draft on failure
        logger.opt(exception=True).warning("Could not settle the entry draft")
    finally:
        screen._guard_active = False


async def _await_roleplay_save_owners(screen: PersonasScreen) -> None:
    """Join only incumbent save owners, never the navigation worker."""

    waits: list[Awaitable[Any]] = []
    for worker in (
        screen._character_save_worker_handle,
        screen._actor_pack_save_worker_handle,
    ):
        if worker is not None:
            waits.append(worker.wait())
    if screen._lore_settings_save_in_flight():
        waits.append(screen._lore_settings_save_worker_handle.wait())
    dictionary_save = screen._dictionary_settings_save_completion
    if dictionary_save is not None:
        waits.append(asyncio.shield(dictionary_save))
    detail = screen._selected_settings_detail()
    if detail is not None and detail.entry_write.locked():
        waits.append(_entry_write_done(detail))
    completion = screen._profile_save_completion
    if completion is not None and not completion.done():
        waits.append(asyncio.shield(completion))
    current_task = asyncio.current_task()
    for task in (
        screen._visual_identity_operation_task,
        screen._persona_shared_visual_identity_operation_task,
        screen._persona_visual_operation_task,
    ):
        if task is not None and task is not current_task and not task.done():
            waits.append(task)
    if waits:
        await asyncio.gather(*waits, return_exceptions=True)


def _aggregate_roleplay_dirty_domains(
    screen: PersonasScreen, snapshot: RoleplayDraftSnapshot
) -> tuple[str, ...]:
    """Name the mounted form owner while preserving stable visual labels."""

    domains = list(snapshot.dirty_domains)
    if "character form" in domains:
        domains[domains.index("character form")] = _form_domain(screen)
    return tuple(domains)
