"""What the open Roleplay item shows around itself (TASK-33910.52, ADR-404).

The card actions above the item and the sentence that explains them, the
compact sample switch, the footer's keys, and the draft aggregate every one of
them reads. ``PersonasScreen`` owns the state and the message handlers; these
functions only read it and paint. They live outside ``personas_screen.py``,
which is under the module size ratchet.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual.containers import Horizontal
from textual.css.query import QueryError
from textual.widgets import Button, Input, Static, TextArea

from ...Widgets.Persona_Widgets.personas_dictionary_tryit import (
    PersonasDictionaryTryItWidget,
)
from ...Widgets.Persona_Widgets.personas_inspector_pane import PersonasInspectorPane
from ...Widgets.Persona_Widgets.personas_lore_tryit import PersonasLoreTryItWidget
from ...Widgets.Persona_Widgets.roleplay_item_list import RoleplayItemList
from ...Widgets.workbench_focus import WorkbenchPaneTarget
from ..Navigation.shortcut_context import ShortcutAction, ShortcutContext

if TYPE_CHECKING:
    from ...Widgets.confirmation_dialog import ConfirmationDialog
    from ...Widgets.Persona_Widgets.personas_messages import EntryDraftAtRisk
    from ..Navigation.character_conversation_navigation import RoleplayDraftSnapshot
    from ..Screens.personas_screen import PersonasScreen

#: F6 order, and the control each pane offers first.
FOCUS_TARGETS = (
    WorkbenchPaneTarget(
        "personas-library-rail-handle",
        ("personas-library-rail-open",),
    ),
    WorkbenchPaneTarget(
        "personas-library-pane",
        (
            "personas-library-search",
            "personas-library-rail-collapse",
            "personas-library-new",
        ),
    ),
    WorkbenchPaneTarget(
        "personas-work-area",
        (
            "personas-conversation-resume",
            "personas-preview-input",
            "personas-start-chat",
            "personas-setup-provider",
            "personas-attach-to-console",
            "personas-preview-toggle",
            "personas-sample-toggle",
            "personas-lore-entries-table",
            "personas-dict-entries-table",
            "personas-lore-name",
            "personas-dict-name",
        ),
    ),
    WorkbenchPaneTarget(
        "personas-inspector-pane",
        (
            "personas-conversations-list",
            "personas-inspector-rail-collapse",
        ),
    ),
    WorkbenchPaneTarget(
        "personas-inspector-rail-handle",
        ("personas-inspector-rail-open",),
    ),
)

#: Below this width one pane shows at a time (list, open item or details).
SINGLE_PANE_WIDTH = 80
#: At or below this height the sample replaces the editor instead of sharing.
COMPACT_SAMPLE_HEIGHT = 40


def build_work_actions() -> tuple[Horizontal, Static]:
    """Build the hidden card action row and the sentence explaining it."""
    actions = Horizontal(
        *PersonasInspectorPane.console_buttons(),
        Button(
            "Set up model",
            id="personas-setup-provider",
            classes="roleplay-items-action",
        ),
        id="personas-work-actions",
        classes="roleplay-items-work-actions h-1",
    )
    effect = Static("", id="personas-work-effect", markup=False)
    actions.display = effect.display = False
    return actions, effect


def build_sample_toggle() -> Button:
    """Build the hidden switch between an editor and its sample preview."""
    toggle = Button(
        "Try a sample",
        compact=True,
        id="personas-sample-toggle",
        classes="h-1 w-full console-action-secondary",
    )
    toggle.display = False
    return toggle


def sync_work_effect(
    screen: PersonasScreen, *, allowed: bool, provider_block_reason: str | None
) -> None:
    """Say what the open item's actions will and will not do.

    Args:
        screen: The Roleplay screen.
        allowed: Whether the Console actions accept the open item.
        provider_block_reason: Why a new chat cannot start, or ``None``.
    """
    try:
        effect = screen.query_one("#personas-work-effect", Static)
    except QueryError:
        return
    state = screen.state
    details = []
    if state.active_mode == "personas" and not state.selected_entity_id:
        if screen._edit_mode == "view":
            details.append(
                "Choose a profile instead of a character. Your name is set in Console."
            )
    if state.active_mode in {"lore", "dictionaries"}:
        if state.active_mode in screen._resource_list_failed:
            details.append("Unable to load items. Retry in the list.")
        elif state.selected_entity_id:
            details.append(
                "Link to a saved chat in Attachments. "
                "Turning on or copying to a card does not link it."
            )
        else:
            details.append(
                "Open an item or choose New. Link it to a saved chat in Attachments."
            )
    if state.runtime_source == "server" and state.selected_entity_kind == "character":
        details.append("Server card: editing unavailable here.")
    if allowed:
        details.append(
            "Set up a model for a new chat."
            if provider_block_reason
            else "New chat starts a separate conversation with this AI."
        )
        details.append(
            "Ctrl+Enter adds card text and any system prompt to the draft. "
            "Same AI. Nothing sent."
        )
    effect.update(" ".join(details))
    show_work_effect(screen)


def show_work_effect(screen: PersonasScreen) -> None:
    """Hide the action help when empty, or when a missing chat needs its rows.

    On a short terminal the help would push the recovery's Retry off screen.
    """
    recovering = any(
        view.display for view in screen.query("#personas-character-link-recovery")
    )
    for effect in screen.query("#personas-work-effect").results(Static):
        effect.display = bool(effect.content) and not recovering


def sync_sample_view(screen: PersonasScreen) -> None:
    """Keep the form usable when the sample would consume most of the pane."""
    if not screen.is_mounted:
        return
    mode = screen.state.active_mode
    toggle = screen.query_one("#personas-sample-toggle", Button)
    compact = screen.size.height <= COMPACT_SAMPLE_HEIGHT
    toggle.display = compact and mode in ("lore", "dictionaries")
    showing_sample = toggle.display and screen._sample_open
    toggle.label = "Back to editor" if showing_sample else "Try a sample"
    screen.query_one("#personas-detail-stack").display = not showing_sample
    for owner, widget in (
        ("dictionaries", PersonasDictionaryTryItWidget),
        ("lore", PersonasLoreTryItWidget),
    ):
        view = screen.query_one(widget)
        view.display = owner == mode and (not compact or showing_sample)
        view.set_class(showing_sample, "roleplay-items-sample-open")


def single_pane(screen: PersonasScreen) -> bool:
    """Whether the terminal is too narrow for the list and work area at once."""
    return screen.size.width < SINGLE_PANE_WIDTH


def focus_open_card_action(screen: PersonasScreen) -> None:
    """Give the keyboard a target when the work area hides the focused list."""
    if not screen.is_active or not single_pane(screen):
        return
    if screen.focused is not None and screen.focused.id != "personas-library-rows":
        return
    if screen._compact_active_pane != "work":
        return
    if not screen.state.selected_entity_id:
        # Nothing is open (a cancelled New): show the list that has the focus.
        screen._reveal_library_for_input()
        return
    work_area = screen.query_one("#personas-work-area")
    for widget in screen.focus_chain:
        # Never a text field: the next letter key would edit it.
        if work_area in widget.ancestors and not isinstance(widget, (Input, TextArea)):
            screen.set_focus(widget)
            return


def shortcut_context(
    screen: PersonasScreen, *, transcript_open: bool
) -> ShortcutContext:
    """Truthful footer hints built from the live workbench state.

    Re-registered (replace-on-change) on every transition that changes an
    availability: entering/leaving an editor, selection changes, saves,
    deletes, focus moves and mode switches.
    """
    focused = screen.focused
    mode = screen.state.active_mode
    typing = isinstance(focused, (Input, TextArea))
    in_list = isinstance(focused, RoleplayItemList)
    has_row = in_list and focused.highlighted_id() is not None
    editing = screen._edit_mode in ("create", "edit")
    back_to_list = screen._narrow_detail_visible() and not (editing or transcript_open)
    return ShortcutContext(
        source="personas",
        actions=(
            ShortcutAction("esc", "list", available=back_to_list),
            ShortcutAction("", "Typing", available=typing),
            ShortcutAction("enter", "open", available=has_row),
            ShortcutAction("ctrl+s", "save", available=editing),
            ShortcutAction("ctrl+f", "search"),
            ShortcutAction(
                "ctrl+n",
                "new",
                available=(
                    mode != "characters" or screen._local_character_actions_allowed()
                ),
            ),
            ShortcutAction("esc", "back", available=editing or transcript_open),
            # task-2232: the hint names the one secondary CTA verbatim.
            ShortcutAction(
                "ctrl+enter",
                "Add to draft",
                available=screen._console_action_allowed(),
            ),
            # F-038: disclose the always-on accelerators that used to be
            # invisible (show=False bindings with no footer/chip mention).
            ShortcutAction("f6", "pane"),
            ShortcutAction("c/p/d/l", "mode", available=not typing),
            ShortcutAction("[ ]", "mode", available=not typing),
            # F-040: the sort cycle key applies where the Sort button shows.
            ShortcutAction(
                "s", "sort", available=in_list and mode in ("characters", "personas")
            ),
            # The items list's space binding turns dictionary and lore book
            # rows on and off (Roleplay frame B2a added lore), so it is
            # advertised in those two modes only (never claim a key that does
            # nothing in context).
            ShortcutAction(
                "space",
                "toggle",
                available=has_row and mode in ("dictionaries", "lore"),
            ),
        ),
    )


def aggregate_draft_snapshot(
    screen: PersonasScreen, *, generation: bool = True
) -> RoleplayDraftSnapshot:
    """Capture every Roleplay draft and save owner in one stable snapshot.

    Args:
        screen: The Roleplay screen.
        generation: Whether work that Discard cancels (reactions, a new Actor
            Pack) counts as in flight, next to saves and publications.
    """
    from ..Navigation.character_conversation_navigation import RoleplayDraftSnapshot

    detail = screen._selected_settings_detail()
    form_dirty = (
        detail.has_unsaved_settings
        if detail is not None
        else screen.state.has_unsaved_changes
    )
    inflight: list[str] = []
    if screen._lore_settings_save_in_flight():
        inflight.append("lore settings")
    if screen._dictionary_settings_save_completion is not None:
        inflight.append("dictionary settings")
    if detail is not None and detail.entry_write.locked():
        inflight.append(detail.ENTRY_NOUN)
    pack = screen._actor_pack_operation_task
    saving = generation or pack is None or pack.done()
    if screen._character_save_inflight and saving:
        inflight.append("character form")
    # ``_profile_save_inflight`` also remains true after a successful
    # save to deduplicate that editor baseline. Only the operation flag
    # denotes work that navigation must await.
    if screen._profile_save_operation_inflight and saving:
        inflight.append("Persona form")
    for domain, publishing, task in (
        (
            "character visuals",
            screen._visual_identity_publication_inflight,
            screen._visual_identity_operation_task,
        ),
        (
            "Persona visuals",
            screen._persona_shared_visual_identity_publication_inflight,
            screen._persona_shared_visual_identity_operation_task,
        ),
        (
            "Persona visuals",
            screen._persona_visual_publication_inflight,
            screen._persona_visual_operation_task,
        ),
    ):
        if publishing or (generation and task is not None and not task.done()):
            inflight.append(domain)
    attachments_dirty = False
    # The cached demand-mounted editor, never a DOM query: the 0.25 s
    # readiness poll gathers this aggregate on every tick (Roleplay B1).
    try:
        editor = screen._ready_center_view("character-editor")
        attachments_dirty = editor is not None and editor.has_unsaved_attachment()
    except (AttributeError, QueryError):
        pass
    visual = screen._persona_visual_authoring
    return RoleplayDraftSnapshot(
        form_dirty=bool(form_dirty),
        character_visual_dirty=screen._visual_identity_authoring is not None,
        persona_visual_dirty=bool(
            screen._persona_shared_visual_identity_authoring is not None
            or (visual is not None and visual.dirty)
        ),
        attachments_dirty=attachments_dirty,
        inflight_save_domains=tuple(dict.fromkeys(inflight)),
        entry_draft=detail.entry_draft if detail is not None else "",
    )


def ask_about_entry_draft(screen: PersonasScreen, message: EntryDraftAtRisk) -> None:
    """Ask before an action inside the open item drops unadded entry text."""
    from .roleplay_draft_guard import resolve_entry_draft

    message.stop()
    if screen._guard_active:
        return
    screen._guard_active = True
    screen.run_worker(
        resolve_entry_draft(screen, message, screen.app.push_screen_wait),
        group="personas-guard",
    )


def revert_dialog(screen: PersonasScreen, revision: int) -> ConfirmationDialog:
    """Build the version Revert confirmation, naming any unadded entry text."""
    from ...Widgets.confirmation_dialog import ConfirmationDialog
    from ...Widgets.Persona_Widgets.personas_dictionary_detail import (
        PersonasDictionaryDetailWidget,
    )

    detail = screen.query_one(PersonasDictionaryDetailWidget)
    message = (
        f"Revert to revision {revision}? Current settings and entries are replaced."
    )
    if detail.entry_draft:
        message += (
            " Text typed into the entry form and not added yet"
            f" ({detail.entry_draft}) will be lost."
        )
    return ConfirmationDialog(
        title="Revert",
        message=message,
        confirm_label="Revert",
        cancel_label="Cancel",
    )
