"""Shared state model for the destination-native Personas workbench."""

from __future__ import annotations

import asyncio
import dataclasses
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    import threading
    import weakref
    from collections.abc import Callable
    from pathlib import Path

    from tldw_chatbook.Character_Chat.persona_visual_identity import (
        LocalPersonaVisualIdentityAuthority,
    )
    from tldw_chatbook.Character_Chat.visual_identity import VisualIdentityCandidate
    from tldw_chatbook.Persona_Visual.authoring import PersonaVisualAuthoringDraft
    from tldw_chatbook.Persona_Visual.authoring_workspace import (
        PersonaVisualAuthoringWorkspace,
    )
    from tldw_chatbook.Persona_Visual.importer import PersonaVisualImportReview
    from tldw_chatbook.TTS import (
        AssignedTTSProfileSnapshot,
        CharacterRef,
        LoadedTTSProfile,
        TTSProfileAvailability,
    )
    from tldw_chatbook.Widgets.Persona_Widgets.persona_profile_editor_widget import (
        PersonaProfileEditorWidget,
    )
    from tldw_chatbook.Widgets.Persona_Widgets.personas_character_editor_widget import (
        PersonasCharacterEditorWidget,
    )
    from tldw_chatbook.Widgets.Persona_Widgets.personas_pane_messages import (
        VisualIdentityAssetMetadata,
        VisualIdentityPackMetadata,
    )
    from tldw_chatbook.Widgets.Persona_Widgets.personas_persona_visual_pack_widget import (
        PersonasPersonaVisualPackWidget,
    )
    from tldw_chatbook.Widgets.Persona_Widgets.personas_visual_identity_pack_widget import (
        PersonasVisualIdentityPackWidget,
    )


from dataclasses import dataclass

from .personas_messages import (
    EntryDraftAtRisk,
    PersonaEntityKind,
    PersonaWorkbenchMode,
)

VALID_PERSONA_MODES: tuple[PersonaWorkbenchMode, ...] = (
    "characters",
    "personas",
    "prompts",
    "dictionaries",
    "lore",
    "import_export",
)
VALID_PERSONA_ENTITY_KINDS: tuple[PersonaEntityKind, ...] = (
    "character",
    "persona",
    "prompt",
    "dictionary",
    "lore",
)
MODE_LABELS: dict[PersonaWorkbenchMode, str] = {
    "characters": "Characters",
    "personas": "Personas",
    "prompts": "Prompts",
    "dictionaries": "Dictionaries",
    "lore": "Lore",
    "import_export": "Import / Export",
}


@dataclass(slots=True)
class PersonasWorkbenchState:
    """Serializable state shared by future Personas workbench panes."""

    active_mode: PersonaWorkbenchMode = "characters"
    runtime_source: str = "local"
    search_query: str = ""
    filter_text: str = ""
    #: Active library sort key (see ``PersonasScreen._character_sort_cycle``).
    sort_key: str = "name_asc"
    #: Active characters-only tag filter (``None`` means "all tags").
    tag_filter: str | None = None
    selected_entity_kind: PersonaEntityKind | None = None
    selected_entity_id: str | None = None
    selected_entity_name: str = ""
    selected_runtime_target: str | None = None
    is_loading: bool = False
    has_unsaved_changes: bool = False
    status_message: str = "Mode: Characters"

    def switch_mode(self, mode: PersonaWorkbenchMode) -> None:
        """Switch the active workbench mode and clear mode-scoped edit state."""
        if mode not in VALID_PERSONA_MODES:
            raise ValueError(f"Unsupported Personas mode: {mode}")
        self.active_mode = mode
        self.clear_selection()
        # Each mode starts with a fresh list: default sort and no tag filter.
        # Search is cleared by the screen's _apply_mode.
        self.sort_key = "name_asc"
        self.tag_filter = None
        self.has_unsaved_changes = False
        self.is_loading = False
        self.status_message = f"Mode: {MODE_LABELS[mode]}"

    def select_entity(
        self,
        *,
        entity_kind: PersonaEntityKind,
        entity_id: str,
        entity_name: str,
        runtime_target: str | None = None,
    ) -> None:
        """Select an entity and derive its Console runtime target when omitted."""
        if entity_kind not in VALID_PERSONA_ENTITY_KINDS:
            raise ValueError(f"Unsupported Personas entity kind: {entity_kind}")
        self.selected_entity_kind = entity_kind
        self.selected_entity_id = str(entity_id)
        self.selected_entity_name = str(entity_name)
        self.selected_runtime_target = runtime_target or self._default_runtime_target(
            entity_kind,
            self.selected_entity_id,
        )
        self.status_message = f"Selected: {self.selected_entity_name}"

    def clear_selection(self) -> None:
        """Clear the selected entity without changing the active mode."""
        self.selected_entity_kind = None
        self.selected_entity_id = None
        self.selected_entity_name = ""
        self.selected_runtime_target = None

    def reset_for_runtime_source_change(self, runtime_source: str) -> None:
        """Reset source-scoped state after switching local/server runtime authority."""
        self.runtime_source = str(runtime_source or "local")
        self.search_query = ""
        self.filter_text = ""
        self.sort_key = "name_asc"
        self.tag_filter = None
        self.clear_selection()
        self.is_loading = False
        self.has_unsaved_changes = False
        self.status_message = f"Mode: {MODE_LABELS[self.active_mode]}"

    def selected_metadata(self) -> dict[str, str]:
        """Return stable Console handoff metadata for the selected entity."""
        if (
            self.selected_entity_kind is None
            or self.selected_entity_id is None
            or self.selected_runtime_target is None
        ):
            return {}
        return {
            "selected_kind": self.selected_entity_kind,
            "selected_record_id": self.selected_entity_id,
            "selected_name": self.selected_entity_name,
            "selected_target_id": self.selected_runtime_target,
        }

    def _default_runtime_target(
        self, entity_kind: PersonaEntityKind, entity_id: str
    ) -> str:
        return f"{self.runtime_source}:{entity_kind}:{entity_id}"


__all__ = [
    "EntryFormDraft",
    "MODE_LABELS",
    "VALID_PERSONA_ENTITY_KINDS",
    "VALID_PERSONA_MODES",
    "PersonasWorkbenchState",
]


@dataclasses.dataclass(frozen=True, slots=True)
class _CharacterTTSControlSnapshot:
    """Exact service and authority tokens behind one rendered control state."""

    request_generation: int
    runtime_source: str
    character_id: str
    character_ref: CharacterRef
    repository_generation: int
    loaded_profiles: tuple[LoadedTTSProfile, ...]
    availability: tuple[TTSProfileAvailability, ...]
    current: AssignedTTSProfileSnapshot | None
    assignment_count: int | None
    configuration_revision: int
    catalog_revision: int | None
    expected_server_id: str | None
    server_context_capture: object | None = dataclasses.field(
        repr=False,
        compare=False,
    )

@dataclasses.dataclass(frozen=True, slots=True)
class _ActorPackExportUIAuthority:
    """Exact screen and selection authority for one app-owned export."""

    source: str
    actor_kind: str
    local_actor_id: str
    actor_revision: int
    session_generation: int
    screen: object = dataclasses.field(repr=False, compare=False)
    controller: object = dataclasses.field(repr=False, compare=False)
    service: object = dataclasses.field(repr=False, compare=False)

class _CharacterTTSAuthorityUnavailable(RuntimeError):
    """Stable character authority could not be proved."""

class _CharacterTTSMixedSnapshot(RuntimeError):
    """Repository or capability observations did not form one snapshot."""

@dataclasses.dataclass(frozen=True, slots=True)
class _CharacterVisualIdentityLoadSnapshot:
    """Authority captured before an editor pack-metadata worker starts."""

    editor_ref: weakref.ReferenceType[PersonasCharacterEditorWidget]
    db: object | None
    character_id: int | None
    screen_generation: int
    editor_session_token: int

@dataclasses.dataclass(frozen=True, slots=True)
class _VisualIdentityPreviewSnapshot:
    """Weak, path-free authority snapshot for one selected preview."""

    editor_ref: weakref.ReferenceType[PersonasCharacterEditorWidget]
    browser_ref: weakref.ReferenceType[PersonasVisualIdentityPackWidget]
    db: object
    character_id: int
    screen_generation: int
    editor_session_token: int
    binding_id: int
    pack_id: int
    pack_version_id: int
    source_kind: str
    asset: VisualIdentityAssetMetadata

@dataclasses.dataclass(frozen=True, slots=True)
class _VisualIdentityAuthorSnapshot:
    """Exact editor/browser authority for one unpublished candidate."""

    editor_ref: weakref.ReferenceType[PersonasCharacterEditorWidget]
    browser_ref: weakref.ReferenceType[PersonasVisualIdentityPackWidget]
    db: object
    character_id: int
    screen_generation: int
    editor_session_token: int
    binding_id: int
    pack_id: int
    pack_version_id: int

@dataclasses.dataclass(slots=True)
class _VisualIdentityAuthoringState:
    """One candidate plus cancellation shared by its provider calls."""

    snapshot: _VisualIdentityAuthorSnapshot
    candidate: VisualIdentityCandidate
    cancel_event: threading.Event
    authoritative_pack: VisualIdentityPackMetadata

@dataclasses.dataclass(frozen=True, slots=True)
class _PersonaVisualAuthorSnapshot:
    """Exact local Persona editor authority for one isolated visual draft."""

    editor_ref: weakref.ReferenceType[PersonaProfileEditorWidget]
    browser_ref: weakref.ReferenceType[PersonasPersonaVisualPackWidget]
    db: object
    local_service: object
    persona_id: str
    persona_revision: int
    screen_generation: int
    editor_session_token: int

@dataclasses.dataclass(frozen=True, slots=True)
class _PersonaSharedVisualIdentityLoadSnapshot:
    """Exact local Persona editor authority for Shared Identity metadata."""

    editor_ref: weakref.ReferenceType[PersonaProfileEditorWidget]
    db: object
    local_service: object
    persona_id: str
    persona_revision: int
    screen_generation: int
    editor_session_token: int

@dataclasses.dataclass(frozen=True, slots=True)
class _PersonaSharedVisualIdentityAuthorSnapshot:
    """Exact Persona/editor/pack authority for one unpublished reaction draft."""

    editor_ref: weakref.ReferenceType[PersonaProfileEditorWidget]
    browser_ref: weakref.ReferenceType[PersonasVisualIdentityPackWidget]
    db: object
    local_service: object
    persona_id: str
    persona_revision: int
    persona_authority: LocalPersonaVisualIdentityAuthority
    screen_generation: int
    editor_session_token: int
    binding_id: int
    pack_id: int
    pack_version_id: int

@dataclasses.dataclass(slots=True)
class _PersonaSharedVisualIdentityAuthoringState:
    """One Persona reaction candidate plus its cancellation authority."""

    snapshot: _PersonaSharedVisualIdentityAuthorSnapshot
    candidate: VisualIdentityCandidate
    cancel_event: threading.Event
    authoritative_pack: VisualIdentityPackMetadata

@dataclasses.dataclass(slots=True)
class _PersonaVisualAuthoringState:
    """One unpublished Persona Visual draft plus its private source lease."""

    snapshot: _PersonaVisualAuthorSnapshot
    draft: PersonaVisualAuthoringDraft
    source_root: Path = dataclasses.field(repr=False)
    workspace: PersonaVisualAuthoringWorkspace | None = dataclasses.field(
        default=None, repr=False
    )
    import_review: PersonaVisualImportReview | None = dataclasses.field(
        default=None, repr=False
    )
    dirty: bool = False

@dataclasses.dataclass(frozen=True, slots=True)
class _CharacterSaveAuthority:
    """Editor identity allowed to reconcile one completed character save."""

    editor_ref: weakref.ReferenceType[PersonasCharacterEditorWidget]
    selected_id: str | None
    edit_mode: str
    screen_generation: int
    editor_session_token: int

@dataclasses.dataclass(frozen=True, slots=True)
class _ActorPackPortraitChoice:
    """One immutable eligible local portrait option."""

    character_id: int
    name: str
    revision: int
    sha256: str

@dataclasses.dataclass(frozen=True, slots=True)
class _ActorPackCreateSession:
    """Workbench authority for one pack-ready actor draft."""

    generation: int
    actor_kind: str
    source: str
    editor_generation: int
    editor_session_token: int
    portrait_choices: tuple[_ActorPackPortraitChoice, ...] = ()


if TYPE_CHECKING:
    from textual.widget import Widget as _EntryFormHost
else:
    _EntryFormHost = object


class EntryFormDraft(_EntryFormHost):
    """The unsaved half of a lore or dictionary entry form (TASK-33910.67).

    Mixed into both detail widgets. The form is always filled from an entry or
    reset to blank, and what it was last given is the baseline: any difference
    is text the user typed and has not added yet.
    """

    #: ``(selector, blank value)`` per control; the first one is the key field.
    ENTRY_CONTROLS: ClassVar[tuple[tuple[str, Any], ...]] = ()
    #: What the unsaved question calls one entry.
    ENTRY_NOUN: ClassVar[str] = "entry"
    #: The entries table; its cursor stays on the entry the form shows.
    ENTRIES_TABLE: ClassVar[str] = ""
    #: Entry ids are places in the list, so a delete or a move renames the rest.
    ENTRY_IDS_ARE_POSITIONS: ClassVar[bool] = False

    #: The entry the form was filled from, or None for a blank form.
    _form_entry_id: str | None = None
    #: The row the form was filled from, whatever a save would do with it.
    _form_row_id: str | None = None
    #: None until an item is loaded, so a fresh mount never counts as edited.
    _form_baseline: tuple | None = None
    #: The stored entries changed and the table does not show it yet.
    _entries_stale: bool = False
    #: Goes up whenever an entry id may have come to name another entry.
    ids_version: int = 0
    #: Stored ids shifted, and the table still shows the old ones.
    _shift_unshown: bool = False

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        #: Held while the item's entries are written and reloaded. The unsaved
        #: question waits for it, so it never stores the same text twice.
        self.entry_write = asyncio.Lock()

    def entry_snapshot(self) -> tuple:
        """The raw entry controls, unfinished input included."""
        controls: list[Any] = [self.query_one(sel) for sel, _ in self.ENTRY_CONTROLS]
        return tuple(
            control.text if hasattr(control, "text") else control.value
            for control in controls
        )

    def _set_entry_controls(self, values: tuple) -> None:
        for (selector, _), value in zip(self.ENTRY_CONTROLS, values, strict=True):
            control = self.query_one(selector)
            setattr(control, "text" if hasattr(control, "text") else "value", value)

    def _mark_entry_filled(self, entry_id: str) -> None:
        """Take the form as just filled from ``entry_id``."""
        self._form_entry_id = None if self._entries_stale else entry_id
        self._form_row_id = entry_id
        self._form_baseline = self.entry_snapshot()

    def reset_entry_form(self) -> None:
        """Blank the form: text typed for one item never follows into another."""
        self._set_entry_controls(tuple(blank for _, blank in self.ENTRY_CONTROLS))
        self._form_entry_id = None
        self._form_row_id = None
        self.ids_version += 1  # another item, or no entries left
        self._form_baseline = self.entry_snapshot()

    def acknowledge_entry_change(self, saved: tuple | None) -> None:
        """Note that the item's stored entries changed, before they reload.

        The reload refills the form. Should it fail, the form is tied to no
        entry, whichever old row is picked next (dictionary ids are positions,
        so an old one may now name another entry): a later Save adds one
        instead of overwriting.

        Args:
            saved: ``entry_snapshot()`` the stored request was built from
                (anything typed since stays a draft), or None for a delete or
                a move.
        """
        self._form_entry_id = None
        self._entries_stale = True
        if saved is not None:
            self._form_baseline = saved
        elif self.ENTRY_IDS_ARE_POSITIONS:
            self.ids_version += 1
            self._shift_unshown = True

    def _take_entries(self, entries: list[dict]) -> None:
        """Take freshly read entries, before the table shows them."""
        self._entries = list(entries)
        self._entries_stale = False
        if self._shift_unshown:
            self._shift_unshown = False
            self.ids_version += 1  # for an action picked from the old table
            self._form_row_id = None

    def entry_stored(self, submitted: tuple) -> bool:
        """Whether ``submitted``, a draft's ``entry_snapshot()``, was stored."""
        return self._form_baseline == submitted

    def discard_entry(self) -> None:
        """Put the form back to what it was last filled with."""
        if self._form_baseline is not None:
            self._set_entry_controls(self._form_baseline)

    @staticmethod
    def _entry_key(raw: str) -> Any:
        """The key field as it would be stored, to tell a new key from spacing."""
        return raw.strip()

    @property
    def draft_entry_id(self) -> str | None:
        """The entry that saving the draft changes, or None when it adds one.

        A form always shows some entry once an item has any, so a new entry is
        typed over an old one. Only an unchanged key means the same entry;
        otherwise Save adds, and nothing is overwritten.
        """
        if self._form_baseline is None or self._entry_key(
            self.entry_snapshot()[0]
        ) != self._entry_key(self._form_baseline[0]):
            return None
        return self._form_entry_id

    @property
    def entry_draft(self) -> str:
        """What the unsaved question calls the typed text, or ``""`` if none."""
        if self._form_baseline is None or self.entry_snapshot() == self._form_baseline:
            return ""
        return f"{'new' if self.draft_entry_id is None else 'changed'} {self.ENTRY_NOUN}"

    # ----- actions inside the open item (TASK-33910.68) -----

    @property
    def entries_stale(self) -> bool:
        """Whether the last change was stored but could not be shown."""
        return self._entries_stale

    def leave_entry(
        self, proceed: Callable[[], object], *, deletes_entry: bool = False
    ) -> None:
        """Run an action that replaces the form, asking first if it holds a draft.

        Args:
            proceed: The action.
            deletes_entry: Whether it deletes the entry the form shows.
        """
        if self.entry_draft:
            self.post_message(
                EntryDraftAtRisk(self, proceed, deletes_entry=deletes_entry)
            )
        else:
            proceed()

    def pick_entry(self, entry_id: str) -> None:
        """Show another entry; the one the draft was typed over is no move."""
        if not self.entry_draft or entry_id != self._form_row_id:
            self.leave_entry(lambda: self._show_entry(entry_id))

    def _row_reached(self, entry_id: str) -> None:
        """Answer the table's own cursor, which has already moved."""
        if entry_id != self.selected_entry_id:
            return  # it has moved on since, and that move sent its own event
        if self.entry_draft:
            self._move_cursor_to(self._form_row_id)
        self.pick_entry(entry_id)

    def _show_entry(self, entry_id: str) -> None:
        self._move_cursor_to(entry_id)
        self._fill_form_from_entry(entry_id)

    def _move_cursor_to(self, entry_id: str | None) -> None:
        ids = self.entry_ids_in_order()
        if entry_id in ids:
            self.query_one(self.ENTRIES_TABLE).move_cursor(row=ids.index(entry_id))
