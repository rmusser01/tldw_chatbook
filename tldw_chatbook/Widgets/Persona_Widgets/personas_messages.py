"""Screen-independent message contracts for Personas workbench widgets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from textual.message import Message

if TYPE_CHECKING:
    from collections.abc import Callable

    from tldw_chatbook.UI.Persona_Modules.roleplay_list_window_state import WindowIntent


PersonaWorkbenchMode = Literal[
    "characters",
    "personas",
    "prompts",
    "dictionaries",
    "lore",
    "import_export",
]
PersonaEntityKind = Literal[
    "character",
    "persona",
    "prompt",
    "dictionary",
    "lore",
]
PersonaAction = Literal[
    "new",  # frame slice B2b: open the New chooser (+ New, Ctrl+N)
    "create",  # a blank item of the current kind, at once
    "import",
    "export",
    "duplicate",
    "toggle_enabled",
    "attach_to_console",
    "start_chat",
    "save",
    "cancel",
    "refresh",
    "retry",  # frame slice B2b: read the failed items list again (spec 1.5.4)
]
PersonaBuddyAction = Literal["use", "show", "close", "disable"]
PersonaBuddySource = Literal["local", "server"]
ActorPackExportActorKind = Literal["character", "persona"]


@dataclass(frozen=True, slots=True)
class _PersonaBuddyActionPayload:
    action: PersonaBuddyAction
    source: PersonaBuddySource
    persona_id: str
    revision: int


class PersonaBuddyActionRequested(Message):
    """Request one explicit Buddy ownership or visibility change."""

    __slots__ = ("_payload",)

    def __init__(
        self,
        *,
        action: PersonaBuddyAction,
        source: PersonaBuddySource,
        persona_id: str,
        revision: int,
    ) -> None:
        super().__init__()
        if (
            action not in {"use", "show", "close", "disable"}
            or source not in {"local", "server"}
            or not persona_id
            or type(revision) is not int
            or revision < 1
        ):
            raise ValueError("invalid Persona Buddy action")
        self._payload = _PersonaBuddyActionPayload(
            action=action,
            source=source,
            persona_id=persona_id,
            revision=revision,
        )

    @property
    def action(self) -> PersonaBuddyAction:
        return self._payload.action

    @property
    def source(self) -> PersonaBuddySource:
        return self._payload.source

    @property
    def persona_id(self) -> str:
        return self._payload.persona_id

    @property
    def revision(self) -> int:
        return self._payload.revision


@dataclass(frozen=True, slots=True)
class _ActorPackExportPayload:
    actor_kind: ActorPackExportActorKind
    source: PersonaBuddySource
    local_actor_id: str
    actor_revision: int


class ActorPackExportRequested(Message):
    """Request export of one exact selected local actor revision."""

    __slots__ = ("_payload",)

    def __init__(
        self,
        *,
        actor_kind: ActorPackExportActorKind,
        source: PersonaBuddySource,
        local_actor_id: str,
        actor_revision: int,
    ) -> None:
        super().__init__()
        if (
            actor_kind not in {"character", "persona"}
            or source not in {"local", "server"}
            or type(local_actor_id) is not str
            or not local_actor_id
            or type(actor_revision) is not int
            or actor_revision < 1
        ):
            raise ValueError("invalid Actor Pack export request")
        self._payload = _ActorPackExportPayload(
            actor_kind=actor_kind,
            source=source,
            local_actor_id=local_actor_id,
            actor_revision=actor_revision,
        )

    @property
    def actor_kind(self) -> ActorPackExportActorKind:
        return self._payload.actor_kind

    @property
    def source(self) -> PersonaBuddySource:
        return self._payload.source

    @property
    def local_actor_id(self) -> str:
        return self._payload.local_actor_id

    @property
    def actor_revision(self) -> int:
        return self._payload.actor_revision


class PersonaModeChanged(Message):
    """Request a Personas workbench mode change."""

    def __init__(self, mode: PersonaWorkbenchMode) -> None:
        super().__init__()
        self.mode = mode


class PersonaEntitySelected(Message):
    """Notify the workbench that a character, persona, or related asset was selected."""

    def __init__(
        self,
        *,
        entity_kind: PersonaEntityKind,
        entity_id: str,
        entity_name: str,
        runtime_target: str | None = None,
    ) -> None:
        super().__init__()
        self.entity_kind = entity_kind
        self.entity_id = entity_id
        self.entity_name = entity_name
        self.runtime_target = runtime_target


class DeferredPersonaEntitySelected(PersonaEntitySelected):
    """A first-match activation still owned by its cancellable window intent."""

    def __init__(
        self,
        *,
        entity_kind: PersonaEntityKind,
        entity_id: str,
        entity_name: str,
        intent: WindowIntent,
    ) -> None:
        super().__init__(
            entity_kind=entity_kind, entity_id=entity_id, entity_name=entity_name
        )
        self.intent = intent


class PersonaSearchChanged(Message):
    """Notify the workbench that list search or filter input changed."""

    def __init__(self, *, query: str = "", filter_text: str = "") -> None:
        super().__init__()
        self.query = query
        self.filter_text = filter_text


class PersonaActionRequested(Message):
    """Request a Personas action without coupling child widgets to a screen class."""

    def __init__(
        self,
        *,
        action: PersonaAction,
        entity_kind: PersonaEntityKind | None = None,
        entity_id: str | None = None,
    ) -> None:
        super().__init__()
        self.action = action
        self.entity_kind = entity_kind
        self.entity_id = entity_id


class PersonaSearchSubmitted(Message):
    """Enter in the library search box (frame slice B2a, spec 1.6's 4-key find)."""


class AlsoInRequested(Message):
    """Enter or a click on an ``Also in:`` target (frame slice B2b, spec 1.5.4).

    The screen switches to ``kind``'s list with the search applied, through
    the unsaved guard.
    """

    def __init__(self, kind: str) -> None:
        super().__init__()
        self.kind = kind


class PersonaSortCycleRequested(Message):
    """The user asked to advance the library sort (screen decides the next key)."""


class PersonaTagFilterRequested(Message):
    """The user asked to open the tag filter (characters only)."""


class PersonaMarksChanged(Message):
    """The library pane's marked (multi-selected) row set changed (F-040).

    ``marks`` is a tuple of ``(kind, item_id, name)`` triples in row order;
    empty when the last mark was cleared.
    """

    def __init__(self, marks: tuple[tuple[str, str, str], ...]) -> None:
        super().__init__()
        self.marks = marks


class EntryDraftAtRisk(Message):
    """An action inside the open item would drop unadded entry text.

    Args:
        detail: The detail widget whose entry form holds the text.
        proceed: Carries the action out; called once the text is stored or
            dropped, and never on Stay.
        deletes_entry: The action deletes the entry the form shows.
    """

    def __init__(
        self, detail: Any, proceed: Callable[[], object], *, deletes_entry: bool
    ) -> None:
        super().__init__()
        self.detail = detail
        self.proceed = proceed
        self.deletes_entry = deletes_entry
        #: The table the action was chosen from. Dictionary ids are positions,
        #: so after a reload the same id may name another entry.
        self.entries = detail.shown_entries
        self.stale = detail.entries_stale


__all__ = [
    "ActorPackExportActorKind",
    "AlsoInRequested",
    "ActorPackExportRequested",
    "EntryDraftAtRisk",
    "PersonaAction",
    "PersonaActionRequested",
    "PersonaBuddyAction",
    "PersonaBuddyActionRequested",
    "PersonaBuddySource",
    "PersonaEntityKind",
    "PersonaEntitySelected",
    "PersonaMarksChanged",
    "PersonaModeChanged",
    "PersonaSearchChanged",
    "PersonaSearchSubmitted",
    "PersonaSortCycleRequested",
    "PersonaTagFilterRequested",
    "PersonaWorkbenchMode",
]
