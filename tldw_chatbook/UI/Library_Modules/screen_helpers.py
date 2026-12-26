"""Library screen helpers under ADR-097's decomposition boundary.

Library retains its public imports; study/landing use its live defining globals.
Config readers stay screen-owned so patches to ``get_cli_setting`` and
``_read_library_ingest_options_from_config`` reach their original global lookup.
See Docs/superpowers/specs/2026-09-01-library-screen-decomposition-design.md.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any


from ...Library.library_content_evidence import LibraryEvidenceStatus
from ...Library.library_rail_state import LibraryLifecycle
from ...runtime_policy.server_event_scope import event_principal_id_from_active_context
from ...STT.transcribe_cpp_config import is_gguf_file
from ...Third_Party.textual_fspicker import Filters
from ..Screens.study_scope_models import (
    StudyScopeContext,
    StudySourceItem,
    summarize_carried_titles,
)
from .screen_constants import (
    LIBRARY_NOTE_BLANK_SEED_TITLE,
)

if TYPE_CHECKING:
    from textual.worker import Worker

    from ..Screens.library_screen import LibraryScreen


def _library_screen_is_current(screen: Any) -> bool:
    """Reject delayed callbacks owned by a replaced, detached or exiting Library screen.

    TASK-42012: ``is_attached`` is False once shutdown sets ``App._exit``, and
    an empty stack makes ``app.screen`` raise; neither screen is current.
    """
    try:
        return bool(screen.is_attached) and screen.app.screen is screen
    except Exception:
        return False


def refresh_library_onboarding_evidence(screen: LibraryScreen) -> Worker | None:
    """Refresh the landing and check content until graduation is saved."""
    screen._library_onboarding_generation += 1
    generation = screen._library_onboarding_generation
    saved_graduation = (
        screen._library_lifecycle is LibraryLifecycle.GRADUATED
        and screen._library_lifecycle_last_persisted is LibraryLifecycle.GRADUATED
    )
    back_was_admitted = (
        screen._library_lifecycle is LibraryLifecycle.EXPANDED
        and screen._library_onboarding_all_empty
    )
    screen._library_onboarding_all_empty = False
    screen._library_onboarding_status = (
        LibraryEvidenceStatus.SETTLED
        if saved_graduation
        else LibraryEvidenceStatus.LOADING
    )
    screen._sync_library_onboarding_status_copy()
    if not screen.is_attached:
        return None
    if back_was_admitted:
        screen._sync_library_rail_lifecycle_presentation()
    elif screen.is_mounted:
        screen._sync_library_landing_lifecycle_presentation()
    if saved_graduation:
        # Saved graduation is permanent. Unsaved transitions still retry.
        return None
    return screen.run_worker(
        screen._gather_library_onboarding_evidence(generation),
        group="library_onboarding_evidence",
        exclusive=True,
    )


def library_note_persisted_title(raw_title: str) -> str:
    """The exact title a note with ``raw_title`` is actually stored under.

    (P0, xhigh review + live-verify round) The save port substitutes the
    seed title for a blank one on the wire (task-2858's reviewed decision:
    an emptied-out title persists as "Untitled", never as a blank row
    name), but ``DatabaseNotePortSaveReply`` carries no title back -- so
    the session snapshot's baseline kept the blank the draft had while the
    DB row was named "Untitled", and every list row patched from that
    snapshot inherited the disagreement. The substitution is a pure
    function of the payload title, so both sides derive it from HERE
    instead of one side guessing: the port before the write, the list
    patch after it.

    Args:
        raw_title: The draft/payload title exactly as the user left it.

    Returns:
        ``raw_title`` when it carries any non-whitespace text, otherwise
        :data:`LIBRARY_NOTE_BLANK_SEED_TITLE`.
    """
    return raw_title if raw_title.strip() else LIBRARY_NOTE_BLANK_SEED_TITLE


def _ingestible_file_filters() -> Filters:
    """Filters that separate importable files from the rest.

    The picker previously listed every file regardless of whether ingest
    could do anything with it, so a user could pick something that was only
    ever going to fail. The supported set is taken from the ingest capability
    layer, so it cannot drift from what the pipeline actually accepts.
    """
    from ...Library.ingest_capabilities import UNSUPPORTED_GROUP, get_type_group

    def _is_ingestible(path: Path) -> bool:
        try:
            return get_type_group(str(path)) != UNSUPPORTED_GROUP
        except Exception:
            return False
    return Filters(
        ("Importable files", _is_ingestible),
        ("All files", lambda _path: True),
    )


def _transcribe_cpp_gguf_filters() -> Filters:
    """Restrict the direct-local model picker to GGUF files."""
    return Filters(("GGUF models", is_gguf_file))


def _library_carries_forward_line(titles: Sequence[str]) -> str:
    """Build the handoff canvas's capped, markup-escaped carries-forward line.

    Args:
        titles: Sampled source titles (notes/media/conversations) that will
            carry forward into Study. Must be non-empty -- callers render no line at all
            when there is no source context (see ``study_handoff_copy``).

    Returns:
        ``"Carries forward: a, b, c"`` when there are at most
        ``LIBRARY_STUDY_HANDOFF_TITLES_CAP`` titles, else ``"Carries
        forward: a, b, c and N more."`` where N counts the rest of what Study
        keeps -- the same ``summarize_carried_titles`` rule Study's banner
        renders (TASK-34000.6), so the two descriptions cannot disagree.
    """
    summary = summarize_carried_titles(titles)  # cleans + escapes (one rule)
    if summary.remaining > 0:
        return f"Carries forward: {summary.text}."
    return f"Carries forward: {summary.text}"


def _unbreakable_size_text(size_text: str) -> str:
    """Drop the space between a formatted size's number and its unit, so
    the rail's narrow Details column never wraps mid-unit (task-2859 item
    5: "Prompts 144.0 / KB").

    A non-breaking space (U+00A0) was the first thing tried here and does NOT work:
    Rich's own word-wrap splitter (``rich._wrap.words``, used by every plain ``Static``)
    tokenizes on ``re.compile(r"\\s*\\S+\\s*")``, and Python's ``re`` module's
    Unicode-aware ``\\s`` matches U+00A0 the same as an ordinary space -- confirmed by
    reproducing the exact wrap live (rail width ~24-26 cells still split "144.0" from
    "KB" with the NBSP already in place) and again directly against ``rich._wrap`` at
    that width. Removing the space entirely denies the wrapper any character to split on
    there at all -- verified stable across widths 20-29.

    ``get_formatted_file_size``/``get_formatted_db_size_with_wal`` values (e.g. ``"144.0
    KB"``, ``"512 B"``) carry exactly one space; a fallback value with no space at all
    (``"?"``, ``"N/A"``, ``"Error"``) passes through unchanged.
    """
    return size_text.replace(" ", "")


def _active_library_principal_id(app_instance: Any) -> str | None:
    """Authenticated principal scope for the active server context.

    Reads the auth token, which can be an OS-keyring read that blocks for seconds on
    Linux (TASK-32926): call it from a worker thread, never from the event loop.
    """
    server_context_provider = getattr(app_instance, "server_context_provider", None)
    get_active_context = getattr(server_context_provider, "get_active_context", None)
    if not callable(get_active_context):
        return None
    try:
        return event_principal_id_from_active_context(get_active_context())
    except Exception:
        return None


def _active_library_sync_scope(
    app_instance: Any, *, resolve_principal: bool = True
) -> dict[str, str | None]:
    runtime_policy = getattr(app_instance, "runtime_policy", None)
    runtime_state = runtime_policy.state if runtime_policy is not None else None
    active_source = str(
        getattr(runtime_state, "active_source", "local") or "local"
    ).lower()
    server_profile_id = getattr(runtime_state, "active_server_id", None)
    source_authority = (
        "server" if active_source == "server" and server_profile_id else "local"
    )
    authenticated_principal_id = None
    if source_authority == "server" and resolve_principal:
        authenticated_principal_id = _active_library_principal_id(app_instance)
    workspace_scope = None
    workspace_service = getattr(app_instance, "workspace_registry_service", None)
    get_active_workspace = getattr(workspace_service, "get_active_workspace", None)
    if callable(get_active_workspace):
        try:
            active_workspace = get_active_workspace()
            workspace_scope = getattr(active_workspace, "workspace_id", None)
        except Exception:
            workspace_scope = None
    return {
        "source_authority": source_authority,
        "server_profile_id": str(server_profile_id) if server_profile_id else None,
        "authenticated_principal_id": authenticated_principal_id,
        "workspace_scope": workspace_scope,
    }


def _record_value(record: Any, key: str, fallback: Any = "") -> Any:
    if isinstance(record, Mapping):
        return record.get(key, fallback)
    return getattr(record, key, fallback)


def _library_collection_record_data(record: Any) -> dict[str, Any]:
    return {
        "collection_id": _record_value(record, "collection_id"),
        "name": _record_value(record, "name"),
        "description": _record_value(record, "description"),
        "item_count": _record_value(record, "item_count", 0),
        "source_authority": _record_value(record, "source_authority", "local"),
        "sync_status": _record_value(record, "sync_status", "local-only"),
        "created_at": _record_value(record, "created_at"),
        "updated_at": _record_value(record, "updated_at"),
    }


def _library_collection_browse_summary(record: Any) -> dict[str, Any]:
    """Project one committed record into the strict bounded-page row shape."""
    return {
        "collection_id": _record_value(record, "collection_id"),
        "name": _record_value(record, "name"),
        "description": _record_value(record, "description"),
        "item_count": _record_value(record, "item_count", 0),
        "created_at": _record_value(record, "created_at"),
        "updated_at": _record_value(record, "updated_at"),
    }


def _collection_scoped_mirror_report(
    report: Mapping[str, Any] | None,
    collection_id: str,
) -> dict[str, Any] | None:
    if not report:
        return None
    actions = tuple(
        action
        for action in report.get("actions", ())
        if isinstance(action, Mapping)
        and isinstance(action.get("identity"), Mapping)
        and str(action["identity"].get("local_entity_id", "")) == collection_id
    )
    if not actions:
        return None
    scoped_report = dict(report)
    scoped_report["actions"] = actions
    scoped_report["mapped_count"] = len(actions)
    scoped_report["dry_run"] = bool(report.get("dry_run", True))
    scoped_report["write_enabled"] = bool(report.get("write_enabled", False))
    return scoped_report


def _collection_scoped_conflicts(
    conflict_reports: Sequence[Mapping[str, Any]],
    collection_id: str,
) -> tuple[Mapping[str, Any], ...]:
    scoped: list[Mapping[str, Any]] = []
    local_side_suffix = f":local:{collection_id}"
    remote_side_suffix = f":remote:{collection_id}"
    for conflict in conflict_reports:
        local_side_key = str(conflict.get("local_side_key") or "")
        remote_side_key = str(conflict.get("remote_side_key") or "")
        if local_side_key or remote_side_key:
            if local_side_key.endswith(local_side_suffix) or remote_side_key.endswith(
                remote_side_suffix
            ):
                scoped.append(conflict)
            continue
        details = conflict.get("details", {})
        if isinstance(details, Mapping):
            local_entity_id = details.get("local_entity_id")
            if local_entity_id is not None and str(local_entity_id) != collection_id:
                continue
        scoped.append(conflict)
    return tuple(scoped)


def _canonical_shortcut_key(key: str) -> str:
    """Fold a shortcut key label to its canonical dedupe form.

    (task-3312 #1) The footer's shared shortcut sets use display spellings ("esc", "F6")
    while ``BINDINGS`` uses Textual key names ("escape", "f6"); the F1 panel merges the
    two sources and must treat those as the SAME key or it advertises one action twice.

    Args:
        key: A shortcut key label from either source.

    Returns:
        A casefolded key with the "escape"/"esc" spelling unified.
    """
    lowered = key.strip().casefold()
    return "esc" if lowered == "escape" else lowered


def study_source_items(
    self: Any, *, source: Mapping[str, Any]
) -> tuple[StudySourceItem, ...]:
    source_items: list[StudySourceItem] = []
    source_type_map = {
        "notes": "note",
        "media": "media",
    }
    for source_type, study_source_type in source_type_map.items():
        for record in self._local_source_records[source_type]:
            source_id = self._source_record_id(record)
            if not source_id:
                continue
            source_items.append(
                source["StudySourceItem"](
                    source_type=study_source_type,
                    source_id=source_id,
                    label=self._source_title(source_type, record),
                )
            )
    return tuple(source_items)


def source_study_context(
    self: Any, *, source: Mapping[str, Any]
) -> StudyScopeContext | None:
    if not self._has_local_sources():
        return None
    material_titles: list[str] = []
    for source_type in ("notes", "media", "conversations"):
        material_titles.extend(self._source_sample_titles(source_type))
    return source["StudyScopeContext"](
        material_source=source["MATERIAL_SOURCE_LIBRARY"],
        material_title=source["MATERIAL_TITLE_LIBRARY_SOURCES"],
        material_summary=self._source_snapshot_body(),
        material_titles=tuple(material_titles),
        source_items=study_source_items(self, source=source),
        return_hint=source["MATERIAL_SOURCE_LIBRARY"],
    )


def source_study_handoff_titles(self: Any) -> tuple[str, ...]:
    material_titles: list[str] = []
    for source_type in ("notes", "media", "conversations"):
        material_titles.extend(self._source_sample_titles(source_type))
    return tuple(material_titles)


def study_handoff_copy(
    self: Any, kind: str, *, source: Mapping[str, Any]
) -> dict[str, str]:
    mode = source["LIBRARY_STUDY_HANDOFF_MODES"].get(
        kind,
        source["LIBRARY_STUDY_HANDOFF_MODES"]["study"],
    )
    titles = source_study_handoff_titles(self)
    has_context = self._has_local_sources()
    action_label = mode["action_label"]
    if has_context and titles:
        context_copy = source["_library_carries_forward_line"](titles)
    elif has_context:
        context_copy = "Carries forward: Library source snapshot (titles unavailable)"
    else:
        # No Library sources at all: the carries-forward line is omitted
        # entirely rather than stating the negative (the blocked
        # "recovery" line below already carries that signal).
        context_copy = ""
    return {
        "header": mode["header"],
        "action_label": action_label,
        "button_label": mode["button_label"],
        "purpose": mode["purpose"],
        "context": context_copy,
        "owner": source["LIBRARY_STUDY_HANDOFF_OWNERSHIP_COPY"],
        "recovery": (
            study_handoff_ready_copy(self, source=source)
            if has_context
            else (
                "Import sources or create notes first, or open "
                f"{action_label} globally without Library context."
            )
        ),
    }


def study_handoff_ready_copy(self: Any, *, source: Mapping[str, Any]) -> str:
    """The readiness line for a hand-off that HAS a source snapshot.

    TASK-34000.6 (S-05): "Source snapshot is ready." promised a generation local mode
    cannot run (Study refuses with "Source generation requires server mode."). In local
    mode the line says what needs a server and what still works by hand; server mode
    keeps the ready line.
    """
    if self._runtime_active_source() == "server":
        return source["LIBRARY_STUDY_HANDOFF_READY_COPY"]
    return source["LIBRARY_STUDY_HANDOFF_LOCAL_MODE_COPY"]


def follow_notes_focus(screen: Any) -> Callable[[Any], Any]:
    """Return a function that moves a Notes focus identity along with the focus.

    TASK-49587: a Notes repaint captures an identity when it is asked for and
    puts focus back there when it is done, which undid a click or key that came
    in between. Call this when the repaint is asked for, and the result right
    before the restore. If focus was put elsewhere since, the identity then
    names that control or, once the repaint has replaced it, its successor: by
    role, or by id for a control that has no role.

    Args:
        screen: The Library screen, or a controller that holds it.

    Returns:
        A function from the captured identity to the one to restore. It returns
        the captured one if nobody moved, or if the newer control is gone or
        cannot take focus.
    """
    owner = getattr(screen, "_screen", screen)
    asked_on = getattr(owner, "focus_place", None)

    def follow(identity: Any) -> Any:
        place = getattr(owner, "focus_place", None)
        # Nobody moved. An identity without a role goes on, to be completed:
        # its control has none, or focus was parked when it was captured.
        if place is None or (
            place is asked_on and (place.is_attached or identity.semantic_role)
        ):
            return identity
        role = owner._library_notes_semantic_role(place)
        if place.id and (not role or place is owner.focused):
            role = f"context-action:{place.id}"  # resolved by id, on any pane
        newer = dataclasses.replace(
            identity,
            semantic_role=role,
            note_id=getattr(place, "note_id", None) or identity.note_id,
        )
        if identity.stage == "rail" and place is not owner.focused:
            # The offset is the rail's: scroll to the control instead.
            newer = dataclasses.replace(newer, stage="notes", scroll_offset=None)
        target = owner._library_notes_role_target(newer)
        return newer if target is not None and target.focusable else identity

    return follow


def run_after_notes_repaint(screen: Any, action: Callable[[], Any]) -> bool:
    """Queue ``action`` behind the Notes repaint that has focus parked, if any.

    TASK-49587: Tab goes on from the focused control, so while a repaint has
    focus parked on a neighbour it waits for the control it gives focus back to.
    ``call_next`` puts it behind a second repaint that is waiting already.

    Args:
        screen: The Library screen.
        action: What to run once the repaint is done.

    Returns:
        Whether ``action`` was queued; ``False`` leaves it to the caller.
    """
    if screen.focused is screen.focus_place:
        return False
    for canvas in screen.query("#library-note-work-pane, #library-notes-canvas"):
        if canvas._recompose_required or getattr(canvas, "recompose_in_flight", False):
            canvas.call_next(action)
            return True
    return False


def land_stage_pick(
    screen: Any,
    destination: str,
    item_id: object,
    shell_selector: str,
    *,
    source: Mapping[str, Any],
) -> None:
    """Focus a still-pending item's first control once it mounts.
    Picks rebuild the list; user input can withdraw the screen's focus handoff.
    Until controls mount, the landing stays pending for the next detail sync.
    """
    if screen._library_stage_pick_landing != (destination, str(item_id)):
        return
    try:
        shell = screen.query_one(shell_selector, source["LibraryAdaptiveReaderShell"])
    except (source["NoMatches"], source["QueryError"]):
        return
    target = next(
        (
            candidate
            for candidate in screen.focus_chain
            if shell.work.display and shell.work in candidate.ancestors_with_self
        ),
        None,
    )
    if target is not None:
        screen._library_stage_pick_landing = None
        screen.set_focus(target)
