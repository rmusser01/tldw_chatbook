"""Pure UI-formatting, hierarchy, capability, and command helpers for WritingScreen."""

from __future__ import annotations

from collections.abc import Collection
from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:
    from tldw_chatbook.UI.Screens.writing_screen import WritingScreen
    from tldw_chatbook.UI.Writing_Modules.writing_assistant_controller import (
        WritingSceneContext,
    )
    from tldw_chatbook.UI.Writing_Modules.writing_controller import WritingController
    from tldw_chatbook.UI.Writing_Modules.writing_helper_models import (
        WritingHelperCounts,
    )


MEASURE_CLASSES: dict[str, str] = {
    "focused": "-measure-focused",
    "wide": "-measure-wide",
    "full": "-measure-full",
}


def footer_shortcuts_for_zone(zone: str) -> tuple[tuple[str, str], ...]:
    """Return ADR-299 footer shortcuts matching the active Writing focus zone."""
    if zone == "editor":
        return (
            ("Ctrl+S", "Save"),
            ("Ctrl+G", "Leader"),
            ("Ctrl+B", "Workbench"),
            ("Ctrl+J", "Agent"),
            ("Ctrl+O", "Switch"),
            ("Esc", "Command"),
        )
    if zone == "command":
        return (
            ("Space", "Leader"),
            ("i/Enter", "Editor"),
            ("Esc", "Editor"),
            ("Ctrl+B", "Workbench"),
            ("Ctrl+O", "Switch"),
        )
    if zone == "leader":
        return (
            ("Key", "Run action"),
            ("Esc", "Close"),
        )
    if zone == "outline":
        return (
            ("Enter", "Open/Toggle"),
            ("n", "New"),
            ("e", "Meta"),
            ("r", "Rename"),
            ("d", "Delete"),
            ("Shift+Up/Dn", "Reorder"),
            ("Ctrl+G", "Leader"),
            ("Esc", "Editor"),
        )
    if zone == "agent":
        return (
            ("Enter", "Send"),
            ("Ctrl+J", "Toggle Agent"),
            ("Ctrl+G", "Leader"),
            ("Esc", "Editor"),
        )
    if zone == "agent_inbox_list":
        return (
            ("Enter", "Open"),
            ("j/k", "Move"),
            ("Ctrl+J", "Toggle Agent"),
            ("Esc", "Editor"),
        )
    if zone == "agent_inbox_detail":
        return (
            ("e", "Expand"),
            ("Ctrl+J", "Toggle Agent"),
            ("Esc", "Back"),
        )
    return (
        ("Ctrl+G", "Leader"),
        ("Ctrl+B", "Workbench"),
        ("Ctrl+O", "Switch"),
    )


def format_helper_badge(counts: "WritingHelperCounts | None") -> str | None:
    """Format a quiet status-strip badge summarizing background helper job counts."""
    if counts is None:
        return None
    if counts.running > 0 and counts.ready > 0:
        return f"{counts.running} running · {counts.ready} ready"
    if counts.running > 0:
        return f"{counts.running} running"
    if counts.ready > 0:
        return f"{counts.ready} ready"
    if counts.failed > 0 and counts.interrupted > 0:
        return f"{counts.failed} failed · {counts.interrupted} interrupted"
    if counts.failed > 0:
        return f"{counts.failed} failed"
    if counts.interrupted > 0:
        return f"{counts.interrupted} interrupted"
    return None


def backend_helper_save_capabilities(
    scope_service: Any, source: str
) -> tuple[bool, bool, bool]:
    """Return ``(can_create_character, can_create_world_info, can_create_citation)``."""
    if scope_service is None:
        return False, False, False
    backend_attr = "server_service" if source == "server" else "local_service"
    backend = getattr(scope_service, backend_attr, None)
    if backend is None:
        return False, False, False
    return (
        callable(getattr(backend, "create_character", None)),
        callable(getattr(backend, "create_world_info", None)),
        callable(getattr(backend, "create_citation", None)),
    )


def compute_helper_target_label(
    job: Mapping[str, Any],
    *,
    active_scene_id: str | None,
    active_scene_title: str | None,
    known_scene_ids: Collection[str] | None = None,
) -> str:
    """Compute the human-readable save target label for a background helper job."""
    kind = str(job.get("kind") or "custom").strip().lower()
    origin_scene_id = str(job.get("origin_scene_id") or "").strip() or None
    origin_scene_title = str(job.get("origin_scene_title") or "").strip() or None
    origin_exists = bool(
        origin_scene_id
        and (known_scene_ids is None or origin_scene_id in known_scene_ids)
    )

    if kind in {"character", "world_info"}:
        if origin_exists:
            return origin_scene_title or "Originating scene"
        return "Project only"
    if kind == "research":
        if origin_exists:
            return origin_scene_title or "Originating scene"
        if active_scene_id:
            clean_active = str(active_scene_title or "").strip() or "Active scene"
            return f"Attach to current scene: {clean_active}"
        return "No scene open"
    return "Brief only"


def compute_helper_save_disabled_reason(
    job: Mapping[str, Any],
    *,
    active_scene_id: str | None,
    can_create_character: bool,
    can_create_world_info: bool,
    can_create_citation: bool,
    known_scene_ids: Collection[str] | None = None,
) -> str | None:
    """Return a concise explanation when promoting a ready helper job is disabled."""
    status = str(job.get("status") or "").strip().lower()
    if status != "ready":
        return None
    kind = str(job.get("kind") or "custom").strip().lower()
    raw_payload = job.get("result_payload")
    payload: Mapping[str, Any] = (
        raw_payload if isinstance(raw_payload, Mapping) else {}
    )

    if kind in {"character", "world_info"}:
        if not payload.get("structured_valid") or not isinstance(
            payload.get("draft"), Mapping
        ):
            return "Unstructured reply — copy or retry"
        if kind == "character" and not can_create_character:
            return "Character save unavailable for this source"
        if kind == "world_info" and not can_create_world_info:
            return "World-info save unavailable for this source"
        return None

    if kind == "research":
        raw_citations = payload.get("citations")
        has_citations = isinstance(raw_citations, list) and len(raw_citations) > 0
        if payload.get("ungrounded") or not has_citations:
            return "No grounded citations to save"
        origin_scene_id = str(job.get("origin_scene_id") or "").strip() or None
        origin_exists = bool(
            origin_scene_id
            and (known_scene_ids is None or origin_scene_id in known_scene_ids)
        )
        if not (origin_exists or active_scene_id):
            if origin_scene_id:
                return (
                    "Originating scene was deleted — open a scene to attach citations"
                )
            return "Open a scene to attach citations"
        if not can_create_citation:
            return "Citation save unavailable for this source"
        return None

    return None


def helper_save_status_notice(kind: str, result: Any) -> str | None:
    """Build a concise quiet status-strip notice for a ``SaveJobResult``."""
    error = getattr(result, "error", None)
    if error:
        return str(error)
    warning = getattr(result, "warning", None)
    if warning:
        return str(warning)
    if getattr(result, "saved", False):
        norm_kind = str(kind or "").strip().lower()
        if norm_kind == "character":
            return "Saved character"
        if norm_kind == "world_info":
            return "Saved world-info"
        if norm_kind == "research":
            return "Saved citations"
        if norm_kind == "custom":
            return "Marked done"
        return "Saved"
    return None


def format_status_strip(
    *,
    mode: str,
    source: str,
    prose_measure: str,
    save_status: str,
    dirty: bool,
    word_count: int,
    target_word_count: int | None,
    in_command_state: bool,
    fidelity_warning: str | None,
    status_notice: str | None,
    helper_badge: str | None = None,
) -> str:
    """Format the 1-line Writing status strip text."""
    mode_label = "Quiet" if mode == "quiet" else "Workbench"
    source_label = "Server" if source == "server" else "Local"
    measure_label = prose_measure.title()
    save_label = save_status.capitalize()
    if dirty and save_status == "saved":
        save_label = "Unsaved"

    if target_word_count:
        words_text = f"{word_count:,} / {target_word_count:,} w"
    else:
        words_text = f"{word_count:,} w"

    segments = [mode_label, source_label, measure_label, save_label, words_text]
    if in_command_state:
        segments.append("[Command]")
    if status_notice:
        segments.append(status_notice)
    if fidelity_warning:
        segments.append(fidelity_warning)
    if helper_badge:
        cleaned_badge = str(helper_badge).strip()
        if cleaned_badge:
            segments.append(cleaned_badge)
    return " | ".join(segments)


def compute_leader_capabilities(
    controller: "WritingController",
    source: str,
    *,
    project_id: str | None,
    manuscript_id: str | None,
    chapter_id: str | None,
) -> dict[str, bool]:
    """Compute feature availability flags for the Leader Popup and palette."""
    if getattr(controller, "scope_service", None) is None:
        return {
            "new_project": False,
            "new_manuscript": False,
            "new_chapter": False,
            "new_scene": False,
            "versions": False,
            "trash": False,
            "helpers": False,
        }
    has_project = bool(project_id)
    has_manuscript = bool(manuscript_id)
    has_chapter = bool(chapter_id)
    scene_parent = "chapter" if has_chapter else ("manuscript" if has_manuscript else None)

    new_project = controller.get_capability(
        source, action="create", entity_kind="project"
    ).supported
    new_manuscript = (
        has_project
        and controller.get_capability(
            source,
            action="create",
            entity_kind="manuscript",
            parent_kind="project",
        ).supported
    )
    new_chapter = (
        has_manuscript
        and controller.get_capability(
            source,
            action="create",
            entity_kind="chapter",
            parent_kind="manuscript",
        ).supported
    )
    new_scene = (
        scene_parent is not None
        and controller.get_capability(
            source,
            action="create",
            entity_kind="scene",
            parent_kind=scene_parent,
        ).supported
    )
    versions = controller.get_capability(
        source, action="list", entity_kind="version"
    ).supported
    trash = controller.get_capability(
        source, action="list", entity_kind="trash"
    ).supported
    return {
        "new_project": bool(new_project),
        "new_manuscript": bool(new_manuscript),
        "new_chapter": bool(new_chapter),
        "new_scene": bool(new_scene),
        "versions": bool(versions),
        "trash": bool(trash),
        "helpers": bool(has_project),
    }


def find_project(
    projects: list[dict[str, Any]], project_id: str | None
) -> dict[str, Any] | None:
    """Look up a project record by ID."""
    if not project_id:
        return None
    for project in projects:
        if str(project.get("id") or "") == project_id:
            return project
    return None


def find_first_scene_context(
    structure: Mapping[str, Any],
) -> tuple[str | None, str | None, dict[str, Any] | None]:
    """Return ``(manuscript_id, chapter_id, first_scene)`` from ``structure``."""
    for ms_entry in structure.get("manuscripts") or []:
        ms = ms_entry.get("manuscript", ms_entry)
        ms_id = str(ms.get("id") or "") or None
        for ch_entry in ms_entry.get("chapters") or []:
            ch = ch_entry.get("chapter", ch_entry)
            ch_id = str(ch.get("id") or "") or None
            scenes = ch_entry.get("scenes") or []
            if scenes:
                return ms_id, ch_id, dict(scenes[0])
        direct_scenes = ms_entry.get("scenes") or []
        if direct_scenes:
            return ms_id, None, dict(direct_scenes[0])
    for ch_entry in structure.get("unassigned_chapters") or []:
        ch = ch_entry.get("chapter", ch_entry)
        ch_id = str(ch.get("id") or "") or None
        scenes = ch_entry.get("scenes") or []
        if scenes:
            return None, ch_id, dict(scenes[0])
    return None, None, None


def locate_scene_parents(
    structure: Mapping[str, Any], scene_id: str
) -> tuple[str | None, str | None, str | None]:
    """Return ``(manuscript_id, chapter_id, chapter_title)`` for ``scene_id``."""
    for ms_entry in structure.get("manuscripts") or []:
        ms = ms_entry.get("manuscript", ms_entry)
        ms_id = str(ms.get("id") or "") or None
        for ch_entry in ms_entry.get("chapters") or []:
            ch = ch_entry.get("chapter", ch_entry)
            ch_id = str(ch.get("id") or "") or None
            ch_title = str(ch.get("title") or "") or None
            for sc in ch_entry.get("scenes") or []:
                if str(sc.get("id") or "") == scene_id:
                    return ms_id, ch_id, ch_title
        for sc in ms_entry.get("scenes") or []:
            if str(sc.get("id") or "") == scene_id:
                return ms_id, None, None
    for ch_entry in structure.get("unassigned_chapters") or []:
        ch = ch_entry.get("chapter", ch_entry)
        ch_id = str(ch.get("id") or "") or None
        ch_title = str(ch.get("title") or "") or None
        for sc in ch_entry.get("scenes") or []:
            if str(sc.get("id") or "") == scene_id:
                return None, ch_id, ch_title
    return None, None, None


def fallback_container_ids(
    structure: Mapping[str, Any],
) -> tuple[str | None, str | None]:
    """Return the first manuscript/chapter IDs in ``structure`` if any exist."""
    ms_id: str | None = None
    ch_id: str | None = None
    for ms_entry in structure.get("manuscripts") or []:
        ms = ms_entry.get("manuscript", ms_entry)
        ms_id = str(ms.get("id") or "") or None
        chapters = ms_entry.get("chapters") or []
        if chapters:
            ch = chapters[0].get("chapter", chapters[0])
            ch_id = str(ch.get("id") or "") or None
        if ms_id:
            break
    if ch_id is None:
        for ch_entry in structure.get("unassigned_chapters") or []:
            ch = ch_entry.get("chapter", ch_entry)
            ch_id = str(ch.get("id") or "") or None
            if ch_id:
                break
    return ms_id, ch_id


def find_chapter_synopsis(
    structure: Mapping[str, Any], chapter_id: str | None
) -> str | None:
    """Find chapter synopsis in the normalized project structure."""
    if not chapter_id:
        return None
    for ms_entry in structure.get("manuscripts") or []:
        for ch_entry in ms_entry.get("chapters") or []:
            ch = ch_entry.get("chapter", ch_entry)
            if str(ch.get("id") or "") == chapter_id:
                syn = ch.get("synopsis")
                return str(syn) if syn is not None else None
    for ch_entry in structure.get("unassigned_chapters") or []:
        ch = ch_entry.get("chapter", ch_entry)
        if str(ch.get("id") or "") == chapter_id:
            syn = ch.get("synopsis")
            return str(syn) if syn is not None else None
    return None


def compute_reorder_items(
    structure: Mapping[str, Any], node: Mapping[str, Any], direction: int
) -> tuple[str, list[dict[str, Any]]] | None:
    """Compute swapped sibling sort_order payload for outline reordering."""
    kind = str(node.get("kind") or "")
    node_id = str(node.get("id") or "")
    located: tuple[str, list[dict[str, Any]]] | None = None
    if kind == "manuscript":
        siblings = [
            dict(entry.get("manuscript", entry))
            for entry in (structure.get("manuscripts") or [])
        ]
        located = ("manuscripts", siblings)
    elif kind == "chapter":
        target_ms = node.get("manuscript_id")
        for ms_entry in structure.get("manuscripts") or []:
            ms = ms_entry.get("manuscript", ms_entry)
            if str(ms.get("id") or "") == str(target_ms or ""):
                chapters = [
                    dict(ch_entry.get("chapter", ch_entry))
                    for ch_entry in (ms_entry.get("chapters") or [])
                ]
                located = ("chapters", chapters)
                break
        if located is None:
            unassigned = [
                dict(ch_entry.get("chapter", ch_entry))
                for ch_entry in (structure.get("unassigned_chapters") or [])
            ]
            if any(str(ch.get("id") or "") == node_id for ch in unassigned):
                located = ("chapters", unassigned)
    elif kind == "scene":
        target_ch = node.get("chapter_id")
        target_ms = node.get("manuscript_id")
        for ms_entry in structure.get("manuscripts") or []:
            ms = ms_entry.get("manuscript", ms_entry)
            if target_ch is None and str(ms.get("id") or "") == str(target_ms or ""):
                located = ("scenes", [dict(s) for s in (ms_entry.get("scenes") or [])])
                break
            for ch_entry in ms_entry.get("chapters") or []:
                ch = ch_entry.get("chapter", ch_entry)
                if str(ch.get("id") or "") == str(target_ch or ""):
                    located = (
                        "scenes",
                        [dict(s) for s in (ch_entry.get("scenes") or [])],
                    )
                    break
            if located is not None:
                break
        if located is None:
            for ch_entry in structure.get("unassigned_chapters") or []:
                ch = ch_entry.get("chapter", ch_entry)
                if str(ch.get("id") or "") == str(target_ch or ""):
                    located = (
                        "scenes",
                        [dict(s) for s in (ch_entry.get("scenes") or [])],
                    )
                    break

    if located is None:
        return None
    entity_type, siblings = located
    idx = next(
        (i for i, item in enumerate(siblings) if str(item.get("id") or "") == node_id),
        None,
    )
    if idx is None:
        return None
    target_idx = idx + (-1 if direction < 0 else 1)
    if target_idx < 0 or target_idx >= len(siblings):
        return None
    reordered = list(siblings)
    reordered[idx], reordered[target_idx] = reordered[target_idx], reordered[idx]
    items = [
        {
            "id": str(item.get("id") or ""),
            "sort_order": float((pos + 1) * 10),
            "version": item.get("version"),
        }
        for pos, item in enumerate(reordered)
    ]
    return entity_type, items


def resolve_fidelity_warning(source: str, scene: Mapping[str, Any]) -> str | None:
    """Return a non-blocking Markdown fidelity warning for lossy Server scenes."""
    fidelity = str(scene.get("content_markdown_fidelity") or "").strip().lower()
    if (
        source == "server"
        and fidelity
        and fidelity
        not in {
            "exact",
            "lossless",
            "full",
            "native_markdown",
            "chatbook_markdown",
        }
    ):
        return f"Markdown fidelity: {fidelity}"
    return None


def extract_trash_restore_target(entry: Mapping[str, Any]) -> tuple[str, str, Any]:
    """Normalize ``(kind, entity_id, expected_version)`` from a trash modal item."""
    raw_kind = str(
        entry.get("kind")
        or entry.get("entity_type")
        or entry.get("record_type")
        or "scene"
    )
    return (
        raw_kind.removeprefix("writing_"),
        str(entry.get("id") or ""),
        entry.get("version"),
    )


def build_assistant_context(
    *,
    source: str,
    project: Mapping[str, Any] | None,
    chapter_id: str | None,
    chapter_title: str | None,
    structure: Mapping[str, Any],
    scene_id: str | None,
    scene_title: str | None,
    prose: str,
    selected: str,
    offset: int,
) -> "WritingSceneContext":
    """Construct a bounded ``WritingSceneContext`` snapshot."""
    from tldw_chatbook.UI.Writing_Modules.writing_assistant_controller import (
        WritingSceneContext,
    )

    return WritingSceneContext(
        source=source,
        project_id=str((project or {}).get("id") or "") or None,
        project_title=str((project or {}).get("title") or "Untitled Project"),
        project_genre=str((project or {}).get("genre") or "") or None,
        project_synopsis=str((project or {}).get("synopsis") or "") or None,
        chapter_title=chapter_title or None,
        chapter_synopsis=find_chapter_synopsis(structure, chapter_id),
        scene_id=scene_id,
        scene_title=scene_title or "Untitled Scene",
        scene_markdown=prose,
        selected_text=selected,
        cursor_offset=offset,
    )


def build_writing_commands(screen: "WritingScreen") -> tuple[tuple[str, Any, str], ...]:
    """Build capability-filtered Writing command palette items."""
    has_scene = bool(screen.session_state.scene_id)
    caps = screen.current_leader_capabilities()
    entries: list[tuple[str, Any, str]] = [
        (
            "Writing: Toggle Workbench / Quiet",
            screen.action_toggle_workbench,
            "Switch between distractionless Quiet mode and two-rail Workbench",
        ),
        (
            "Writing: Toggle Outline Rail",
            lambda: screen.run_leader_action("toggle_outline"),
            "Show or hide the left project outline rail",
        ),
        (
            "Writing: Toggle Agent Sidepanel",
            screen.action_toggle_agent,
            "Show or hide the writing assistant sidepanel",
        ),
        (
            "Writing: Quick Jump (Project / Scene)",
            screen.action_open_quick_jump,
            "Open fuzzy quick-jump switcher for projects and scenes",
        ),
        (
            "Writing: Cycle Prose Measure",
            lambda: screen.run_leader_action("cycle_measure"),
            "Cycle prose column width: Focused, Wide, or Full",
        ),
        (
            "Writing: Switch Source (Local / Server)",
            lambda: screen.run_leader_action("switch_source"),
            "Toggle active writing repository between Local SQLite and Server",
        ),
        (
            "Writing: Open Leader Menu",
            screen.action_open_leader,
            "Open the bottom-docked which-key leader strip",
        ),
    ]
    conditional = (
        ("new_project", "Writing: New Project", "Create a new writing project"),
        (
            "new_manuscript",
            "Writing: New Manuscript",
            "Create a new manuscript in the active project",
        ),
        (
            "new_chapter",
            "Writing: New Chapter",
            "Create a new chapter in the active manuscript",
        ),
        (
            "new_scene",
            "Writing: New Scene",
            "Create a new scene and open it in the editor",
        ),
    )
    for action_id, title, help_text in conditional:
        if caps.get(action_id, False):
            entries.append(
                (title, lambda a=action_id: screen.run_leader_action(a), help_text)
            )
    if has_scene and caps.get("versions", False):
        entries.append(
            (
                "Writing: Create Version Snapshot",
                lambda: screen.run_leader_action("version_create"),
                "Save a version snapshot of the current scene",
            )
        )
        entries.append(
            (
                "Writing: Version History & Restore",
                lambda: screen.run_leader_action("version_history"),
                "Browse and restore saved snapshots for the current scene",
            )
        )
    if caps.get("trash", False):
        entries.append(
            (
                "Writing: Open Trash",
                lambda: screen.run_leader_action("open_trash"),
                "View and restore soft-deleted writing items",
            )
        )
    if caps.get("helpers", False):
        entries.extend(
            (
                (
                    "Writing: Research Topic",
                    screen.action_helper_research,
                    "Dispatch a background research helper",
                ),
                (
                    "Writing: Draft Character",
                    screen.action_helper_character,
                    "Dispatch a background character profile helper",
                ),
                (
                    "Writing: Draft World-Info",
                    screen.action_helper_world_info,
                    "Dispatch a background lore/world-info helper",
                ),
                (
                    "Writing: Custom Background Task",
                    screen.action_helper_custom,
                    "Dispatch a custom background writing helper",
                ),
                (
                    "Writing: Open Helper Inbox",
                    screen.action_open_helper_inbox,
                    "Open the Writing helper review inbox",
                ),
            )
        )
    if has_scene:
        entries.append(
            (
                "Writing: Reload Active Scene",
                lambda: screen.run_leader_action("reload_scene"),
                "Reload the active scene from storage",
            )
        )
    return tuple(entries)
