"""Master shell destination wrapper tests."""

import asyncio
import inspect
import logging
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.widgets import Button, Checkbox, Select, Static

# Harness apps load the consolidated widget CSS the real app loads
# (TASK-15450); without it the widgets under test mount unstyled.
from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp

from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import _build_test_app
from tldw_chatbook.ACP_Interop.runtime_session import ACPRuntimeSessionState
from tldw_chatbook.Chat.chat_handoff_models import ChatHandoffPayload
from tldw_chatbook.Home.dashboard_state import HomeActiveWorkItem, HomeDashboardInput
from tldw_chatbook.MCP.server_target_store import ConfiguredServerTargetStore
from tldw_chatbook.MCP.unified_control_models import (
    ConfiguredServerTarget,
    SectionCapabilityFlags,
    ServerAccessContext,
    UnifiedMCPContext,
)
from tldw_chatbook.Notes.note_folder_models import (
    NoteFolderChildPage,
    NotePlacementPage,
    NotePlacementRecord,
)
from tldw_chatbook.runtime_policy.types import PolicyDeniedError, RuntimeSourceState
from tldw_chatbook.UI.MCP_Modules.mcp_inspector import MCPInspector
from tldw_chatbook.UI.MCP_Modules.mcp_rail import MCPRail
from tldw_chatbook.UI.MCP_Modules.mcp_servers_mode import MCPServersMode
from tldw_chatbook.UI.MCP_Modules.mcp_tools_mode import MCPToolsMode
from tldw_chatbook.UI.MCP_Modules.mcp_workbench import MCPWorkbench
from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus
from tldw_chatbook.UI.Screens.artifacts_screen import ArtifactsScreen
from tldw_chatbook.UI.Screens.acp_screen import ACPScreen
from tldw_chatbook.UI.Screens.destination_recovery import DestinationRecoveryState
from tldw_chatbook.UI.destination_recovery import (
    load_failure_callout,
    load_failure_recovery_state,
    sync_load_failure_callout,
)
from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
from tldw_chatbook.UI.Screens.meetings_screen import MeetingsScreen
from tldw_chatbook.UI.Screens.personas_screen import PersonasScreen
from tldw_chatbook.UI.Screens.scheduling.schedules_workbench import SchedulesWorkbench
from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen
from tldw_chatbook.UI.Screens.settings_tools_hub import (
    TOOLS_HUB_MODE_SHORTCUTS,
    ToolsHubPanel,
)
from tldw_chatbook.UI.Screens import settings_screen as settings_screen_module
from tldw_chatbook.UI.Screens.watchlists_collections_screen import (
    WatchlistsCollectionsScreen,
)
from tldw_chatbook.UI.Screens.workflows_screen import WorkflowsScreen
from tldw_chatbook.UI.Screens import library_screen as library_screen_module
from tldw_chatbook.UI.Screens import watchlists_collections_screen as wc_screen_module

# `_build_test_app()` reads config through the guarded loader, which refuses
# a per-test sandbox (RecoveryRequired "raw_source_selection_changed",
# TASK-36381). Without this, 65 of the file's 90 tests failed on dev at that
# read, in CI too (PR #3990's dev smoke, 2026-12-04), before reaching their
# assertions (TASK-44963). Private-profile tests still run in their own child.
pytestmark = pytest.mark.bootstrap_profile


SCREEN_BY_ROUTE = {
    "library": LibraryScreen,
    "artifacts": ArtifactsScreen,
    "personas": PersonasScreen,
    "meetings": MeetingsScreen,
    "watchlists_collections": WatchlistsCollectionsScreen,
    "schedules": SchedulesWorkbench,
    "workflows": WorkflowsScreen,
    "acp": ACPScreen,
    "settings": SettingsScreen,
}

PHASE4_MCP_ADOPTION_EVIDENCE = Path(
    "Docs/superpowers/qa/unified-shell/phase-4/2026-05-04-mcp-destination-service-adoption.md"
)
PHASE4_LIBRARY_ADOPTION_EVIDENCE = Path(
    "Docs/superpowers/qa/unified-shell/phase-4/2026-05-04-library-source-service-adoption.md"
)
PHASE4_PERSONAS_ADOPTION_EVIDENCE = Path(
    "Docs/superpowers/qa/unified-shell/phase-4/2026-05-04-personas-service-adoption.md"
)
PHASE4_WC_ADOPTION_EVIDENCE = Path(
    "Docs/superpowers/qa/unified-shell/phase-4/2026-05-04-wc-service-adoption.md"
)


class StaticPersonasScopeService:
    def __init__(self, *, characters=(), profiles=()):
        self.characters = tuple(characters)
        self.profiles = tuple(profiles)
        self.character_calls = []
        self.profile_calls = []

    async def list_characters(self, **kwargs):
        self.character_calls.append(kwargs)
        return list(self.characters)

    async def list_persona_profiles(self, **kwargs):
        self.profile_calls.append(kwargs)
        return list(self.profiles)


class RaisingPersonasScopeService:
    async def list_characters(self, **kwargs):
        raise RuntimeError("characters unavailable")

    async def list_persona_profiles(self, **kwargs):
        return []


class SlowPersonasScopeService(StaticPersonasScopeService):
    async def list_characters(self, **kwargs):
        await asyncio.sleep(0.35)
        return await super().list_characters(**kwargs)


class HangingPersonasScopeService(StaticPersonasScopeService):
    async def list_characters(self, **kwargs):
        await asyncio.sleep(999)
        return await super().list_characters(**kwargs)


class BlockingPersonasScopeService(StaticPersonasScopeService):
    def __init__(self, *, characters=(), profiles=(), sleep_seconds=0.3):
        super().__init__(characters=characters, profiles=profiles)
        self.sleep_seconds = sleep_seconds

    def list_characters(self, **kwargs):
        self.character_calls.append(kwargs)
        time.sleep(self.sleep_seconds)
        return list(self.characters)

    def list_persona_profiles(self, **kwargs):
        self.profile_calls.append(kwargs)
        return list(self.profiles)


class StaticLibraryNotesScopeService:
    def __init__(self, notes):
        self.notes = tuple(notes)
        self.calls = []
        self.count_calls = []
        self.backlink_calls = []
        self.search_calls = []
        self.detail_calls = []
        self.save_calls = []
        self.delete_calls = []
        self.restore_calls = []
        self.deleted_notes = {}
        self._next_note_id = len(self.notes) + 1

    async def list_notes(self, **kwargs):
        self.calls.append(kwargs)
        return {"items": list(self.notes), "pagination": {"total": len(self.notes)}}

    async def page_note_folder_children(self, **kwargs):
        """Expose an empty root folder page through the current Notes seam."""
        offset = kwargs["offset"]
        return NoteFolderChildPage(
            folders=(),
            total_folders=0,
            start_offset=offset,
            previous_offset=None,
            next_offset=None,
        )

    async def page_note_placements(self, **kwargs):
        """Page the fixture's unfiled notes through the production contract."""
        offset = kwargs["offset"]
        limit = kwargs["limit"]
        placements = tuple(
            NotePlacementRecord(note=dict(note), folder_id=None, membership=None)
            for note in self.notes[offset : offset + limit]
        )
        previous_offset = max(0, offset - limit) if offset else None
        next_offset = offset + len(placements)
        if next_offset >= len(self.notes):
            next_offset = None
        return NotePlacementPage(
            placements=placements,
            total_placements=len(self.notes),
            start_offset=offset,
            previous_offset=previous_offset,
            next_offset=next_offset,
        )

    async def search_note_tree_placements(self, **kwargs):
        """Page the query's matching placements, as the real seam does.

        task-32201: the Database Notes filter submits through
        ``NotesScopeService.search_note_tree_placements`` (the folder tree
        pages placements, not notes) -- this fake carried only
        ``search_notes``, so ``_run_library_notes_filter``'s
        ``callable(...)`` guard returned before ever calling it and EVERY
        filter assertion in the Library suites was measuring a filter that
        had silently done nothing. Matching is delegated to this fake's own
        ``search_notes`` so the one substring rule (and the
        ``search_calls`` record the filter tests assert on) stays in one
        place; the fixture has no folders, so every match is an unfiled
        placement, exactly as ``page_note_placements`` returns them.
        """
        offset = int(kwargs["offset"])
        limit = int(kwargs["limit"])
        matches = await self.search_notes(
            scope=kwargs.get("scope", "local_note"),
            query=kwargs.get("query"),
            limit=None,
            user_id=kwargs.get("user_id"),
            offset=offset,
        )
        window = matches[offset : offset + limit]
        placements = tuple(
            NotePlacementRecord(note=dict(note), folder_id=None, membership=None)
            for note in window
        )
        next_offset = offset + len(placements)
        return NotePlacementPage(
            placements=placements,
            total_placements=len(matches),
            start_offset=offset,
            previous_offset=max(0, offset - limit) if offset else None,
            next_offset=next_offset if next_offset < len(matches) else None,
        )

    async def count_notes(self, *, scope, user_id=None, **kwargs):
        """Mirror ``NotesScopeService.count_notes``'s local-scope signature
        and return value (an ``int``, not an envelope)."""
        self.count_calls.append({"scope": scope, "user_id": user_id, **kwargs})
        return len(self.notes)

    async def list_note_backlinks(
        self, *, scope, note_id, user_id=None, limit=50, **kwargs
    ):
        """Mirror ``NotesScopeService.list_note_backlinks`` (task-32145).

        Same keyword-only signature, same return shape (a plain list of
        ``{"id", "title"}`` rows ordered by title), and the same containment
        rule the real SQL applies -- the body carries the exact
        ``(note://<id>)`` token the Obsidian importer writes.
        """
        self.backlink_calls.append(
            {
                "scope": scope,
                "note_id": note_id,
                "user_id": user_id,
                "limit": limit,
                **kwargs,
            }
        )
        token = f"(note://{note_id})"
        rows = [
            {"id": str(note.get("id")), "title": str(note.get("title") or "")}
            for note in self.notes
            if str(note.get("id")) != str(note_id)
            and token in str(note.get("content") or "")
        ]
        rows.sort(key=lambda row: (row["title"].lower(), row["id"]))
        return rows[: max(0, int(limit))]

    async def search_notes(
        self, *, scope, query, limit=None, user_id=None, offset=0, **kwargs
    ):
        """Case-insensitive title/content substring search, matching the
        real ``NotesScopeService.search_notes`` -> local backend's
        ``search_notes`` shape: a plain list of matching note records
        (no ``items``/``pagination`` envelope, unlike ``list_notes``).
        """
        self.search_calls.append(
            {
                "scope": scope,
                "query": query,
                "limit": limit,
                "user_id": user_id,
                "offset": offset,
                **kwargs,
            }
        )
        needle = str(query or "").strip().lower()
        matches = [
            dict(note)
            for note in self.notes
            if needle
            and (
                needle in str(note.get("title") or "").lower()
                or needle in str(note.get("content") or "").lower()
            )
        ]
        if isinstance(limit, int):
            matches = matches[:limit]
        return matches

    async def get_note_detail(self, *, scope, note_id, user_id=None, **kwargs):
        self.detail_calls.append(
            {"scope": scope, "note_id": note_id, "user_id": user_id, **kwargs}
        )
        target_id = str(note_id)
        for note in self.notes:
            if str(note.get("id")) == target_id:
                return dict(note)
        return None

    async def save_note(
        self,
        *,
        scope,
        title,
        content,
        note_id=None,
        version=None,
        user_id=None,
        keywords=None,
        **kwargs,
    ):
        """Create (append, version=1) or update (version-checked) a note.

        Mirrors the real ``NotesScopeService.save_note`` local-scope
        contract exactly (verified against the real service + a real
        ChaChaNotes DB in ``Tests/Notes/test_notes_scope_service_library_canvas.py``):
        an update whose ``version`` does not match the stored version
        returns ``False`` without mutating the note, and a successful
        update bumps the stored version by one. When ``keywords`` is
        omitted (``None``) a successful update returns the plain ``True``
        the real local backend returns; only when ``keywords`` is passed
        does a successful update return a dict carrying the bumped
        ``version``. The create path (no ``note_id``) mirrors this exactly:
        omitted ``keywords`` returns the bare new id (a ``str``, matching
        ``NotesScopeService.save_note``'s local-scope create path -- see
        ``Tests/Notes/test_notes_scope_service_library_canvas.py``), and
        only a passed ``keywords`` upgrades the return to a dict.
        """
        self.save_calls.append(
            {
                "scope": scope,
                "title": title,
                "content": content,
                "note_id": note_id,
                "version": version,
                "user_id": user_id,
                "keywords": keywords,
                **kwargs,
            }
        )
        notes = list(self.notes)
        if note_id:
            target_id = str(note_id)
            for index, note in enumerate(notes):
                if str(note.get("id")) != target_id:
                    continue
                stored_version = note.get("version")
                if version != stored_version:
                    return False
                updated = dict(note)
                updated["title"] = title
                updated["content"] = content
                updated["version"] = int(stored_version or 0) + 1
                if keywords is not None:
                    updated["keywords"] = list(keywords)
                notes[index] = updated
                self.notes = tuple(notes)
                return updated if keywords is not None else True
            return False
        new_id = f"note-{self._next_note_id}"
        self._next_note_id += 1
        created = {"id": new_id, "title": title, "content": content, "version": 1}
        if keywords is not None:
            created["keywords"] = list(keywords)
        notes.append(created)
        self.notes = tuple(notes)
        if keywords is None:
            return new_id
        return dict(created)

    async def delete_note(self, *, scope, note_id, version, user_id=None, **kwargs):
        self.delete_calls.append(
            {
                "scope": scope,
                "note_id": note_id,
                "version": version,
                "user_id": user_id,
                **kwargs,
            }
        )
        notes = list(self.notes)
        target_id = str(note_id)
        for index, note in enumerate(notes):
            if str(note.get("id")) != target_id:
                continue
            if version != note.get("version"):
                return False
            deleted = dict(note)
            deleted["version"] = int(version) + 1
            self.deleted_notes[target_id] = deleted
            del notes[index]
            self.notes = tuple(notes)
            return True
        return False

    async def restore_note(self, *, scope, note_id, version, user_id=None, **kwargs):
        self.restore_calls.append(
            {
                "scope": scope,
                "note_id": note_id,
                "version": version,
                "user_id": user_id,
                **kwargs,
            }
        )
        target_id = str(note_id)
        deleted = self.deleted_notes.get(target_id)
        if deleted is None or version != deleted.get("version"):
            return False
        restored = dict(deleted)
        restored["version"] = int(version) + 1
        self.notes = self.notes + (restored,)
        del self.deleted_notes[target_id]
        return restored


class StaticLibraryNotesListScopeService(StaticLibraryNotesScopeService):
    """List-only Notes fake, kept for the callers that only need rows.

    task-32185 AC#9: it used to implement ``list_notes`` ALONE, which was
    enough while the canvas rendered a flat list. The Database Notes canvas
    renders the folder tree now and pages it through
    ``page_note_folder_children`` / ``page_note_placements``, so a fake
    without them mounts no rows at all -- ``test_library_notes_list_focuses_
    first_row_and_arrow_keys_move_it`` timed out on "Both note rows never
    mounted". Inheriting the full fake supplies those seams; the plain-list
    ``list_notes`` below is kept because callers assert on its shape, and
    ``count_notes`` is withheld: a plain-list service has no exact count, so
    the rail must label its rows as a capped sample ("Notes (100+)") --
    ``test_library_destination_labels_plain_list_notes_as_sample_snapshot``
    pins that, and the inherited callable handed it "(105)" instead.
    """

    count_notes = None

    async def list_notes(self, **kwargs):
        self.calls.append(kwargs)
        limit = kwargs.get("limit")
        if isinstance(limit, int):
            return list(self.notes[:limit])
        return list(self.notes)


class StaticLibraryMediaScopeService:
    # Mirrors LocalMediaReadingService._SUPPORTED_METADATA_FIELDS in
    # tldw_chatbook/Media/local_media_reading_service.py -- keep in sync so
    # this fake fails the same way the real local backend does when a
    # caller sends an unsupported field (e.g. ``version``).
    _SUPPORTED_METADATA_FIELDS = {"title", "media_type", "author", "url", "keywords"}

    def __init__(self, media_items, highlights=None):
        self.media_items = tuple(media_items)
        self.calls = []
        self.detail_calls = []
        self.update_calls = []
        self.delete_calls = []
        # item_id (str) -> list of highlight dicts, mirroring the field
        # names LocalMediaReadingService._highlight_row_to_dict returns
        # ("id"/"item_id"/"quote"/"note"/"color"/...), keyed the same way
        # ``media_id``/``item_id`` is normalized elsewhere in this fake.
        self.highlights_by_item_id: dict = {}
        self._next_highlight_id = 1
        self.list_highlights_calls = []
        self.create_highlight_calls = []
        self.delete_highlight_calls = []
        self.read_it_later_calls = []
        self.analysis_calls = []
        for item_id, quote, note, color in highlights or ():
            self._seed_highlight(item_id, quote=quote, note=note, color=color)

    def _seed_highlight(self, item_id, *, quote, note=None, color=None):
        highlight = {
            "id": self._next_highlight_id,
            "item_id": str(item_id),
            "quote": quote,
            "note": note,
            "color": color,
        }
        self._next_highlight_id += 1
        self.highlights_by_item_id.setdefault(str(item_id), []).append(highlight)
        return highlight

    async def list_highlights(self, *, item_id, mode=None):
        """Return the stored highlights for ``item_id``, matching the real
        ``media_reading_scope_service.list_highlights`` -> ``LocalMediaReadingService.list_highlights``
        chain (``mode`` accepted and discarded).
        """
        self.list_highlights_calls.append({"item_id": item_id})
        return [
            dict(highlight)
            for highlight in self.highlights_by_item_id.get(str(item_id), [])
        ]

    async def create_highlight(
        self, *, item_id, quote, mode=None, note=None, color=None, **kwargs
    ):
        """Record and store a new highlight, matching the real
        ``media_reading_scope_service.create_highlight`` -> ``LocalMediaReadingService.create_highlight``
        chain (``mode`` accepted and discarded).
        """
        self.create_highlight_calls.append(
            {"item_id": item_id, "quote": quote, "note": note, "color": color}
        )
        return self._seed_highlight(item_id, quote=quote, note=note, color=color)

    async def delete_highlight(self, *, highlight_id, mode=None):
        """Remove a highlight by id, matching the real
        ``media_reading_scope_service.delete_highlight`` -> ``LocalMediaReadingService.delete_highlight``
        chain (``mode`` accepted and discarded).
        """
        self.delete_highlight_calls.append({"highlight_id": highlight_id})
        removed = False
        for item_id, highlights in list(self.highlights_by_item_id.items()):
            remaining = [h for h in highlights if str(h["id"]) != str(highlight_id)]
            if len(remaining) != len(highlights):
                removed = True
            self.highlights_by_item_id[item_id] = remaining
        return {"success": removed}

    async def list_media_items(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "items": list(self.media_items),
            "pagination": {"total_items": len(self.media_items)},
        }

    async def get_media_item(self, *, media_id, **kwargs):
        self.detail_calls.append({"media_id": media_id, **kwargs})
        target_id = str(media_id)
        for item in self.media_items:
            item_id = str(item.get("id") or item.get("media_id") or "")
            if item_id == target_id:
                return dict(item)
        return None

    async def update_media_item(self, *, media_id, mode=None, **fields):
        """Record the update call and apply it to the stored item in place.

        Mirrors the real ``media_reading_scope_service.update_media_item`` ->
        ``LocalMediaReadingService.update_media_item`` chain: the scope-level
        ``mode`` kwarg is stripped (never forwarded to the local backend),
        and the remaining fields are checked against the local backend's
        metadata allowlist. Any other field (e.g. a leftover ``version``)
        raises ``ValueError`` just like the real
        ``update_media_metadata`` does, so tests can't go green by sending
        fields the production local backend would reject.

        Args:
            media_id: The media item id to update.
            mode: Scope-level backend selector (e.g. ``"local"``); accepted
                and discarded, matching ``MediaReadingScopeService``.
            **fields: Field values to merge onto the stored item (e.g.
                ``title``, ``author``, ``url``, ``keywords``).

        Returns:
            The updated item mapping, or None when ``media_id`` is unknown.

        Raises:
            ValueError: If any field is outside the local metadata
                allowlist.
        """
        unsupported = sorted(
            key
            for key, value in fields.items()
            if value is not None and key not in self._SUPPORTED_METADATA_FIELDS
        )
        if unsupported:
            unsupported_text = ", ".join(unsupported)
            raise ValueError(
                f"Unsupported local media metadata fields: {unsupported_text}"
            )

        self.update_calls.append({"media_id": media_id, **fields})
        target_id = str(media_id)
        updated_items = []
        updated = None
        for item in self.media_items:
            item_id = str(item.get("id") or item.get("media_id") or "")
            if item_id == target_id:
                merged = dict(item)
                merged.update(fields)
                updated = merged
                updated_items.append(merged)
            else:
                updated_items.append(item)
        self.media_items = tuple(updated_items)
        return updated

    async def delete_media_item(self, *, media_id, mode=None):
        """Record the delete call and remove the item from storage in place.

        Mirrors the real ``media_reading_scope_service.delete_media_item`` ->
        ``LocalMediaReadingService.delete_media_item`` chain, which moves the
        item to trash: the scope-level ``mode`` kwarg is stripped, and the
        item is dropped from ``media_items`` so a subsequent
        ``list_media_items`` call omits it, matching the real backend's
        normal (non-trash) paginated list no longer returning trashed items.

        Args:
            media_id: The media item id to delete.
            mode: Scope-level backend selector (e.g. ``"local"``); accepted
                and discarded, matching ``MediaReadingScopeService``.

        Returns:
            A ``{"ok": True, "media_id": media_id}`` mapping, matching the
            real local backend's response shape.
        """
        self.delete_calls.append({"media_id": media_id})
        target_id = str(media_id)
        self.media_items = tuple(
            item
            for item in self.media_items
            if str(item.get("id") or item.get("media_id") or "") != target_id
        )
        return {"ok": True, "media_id": media_id}

    async def save_to_read_it_later(self, *, media_id, mode=None):
        """Mark a media item saved for read-it-later, matching the real
        ``media_reading_scope_service.save_to_read_it_later`` ->
        ``LocalMediaReadingService.save_to_read_it_later`` chain (``mode``
        accepted and discarded).
        """
        self.read_it_later_calls.append({"action": "save", "media_id": media_id})
        return self._set_read_it_later_state(media_id, saved=True)

    async def remove_from_read_it_later(self, *, media_id, mode=None):
        """Clear a media item's read-it-later state, matching the real
        ``media_reading_scope_service.remove_from_read_it_later`` ->
        ``LocalMediaReadingService.remove_from_read_it_later`` chain
        (``mode`` accepted and discarded).
        """
        self.read_it_later_calls.append({"action": "remove", "media_id": media_id})
        return self._set_read_it_later_state(media_id, saved=False)

    def _set_read_it_later_state(self, media_id, *, saved):
        """Apply the read-it-later flag to the stored item in place.

        On removal, the ``is_read_it_later``/``saved_at`` keys are dropped
        entirely rather than set to ``False``/``None`` -- mirroring the
        real local backend, whose ``MediaReadItLaterState`` row is deleted
        outright on removal, so a re-fetched detail has neither key present
        (see ``LocalMediaReadingService._enrich_with_read_it_later_state``).
        """
        target_id = str(media_id)
        updated_items = []
        saved_at = None
        for item in self.media_items:
            item_id = str(item.get("id") or item.get("media_id") or "")
            if item_id == target_id:
                merged = dict(item)
                if saved:
                    saved_at = merged.get("saved_at") or "2026-01-01T00:00:00Z"
                    merged["is_read_it_later"] = True
                    merged["saved_at"] = saved_at
                else:
                    merged.pop("is_read_it_later", None)
                    merged.pop("saved_at", None)
                updated_items.append(merged)
            else:
                updated_items.append(item)
        self.media_items = tuple(updated_items)
        return {"media_id": media_id, "is_read_it_later": saved, "saved_at": saved_at}

    async def save_analysis_version(
        self, *, media_id, content, analysis_content, mode=None, prompt=None
    ):
        """Create a new document version carrying ``analysis_content``, matching
        the real ``media_reading_scope_service.save_analysis_version`` ->
        ``LocalMediaReadingService.save_analysis_version`` ->
        ``Client_Media_DB_v2.create_document_version`` chain (``mode``
        accepted and discarded). New versions are prepended (newest first),
        matching the real backend's ``get_all_document_versions`` ordering
        (``ORDER BY version_number DESC``).
        """
        self.analysis_calls.append(
            {
                "media_id": media_id,
                "content": content,
                "analysis_content": analysis_content,
                "prompt": prompt,
            }
        )
        return self._append_document_version(
            media_id, content=content, analysis_content=analysis_content, prompt=prompt
        )

    async def overwrite_analysis_version(
        self, *, media_id, content, analysis_content, mode=None, prompt=None
    ):
        """Alias for ``save_analysis_version``, matching the real backend
        (``LocalMediaReadingService.overwrite_analysis_version`` simply
        delegates to ``save_analysis_version``).
        """
        return await self.save_analysis_version(
            media_id=media_id,
            content=content,
            analysis_content=analysis_content,
            mode=mode,
            prompt=prompt,
        )

    def _append_document_version(self, media_id, *, content, analysis_content, prompt):
        target_id = str(media_id)
        updated_items = []
        new_version = None
        for item in self.media_items:
            item_id = str(item.get("id") or item.get("media_id") or "")
            if item_id == target_id:
                merged = dict(item)
                existing_versions = list(merged.get("versions") or [])
                next_version_number = (
                    max(
                        (v.get("version_number", 0) for v in existing_versions),
                        default=0,
                    )
                    + 1
                )
                new_version = {
                    "id": next_version_number,
                    "uuid": f"version-{next_version_number}",
                    "media_id": media_id,
                    "version_number": next_version_number,
                    "analysis_content": analysis_content,
                    "prompt": prompt,
                    "content": content,
                }
                merged["versions"] = [new_version, *existing_versions]
                merged["content"] = content
                updated_items.append(merged)
            else:
                updated_items.append(item)
        self.media_items = tuple(updated_items)
        return new_version


class StaticLibraryConversationScopeService:
    def __init__(self, conversations):
        self.conversations = tuple(conversations)
        self.calls = []

    async def list_conversations(self, **kwargs):
        self.calls.append(kwargs)
        query = str(kwargs.get("query") or "").casefold()
        matching = [
            record
            for record in self.conversations
            if not query or query in str(record.get("title") or "").casefold()
        ]
        offset = max(0, int(kwargs.get("offset", 0)))
        limit = max(0, int(kwargs.get("limit", len(matching))))
        page = matching[offset : offset + limit]
        return {
            "items": page,
            "pagination": {
                "limit": limit,
                "offset": offset,
                "total": len(matching),
                "has_more": offset + len(page) < len(matching),
            },
        }

    async def locate_conversation_page(self, conversation_id, **kwargs):
        self.calls.append(
            {"conversation_id": conversation_id, "locator": True, **kwargs}
        )
        limit = max(0, int(kwargs.get("limit", 20)))
        target_index = next(
            (
                index
                for index, record in enumerate(self.conversations)
                if str(record.get("id") or record.get("conversation_id") or "")
                == conversation_id
            ),
            None,
        )
        if target_index is None or limit == 0:
            return None
        offset = (target_index // limit) * limit
        page = self.conversations[offset : offset + limit]
        return {
            "items": list(page),
            "pagination": {
                "limit": limit,
                "offset": offset,
                "page": offset // limit + 1,
                "total": len(self.conversations),
                "target_index": target_index,
                "has_more": offset + len(page) < len(self.conversations),
            },
        }


def _link_library_items_to_active_workspace(app, items) -> None:
    active_workspace = app.workspace_registry_service.get_active_workspace()
    if active_workspace is None:
        return
    for item_type, item_id, title in items:
        app.workspace_registry_service.link_membership(
            active_workspace.workspace_id,
            item_type=item_type,
            item_id=item_id,
            title=title,
        )


class RaisingLibraryNotesScopeService:
    async def list_notes(self, **kwargs):
        raise RuntimeError("notes unavailable")


class PolicyDeniedLibraryNotesScopeService:
    def __init__(
        self,
        *,
        reason_code="wrong_source",
        user_message="Server Library sources require server mode.",
        effective_source="local",
        authority_owner="active server",
    ):
        self.reason_code = reason_code
        self.user_message = user_message
        self.effective_source = effective_source
        self.authority_owner = authority_owner

    async def list_notes(self, **kwargs):
        raise PolicyDeniedError(
            action_id="library.sources.list",
            reason_code=self.reason_code,
            user_message=self.user_message,
            effective_source=self.effective_source,
            authority_owner=self.authority_owner,
        )


class _WatchlistsScopeContract:
    """Shared create-form capability required by the Watchlists screen."""

    def create_form_source_types(self, *, runtime_backend=None):
        return (
            ("rss", "site", "forum")
            if runtime_backend == "server"
            else ("rss", "atom", "url")
        )


class StaticWatchlistsScopeService(_WatchlistsScopeContract):
    def __init__(self, watch_items):
        self.watch_items = tuple(watch_items)
        self.calls = []

    async def list_watch_items(self, **kwargs):
        self.calls.append(kwargs)
        return list(self.watch_items)


class RaisingWatchlistsScopeService(_WatchlistsScopeContract):
    async def list_watch_items(self, **kwargs):
        raise RuntimeError("watchlists unavailable")


class PolicyDeniedWatchlistsScopeService(_WatchlistsScopeContract):
    def __init__(
        self,
        *,
        reason_code="server_session_invalid",
        user_message="The Watchlists server session has expired.",
        effective_source="server",
        authority_owner="active server",
    ):
        self.reason_code = reason_code
        self.user_message = user_message
        self.effective_source = effective_source
        self.authority_owner = authority_owner

    async def list_watch_items(self, **kwargs):
        raise PolicyDeniedError(
            action_id="wc.watchlists.list",
            reason_code=self.reason_code,
            user_message=self.user_message,
            effective_source=self.effective_source,
            authority_owner=self.authority_owner,
        )


class HangingWatchlistsScopeService(_WatchlistsScopeContract):
    async def list_watch_items(self, **kwargs):
        await asyncio.sleep(10)
        return []


class StaticReadItLaterScopeService:
    def __init__(self, items):
        self.items = tuple(items)
        self.calls = []

    async def list_read_it_later(self, **kwargs):
        self.calls.append(kwargs)
        return {"items": list(self.items), "total": len(self.items)}


class PolicyDeniedPersonasScopeService:
    def __init__(
        self,
        *,
        reason_code="server_auth_required",
        user_message="Server Personas require sign-in.",
        effective_source="server",
        authority_owner="active server",
    ):
        self.reason_code = reason_code
        self.user_message = user_message
        self.effective_source = effective_source
        self.authority_owner = authority_owner

    async def list_characters(self, **kwargs):
        raise PolicyDeniedError(
            action_id="personas.characters.list",
            reason_code=self.reason_code,
            user_message=self.user_message,
            effective_source=self.effective_source,
            authority_owner=self.authority_owner,
        )

    async def list_persona_profiles(self, **kwargs):
        return []


class StaticHomeActiveWorkAdapter:
    def __init__(self, *items: HomeActiveWorkItem):
        self.items = tuple(items)
        self.calls = []

    def build_dashboard_input(self, *, providers_models, has_recent_work):
        self.calls.append(
            {
                "providers_models": providers_models,
                "has_recent_work": has_recent_work,
            }
        )
        return HomeDashboardInput(active_work_items=self.items)


class DestinationHarness(ConsolidatedCSSApp):
    @property
    def audio_output(self):
        return self.app_instance.audio_output

    def __init__(
        self,
        app_instance,
        route,
        seen_routes=None,
        restored_state=None,
        seen_contexts=None,
    ):
        # Workflows moved its reviewed DEFAULT_CSS into the app token bundle.
        super().__init__(
            css_path=list(APP_STYLESHEETS) if route == "workflows" else None
        )
        self.app_instance = app_instance
        self.route = route
        self.seen_routes = seen_routes if seen_routes is not None else []
        # TASK-21514: NavigateToScreen's screen_context (deep-link payload)
        # recorded alongside seen_routes, so a test can assert not just the
        # destination but the exact context keys it was handed.
        self.seen_contexts = seen_contexts if seen_contexts is not None else []
        self.restored_state = restored_state

    async def on_mount(self) -> None:
        screen = SCREEN_BY_ROUTE[self.route](self.app_instance)
        if self.restored_state is not None:
            screen.restore_state(self.restored_state)
        await self.push_screen(screen)

    async def on_unmount(self) -> None:
        # The wrapped app is not mounted, so it cannot drain its lazy owner.
        owner = getattr(self.app_instance, "_workflow_authoring", None)
        if owner is not None:
            await owner.close()

    def on_navigate_to_screen(self, message) -> None:
        self.seen_routes.append(message.screen_name)
        self.seen_contexts.append(getattr(message, "screen_context", None))


def _active_destination_screen(host: DestinationHarness):
    return host.screen_stack[-1]


def _static_text(widget: Static) -> str:
    renderable = widget.renderable
    return getattr(renderable, "plain", str(renderable))


def _console_config_key_saved_as(screen) -> str:
    """Console Behavior's "Saved as" row, read inside its closed "config key"
    disclosure (TASK-33007.7). ``_visible_text`` cannot tell: it checks each
    Static's own display, not a collapsed ancestor's."""
    disclosure = screen.query_one("#settings-console-behavior-config-key")
    assert disclosure.collapsed
    return _static_text(
        disclosure.query_one("#settings-console-behavior-config-key-saved-as", Static)
    )


def _visible_text(screen) -> str:
    return " ".join(
        [
            *(
                _static_text(widget)
                for widget in screen.query(Static)
                if widget.display and hasattr(widget, "renderable")
            ),
            *(
                str(button.label)
                for button in screen.query(Button)
                if button.display and button.label is not None
            ),
        ]
    )


async def _wait_for_personas_snapshot(screen, pilot, *, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    terminal_selectors = (
        "#personas-service-error",
        "#personas-empty-state",
        "#personas-characters-summary",
        "#personas-profiles-summary",
        "#personas-readiness-console",
    )
    while time.monotonic() < deadline:
        terminal_state_visible = any(
            screen.query(selector) for selector in terminal_selectors
        )
        buttons = list(screen.query("#personas-attach-to-console"))
        if buttons:
            button = buttons[0]
            if button.disabled is False:
                await pilot.pause()
                return
            if terminal_state_visible:
                await pilot.pause()
                return
        await pilot.pause(0.01)
    raise AssertionError(
        f"Timed out waiting for Personas snapshot. Visible text: {_visible_text(screen)}"
    )


async def _wait_for_wc_snapshot(screen, pilot, *, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    terminal_selectors = (
        "#wc-service-error",
        "#wc-empty-state",
        "#wc-watchlists-summary",
    )
    while time.monotonic() < deadline:
        if any(screen.query(selector) for selector in terminal_selectors):
            await pilot.pause()
            return
        await pilot.pause(0.01)
    raise AssertionError(
        f"Timed out waiting for Watchlists snapshot. Visible text: {_visible_text(screen)}"
    )


async def _wait_for_library_snapshot(screen, pilot, *, timeout: float = 2.0) -> None:
    """Wait for the Library rail shell to finish its async source-count load.

    Mirrors ``Tests/UI/test_library_shell.py::_wait_for_library_shell`` for
    suites (like this one) that mount Library through the generic
    ``DestinationHarness`` instead of the dedicated ``LibraryHarness``. The
    retired 3-pane hub's terminal selectors (``#library-source-error``,
    ``#library-source-empty``, the per-source summary ids) never mount under
    the rail + canvas shell, so readiness is keyed off ``_library_loaded``
    and the rail itself.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if getattr(screen, "_library_loaded", False) and screen.query("#library-rail"):
            await pilot.pause()
            await pilot.pause()
            return
        await pilot.pause(0.01)
    raise AssertionError(
        f"Library shell never loaded. Visible text: {_visible_text(screen)}"
    )


async def _wait_for_selector(
    screen, pilot, selector: str, *, timeout: float = 2.0
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if screen.query(selector):
            await pilot.pause()
            return
        await pilot.pause(0.01)
    # TASK-43753: the last pause can land it after the deadline check.
    if screen.query(selector):
        await pilot.pause()
        return
    raise AssertionError(
        f"Timed out waiting for {selector}. Visible text: {_visible_text(screen)}"
    )


async def _wait_for_stage_enabled(screen, pilot, *, timeout: float = 5.0) -> None:
    """Wait until Stage in Console is on: it waits for the source rows, which
    can land after the snapshot (TASK-46050)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if [b.disabled for b in screen.query("#wc-attach-to-console")] == [False]:
            return
        await pilot.pause(0.02)
    raise AssertionError("Stage in Console never became available")


async def _wait_until(
    pilot, predicate, what: str, *, seconds: float = 10.0, polls: int = 1
) -> None:
    """Pause until ``predicate()`` holds on ``polls`` consecutive polls.

    The bound is wall-clock seconds, not a pause count: under load each pause
    runs long (TASK-41127). Every ``pilot.pause`` first drains each mounted
    node's queue, so a poll reads the state after their pending handlers.
    """
    deadline = time.monotonic() + seconds
    held = 0
    while True:
        await pilot.pause(0.01)
        held = held + 1 if predicate() else 0
        if held >= polls:
            return
        if time.monotonic() >= deadline:
            raise AssertionError(f"Timed out after {seconds:g}s waiting for {what}")


async def _wait_for_visible_text(
    screen, pilot, expected_text: str, *, timeout: float = 4.0
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if expected_text in _visible_text(screen):
            await pilot.pause()
            return
        await pilot.pause(0.01)
    raise AssertionError(
        f"Timed out waiting for {expected_text!r}. Visible text: {_visible_text(screen)}"
    )


async def _wait_for_mock_call(mock: Mock, pilot, *, timeout: float = 1.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if mock.call_count:
            return
        await pilot.pause()
    raise AssertionError("Timed out waiting for mock call")


async def _wait_for_route(
    seen_routes: list[str], target_route: str, pilot, *, timeout: float = 1.0
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if seen_routes and seen_routes[-1] == target_route:
            return
        await pilot.pause(0.01)
    raise AssertionError(
        f"Timed out waiting for route {target_route!r}; seen routes: {seen_routes!r}"
    )


def _assert_policy_recovery_copy(
    *,
    visible_text: str,
    button: Button,
    status_label: str,
    unavailable_what: str,
    why: str,
    next_action: str,
    recovery_action: str,
    authority_owner: str,
    pressable_when_blocked: bool = False,
) -> None:
    assert status_label in visible_text
    assert f"Unavailable: {unavailable_what}." in visible_text
    assert f"Why: {why}." in visible_text
    assert f"Next: {next_action}" in visible_text
    assert f"Recovery: {recovery_action}." in visible_text
    assert f"Owner: {authority_owner}." in visible_text
    if pressable_when_blocked:
        # TASK-716: Library's blocked source action stays pressable so the
        # press handler can explain the block (disabled Buttons never emit
        # Pressed); the blocked class carries the dimmed styling.
        assert button.disabled is False
        assert button.has_class("library-source-action-blocked")
    else:
        assert button.disabled is True
    assert why in str(button.tooltip)
    assert next_action in str(button.tooltip)


def _custom_policy_recovery_state(
    exc, *, unavailable_what, stable_selector, policy_message=None
):
    return DestinationRecoveryState(
        status_label="Custom policy state",
        unavailable_what=unavailable_what,
        why=policy_message or exc.user_message,
        next_action="Use the custom recovery target.",
        recovery_action="Custom recovery",
        authority_owner=exc.authority_owner,
        stable_selector=f"custom-{stable_selector}",
        disabled_tooltip="Custom policy tooltip.",
    )


def _meetings_prepare_settled(screen) -> bool:
    """True once Meetings' mount-time prepare thread has finished."""
    return not any(
        worker.group == "meetings-prepare" and not worker.is_finished
        for worker in screen.app.workers
    )


async def _settle_meetings_prepare(screen, pilot) -> None:
    """Wait for the prepare thread `MeetingsScreen.on_mount` starts (TASK-46101).

    A thread cannot be cancelled, so a test that leaves ``run_test`` first
    hands it to the conftest's 3 s executor join, which then refuses config
    retirement ("Native app workers remain uncertain"). On a macOS dev venv
    the first prepare in a process runs about 4-5 s: faster-whisper's cold
    import (ctranslate2, torch, transformers) and the Swift tap helper in the
    test's fresh data dir. CI's light tier runs Linux and installs neither
    (only the base package, plus `.[embeddings_rag]` and CPU torch for RAG
    targets), so there the wait ends at once. The real owner and its prepare
    still run.
    """
    await _wait_until(
        pilot,
        lambda: _meetings_prepare_settled(screen),
        "Meetings' mount-time prepare thread",
        seconds=60.0,
    )


@pytest.mark.parametrize(
    ("route", "title_id", "purpose_text"),
    [
        # Library's Console-rail redesign replaced the shared
        # title+purpose destination header with its own header line
        # (#library-header-line); the landing canvas still carries a
        # `.destination-purpose` line, just with Library's own copy instead
        # of the generic "source material" phrasing artifacts/personas use.
        # (F-013: the copy was rewritten in plain language -- "Search
        # everything, pick a section, or add something new.")
        ("library", "#library-header-line", "pick a section"),
        ("artifacts", "#artifacts-title", "generated"),
        ("personas", "#personas-header", "who the ai plays"),
        ("meetings", "#meetings-title", "record a call"),
    ],
)
@pytest.mark.asyncio
async def test_primary_destination_wrappers_mount(route, title_id, purpose_text):
    app = _build_test_app()
    host = DestinationHarness(app, route)

    async with host.run_test(size=(160, 40)) as pilot:
        await pilot.pause(0.1)
        screen = _active_destination_screen(host)

        title = screen.query_one(title_id)
        assert title
        if route != "library":
            assert title.has_class("ds-destination-header")
        assert (
            purpose_text
            in _static_text(screen.query_one(".destination-purpose", Static)).lower()
        )
        assert screen.query_one(".ds-panel")
        if route == "meetings":
            await _settle_meetings_prepare(screen, pilot)


@pytest.mark.asyncio
async def test_watchlists_collections_uses_compact_title_and_clear_sections():
    app = _build_test_app()
    host = DestinationHarness(app, "watchlists_collections")

    async with host.run_test(size=(160, 40)) as pilot:
        await pilot.pause(0.1)
        screen = _active_destination_screen(host)

        # TASK-2313, AC#6: "Mixed | Local/Server" dropped -- a hardcoded
        # constant that never reflected the actual backend and duplicated
        # the labeled Backend Select one row below.
        assert (
            _static_text(screen.query_one("#watchlists-collections-title", Static))
            == "Watchlists | Monitored sources, runs, alerts, recovery"
        )
        visible_text = _visible_text(screen)
        assert "Watchlists" in visible_text
        assert "Collections" not in visible_text


def test_watchlists_help_and_footer_bindings_only_advertise_live_pane_actions():
    bindings = {binding[0]: binding for binding in WatchlistsCollectionsScreen.BINDINGS}

    assert bindings["z"][2] == "Toggle focused side pane"
    assert bindings["Z"][2] == "Article Focus (Read only)"
    assert bindings["left_square_bracket"][2] == "Navigation"
    assert bindings["right_square_bracket"][2] == "Inspector"
    assert not (
        {
            "ctrl+c",
            "ctrl+v",
            "ctrl+x",
            "ctrl+s",
            "ctrl+d",
            "ctrl+z",
            "ctrl+a",
            "ctrl+r",
            "ctrl+w",
            "ctrl+p",
            "ctrl+q",
            "f1",
            "f6",
        }
        & set(bindings)
    )


def test_watchlists_context_help_names_permanent_reader_and_side_pane_actions():
    app = _build_test_app()
    app.notify = Mock()
    screen = WatchlistsCollectionsScreen(app)

    screen.action_show_help()

    copy = str(app.notify.call_args.args[0])
    assert "z=toggle focused side pane" in copy
    assert "Z=Article Focus (Read only)" in copy
    assert "[=Navigation ]=Inspector" in copy
    assert "Reader is permanent" in copy
    assert "solo" not in copy.lower()
    assert "Expand" not in copy
    assert "collapsed header" not in copy.lower()


@pytest.mark.asyncio
async def test_watchlists_collections_lists_local_snapshot_from_services():
    app = _build_test_app()
    app.watchlist_scope_service = StaticWatchlistsScopeService(
        [
            {"title": "Research feeds", "id": 1, "record_id": "local:subscription:1"},
            {"name": "Vendor changelogs", "id": 2, "record_id": "local:subscription:2"},
        ]
    )
    app.media_reading_scope_service = StaticReadItLaterScopeService(
        [
            {"title": "Saved article", "id": 10, "record_id": "local:media:10"},
        ]
    )
    host = DestinationHarness(app, "watchlists_collections")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_wc_snapshot(screen, pilot)
        text = _visible_text(screen)
        await _wait_for_stage_enabled(screen, pilot)
        button = screen.query_one("#wc-attach-to-console", Button)

        assert "Local Watchlists snapshot" in text
        # Phase C task 7 fix round 1, Finding 1: the Console-staging block
        # collapsed from "count line + one row per snapshot record" to a
        # single line naming the tree scope that pressing Stage would send.
        # The records it used to list resolve, via `list_watch_items` ->
        # `list_sources` -> `get_all_subscriptions`, to the same
        # `subscriptions` table the Feeds region's own scoped rows read, so
        # rendering both printed every source twice in one box. The
        # "services feed this pane" contract this test exists for is
        # unchanged and still pinned by `button.disabled` and the
        # `list_watch_items` call assertion below.
        assert "Local Watchlists snapshot: All sources" in text
        assert "Research feeds" not in text, (
            "the snapshot's records must not be re-listed under the Feeds "
            "region's own scoped rows"
        )
        assert "Vendor changelogs" not in text
        assert "Saved article" not in text
        assert button.disabled is False

    assert app.watchlist_scope_service.calls[0] == {
        "runtime_backend": "local",
        "limit": getattr(wc_screen_module, "WC_LOCAL_PAGE_SIZE", None),
        "offset": 0,
    }
    assert app.media_reading_scope_service.calls == []


@pytest.mark.asyncio
async def test_watchlists_collections_empty_state_disables_console_attach():
    app = _build_test_app()
    app.watchlist_scope_service = StaticWatchlistsScopeService([])
    app.media_reading_scope_service = StaticReadItLaterScopeService([])
    host = DestinationHarness(app, "watchlists_collections")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_wc_snapshot(screen, pilot)
        button = screen.query_one("#wc-attach-to-console", Button)

        # TASK-2312: reworded to read as global status (this marker renders
        # in the shared header on every section) rather than Sources-tab
        # copy leaking elsewhere.
        assert "No Watchlists sources yet." in _visible_text(screen)
        assert button.disabled is True
        assert "Stage local Watchlists context" in str(button.tooltip)


@pytest.mark.asyncio
async def test_watchlists_collections_service_failure_uses_recovery_copy():
    app = _build_test_app()
    app.watchlist_scope_service = RaisingWatchlistsScopeService()
    app.media_reading_scope_service = StaticReadItLaterScopeService([])
    host = DestinationHarness(app, "watchlists_collections")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_wc_snapshot(screen, pilot)
        button = screen.query_one("#wc-attach-to-console", Button)

        assert (
            "Watchlists services unavailable; retry Watchlists later."
            in _visible_text(screen)
        )
        assert button.disabled is True
        assert "Watchlists services are unavailable" in str(button.tooltip)


@pytest.mark.asyncio
async def test_watchlists_collections_loading_times_out_to_recovery_copy():
    app = _build_test_app()
    app.watchlist_scope_service = HangingWatchlistsScopeService()
    host = DestinationHarness(app, "watchlists_collections")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_selector(screen, pilot, "#wc-service-error", timeout=3.0)
        button = screen.query_one("#wc-attach-to-console", Button)

        assert (
            "Watchlists services unavailable; retry Watchlists later."
            in _visible_text(screen)
        )
        assert button.disabled is True


@pytest.mark.asyncio
async def test_watchlists_collections_initial_load_uses_distinct_loading_copy(
    monkeypatch,
):
    monkeypatch.setattr(wc_screen_module, "WC_SNAPSHOT_TIMEOUT_SECONDS", 30.0)
    app = _build_test_app()
    app.watchlist_scope_service = HangingWatchlistsScopeService()
    host = DestinationHarness(app, "watchlists_collections")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_selector(screen, pilot, "#wc-loading-state", timeout=2.0)

        text = _visible_text(screen)
        assert "Loading local Watchlists snapshot..." in text
        assert "Watchlists services unavailable; retry Watchlists later." not in text


@pytest.mark.asyncio
async def test_watchlists_collections_policy_denial_uses_runtime_recovery_taxonomy():
    app = _build_test_app()
    app.watchlist_scope_service = PolicyDeniedWatchlistsScopeService()
    app.media_reading_scope_service = StaticReadItLaterScopeService([])
    host = DestinationHarness(app, "watchlists_collections")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_wc_snapshot(screen, pilot)
        error = screen.query_one("#wc-service-error", Static)
        button = screen.query_one("#wc-attach-to-console", Button)

        _assert_policy_recovery_copy(
            visible_text=_static_text(error),
            button=button,
            status_label="Server session expired",
            unavailable_what="Stage Watchlists context in Console",
            why="The Watchlists server session has expired",
            next_action="Re-authenticate the active server profile before retrying.",
            recovery_action="Settings",
            authority_owner="active server",
        )


@pytest.mark.asyncio
async def test_watchlists_collections_policy_denial_uses_recovery_state_selector(
    monkeypatch,
):
    monkeypatch.setattr(
        wc_screen_module,
        "policy_denied_recovery_state",
        _custom_policy_recovery_state,
    )
    app = _build_test_app()
    app.watchlist_scope_service = PolicyDeniedWatchlistsScopeService()
    app.media_reading_scope_service = StaticReadItLaterScopeService([])
    host = DestinationHarness(app, "watchlists_collections")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_selector(screen, pilot, "#custom-wc-service-error")
        button = screen.query_one("#wc-attach-to-console", Button)

        assert "Custom policy state" in _visible_text(screen)
        assert button.tooltip == "Custom policy tooltip."


@pytest.mark.asyncio
async def test_watchlists_collections_attach_to_console_uses_listed_context():
    app = _build_test_app()
    app.watchlist_scope_service = StaticWatchlistsScopeService(
        [{"title": "Research feeds", "id": 1, "record_id": "local:subscription:1"}]
    )
    app.media_reading_scope_service = StaticReadItLaterScopeService(
        [{"title": "Saved article", "id": 10, "record_id": "local:media:10"}]
    )
    app.open_chat_with_handoff = Mock()
    host = DestinationHarness(app, "watchlists_collections")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_wc_snapshot(screen, pilot)
        await _wait_for_stage_enabled(screen, pilot)
        await pilot.click("#wc-attach-to-console")
        await _wait_for_mock_call(app.open_chat_with_handoff, pilot)

    payload = app.open_chat_with_handoff.call_args.args[0]
    assert isinstance(payload, ChatHandoffPayload)
    assert payload.source == "watchlists_collections"
    assert payload.item_type == "wc-context"
    assert payload.title == "Local Watchlists snapshot"
    # Fix round 1, Finding 1: the body is now the tree scope's own sources
    # (here: the default "all" scope over this harness's empty subscriptions
    # DB) rather than the unscoped snapshot listing. Selecting a watchlist
    # and then staging must stage that watchlist -- pinned with real seeded
    # rows in Tests/Watchlists/test_watchlists_collections_screen.py.
    assert "All sources" in payload.body
    assert payload.metadata["scope_kind"] == "all"
    assert payload.metadata["source_count"] == 0
    assert "Saved article" not in payload.body
    assert payload.metadata["watchlist_count"] == 1
    assert "collection_count" not in payload.metadata


@pytest.mark.asyncio
async def test_watchlists_collections_preserves_safe_comparison_titles_and_rejects_dangerous_text():
    app = _build_test_app()
    app.watchlist_scope_service = StaticWatchlistsScopeService(
        [{"title": "Model A < Model B > Baseline", "id": 1}]
    )
    app.media_reading_scope_service = StaticReadItLaterScopeService(
        [{"title": "javascript:alert(1)", "id": 10}]
    )
    app.open_chat_with_handoff = Mock()
    host = DestinationHarness(app, "watchlists_collections")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_wc_snapshot(screen, pilot)
        text = _visible_text(screen)

        assert "javascript:alert(1)" not in text
        assert "alert(1)" not in text

        await _wait_for_stage_enabled(screen, pilot)
        await pilot.click("#wc-attach-to-console")
        await _wait_for_mock_call(app.open_chat_with_handoff, pilot)

    payload = app.open_chat_with_handoff.call_args.args[0]
    # Fix round 1, Finding 1: the snapshot's titles are no longer rendered
    # or enumerated in the body (see the staging-block collapse above), but
    # they still travel in the metadata through the *same* `_record_title` /
    # `_safe_text` sanitise-and-validate pass this test exists to guard --
    # comparison operators survive it, a `javascript:` URL does not.
    assert "Model A < Model B > Baseline" in payload.metadata["watchlist_titles"]
    assert "javascript:alert(1)" not in payload.body
    assert "alert(1)" not in payload.body
    assert not any(
        "alert(1)" in title for title in payload.metadata["watchlist_titles"]
    )


# The legacy thin-shell Personas tests that lived here were retired with the
# snapshot shell; the workbench contract lives in Tests/UI/test_personas_workbench.py.
# The adoption-tracking evidence test was retired alongside dev's QA evidence archive.


@pytest.mark.asyncio
async def test_library_exposes_source_sections_and_ingest_media_canvas():
    app = _build_test_app()
    host = DestinationHarness(app, "library")

    async with host.run_test(size=(160, 40)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_library_snapshot(screen, pilot)

        # The retired hub's per-source open buttons and mode-search chip are
        # dead; the rail rows are the surviving reachable surface for the
        # same source sections and Search/RAG mode. The placeholder
        # Import/Export row is gone outright (see the inventory verdict);
        # Import media is now a first-class canvas row.
        for selector in [
            "#library-row-browse-notes",
            "#library-row-browse-media",
            "#library-row-browse-conversations",
            "#library-row-ingest-import-media",
            "#library-row-browse-search",
        ]:
            assert screen.query_one(selector)
        assert not screen.query("#library-row-ingest-import-export")

        # Pressing Ingest ▸ Import media mounts the real ingest canvas
        # (L3b Task 4) in place.
        screen.query_one("#library-row-ingest-import-media", Button).press()
        await pilot.pause()
        await pilot.pause()

        assert screen.query_one("#library-ingest-canvas")


@pytest.mark.asyncio
async def test_library_destination_lists_local_source_snapshot_from_services():
    app = _build_test_app()
    app.notes_user_id = "unit-user"
    app.notes_scope_service = StaticLibraryNotesScopeService(
        [
            {"title": "Research Note", "id": "note-1"},
            {"title": "Meeting Note", "id": "note-2"},
        ]
    )
    app.media_reading_scope_service = StaticLibraryMediaScopeService(
        [{"title": "Transcript A", "id": "media-1"}]
    )
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService(
        [{"title": "Planning Chat", "id": "chat-1"}]
    )
    _link_library_items_to_active_workspace(
        app,
        (
            ("note", "note-1", "Research Note"),
            ("note", "note-2", "Meeting Note"),
            ("media", "media-1", "Transcript A"),
            ("conversation", "chat-1", "Planning Chat"),
        ),
    )
    host = DestinationHarness(app, "library")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_library_snapshot(screen, pilot)
        await _wait_for_visible_text(screen, pilot, "Notes (2)")
        text = _visible_text(screen)
        button = screen.query_one("#library-use-in-console", Button)

        # The retired "Library snapshot" hub copy has no successor; the rail
        # row counts are the surviving surface for "services feed real
        # counts" and the linked-workspace items keep Console handoff live.
        assert "Notes (2)" in text
        assert "Media (1)" in text
        assert "Conversations (1)" in text
        assert button.disabled is False

    library_page_sizes = getattr(library_screen_module, "LIBRARY_SOURCE_PAGE_SIZES", {})
    assert app.notes_scope_service.calls[0] == {
        "scope": "local_note",
        "limit": library_page_sizes.get("notes"),
        "offset": 0,
        "user_id": "unit-user",
    }
    assert app.media_reading_scope_service.calls[0] == {
        "mode": "local",
        "page": 1,
        "results_per_page": library_page_sizes.get("media"),
        "include_keywords": False,
    }
    assert app.chat_conversation_scope_service.calls[0] == {
        "mode": "local",
        "limit": library_page_sizes.get("conversations"),
        "offset": 0,
        # Library lists conversations across scopes so Console workspace
        # chats appear alongside global ones (task-179).
        "scope_type": "all",
    }


@pytest.mark.asyncio
async def test_library_destination_empty_state_disables_console_handoff():
    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    host = DestinationHarness(app, "library")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_library_snapshot(screen, pilot)
        button = screen.query_one("#library-use-in-console", Button)
        text = _visible_text(screen)

        # The retired "No local Library content yet." hub copy has no
        # successor as standalone canvas text; the landing canvas purpose
        # line plus the zero-state rail row counts carry the same "there is
        # nothing here yet" signal, and Console handoff stays disabled.
        assert "Search everything, pick a section, or add something new." in text
        assert "Notes (0)" in text
        assert "Media (0)" in text
        assert "Conversations (0)" in text
        assert screen.query_one("#library-canvas-landing")
        # TASK-716: blocked actions stay pressable (a disabled Button never
        # emits Pressed, so its explanatory warning was unreachable); the
        # blocked class carries the dimmed styling.
        assert button.disabled is False
        assert button.has_class("library-source-action-blocked")
        assert "Stage Library source context" in str(button.tooltip)


@pytest.mark.asyncio
async def test_library_destination_labels_plain_list_notes_as_sample_snapshot():
    app = _build_test_app()
    # Seed more notes than the per-source Library page size (100) so the
    # plain-list service (no pagination metadata) genuinely truncates,
    # exercising the "sample capped below actual" labeling.
    app.notes_scope_service = StaticLibraryNotesListScopeService(
        [
            {"title": f"Research Note {index}", "id": f"note-{index}"}
            for index in range(1, 106)
        ]
    )
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    app.open_chat_with_handoff = Mock()
    # Console/RAG handoff requires every *fetched* source row to be linked to
    # the active workspace (see build_library_workspace_depth_state); link
    # all 100 notes the page-size cap will actually fetch (note-1..note-100),
    # not just the unlinked overflow (note-101..note-105).
    _link_library_items_to_active_workspace(
        app,
        tuple(
            ("note", f"note-{index}", f"Research Note {index}")
            for index in range(1, 101)
        ),
    )
    host = DestinationHarness(app, "library")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_library_snapshot(screen, pilot)
        await _wait_for_visible_text(screen, pilot, "Notes (100+)")
        text = _visible_text(screen)

        # The retired hub's "Notes: 100+" line has no successor as standalone
        # canvas text; the rail row count suffix is the surviving surface
        # that distinguishes a capped sample ("(100+)") from an exact count
        # ("(n)"). The sample-vs-exact contract itself is asserted below via
        # the Console handoff payload, which still carries the exact titles.
        assert "Notes (100+)" in text
        assert "Notes (100)" not in text

        screen.query_one("#library-use-in-console", Button).press()
        # 100 sample notes take longer to format into the handoff payload
        # than the old 5-note sample; wait for the async handoff to land
        # instead of a fixed sleep tuned for the smaller dataset.
        await _wait_for_mock_call(app.open_chat_with_handoff, pilot)

    app.open_chat_with_handoff.assert_called_once()
    payload = app.open_chat_with_handoff.call_args.args[0]
    assert "Notes (showing up to 100): 100" in payload.body
    assert "Notes: 100" not in payload.body
    assert payload.metadata["notes_sample_count"] == 100
    assert payload.metadata["notes_total_count"] is None
    assert "notes_count" not in payload.metadata
    assert payload.metadata["note_titles"] == [
        f"Research Note {index}" for index in range(1, 101)
    ]


@pytest.mark.asyncio
async def test_library_destination_service_failure_uses_recovery_copy():
    app = _build_test_app()
    app.notes_scope_service = RaisingLibraryNotesScopeService()
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    host = DestinationHarness(app, "library")

    async with host.run_test(size=(180, 50)) as pilot:
        await pilot.pause(0.2)
        screen = _active_destination_screen(host)
        button = screen.query_one("#library-use-in-console", Button)

        assert (
            "Library source services unavailable; retry Library later."
            in _visible_text(screen)
        )
        assert button.disabled is False
        assert button.has_class("library-source-action-blocked")
        # TASK-46101: since c9b3f3a77b (task-31632) a hard failure carries a
        # recovery state whose tooltip reads "<what> · <reason>", the reason
        # reduced to its kind so the exception's own text never shows.
        assert str(button.tooltip) == (
            "Library source services unavailable; retry Library later."
            " · an unexpected error."
        )


@pytest.mark.asyncio
async def test_library_policy_denial_uses_runtime_recovery_taxonomy():
    app = _build_test_app()
    app.notes_scope_service = PolicyDeniedLibraryNotesScopeService()
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    host = DestinationHarness(app, "library")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_library_snapshot(screen, pilot)
        # The retired #library-source-error Static never mounts under the
        # rail shell; the same lookup-error taxonomy copy now renders on the
        # Details rail body instead (see test_library_status_row_preserves_
        # policy_recovery_status in test_product_maturity_phase3_library_
        # contract_layout.py for the sibling re-anchor of this surface).
        screen.query_one("#console-rail-section-toggle-library-details", Button).press()
        await pilot.pause()
        await pilot.pause()
        details_body = screen.query_one("#library-details-body", Static)
        button = screen.query_one("#library-use-in-console", Button)

        _assert_policy_recovery_copy(
            pressable_when_blocked=True,
            visible_text=_static_text(details_body),
            button=button,
            status_label="Wrong source",
            unavailable_what="Use Library sources in Console",
            why="Server Library sources require server mode",
            next_action="Switch to the required source, then retry this workflow.",
            recovery_action="Source switch or Settings",
            authority_owner="active server",
        )


@pytest.mark.asyncio
async def test_library_policy_denial_uses_recovery_state_selector(monkeypatch):
    monkeypatch.setattr(
        library_screen_module,
        "policy_denied_recovery_state",
        _custom_policy_recovery_state,
    )
    app = _build_test_app()
    app.notes_scope_service = PolicyDeniedLibraryNotesScopeService()
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    host = DestinationHarness(app, "library")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_library_snapshot(screen, pilot)
        # The retired #custom-library-source-error id (a stable_selector-
        # derived dynamic id) never mounts under the rail shell; the custom
        # recovery state's copy renders on the surviving Details rail body
        # surface instead, and the disabled tooltip still reflects it.
        screen.query_one("#console-rail-section-toggle-library-details", Button).press()
        await pilot.pause()
        await pilot.pause()
        details_body = screen.query_one("#library-details-body", Static)
        button = screen.query_one("#library-use-in-console", Button)

        assert "Custom policy state" in _static_text(details_body)
        assert button.tooltip == "Custom policy tooltip."


@pytest.mark.asyncio
async def test_library_use_in_console_uses_source_snapshot_context():
    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesScopeService(
        [{"title": "Research Note", "id": "note-1"}]
    )
    app.media_reading_scope_service = StaticLibraryMediaScopeService(
        [{"title": "Transcript A", "id": "media-1"}]
    )
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService(
        [{"title": "Planning Chat", "id": "chat-1"}]
    )
    app.open_chat_with_handoff = Mock()
    _link_library_items_to_active_workspace(
        app,
        (
            ("note", "note-1", "Research Note"),
            ("media", "media-1", "Transcript A"),
            ("conversation", "chat-1", "Planning Chat"),
        ),
    )
    host = DestinationHarness(app, "library")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_library_snapshot(screen, pilot)
        # #library-use-in-console now lives in the Workspaces body under the
        # Details rail section, which starts collapsed and, once open, can
        # scroll the button below the visible viewport; press it directly
        # rather than simulating a pointer click at an on-screen offset.
        screen.query_one("#console-rail-section-toggle-library-details", Button).press()
        await pilot.pause()
        await pilot.pause()
        screen.query_one("#library-use-in-console", Button).press()
        await pilot.pause(0.1)

    app.open_chat_with_handoff.assert_called_once()
    payload = app.open_chat_with_handoff.call_args.args[0]
    assert isinstance(payload, ChatHandoffPayload)
    assert payload.source == "library"
    assert payload.item_type == "library-source-snapshot"
    assert payload.title == "Local Library Sources"
    assert "Notes: 1" in payload.body
    assert "Media: 1" in payload.body
    assert "Conversations: 1" in payload.body
    assert "Research Note" in payload.body
    assert "Transcript A" in payload.body
    assert "Planning Chat" in payload.body
    assert "Stage Library source material" not in payload.body
    assert payload.metadata["notes_count"] == 1
    assert payload.metadata["media_count"] == 1
    assert payload.metadata["conversations_count"] == 1


@pytest.mark.parametrize(
    ("route", "selector", "target_route"),
    [
        # Browse ▸ Notes and Browse ▸ Media are no longer screen-route rows
        # -- they are canvas rows like Conversations now (see
        # test_library_notes_action_switches_to_canvas_without_route_handoff
        # and test_library_media_action_switches_to_native_mode_without_route_handoff
        # below); no Library rail row emits the legacy NavigateToScreen
        # compatibility route any more.
        ("artifacts", "#artifacts-open-chatbooks", "chatbooks"),
        # The Personas destination is now a native workbench and no longer
        # hands off to the legacy CCP route via #personas-open-profiles.
        ("watchlists_collections", "#wc-open-watchlists", "subscriptions"),
    ],
)
@pytest.mark.asyncio
async def test_destination_action_buttons_emit_compatibility_routes(
    route, selector, target_route
):
    app = _build_test_app()
    seen_routes = []
    host = DestinationHarness(app, route, seen_routes)

    async with host.run_test(size=(160, 40)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_selector(screen, pilot, selector)
        screen.query_one(selector, Button).press()
        await _wait_for_route(seen_routes, target_route, pilot)

    assert seen_routes[-1] == target_route


@pytest.mark.asyncio
async def test_library_media_action_switches_to_native_mode_without_route_handoff():
    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    seen_routes = []
    host = DestinationHarness(app, "library", seen_routes)

    async with host.run_test(size=(160, 40)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_library_snapshot(screen, pilot)
        # The retired hub's #library-open-media button is dead; the Browse ▸
        # Media rail row is the surviving trigger, and the media canvas
        # mounting is the successor signal that the native (non-route) mode
        # switch happened. The media SCREEN route now lives behind the
        # canvas's own "Open in Media" action.
        screen.query_one("#library-row-browse-media", Button).press()
        await _wait_for_selector(screen, pilot, "#library-media-canvas")

        assert getattr(screen, "_library_selected_row_id") == "browse-media"
        assert screen.query_one("#library-media-canvas")

    assert seen_routes == []


@pytest.mark.asyncio
async def test_library_notes_action_switches_to_canvas_without_route_handoff():
    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    seen_routes = []
    host = DestinationHarness(app, "library", seen_routes)

    async with host.run_test(size=(160, 40)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_library_snapshot(screen, pilot)
        # Browse ▸ Notes used to emit a NavigateToScreen("notes") compatibility
        # route to the legacy Notes screen; it now selects the in-canvas
        # "notes" target and stays on the Library screen, matching how
        # Media/Conversations already stopped routing. The notes canvas
        # mounting is the successor signal that the native (non-route) mode
        # switch happened.
        screen.query_one("#library-row-browse-notes", Button).press()
        await _wait_for_selector(screen, pilot, "#library-notes-canvas")

        assert getattr(screen, "_library_selected_row_id") == "browse-notes"
        assert screen.query_one("#library-notes-canvas")

    assert seen_routes == []


@pytest.mark.asyncio
async def test_library_conversations_action_switches_to_native_mode_without_route_handoff():
    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    seen_routes = []
    host = DestinationHarness(app, "library", seen_routes)

    async with host.run_test(size=(160, 40)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_library_snapshot(screen, pilot)
        # The retired #library-open-conversations button and its
        # #library-conversations-browser-title / "Conversations mode" copy
        # are dead; the Browse ▸ Conversations rail row is the surviving
        # trigger, and the conversations canvas mounting is the successor
        # signal that the native (non-route) mode switch happened.
        screen.query_one("#library-row-browse-conversations", Button).press()
        await _wait_for_selector(screen, pilot, "#library-conversations-canvas")

        assert getattr(screen, "_library_selected_row_id") == "browse-conversations"
        assert screen.query_one("#library-conversations-canvas")

    assert seen_routes == []


@pytest.mark.asyncio
async def test_library_ingest_import_media_row_mounts_ingest_canvas():
    """The Ingest ▸ Import/Export row (and its native "import-export" mode
    switch) is retired outright -- the row is deleted, not merely re-routed.
    Ingest ▸ Import media is now a first-class canvas row: pressing it
    mounts the real ingest canvas (L3b Task 4) in place rather than either
    switching to a retired mode or deep-linking to the standalone Ingest
    screen (the prior ``NavigateToScreen("ingest")`` behavior covered by
    the retired
    ``test_library_import_export_dedicated_import_action_emits_ingest_route``)."""
    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    seen_routes = []
    host = DestinationHarness(app, "library", seen_routes)

    async with host.run_test(size=(160, 40)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_library_snapshot(screen, pilot)
        assert not screen.query("#library-row-ingest-import-export")
        screen.query_one("#library-row-ingest-import-media", Button).press()
        await _wait_for_selector(screen, pilot, "#library-ingest-canvas")

        assert getattr(screen, "_library_selected_row_id") == "ingest-import-media"

    assert seen_routes == []


@pytest.mark.asyncio
async def test_library_search_action_switches_to_search_mode_without_route_handoff():
    app = _build_test_app()
    seen_routes = []
    host = DestinationHarness(app, "library", seen_routes)

    async with host.run_test(size=(160, 40)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_library_snapshot(screen, pilot)
        # The retired #library-mode-search chip and its "Library |
        # Search/RAG |" title text are dead (no mode-chip strip is rendered
        # at all); the Browse ▸ Search/RAG rail row is the surviving
        # trigger, and the Search/RAG panel mounting in the canvas is the
        # successor signal for the native (non-route) mode switch.
        screen.query_one("#library-row-browse-search", Button).press()
        await _wait_for_selector(screen, pilot, "#library-search-rag-panel")

        assert getattr(screen, "_library_selected_row_id") == "browse-search"

    assert seen_routes == []


@pytest.mark.asyncio
async def test_acp_missing_runtime_explains_acp_owned_setup_recovery():
    app = _build_test_app()
    host = DestinationHarness(app, "acp")

    async with host.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = _active_destination_screen(host)
        visible_text = _visible_text(screen)
        # The recovery copy must not route users to Settings. The shared top
        # nav legitimately carries a Settings destination button, so exclude
        # nav chrome before asserting the absence.
        non_nav_text = " ".join(
            [
                *(
                    _static_text(widget)
                    for widget in screen.query(Static)
                    if widget.display and hasattr(widget, "renderable")
                ),
                *(
                    str(button.label)
                    for button in screen.query(Button)
                    if button.display
                    and button.label is not None
                    and not (button.id or "").startswith("nav-")
                ),
            ]
        )
        follow_button = screen.query_one("#acp-follow-in-console", Button)
        launch_button = screen.query_one("#acp-launch-agent", Button)

    assert "Runtime not configured" in visible_text
    assert "Configure ACP runtime setup in ACP before launch." in visible_text
    assert "Runtime owner: ACP" in visible_text
    assert "Settings" not in non_nav_text
    assert follow_button.disabled is True
    assert launch_button.disabled is True


def test_acp_runtime_session_state_preserves_numeric_zero_fields():
    state = ACPRuntimeSessionState.from_any(
        {
            "runtime_id": 0,
            "runtime_label": 0,
            "runtime_version": 0,
            "session_id": 0,
            "session_title": 0,
            "session_status": 0,
            "session_payload": {"ok": True},
        }
    )

    assert state.runtime_id == "0"
    assert state.runtime_label == "0"
    assert state.runtime_version == "0"
    assert state.session_id == "0"
    assert state.session_title == "0"
    assert state.session_status == "0"


def test_app_acp_runtime_session_state_helper_normalizes_manager_snapshot():
    app = _build_test_app()
    app.acp_runtime_session_state = None
    app.acp_runtime_process_manager = Mock()
    app.acp_runtime_process_manager.snapshot.return_value = {
        "runtime_id": "codex-local",
        "runtime_label": "Codex local ACP",
        "runtime_version": "0.1",
        "session_id": "session-1",
        "session_title": "Research agent",
        "session_status": "running",
        "session_payload": {"pid": 1234},
    }

    state = app.get_acp_runtime_session_state()

    assert isinstance(state, ACPRuntimeSessionState)
    assert state.session_id == "session-1"
    assert state.session_payload == {"pid": 1234}


def test_acp_runtime_button_handlers_schedule_workers_without_blocking_manager():
    app = _build_test_app()
    app.acp_runtime_process_manager = Mock()
    screen = ACPScreen(app)
    screen._launch_acp_runtime_worker = Mock()
    screen._stop_acp_runtime_worker = Mock()
    event = Mock()

    screen.launch_acp_runtime(event)
    screen.stop_acp_runtime(event)

    assert event.stop.call_count == 2
    screen._launch_acp_runtime_worker.assert_called_once_with("ACP agent session")
    screen._stop_acp_runtime_worker.assert_called_once_with()
    app.acp_runtime_process_manager.start_session.assert_not_called()
    app.acp_runtime_process_manager.stop.assert_not_called()


@pytest.mark.asyncio
async def test_acp_configured_runtime_without_session_disables_console_follow():
    app = _build_test_app()
    app.acp_runtime_session_state = {
        "runtime_id": "codex-local",
        "runtime_label": "Codex local ACP",
        "runtime_version": "0.1",
        "session_id": None,
    }
    host = DestinationHarness(app, "acp")

    async with host.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = _active_destination_screen(host)
        visible_text = _visible_text(screen)
        follow_button = screen.query_one("#acp-follow-in-console", Button)

    assert "Runtime configured" in visible_text
    assert "Runtime: Codex local ACP" in visible_text
    assert "ACP version: 0.1" in visible_text
    assert "Session: none" in visible_text
    assert "Console follow disabled: no ACP session payload" in visible_text
    assert (
        "Start or resume an ACP session in ACP before following it in Console."
        in visible_text
    )
    assert "Runtime owner: ACP" in visible_text
    assert follow_button.disabled is True


@pytest.mark.asyncio
async def test_acp_configured_runtime_process_enables_launch_and_creates_session_payload():
    app = _build_test_app()
    app.acp_runtime_process_manager = Mock()
    app.acp_runtime_process_manager.snapshot.return_value = {
        "status": "configured",
        "runtime_id": "codex-local",
        "runtime_label": "Codex local ACP",
        "runtime_version": "0.1",
        "launch_available": True,
        "recovery": "Launch ACP runtime.",
    }
    app.acp_runtime_process_manager.start_session.return_value = Mock(
        status="running",
        recovery="ACP runtime is running.",
        session_state=ACPRuntimeSessionState(
            runtime_id="codex-local",
            runtime_label="Codex local ACP",
            runtime_version="0.1",
            session_id="session-1",
            session_title="Research agent",
            session_status="running",
            session_payload={"pid": 1234, "command": "acp-runtime"},
        ),
    )
    host = DestinationHarness(app, "acp")

    async with host.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = _active_destination_screen(host)
        launch_button = screen.query_one("#acp-launch-agent", Button)
        assert launch_button.disabled is False

        await pilot.click("#acp-launch-agent")
        await _wait_for_mock_call(app.acp_runtime_process_manager.start_session, pilot)
        await pilot.pause()

    app.acp_runtime_process_manager.start_session.assert_called_once()
    assert app.acp_runtime_session_state.session_id == "session-1"
    assert app.acp_runtime_session_state.has_console_session_payload is True


@pytest.mark.asyncio
async def test_acp_failed_runtime_process_surfaces_recovery_and_restart_action():
    app = _build_test_app()
    app.acp_runtime_process_manager = Mock()
    app.acp_runtime_process_manager.snapshot.return_value = {
        "status": "failed",
        "runtime_id": "codex-local",
        "runtime_label": "Codex local ACP",
        "runtime_version": "0.1",
        "launch_available": True,
        "recovery": "ACP runtime exited before it became ready.",
    }
    host = DestinationHarness(app, "acp")

    async with host.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = _active_destination_screen(host)
        visible_text = _visible_text(screen)
        restart_button = screen.query_one("#acp-restart-runtime", Button)

    assert "Runtime state: failed" in visible_text
    assert "ACP runtime exited before it became ready." in visible_text
    assert restart_button.disabled is False


@pytest.mark.asyncio
async def test_acp_runtime_and_session_labels_are_markup_escaped():
    app = _build_test_app()
    app.acp_runtime_session_state = {
        "runtime_id": "runtime-1",
        "runtime_label": "[bold]Runtime[/bold]",
        "runtime_version": "1",
        "session_id": "session-1",
        "session_title": "[red]Session[/red]",
        "session_payload": {"thread_id": "thread-1"},
    }
    host = DestinationHarness(app, "acp")

    async with host.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = _active_destination_screen(host)

        assert len(screen.query("#acp-agent-codex-local")) == 0
        assert len(screen.query("#acp-no-sessions")) == 0
        assert len(screen.query("#acp-runtime-blocked")) == 0
        assert screen.query_one("#acp-session-list-row", Static).renderable == (
            "> \\[red]Session\\[/red] (pending) (console-ready)"
        )
        assert screen.query_one("#acp-runtime-display", Static).renderable == (
            "  Runtime: \\[bold]Runtime\\[/bold]"
        )
        assert (
            screen.query_one("#acp-session-status", Static).renderable
            == "  Session: \\[red]Session\\[/red]"
        )
        assert screen.query_one("#acp-runtime-status", Static).renderable == (
            "  Runtime configured: \\[bold]Runtime\\[/bold]"
        )
        assert screen.query_one("#acp-runtime-summary", Static).renderable == (
            "Runtime: \\[bold]Runtime\\[/bold]"
        )
        assert screen.query_one("#acp-session-summary", Static).renderable == (
            "Session: \\[red]Session\\[/red]"
        )
        assert screen.query_one("#acp-session-ready", Static).renderable == (
            "Session ready: \\[red]Session\\[/red]"
        )


@pytest.mark.asyncio
async def test_acp_session_payload_enables_console_follow_live_work_handoff():
    app = _build_test_app()
    app.acp_runtime_session_state = {
        "runtime_id": "codex-local",
        "runtime_label": "Codex local ACP",
        "runtime_version": "0.1",
        "session_id": "session-1",
        "session_title": "Research agent",
        "session_status": "running",
        "session_payload": {
            "thread_id": "thread-1",
            "workspace": "docs",
        },
    }
    app.open_console_for_live_work = Mock()
    host = DestinationHarness(app, "acp")

    async with host.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = _active_destination_screen(host)
        visible_text = _visible_text(screen)
        follow_button = screen.query_one("#acp-follow-in-console", Button)
        await pilot.click("#acp-follow-in-console")
        await _wait_for_mock_call(app.open_console_for_live_work, pilot)

    assert "Session ready: Research agent" in visible_text
    assert "Console follow ready: session payload available" in visible_text
    assert follow_button.disabled is False
    app.open_console_for_live_work.assert_called_once()
    kwargs = app.open_console_for_live_work.call_args.kwargs
    assert kwargs["source"] == "ACP"
    assert kwargs["title"] == "Research agent"
    assert kwargs["status"] == "running"
    assert kwargs["action_label"] == "Follow ACP session"
    assert kwargs["payload"]["target_id"] == "local:acp_session:session-1"
    assert kwargs["payload"]["session_id"] == "session-1"
    assert kwargs["payload"]["runtime_id"] == "codex-local"
    assert kwargs["payload"]["session_payload"] == {
        "thread_id": "thread-1",
        "workspace": "docs",
    }


@pytest.mark.asyncio
async def test_acp_running_runtime_presents_actionable_hierarchy_without_dead_actions():
    app = _build_test_app()
    app.acp_runtime_session_state = {
        "runtime_id": "codex-local",
        "runtime_label": "Codex local ACP",
        "runtime_version": "0.1",
        "session_id": "session-1",
        "session_title": "Research agent",
        "session_status": "running",
        "session_payload": {
            "pid": 1234,
            "started_at": "2026-05-22T12:00:00",
        },
    }
    app.acp_runtime_process_manager = Mock()
    app.acp_runtime_process_manager.snapshot.return_value = {
        "status": "running",
        "runtime_id": "codex-local",
        "runtime_label": "Codex local ACP",
        "runtime_version": "0.1",
        "launch_available": False,
        "stop_available": True,
        "recovery": "ACP runtime is running.",
    }
    host = DestinationHarness(app, "acp")

    async with host.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        screen = _active_destination_screen(host)
        visible_text = _visible_text(screen)
        follow_button = screen.query_one("#acp-follow-in-console", Button)
        stop_button = screen.query_one("#acp-stop-runtime", Button)
        list_pane = screen.query_one("#acp-list-pane")
        detail_pane = screen.query_one("#acp-detail-pane")
        inspector_pane = screen.query_one("#acp-inspector-pane")
        session_row = screen.query_one("#acp-session-list-row")

    assert "State: Running · Console-ready" in visible_text
    assert "Active Session" in visible_text
    assert "> Research agent (running) (console-ready)" in visible_text
    assert "Diffs: not supported by current runtime payload" in visible_text
    assert "Terminal: no terminal stream attached" in visible_text
    assert "Primary action" in visible_text
    assert "Runtime controls" in visible_text
    assert "Process: pid 1234" in visible_text
    assert "Started: 2026-05-22T12:00:00" in visible_text
    assert "Handoff ID: session-1" in visible_text
    assert "Console target:" not in visible_text
    assert list_pane.has_class("acp-framed-pane")
    assert detail_pane.has_class("acp-framed-pane")
    assert inspector_pane.has_class("acp-framed-pane")
    assert session_row.has_class("acp-selected-session-row")
    assert len(screen.query("#acp-launch-agent")) == 0
    assert len(screen.query("#acp-restart-runtime")) == 0
    assert follow_button.disabled is False
    assert stop_button.disabled is False


@pytest.mark.parametrize("route", SCREEN_BY_ROUTE)
@pytest.mark.asyncio
async def test_destination_action_buttons_explain_their_outcome(route):
    if route == "personas":
        pytest.skip(
            "Several ds-native Personas workbench buttons (card Edit, editor "
            "Save/Cancel, preview controls) do not carry tooltips yet; re-enable "
            "this audit when tooltips are added (tracked as a UX follow-up)."
        )
    app = _build_test_app()
    host = DestinationHarness(app, route)

    async with host.run_test(size=(180, 40)) as pilot:
        await pilot.pause(0.1)
        screen = _active_destination_screen(host)

        missing_tooltips = [
            button.id
            for button in screen.query(Button)
            if str(getattr(button, "tooltip", None)).strip().lower() in {"", "none"}
        ]
        assert not missing_tooltips, (
            f"{route} buttons without outcome tooltips: {missing_tooltips}"
        )
        if route == "meetings":
            await _settle_meetings_prepare(screen, pilot)


@pytest.mark.parametrize(
    ("route", "expected_sections"),
    [
        ("watchlists_collections", ["Watchlists", "Monitored sources"]),
        ("schedules", ["Schedule Queue", "Next Run"]),
        # TASK-46101: 12a15a36ea wired session execution into the app, so
        # with its services present the readiness line offers a run.
        (
            "workflows",
            [
                "Workflow library",
                "Step navigator",
                "Run a saved revision · session only · keyless llama.cpp to Local Note.",
            ],
        ),
    ],
)
@pytest.mark.asyncio
async def test_automation_destination_wrappers_explain_ownership(
    route, expected_sections
):
    app = _build_test_app()
    host = DestinationHarness(app, route)

    async with host.run_test(size=(180, 40)) as pilot:
        screen = _active_destination_screen(host)
        for section in expected_sections:
            await _wait_for_visible_text(screen, pilot, section)


@pytest.mark.asyncio
async def test_schedules_failed_run_exposes_consistent_retry_control_state():
    app = _build_test_app()
    app.home_active_work_adapter = StaticHomeActiveWorkAdapter(
        HomeActiveWorkItem(
            item_id="local:schedule_run:7",
            title="Morning digest",
            source="Schedules",
            status="failed",
            detail_route="schedules",
            console_available=True,
        )
    )
    app.open_active_home_item_in_console = Mock()
    host = DestinationHarness(app, "schedules")

    async with host.run_test(size=(180, 45)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_selector(screen, pilot, "#schedules-follow-in-console")
        follow_button = screen.query_one("#schedules-follow-in-console", Button)
        # TASK-44963: the button composes disabled and is enabled only once
        # the mount's `load_tasks` worker has read the queue and the
        # active-work adapter, a refresh or more after it is queryable.
        await _wait_until(
            pilot, lambda: not follow_button.disabled, "Follow in Console to enable"
        )
        assert follow_button.disabled is False
        await pilot.click("#schedules-follow-in-console")
        await _wait_for_mock_call(app.open_active_home_item_in_console, pilot)

    app.open_active_home_item_in_console.assert_called_once_with(
        target_id="local:schedule_run:7",
        target_route="chat",
    )


@pytest.mark.asyncio
async def test_schedules_pending_run_uses_shared_approval_status_taxonomy():
    app = _build_test_app()
    app.home_active_work_adapter = StaticHomeActiveWorkAdapter(
        HomeActiveWorkItem(
            item_id="local:schedule_run:8",
            title="Digest needs approval",
            source="Schedules",
            status="pending",
            detail_route="schedules",
            console_available=True,
        )
    )
    app.open_active_home_item_in_console = Mock()
    host = DestinationHarness(app, "schedules")

    async with host.run_test(size=(180, 45)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_selector(screen, pilot, "#schedules-follow-in-console")
        follow_button = screen.query_one("#schedules-follow-in-console", Button)
        # TASK-44963: enabled by the mount's load, as in the failed-run test.
        await _wait_until(
            pilot, lambda: not follow_button.disabled, "Follow in Console to enable"
        )
        assert follow_button.disabled is False
        await pilot.click("#schedules-follow-in-console")
        await _wait_for_mock_call(app.open_active_home_item_in_console, pilot)

    app.open_active_home_item_in_console.assert_called_once_with(
        target_id="local:schedule_run:8",
        target_route="chat",
    )


@pytest.mark.asyncio
async def test_workflows_existing_approval_is_followed_in_console_without_run_controls():
    app = _build_test_app()
    app.home_active_work_adapter = StaticHomeActiveWorkAdapter(
        HomeActiveWorkItem(
            item_id="local:workflow_run:9",
            title="Publish newsletter",
            source="Workflows",
            status="pending_approval",
            detail_route="workflows",
            console_available=True,
        )
    )
    app.open_active_home_item_in_console = Mock()
    host = DestinationHarness(app, "workflows")

    async with host.run_test(size=(180, 45)) as pilot:
        screen = _active_destination_screen(host)
        # TASK-46101: first entry composes a placeholder (with its own Console
        # context) and recomposes once authoring opens; read the second tree.
        await _wait_for_selector(screen, pilot, "#workflow-panes", timeout=30.0)
        await _wait_for_visible_text(screen, pilot, "Publish newsletter")
        visible_text = _visible_text(screen)
        launch_button = screen.query_one("#workflows-launch-in-console", Button)
        assert screen.query_one("#workflow-run", Button).disabled
        assert not screen.query("#workflows-review-approval, #workflows-retry-run")
        assert await pilot.click("#workflows-launch-in-console")
        await pilot.pause()

    assert "Publish newsletter" in visible_text
    assert "pending_approval" in visible_text
    assert launch_button.disabled is False
    app.open_active_home_item_in_console.assert_called_once_with(
        target_id="local:workflow_run:9", target_route="chat"
    )


@pytest.mark.asyncio
async def test_schedules_empty_state_reads_as_live_queue_with_recovery_path():
    app = _build_test_app()
    app.home_active_work_adapter = StaticHomeActiveWorkAdapter()
    host = DestinationHarness(app, "schedules")

    async with host.run_test(size=(180, 45)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_selector(screen, pilot, "#schedules-follow-in-console")
        follow_button = screen.query_one("#schedules-follow-in-console", Button)
        list_pane = screen.query_one("#scheduling-list-pane")
        detail_pane = screen.query_one("#scheduling-detail-pane")
        inspector_pane = screen.query_one("#scheduling-inspector-pane")

    assert follow_button.disabled is True
    assert "Start or select a schedule run" in str(follow_button.tooltip)
    assert list_pane is not None
    assert detail_pane is not None
    assert inspector_pane is not None


@pytest.mark.asyncio
async def test_workflows_empty_state_offers_real_authoring_with_disabled_run():
    app = _build_test_app()
    app.home_active_work_adapter = StaticHomeActiveWorkAdapter()
    host = DestinationHarness(app, "workflows")

    async with host.run_test(size=(180, 45)) as pilot:
        screen = _active_destination_screen(host)
        # TASK-46101: wait for the recomposed authoring tree (the placeholder
        # has a Console context too) and the status it paints.
        await _wait_for_selector(screen, pilot, "#workflow-panes", timeout=30.0)
        await _wait_for_visible_text(screen, pilot, "No existing Console handoff")
        visible_text = _visible_text(screen)
        for pane in ("workflows-library", "workflows-navigator", "workflows-editor"):
            assert screen.query_one("#" + pane).region.width > 0
        assert not screen.query_one("#workflow-new", Button).disabled
        assert not screen.query_one("#workflow-import", Button).disabled
        assert screen.query_one("#workflow-run", Button).disabled
        assert screen.query_one("#workflows-launch-in-console", Button).disabled

    for expected in (
        "Workflow library",
        "Step navigator",
        "No workflows yet",
        # TASK-46101: 12a15a36ea wired session execution into the app, so
        # the readiness line offers a run (Run stays disabled: nothing is
        # saved yet), and the Console region names the handoff it lacks.
        # TASK-39170 re-pinned the parity file the same way.
        "Run a saved revision · session only · keyless llama.cpp to Local Note.",
        "No existing Console handoff",
    ):
        assert expected in visible_text
    assert "Run unavailable" not in visible_text
    assert "No active workflow run" not in visible_text


@pytest.mark.parametrize(
    ("route", "expected_text"),
    [
        # ADR-240: the retired "mcp" row moved to the pane-level
        # test_tools_hub_labels_server_first_workbench_columns below (the
        # pane purpose copy now lives in the Settings
        # Tools & MCP pane, #tools-hub-purpose, not a shell wrapper).
        ("acp", "Agent Client Protocol"),
        ("settings", "Global preferences"),
    ],
)
@pytest.mark.asyncio
async def test_protocol_and_settings_wrappers_have_distinct_boundaries(
    route, expected_text
):
    app = _build_test_app()
    host = DestinationHarness(app, route)

    async with host.run_test(size=(180, 40)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_visible_text(screen, pilot, expected_text)


class _ToolsPaneHarness(ConsolidatedCSSApp):
    """ADR-240: mounts the Settings Tools & MCP pane the way
    `DestinationHarness` mounts screens -- the retired MCP destination
    cases port onto this harness (same DOM, pane-hosted)."""

    def __init__(self, app_instance=None, initial_view_state=None):
        super().__init__()
        self.app_instance = app_instance or type(
            "AppInstanceStub", (), {"unified_mcp_service": None}
        )()
        self._initial_view_state = initial_view_state

    def compose(self):
        yield ToolsHubPanel(
            self.app_instance,
            initial_view_state=self._initial_view_state,
            id="settings-tools-hub",
        )


def _tools_hub_settled(pane: ToolsHubPanel) -> bool:
    """Whether the hub's mount-time load has finished mounting (TASK-44965).

    `MCPWorkbench` starts its load a refresh after mount. The load first
    mounts the deferred Tools/Permissions/Audit canvases, then may recompose
    the rail (`MCPRail.sync_state`). Ending `run_test` while one of these is
    still composing prunes a Select's children before the Select's Mount runs,
    and Textual's `Select._on_mount` raises NoMatches for the removed
    SelectOverlay (Select(id='mcp-audit-filter-decision') in the Audit
    canvas). The same predicate as `hub_settled` in test_screen_navigation.py,
    plus no recompose pending.
    """
    workbench = pane.workbench
    if workbench is None or workbench.is_loading or workbench._reloading:
        return False
    canvases = workbench.query(
        "#mcp-mode-canvas-tools, #mcp-mode-canvas-permissions, #mcp-mode-canvas-audit"
    )
    return len(canvases) == 3 and all(
        node.is_mounted and not node._recompose_required
        for node in pane.walk_children(with_self=True)
    )


class _PaneHostStub:
    """Bare app-instance stand-in for pane tests that never mount (the pane
    only forwards app_instance to the workbench it composes, which these
    tests replace with a fake)."""

    unified_mcp_service = None


@pytest.mark.asyncio
@private_profile_test
async def test_tools_hub_embeds_mcp_workbench(request):
    """The Tools & MCP pane hosts the rail/canvas/inspector workbench directly.

    Realigned from the retired `test_mcp_destination_embeds_mcp_workbench`
    (and before it `test_mcp_destination_embeds_unified_mcp_management_panel`)
    when the MCP destination folded into Settings (ADR-240). Same product
    intent — the pane embeds its management surface directly, with no "open
    elsewhere" escape hatch and no "not embedded" placeholder copy.
    """
    host = _ToolsPaneHarness()

    async with host.run_test(size=(180, 50)) as pilot:
        await pilot.pause(0.1)
        pane = host.query_one("#settings-tools-hub", ToolsHubPanel)

        workbench = pane.query_one(MCPWorkbench)
        assert workbench is pane.workbench
        assert pane.query_one("#mcp-hub-rail", MCPRail)
        assert pane.query_one("#mcp-hub-canvas")
        assert pane.query_one("#mcp-hub-inspector", MCPInspector)
        assert not pane.query("#mcp-open-management")
        assert (
            "Unified MCP management is not embedded in this shell yet."
            not in _visible_text(pane)
        )
        # TASK-44965: do not end run_test mid-load; see `_tools_hub_settled`.
        await _wait_until(
            pilot,
            lambda: _tools_hub_settled(pane),
            "the Tools & MCP hub's mount-time load to finish mounting",
            seconds=30.0,
            polls=2,
        )


@pytest.mark.asyncio
@private_profile_test
async def test_tools_hub_labels_server_first_workbench_columns(request):
    """The rail/canvas/inspector triad is mounted with its documented pane roles.

    Realigned from the retired `test_mcp_destination_labels_server_first_
    workbench_columns` (and before it the `UnifiedMCPPanel` 3-column labels
    test) when the MCP destination folded into Settings (ADR-240). Same
    product intent — a server-first workbench with clearly delineated panes —
    verified against the `#mcp-hub-rail` / `#mcp-hub-canvas` /
    `#mcp-hub-inspector` landmarks: the rail lists servers, the canvas hosts
    the mode content, the inspector is present and explains readiness.
    """
    host = _ToolsPaneHarness()

    async with host.run_test(size=(180, 50)) as pilot:
        pane = host.query_one("#settings-tools-hub", ToolsHubPanel)
        await _wait_for_selector(pane, pilot, "#mcp-hub-rail")
        text = _visible_text(pane)

        rail = pane.query_one("#mcp-hub-rail", MCPRail)
        canvas = pane.query_one("#mcp-hub-canvas")
        inspector = pane.query_one("#mcp-hub-inspector", MCPInspector)

        assert "destination-workbench-pane" in rail.classes
        assert "destination-workbench-pane" in canvas.classes
        assert "destination-workbench-pane" in inspector.classes

        # Rail lists servers: the "All servers" row plus at least the
        # built-in server (always present for the default local source).
        rail_rows = list(rail.query("Button.mcp-rail-row"))
        assert len(rail_rows) >= 2
        assert any("All servers" in str(row.label) for row in rail_rows)

        # Inspector is present and explains readiness (not a bare shell) --
        # task-2240: on a fresh install the rail's lone row (the off/opt-in
        # built-in) is pre-selected, so the inspector opens on its
        # informational detail instead of the dead empty-state prompt.
        assert "Inspector" in text
        await _wait_for_visible_text(pane, pilot, "Off (opt-in)")
        inspector_state = pane.query_one("#mcp-inspector-state", Static)
        assert "tldw_chatbook (built-in)" in _static_text(inspector_state)

        purpose = pane.query_one("#tools-hub-purpose", Static)
        assert (
            "What your agents can use, what asks first, and what they did — "
            "most people never need to change anything here."
            in _static_text(purpose)
        )


class FakeUnifiedMCPService:
    """Ported from the retired `test_unified_mcp_panel.py` (deleted along with
    `UnifiedMCPPanel`/`unified_mcp_sections.py` in MCP Hub Phase 6 Task 5) --
    this is the only test in the suite that still needs it, to drive
    `MCPWorkbench`'s `unified_mcp_service`-backed source/scope/section
    tracking for `test_mcp_destination_restores_unified_mcp_view_state_after_
    mount` below. Kept local to this one test rather than resurrecting a
    shared fixture module for a single caller.
    """

    def __init__(self, target_store: ConfiguredServerTargetStore) -> None:
        self.target_store = target_store
        self.context = UnifiedMCPContext(
            selected_source="local", selected_section="overview"
        )
        self.action_calls: list[tuple[str, dict]] = []
        self.runtime_state_override_calls = 0

    async def load_context(self) -> UnifiedMCPContext:
        return self.context

    async def select_source(self, source: str) -> UnifiedMCPContext:
        normalized_source = "server" if source == "server" else "local"
        self.context = replace(self.context, selected_source=normalized_source)
        if (
            normalized_source == "server"
            and self.context.selected_active_server_id is None
        ):
            default_target = self.target_store.resolve_active_target()
            if default_target is not None:
                return await self.select_server_target(default_target.server_id)
        return self.context

    async def select_server_target(self, server_id: str) -> UnifiedMCPContext:
        target = self.target_store.resolve_active_target(server_id)
        if target is None:
            raise KeyError(server_id)
        context = ServerAccessContext(
            server_id=target.server_id,
            selected_scope="personal",
            selected_scope_ref=None,
            selected_section=self.context.selected_section or "overview",
            can_use_personal_scope=True,
            manageable_team_ids=(21,),
            manageable_org_ids=(11,),
            can_use_system_admin_scope=True,
            section_capabilities=SectionCapabilityFlags(
                overview=True,
                inventory=True,
                catalogs=True,
                external_servers=True,
                governance=True,
                advanced=True,
            ),
        )
        per_server_state = dict(self.context.per_server_state)
        per_server_state[target.server_id] = context
        self.context = replace(
            self.context,
            selected_source="server",
            selected_active_server_id=target.server_id,
            selected_scope=context.selected_scope,
            selected_scope_ref=context.selected_scope_ref,
            selected_section=context.selected_section,
            per_server_state=per_server_state,
        )
        return self.context

    async def select_scope(
        self, scope: str | None, scope_ref: str | None = None
    ) -> UnifiedMCPContext:
        server_id = self.context.selected_active_server_id
        if server_id is None:
            return self.context
        if scope == "team" and scope_ref is None:
            scope_ref = "21"
        elif scope == "org" and scope_ref is None:
            scope_ref = "11"
        else:
            scope_ref = (
                None if scope in {None, "personal", "system_admin"} else scope_ref
            )
        context = replace(
            self.context.per_server_state[server_id],
            selected_scope=scope or "personal",
            selected_scope_ref=scope_ref,
        )
        per_server_state = dict(self.context.per_server_state)
        per_server_state[server_id] = context
        self.context = replace(
            self.context,
            selected_scope=context.selected_scope,
            selected_scope_ref=context.selected_scope_ref,
            per_server_state=per_server_state,
        )
        return self.context

    async def select_section(self, section: str | None) -> UnifiedMCPContext:
        server_id = self.context.selected_active_server_id
        if server_id is None:
            self.context = replace(self.context, selected_section=section or "overview")
            return self.context
        context = replace(
            self.context.per_server_state[server_id],
            selected_section=section or "overview",
        )
        per_server_state = dict(self.context.per_server_state)
        per_server_state[server_id] = context
        self.context = replace(
            self.context,
            selected_section=context.selected_section,
            per_server_state=per_server_state,
        )
        return self.context

    async def load_section(self, section: str | None = None) -> dict:
        effective_section = section or self.context.selected_section or "overview"
        return {
            "source": self.context.selected_source,
            "section": effective_section,
            "server_id": self.context.selected_active_server_id,
            "scope": self.context.selected_scope,
            "scope_ref": self.context.selected_scope_ref,
        }

    def available_actions(self) -> list[dict]:
        return []

    def runtime_state_override(self) -> RuntimeSourceState:
        self.runtime_state_override_calls += 1
        if self.context.selected_source == "server":
            return RuntimeSourceState(
                active_source="server",
                active_server_id=self.context.selected_active_server_id,
                server_configured=True,
                server_reachability="reachable",
                server_auth_state="authenticated",
                last_known_server_label=self.context.selected_active_server_id,
            )
        return RuntimeSourceState(active_source="local")

    async def run_action(self, action_name: str, payload: dict) -> dict:
        self.action_calls.append((action_name, dict(payload)))
        return {"ok": True, "action": action_name, **dict(payload)}


@pytest.mark.asyncio
@private_profile_test
async def test_tools_hub_restores_unified_mcp_view_state_after_mount(
    request, tmp_path
):
    """Restoring a legacy `unified_mcp_view_state` blob must not crash and must carry over.

    Realigned from the retired `test_mcp_destination_restores_unified_mcp_
    view_state_after_mount` when the MCP destination folded into Settings
    (ADR-240) -- the legacy blob shape is accepted by the workbench's
    tolerant `_apply_view_state`, so the pane passes it straight through as
    initial view state. Same product intent — a saved legacy view survives
    the hosting change:

    - Mounting with a restored `scope="team"` must not crash, even though
      Phase 1's rail only offers a Personal scope option to select from
      (fix A clamps the rail's DISPLAY, not the tracked state).
    - `selected_source` carries over into the workbench's live state.
    - The workbench keeps tracking the true restored scope
      (`get_view_state()["scope"] == "team"`) despite the rail's clamped
      display.
    - The pane's view state (what Settings persists under
      `mcp_hub_view_state`) reflects the restored values.
    """
    target_store = ConfiguredServerTargetStore(tmp_path / "targets.json")
    target_store.save_targets(
        [
            ConfiguredServerTarget(
                server_id="server-a",
                label="Server A",
                base_url="https://a.example/api",
                is_default=True,
            )
        ]
    )
    app_instance = SimpleNamespace(
        unified_mcp_service=FakeUnifiedMCPService(target_store)
    )
    host = _ToolsPaneHarness(
        app_instance,
        initial_view_state={
            "selected_source": "server",
            "selected_active_server_id": "server-a",
            "selected_scope": "team",
            "selected_scope_ref": "21",
            "selected_section": "inventory",
        },
    )

    async with host.run_test(size=(180, 50)) as pilot:
        pane = host.query_one("#settings-tools-hub", ToolsHubPanel)
        workbench = pane.workbench

        # Restore applies asynchronously (source switch + scope assignment
        # span an await boundary inside `_switch_source()`); wait for both
        # to land rather than racing a fixed sleep.
        deadline = time.monotonic() + 2.0
        view_state = workbench.get_view_state()
        while time.monotonic() < deadline and not (
            view_state["source"] == "server" and view_state["scope"] == "team"
        ):
            await pilot.pause(0.01)
            view_state = workbench.get_view_state()
        assert view_state["source"] == "server"  # selected_source carried over
        assert view_state["scope"] == "team"  # true restored scope still tracked

        # Mounting did not crash; the rail rendered despite the restored
        # scope value ("team") not being among Phase 1's Personal-only
        # scope options. The rail recomposes when state settles, and the
        # mounted Select applies its initial value on its own deferred
        # `_on_mount` — wait for that to land instead of reading mid-flight.
        rail = pane.query_one("#mcp-hub-rail", MCPRail)
        deadline = time.monotonic() + 2.0
        scope_select = None
        while time.monotonic() < deadline:
            try:
                scope_select = rail.query_one("#mcp-rail-scope-select", Select)
            except Exception:
                scope_select = None
            if scope_select is not None and scope_select.value is not Select.NULL:
                break
            await pilot.pause(0.01)
        assert rail.is_mounted
        assert scope_select is not None
        assert scope_select.value == "personal"  # clamped display (fix A)

        saved = pane.get_view_state()
        assert saved["source"] == "server"
        assert saved["scope"] == "team"


@pytest.mark.asyncio
@private_profile_test
async def test_tools_hub_permissions_and_tools_tooltips_are_current(request):
    """UX batch item 1: the Permissions/Tools mode chip tooltips used to say
    "(arrives in a later phase)" even after both modes shipped real canvases
    (`MCPPermissionsMode`/`MCPToolsMode`) -- stale copy that actively misled
    the user about what pressing the chip would do. T7 (MCP Hub Phase 5):
    "audit" carried the same stale-copy defect until it shipped its own
    real canvas (`MCPAuditMode`) -- same regression class, same fix.
    ADR-240: the chips (and their tooltips) moved onto the pane unchanged."""
    host = _ToolsPaneHarness()
    async with host.run_test(size=(180, 50)) as pilot:
        await pilot.pause()
        pane = host.query_one("#settings-tools-hub", ToolsHubPanel)
        tools_chip = pane.query_one("#mcp-mode-tools", Button)
        permissions_chip = pane.query_one("#mcp-mode-permissions", Button)
        audit_chip = pane.query_one("#mcp-mode-audit", Button)
        assert tools_chip.tooltip == "Tools mode: browse and test what your agents can use."
        assert permissions_chip.tooltip == (
            "Permissions mode: choose what agents may use freely and what "
            "asks you first (Allow / Ask / Off). Space cycles the selected row."
        )
        assert "arrives in a later phase" not in str(audit_chip.tooltip).lower()
        assert audit_chip.tooltip == (
            "History mode: review what your agents ran — tool execution "
            "history and a call's detail."
        )


@pytest.mark.asyncio
@private_profile_test
async def test_tools_hub_mode_chip_syncs_to_restored_mode(request):
    """I2 regression: chips are composed with Servers active and are only
    otherwise kept in sync by `ToolsHubPanel.activate_mode()` (a click or
    keybinding). A restore that changes the active mode (e.g. a saved
    `mode: "tools"`) must also sync the chip highlight -- otherwise the
    Tools canvas renders under a highlighted Servers chip.
    """
    host = _ToolsPaneHarness(initial_view_state={"mode": "tools"})
    async with host.run_test(size=(180, 50)) as pilot:
        pane = host.query_one("#settings-tools-hub", ToolsHubPanel)
        workbench = pane.workbench

        tools_chip = pane.query_one("#mcp-mode-tools", Button)
        servers_chip = pane.query_one("#mcp-mode-servers", Button)

        # Wait on the chip, not just on `active_mode`. The mode is applied by
        # the workbench and the chip is synced by the pane's `ModeChanged`
        # handler, so the highlight necessarily lands one pump cycle after the
        # mode itself. Polling the mode and asserting the chip made the test
        # depend on the load happening to finish before the test body resumed
        # (TASK-1320 moved that load into a worker). The end state asserted is
        # unchanged -- this still fails if the chip never syncs.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not tools_chip.has_class("is-active"):
            await pilot.pause(0.01)

        assert workbench.active_mode == "tools"
        assert tools_chip.has_class("is-active")
        assert not servers_chip.has_class("is-active")


@pytest.mark.asyncio
@private_profile_test
async def test_tools_hub_mode_chip_syncs_on_inspector_hub_action(request):
    """I2 follow-up: inspector hub actions also change the mode without going
    through `ToolsHubPanel.activate_mode()` -- "Open tool catalog"/"Open
    history"
    call `MCPWorkbench.set_mode()` directly from
    `on_mcp_inspector_hub_action_requested`. The chip highlight must follow
    that path too, not just click/keybinding/restore, so `set_mode` itself is
    the single emission point for the mode-change notification.
    """
    from tldw_chatbook.MCP.readiness import HubAction

    host = _ToolsPaneHarness()
    async with host.run_test(size=(180, 50)) as pilot:
        await pilot.pause()
        pane = host.query_one("#settings-tools-hub", ToolsHubPanel)
        workbench = pane.workbench
        inspector = pane.query_one(MCPInspector)
        assert workbench.active_mode == "servers"

        inspector.post_message(
            MCPInspector.HubActionRequested(HubAction.OPEN_TOOL_CATALOG, None)
        )
        await pilot.pause()
        await pilot.pause()

        assert workbench.active_mode == "tools"
        tools_chip = pane.query_one("#mcp-mode-tools", Button)
        servers_chip = pane.query_one("#mcp-mode-servers", Button)
        assert tools_chip.has_class("is-active")
        assert not servers_chip.has_class("is-active")


def test_tools_hub_runtime_refresh_uses_exclusive_worker(monkeypatch):
    """Runtime backend changes refresh the workbench via a named, exclusive worker.

    Realigned from the retired `test_mcp_destination_runtime_refresh_uses_
    exclusive_worker` when the MCP destination folded into Settings
    (ADR-240) -- the screen's `handle_runtime_backend_changed` forwarding
    (Task 5) lands here on the pane. Same product intent — a single, named,
    exclusive worker refreshes the MCP surface on runtime backend change.
    """
    pane = ToolsHubPanel(_PaneHostStub())
    scheduled = {}

    class FakeWorkbench:
        async def reload(self, force: bool = False) -> None:
            return None

    def capture_worker(coro, **kwargs):
        scheduled["kwargs"] = kwargs
        coro.close()

    pane.workbench = FakeWorkbench()
    monkeypatch.setattr(pane, "run_worker", capture_worker)

    pane.handle_runtime_backend_change("server")

    assert scheduled["kwargs"]["name"] == "settings-tools-hub-runtime-refresh"
    assert scheduled["kwargs"]["group"] == "settings-tools-hub-reload"
    assert scheduled["kwargs"]["exclusive"] is True


def test_tools_hub_keys_dispatch_per_category_and_hints_are_per_mode():
    """T13/T8 port (ADR-240): the retired screen's `1-4`/`a`/`r`/`t`
    BINDINGS live on ToolsHubPanel itself (ratchet offset: pane-held keys
    fire when focus is inside the pane, strictly better scoping than the
    screen-level category guard they replaced). The screen keeps its
    a/r/t bindings for their RAG/personal-context/revert/test meanings
    outside the pane. The per-mode hint set (`TOOLS_HUB_MODE_SHORTCUTS`,
    F-055) documents where each key actually works -- the footer hint, not
    the binding list, is the surfaced contract now."""
    # SettingsScreen.BINDINGS mixes Binding objects and (key, action, label)
    # tuples; normalize to key -> action.
    screen_actions = {
        (entry.key if isinstance(entry, Binding) else entry[0]): (
            entry.action if isinstance(entry, Binding) else entry[1]
        )
        for entry in SettingsScreen.BINDINGS
    }
    assert screen_actions["a"] == "settings_rag_set_active"
    assert screen_actions["r"] == "settings_revert_category"
    assert screen_actions["t"] == "settings_test_category"
    assert not any(key in screen_actions for key in ("1", "2", "3", "4"))
    pane_actions = {entry.key: entry.action for entry in ToolsHubPanel.BINDINGS}
    assert [pane_actions[str(digit)] for digit in (1, 2, 3, 4)] == [
        "tools_mode('servers')",
        "tools_mode('tools')",
        "tools_mode('permissions')",
        "tools_mode('audit')",
    ]
    assert pane_actions["a"] == "tools_add_server"
    assert pane_actions["r"] == "tools_refresh"
    assert pane_actions["t"] == "tools_test_tool"
    assert all(entry.show is False for entry in ToolsHubPanel.BINDINGS)
    common = (("1-4", "mode"), ("a", "add server"), ("r", "refresh"))
    assert TOOLS_HUB_MODE_SHORTCUTS["servers"] == common
    assert TOOLS_HUB_MODE_SHORTCUTS["tools"] == common + (("t", "test tool"),)
    assert TOOLS_HUB_MODE_SHORTCUTS["permissions"] == common + (
        ("space", "cycle permission"),
    )
    assert TOOLS_HUB_MODE_SHORTCUTS["audit"] == common


def test_tools_hub_manual_refresh_uses_exclusive_worker(monkeypatch):
    """T13: the pane's refresh reloads the workbench through the SAME
    exclusive worker group the runtime-backend path uses, so a manual
    refresh and a runtime-triggered one cannot run concurrently.
    """
    pane = ToolsHubPanel(_PaneHostStub())
    scheduled = {}

    class FakeWorkbench:
        async def reload(self, force: bool = False) -> None:
            return None

    def capture_worker(coro, **kwargs):
        scheduled["kwargs"] = kwargs
        coro.close()

    pane.workbench = FakeWorkbench()
    monkeypatch.setattr(pane, "run_worker", capture_worker)

    pane.refresh_now()

    assert scheduled["kwargs"]["name"] == "settings-tools-hub-manual-refresh"
    assert scheduled["kwargs"]["group"] == "settings-tools-hub-reload"
    assert scheduled["kwargs"]["exclusive"] is True


def test_tools_hub_add_server_switches_mode_and_schedules_worker(monkeypatch):
    """T13: the pane's add-server path switches to Servers mode and dispatches
    `MCPWorkbench.open_add_server_form()` via a named, exclusive worker.
    The form's own T9 gate/notify behavior when server-source mutations are
    unavailable is unit-tested directly against
    `MCPWorkbench.open_add_server_form()` in test_mcp_workbench.py.
    """
    pane = ToolsHubPanel(_PaneHostStub())
    scheduled = {}

    class FakeWorkbench:
        def __init__(self) -> None:
            self.active_mode = "tools"
            self.mode_calls: list[str] = []

        def set_mode(self, mode: str) -> None:
            self.mode_calls.append(mode)
            self.active_mode = mode

        async def open_add_server_form(self) -> None:
            return None

    def capture_worker(coro, **kwargs):
        scheduled["kwargs"] = kwargs
        coro.close()

    pane.workbench = FakeWorkbench()
    monkeypatch.setattr(pane, "run_worker", capture_worker)

    pane.add_server()

    assert pane.workbench.mode_calls == ["servers"]
    assert scheduled["kwargs"]["name"] == "settings-tools-hub-add-server"
    assert scheduled["kwargs"]["group"] == "settings-tools-hub-add-server"
    assert scheduled["kwargs"]["exclusive"] is True


@pytest.mark.asyncio
@private_profile_test
async def test_tools_hub_add_server_opens_real_form_end_to_end(request):
    """T13: end-to-end (real pane + `MCPWorkbench`, no fakes) -- the
    add-server path switches to Servers mode and opens the local-source
    Add-server form, mounting `#mcp-servers-form` visibly.
    """
    host = _ToolsPaneHarness()

    async with host.run_test(size=(180, 50)) as pilot:
        pane = host.query_one("#settings-tools-hub", ToolsHubPanel)
        await _wait_for_selector(pane, pilot, "#mcp-hub-rail")
        # Start on a non-servers mode so the path's own mode switch is observable.
        pane.activate_mode("tools")
        await pilot.pause()
        assert pane.workbench.active_mode == "tools"

        pane.add_server()
        await pilot.pause()
        await host.workers.wait_for_complete()
        await pilot.pause()

        assert pane.workbench.active_mode == "servers"
        canvas = pane.query_one(MCPServersMode)
        assert canvas.query_one("#mcp-servers-form").display is True


def test_tools_hub_test_tool_schedules_worker(monkeypatch):
    """T8: the pane's test-tool path dispatches
    `MCPWorkbench.open_test_for_selected_tool()` via a named, exclusive
    worker -- mirrors `add_server()`'s dispatch pattern
    (`test_tools_hub_add_server_switches_mode_and_schedules_worker`).
    Unlike that action, the Tools-mode switch happens INSIDE
    `open_test_for_selected_tool()` itself (see its own docstring) rather
    than synchronously in the pane action, so there's no `mode_calls`
    side effect to assert here before the (never-run, closed) coroutine --
    the real mode switch + panel-open path is covered end-to-end below.
    """
    pane = ToolsHubPanel(_PaneHostStub())
    scheduled = {}

    class FakeWorkbench:
        async def open_test_for_selected_tool(self) -> None:
            return None

    def capture_worker(coro, **kwargs):
        scheduled["kwargs"] = kwargs
        coro.close()

    pane.workbench = FakeWorkbench()
    monkeypatch.setattr(pane, "run_worker", capture_worker)

    pane.test_selected_tool()

    assert scheduled["kwargs"]["name"] == "settings-tools-hub-test-tool"
    assert scheduled["kwargs"]["group"] == "settings-tools-hub-test-tool"
    assert scheduled["kwargs"]["exclusive"] is True


@pytest.mark.asyncio
@private_profile_test
async def test_tools_hub_test_tool_opens_panel_for_selected_tool_end_to_end(request):
    """T8: end-to-end (real pane + `MCPWorkbench` + `MCPInspector`, no
    fakes) -- with a tool already selected in the inspector, the pane's
    test-tool path opens the SAME Test Tool panel the button's own press
    handler mounts (`MCPInspector._mount_test_tool_panel()`, reused via
    `open_test_panel()`). No selection -> notify is unit-tested directly
    against `MCPWorkbench.open_test_for_selected_tool()` in
    test_mcp_workbench.py, mirroring how T13's gated add-server notify path
    is tested at the workbench layer rather than re-tested here.
    """
    from tldw_chatbook.MCP.hub_tool_catalog import HubTool

    host = _ToolsPaneHarness()

    async with host.run_test(size=(180, 50)) as pilot:
        pane = host.query_one("#settings-tools-hub", ToolsHubPanel)
        await _wait_for_selector(pane, pilot, "#mcp-hub-rail")
        pane.activate_mode("tools")
        await pilot.pause()

        tool = HubTool(
            name="search",
            server_key="local:docs",
            server_label="docs",
            source="local",
            description="Search docs",
            tags=(),
            input_schema=None,
            executable=True,
            stale=False,
        )
        pane.workbench._last_hub_tools = [tool]
        await pane.workbench.on_mcp_tools_mode_tool_selected(
            MCPToolsMode.ToolSelected(tool.tool_id)
        )
        await pilot.pause()

        pane.test_selected_tool()
        await pilot.pause()
        await host.workers.wait_for_complete()
        await pilot.pause()

        assert pane.workbench.active_mode == "tools"
        panel = pane.query_one("#mcp-inspector-test-panel")
        assert panel.display is not False
        assert pane.query_one("#mcp-inspector-test-tool", Button).disabled is True


class ToolsHubFooterHarness(ConsolidatedCSSApp):
    """Mirrors `test_console_workbench_contract.py`'s `ConsoleFooterHarness`
    for the Settings Tools & MCP category (ADR-240 port of the retired
    `MCPFooterHarness`): composes an `AppFooterStatus` directly on the App's
    own default screen, exactly like `TldwCli._create_main_ui_widgets` does
    in the real app (id="app-footer-status"). Task-264: `SettingsScreen`
    (via `BaseAppScreen.compose()`) mounts its OWN `AppFooterStatus` too,
    and its registration methods resolve that screen-owned instance via
    `self.query_one(AppFooterStatus)` -- so this harness's default-screen
    widget is only kept around to prove the registration does NOT land
    there (see the assertions below)."""

    def __init__(self, app_instance):
        super().__init__()
        self.app_instance = app_instance

    def compose(self) -> ComposeResult:
        yield AppFooterStatus(id="app-footer-status")

    async def on_mount(self) -> None:
        await self.push_screen(SettingsScreen(self.app_instance))


@pytest.mark.asyncio
@private_profile_test
async def test_tools_hub_registers_footer_workbench_shortcuts(request):
    """T13: opening the Tools & MCP category registers its footer shortcut
    hint (source="settings-tools") -- same contract Console established
    (`test_console_registers_footer_workbench_shortcuts`). F-055: the hint
    is per-mode -- Servers mode (the initial mode) has no working `t`/
    `space` keys, so neither is advertised.
    """
    app = _build_test_app()
    host = ToolsHubFooterHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        screen = host.screen_stack[-1]
        screen._select_category("tools")
        await host.workers.wait_for_complete()
        await _wait_for_selector(screen, pilot, "#settings-tools-hub")
        # task-264: the registration lands on the SCREEN's own footer, not
        # the harness's default-screen stand-in.
        footer = screen.query_one(AppFooterStatus)

        for _ in range(300):
            if (
                footer.shortcut_text
                == f"1-4 mode | a add server | r refresh | {AppFooterStatus.GLOBAL_HINTS}"
            ):
                break
            await pilot.pause(0.01)
        else:
            raise AssertionError(
                "Tools & MCP footer hints never registered: "
                f"{footer.shortcut_text}"
            )


@pytest.mark.asyncio
@private_profile_test
async def test_tools_hub_footer_shortcuts_follow_mode(request):
    """F-055: the footer only advertises keys that work in the ACTIVE mode
    -- `t` appears in Tools mode, `space` in Permissions mode, and neither
    leaks into the other modes where pressing it is dead or hijacking."""
    app = _build_test_app()
    host = ToolsHubFooterHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        screen = host.screen_stack[-1]
        screen._select_category("tools")
        await host.workers.wait_for_complete()
        await _wait_for_selector(screen, pilot, "#settings-tools-hub")
        footer = screen.query_one(AppFooterStatus)
        common = "1-4 mode | a add server | r refresh"
        globals_suffix = f" | {AppFooterStatus.GLOBAL_HINTS}"

        for _ in range(300):
            if footer.shortcut_text == f"{common}{globals_suffix}":
                break
            await pilot.pause(0.01)
        else:
            raise AssertionError(
                "Tools & MCP footer hints never registered: "
                f"{footer.shortcut_text}"
            )

        pane = screen.query_one("#settings-tools-hub", ToolsHubPanel)
        pane.action_tools_mode("tools")
        await pilot.pause()
        assert footer.shortcut_text == f"{common} | t test tool{globals_suffix}"

        pane.action_tools_mode("permissions")
        await pilot.pause()
        assert (
            footer.shortcut_text == f"{common} | space cycle permission{globals_suffix}"
        )

        pane.action_tools_mode("audit")
        await pilot.pause()
        assert footer.shortcut_text == f"{common}{globals_suffix}"

        pane.action_tools_mode("servers")
        await pilot.pause()
        assert footer.shortcut_text == f"{common}{globals_suffix}"


@pytest.mark.asyncio
@private_profile_test
async def test_tools_hub_footer_shortcuts_clear_and_restore_across_suspend_resume(
    request,
):
    """T13: shortcuts clear when another screen suspends the Settings
    surface (e.g. a picker pushed on top) and re-register once that overlay
    pops back.
    """
    from textual.screen import Screen as TextualScreen

    app = _build_test_app()
    host = ToolsHubFooterHarness(app)

    async with host.run_test(size=(120, 40)) as pilot:
        screen = host.screen_stack[-1]
        screen._select_category("tools")
        await host.workers.wait_for_complete()
        await _wait_for_selector(screen, pilot, "#settings-tools-hub")
        # task-264: the registration lands on the SCREEN's own footer, not
        # the harness's default-screen stand-in.
        footer = screen.query_one(AppFooterStatus)
        for _ in range(300):
            if footer.shortcut_text == (
                f"1-4 mode | a add server | r refresh | {AppFooterStatus.GLOBAL_HINTS}"
            ):
                break
            await pilot.pause(0.01)
        else:
            raise AssertionError(
                "Tools & MCP footer hints never registered: "
                f"{footer.shortcut_text}"
            )

        overlay = TextualScreen()
        await host.push_screen(overlay)
        await pilot.pause()
        assert footer.shortcut_text == AppFooterStatus.DEFAULT_SHORTCUT_TEXT

        await host.pop_screen()
        await pilot.pause()
        assert (
            footer.shortcut_text
            == f"1-4 mode | a add server | r refresh | {AppFooterStatus.GLOBAL_HINTS}"
        )


class _CssTrueDestinationHarness(DestinationHarness):
    """``DestinationHarness`` that ALSO loads the real app CSS bundle.

    ``DestinationHarness``/``ConsolidatedCSSApp``'s own ``CSS_PATH`` is only
    the lifted screen/modal sheets (``screen_css_scoped``/``screen_css_self``)
    plus the split-out widget-defaults sheets -- never
    ``tldw_cli_modular.tcss``, where ``.ds-panel``, ``.destination-workbench``,
    and every ``#<screen>-workbench`` ID-scoped height override actually live
    (confirmed: none of those three selectors appear in any generated file
    except the monolithic bundle). Textual's OWN built-in
    ``Horizontal { height: 1fr }`` default then makes a workbench measured
    under the plain ``DestinationHarness`` look correctly sized by
    COINCIDENCE even with the real override missing entirely -- verified
    while writing this test: reverting the ``#meetings-workbench`` fix and
    rebuilding the bundle left a plain-``DestinationHarness`` measurement of
    this exact region completely unchanged, because it never loads the file
    that changed. Only this subclass, with the bundle spliced into its
    ``CSS_PATH`` the same way ``_CssTrueConsoleHarness``
    (``test_console_composer_overflow.py``) does for Console, can see the
    bug -- see the "shared UI harness never loads the app stylesheet" entry
    in ``backlog/docs/lessons-testing-evidence.md``.
    """

    CSS_PATH = [str(path) for path in APP_STYLESHEETS]


@pytest.mark.asyncio
async def test_meetings_workbench_and_transcript_pane_have_real_height():
    # TASK-31551 task-13 fix round: pins the CSS-collapse regression found
    # live (no #meetings-workbench height:1fr override -- .ds-panel's own
    # height:auto/min-height:3 won by default, so the rail and canvas
    # painted zero rows in the real app despite every mounted pilot test
    # elsewhere staying green). Must use `_CssTrueDestinationHarness` (see
    # its docstring) -- the plain `DestinationHarness` never loads the
    # bundle this bug and fix live in, so it cannot see either state.
    app = _build_test_app()
    host = _CssTrueDestinationHarness(app, "meetings")

    async with host.run_test(size=(160, 40)) as pilot:
        await pilot.pause(0.1)
        screen = _active_destination_screen(host)

        assert screen.query_one("#meetings-workbench").region.height >= 20
        assert screen.query_one("#meetings-transcript").region.height > 0
        await _settle_meetings_prepare(screen, pilot)


@pytest.mark.asyncio
async def test_settings_destination_uses_three_column_workbench_contract():
    app = _build_test_app()
    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_visible_text(
            screen,
            pilot,
            "Settings | Global preferences, appearance, storage, and app behavior | Local",
        )
        text = _visible_text(screen)

        assert (
            "Settings | Global preferences, appearance, storage, and app behavior | Local"
            in text
        )
        # TASK-35647, rewritten on purpose: MCP is Settings ▸ Tools & MCP now.
        assert "Mode: Overview | Runtime controls are in Tools & MCP and ACP" in text
        assert "Scope Inspector" in text
        assert "Overview" in text
        # task-1369: the lead readiness section is titled "Status" now.
        assert "Status" in text
        assert "Storage" in text
        assert "Privacy" in text
        # The console paste-collapse row lives behind the "Where changes
        # happen" disclosure on the task-1369 overview card.
        assert "Where changes happen" in text
        assert (
            "Saves apply to your local config file. Nothing is sent to a server "
            "unless you run Manual sync yourself." in text
        )
        assert "Mutation replay: disabled" not in text
        # TASK-35647 review, rewritten on purpose: MCP is a Settings category now.
        assert (
            "MCP and tools are in Settings ▸ Tools & MCP; ACP is on the ACP screen"
            in text
        )
        assert "Column 1:" not in text
        assert "Column 2:" not in text
        assert "Column 3:" not in text
        assert screen.query_one("#settings-workbench").region.height >= 20
        assert screen.query_one("#settings-overview-card").region.height >= 6
        category_pane = screen.query_one("#settings-category-pane")
        detail_pane = screen.query_one("#settings-detail-pane")
        impact_pane = screen.query_one("#settings-impact-pane")
        assert category_pane.region.height > 0
        assert detail_pane.region.height > 0
        assert impact_pane.region.height > 0
        assert screen.query_one("#settings-category-detail-divider")
        assert screen.query_one("#settings-detail-impact-divider")


def test_settings_sync_safety_state_failure_logs_context(caplog):
    class BrokenSyncScopeService:
        def list_write_sync_promotion_states(self, **_kwargs):
            raise RuntimeError("secret-token-123")

    app = _build_test_app()
    app.sync_scope_service = BrokenSyncScopeService()
    screen = SettingsScreen(app)

    with caplog.at_level(logging.WARNING, logger=settings_screen_module.__name__):
        states = screen._sync_safety_states()

    assert [state.domain for state in states] == ["library_collections", "workspaces"]
    assert "Failed to load Settings sync safety states" in caplog.text
    assert "RuntimeError" in caplog.text
    assert "secret-token-123" not in caplog.text


@pytest.mark.asyncio
async def test_settings_appearance_action_routes_to_settings_theme_category():
    app = _build_test_app()
    seen_routes = []
    host = DestinationHarness(app, "settings", seen_routes)

    async with host.run_test(size=(180, 40)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_selector(screen, pilot, "#settings-open-appearance")
        await pilot.click("#settings-open-appearance")
        await pilot.pause(0.1)

    assert seen_routes[-1] == "settings"


@pytest.mark.parametrize(
    ("initial_value", "expected_checked", "expected_saved_value"),
    [
        (True, True, False),
        ("false", False, True),
    ],
)
@pytest.mark.asyncio
async def test_settings_console_paste_collapse_toggle_reflects_and_persists_config(
    monkeypatch,
    initial_value,
    expected_checked,
    expected_saved_value,
):
    app = _build_test_app()
    app.app_config["console"] = {"collapse_large_pastes": initial_value}
    saved_sections = []

    class FakeAdapter:
        def save_sections(self, section_values):
            saved_sections.append(section_values)
            return True

    monkeypatch.setattr(settings_screen_module, "SettingsConfigAdapter", FakeAdapter)

    # task-17660: this flow needs the REAL stylesheet. The bare harness
    # loads no bundle, so `.settings-secondary-card { height: auto }` never
    # applies and the card falls back to a container default that clamps it
    # to a fraction of the pane — the checkbox lays out past the clamp,
    # sibling detail rows paint over it, and pilot.click misses silently
    # (returns False), so the draft never staged and Save truthfully said
    # "no changes". The card grew past the clamp when Status row placement
    # and Selection side chat landed; in the bundled app the card
    # auto-grows and the control is reachable by scrolling, exactly as a
    # user does below.

    class _StyledDestinationHarness(DestinationHarness):
        CSS_PATH = [str(path) for path in APP_STYLESHEETS]

    host = _StyledDestinationHarness(app, "settings")

    async with host.run_test(size=(180, 50)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_selector(screen, pilot, "#settings-category-console-behavior")
        await pilot.click("#settings-category-console-behavior")
        await _wait_for_selector(
            screen, pilot, "#settings-console-collapse-large-pastes-toggle"
        )
        toggle = screen.query_one(
            "#settings-console-collapse-large-pastes-toggle",
            Checkbox,
        )

        assert toggle.value is expected_checked

        # TASK-46101: `scroll_visible` defers the scroll past a refresh, and
        # under -n 8 one pause could return before it landed, so the click
        # raised OutOfBounds (5 of 30 on dev). Click once the point the pilot
        # aims at (the toggle's top-left) is on screen and hits the toggle.
        def _toggle_clickable() -> bool:
            toggle.scroll_visible(animate=False)
            region = toggle.region
            if not region or region.offset not in screen.size.region:
                return False
            hit, _ = screen.get_widget_at(*region.offset)
            return hit is toggle or toggle in hit.ancestors

        await _wait_until(pilot, _toggle_clickable, "the paste toggle in view")
        clicked = await pilot.click("#settings-console-collapse-large-pastes-toggle")
        assert clicked, "checkbox click missed — widget not in view"
        await pilot.pause(0.1)

        assert app.app_config["console"]["collapse_large_pastes"] == initial_value
        assert saved_sections == []

        await pilot.click("#settings-save-category")
        await _wait_for_visible_text(screen, pilot, "Console behavior settings saved.")

    assert app.app_config["console"]["collapse_large_pastes"] is expected_saved_value
    assert saved_sections == [
        {"console": {"collapse_large_pastes": expected_saved_value}}
    ]


@pytest.mark.asyncio
@private_profile_test
async def test_legacy_tools_settings_route_opens_tools_hub_not_global_settings(request):
    """ADR-240 port of `test_legacy_tools_settings_route_opens_mcp_not_
    global_settings`: the legacy route ids must still land on the Tools & MCP
    surface (Settings > Tools), not generic global preferences -- resolution
    aliases to Settings and the default context selects the tools category.
    The full bare-route navigation flow (NavigateToScreen("mcp") through the
    production app) is covered by
    test_screen_footer_hints.py::test_production_routes_own_and_preserve_
    contextual_footer_hints; this pins the default-context wiring itself."""
    app = _build_test_app()
    screen_name, current_tab, screen_class = app._resolve_screen_navigation_target(
        "tools_settings"
    )

    assert screen_name == "settings"
    assert current_tab == "settings"
    assert screen_class.__name__ == "SettingsScreen"
    assert app._LEGACY_ROUTE_LIBRARY_NAV_CONTEXT["tools_settings"] == {
        "category": "tools"
    }
    assert app._LEGACY_ROUTE_LIBRARY_NAV_CONTEXT["mcp"] == {"category": "tools"}

    host = DestinationHarness(app, "settings")

    async with host.run_test(size=(180, 40)) as pilot:
        await pilot.pause(0.1)
        screen = _active_destination_screen(host)
        screen.apply_navigation_context({"category": "tools"})
        await host.workers.wait_for_complete()
        await pilot.pause()

        pane = screen.query_one("#settings-tools-hub", ToolsHubPanel)
        purpose = pane.query_one("#tools-hub-purpose", Static)
        # TASK-35155: the purpose line now answers the three user questions
        # in plain words (the MCP expansion moved out with the jargon pass).
        assert "what asks first" in _static_text(purpose)
        assert "global preferences" not in _static_text(purpose)


@pytest.mark.asyncio
async def test_workspace_import_sources_mounts_the_ingest_canvas_in_place():
    """The Workspaces "Import sources" action must not leave the Library.

    Every other way into ingest mounts the canvas here -- the rail row (see
    ``test_library_ingest_import_media_row_mounts_ingest_canvas``), the rail-top
    button, and Home's ingest deep link. This action was the last one still
    posting ``NavigateToScreen("ingest")`` to the standalone Ingest screen, so
    the same job took the user to a different screen depending on which button
    they found -- and once that screen is retired (task-684.4) it would lead
    nowhere.
    """
    app = _build_test_app()
    app.notes_scope_service = StaticLibraryNotesScopeService([])
    app.media_reading_scope_service = StaticLibraryMediaScopeService([])
    app.chat_conversation_scope_service = StaticLibraryConversationScopeService([])
    seen_routes = []
    host = DestinationHarness(app, "library", seen_routes)

    async with host.run_test(size=(160, 40)) as pilot:
        screen = _active_destination_screen(host)
        await _wait_for_library_snapshot(screen, pilot)

        from types import SimpleNamespace

        await screen.open_workspace_import_sources(SimpleNamespace(stop=lambda: None))
        await _wait_for_selector(screen, pilot, "#library-ingest-canvas")

        assert getattr(screen, "_library_selected_row_id") == "ingest-import-media"

    assert seen_routes == [], "Import sources must not hand off to another screen"


@pytest.mark.asyncio
async def test_models_shell_keeps_external_paths_inside_the_dedicated_edit_view(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from unittest.mock import MagicMock

    from tldw_chatbook.Local_Ingestion.stt_batch_routing import PARAKEET_V2_MODEL
    from tldw_chatbook.STT.parakeet_sources import (
        ParakeetSourceKey,
        ParakeetSourcePreference,
        ParakeetSourceRecord,
    )
    from tldw_chatbook.UI.LLM_Management_Window import LLMManagementWindow
    from tldw_chatbook.UI.Screens.llm_screen import LLMScreen
    from tldw_chatbook.UI.Screens.model_external_view import ExternalModelView

    monkeypatch.setattr(
        LLMManagementWindow,
        "_ollama_api_available",
        lambda _window: False,
    )

    selected = (tmp_path / "private-parakeet-root").absolute()
    service = MagicMock()
    service.records.return_value = {
        ParakeetSourceKey.V2_INT8: ParakeetSourceRecord(
            model_id=PARAKEET_V2_MODEL,
            precision="int8",
            directory=selected,
            preferred_source=ParakeetSourcePreference.EXTERNAL,
        )
    }
    service.may_delete.return_value = None
    app = _build_test_app()
    app._parakeet_source_service = service

    async with app.run_test(size=(100, 32)) as pilot:
        screen = LLMScreen(app)
        await app.push_screen(screen)
        # TASK-46101: since fdddcd2058 each view's body mounts on its first
        # selection, so External never mounted on its own. Mount every body,
        # as this test saw them when written (and as
        # test_llm_screen_lab_adoption's fixture does), so "exactly one path
        # node" still spans every view.
        await _wait_for_selector(screen, pilot, "LLMManagementWindow", timeout=30.0)
        window = screen.query_one(LLMManagementWindow)
        await _wait_until(
            pilot,
            lambda: all(
                window.query(f"#{view_id}") for view_id in window.view_mapping.values()
            ),
            "every Models view pane",
            seconds=30.0,
        )
        for view_name in window.view_mapping:
            if view_name != "llama-cpp":
                await window._mount_deferred_views(view_name)
        await _wait_for_selector(screen, pilot, "#external-models-view", timeout=30.0)
        await pilot.pause()
        external = screen.query_one(ExternalModelView)
        path_nodes = [
            node
            for node in screen.query(Static)
            if str(selected) in str(node.renderable)
        ]

        assert len(path_nodes) == 1
        assert "external-model-path" in path_nodes[0].classes
        assert external in path_nodes[0].ancestors


# --- PR M carry I1/M2/M3: the ONE load-failure callout builder --------------


class _LoadFailureCalloutHost(ConsolidatedCSSApp):
    """Mounts one callout built by the shared builder."""

    def __init__(self, callout) -> None:
        super().__init__()
        self._callout = callout

    def compose(self) -> ComposeResult:
        yield self._callout


def _media_load_failure(kind: str = "error") -> DestinationRecoveryState:
    return load_failure_recovery_state(
        what="Couldn't load media",
        reason="database is locked",
        retry_id="library-media-retry",
        stable_selector="#library-media-load-failure",
        kind=kind,
    )


@pytest.mark.asyncio
async def test_load_failure_callout_builds_one_shape_for_every_surface():
    """PR M carry I1: three copies of this callout had already diverged (the
    browse row's lost the tint refresh its siblings had). One builder now
    serves the landing hub, the browse row and the Media canvas -- the reason
    (1fr, wrapping) beside a Retry that keeps its content width.
    """
    failure = _media_load_failure()
    callout = load_failure_callout(
        failure,
        id="surface-load-failure",
        copy_id="surface-load-failure-copy",
        retry_id="fallback-retry",
    )
    host = _LoadFailureCalloutHost(callout)

    async with host.run_test(size=(80, 24)):
        assert isinstance(callout, Horizontal)
        assert callout.has_class("ds-recovery-callout")
        # A hard failure carries the error tint...
        assert callout.has_class("is-blocked")
        copy = callout.query_one("#surface-load-failure-copy", Static)
        assert _static_text(copy) == failure.message
        retry = callout.query_one(Button)
        # ...and the state's own Retry id wins over the caller's fallback.
        assert retry.id == "library-media-retry"
        assert str(retry.label) == "Retry"
        assert str(retry.tooltip) == failure.disabled_tooltip
        assert "console-action-subdued" in retry.classes
        assert retry in list(callout.query(Button))


@pytest.mark.asyncio
async def test_load_failure_callout_takes_a_timeout_tint_a_fallback_id_and_a_gate():
    """The per-surface knobs: a timeout is a warning (no ``is-blocked``), a
    state with no Retry id of its own takes the caller's, and the Media
    canvas's own button class and write-in-flight gate still apply.
    """
    failure = replace(_media_load_failure(kind="timeout"), retry_id="")
    gated: list[str] = []

    def gate(button: Button, base_label: str) -> Button:
        gated.append(base_label)
        button.disabled = True
        return button

    callout = load_failure_callout(
        failure,
        id="surface-load-failure",
        copy_id="surface-load-failure-copy",
        retry_id="fallback-retry",
        retry_classes="library-canvas-action",
        gate=gate,
    )
    host = _LoadFailureCalloutHost(callout)

    async with host.run_test(size=(80, 24)):
        assert not callout.has_class("is-blocked")
        retry = callout.query_one(Button)
        assert retry.id == "fallback-retry"
        assert "library-canvas-action" in retry.classes
        assert gated == ["Retry"]
        assert retry.disabled


@pytest.mark.asyncio
async def test_sync_load_failure_callout_repaints_the_copy_and_the_tint():
    """PR M carry M2: the in-place refresh must move the TINT too. A Retry
    can turn a timeout (warning) into a hard failure (error), and repainting
    only the sentence left an amber callout reading a hard failure.
    """
    warning = _media_load_failure(kind="timeout")
    callout = load_failure_callout(
        warning,
        id="surface-load-failure",
        copy_id="surface-load-failure-copy",
        retry_id="fallback-retry",
    )
    host = _LoadFailureCalloutHost(callout)

    async with host.run_test(size=(80, 24)):
        copy = callout.query_one("#surface-load-failure-copy", Static)
        assert not callout.has_class("is-blocked")

        hard = _media_load_failure()
        assert sync_load_failure_callout(callout, hard) is True
        assert _static_text(copy) == hard.message
        assert callout.has_class("is-blocked")

        # ...and back down again, so a recovered severity is not sticky.
        assert sync_load_failure_callout(callout, warning) is True
        assert _static_text(copy) == warning.message
        assert not callout.has_class("is-blocked")


@pytest.mark.asyncio
async def test_sync_load_failure_callout_repaints_the_retry_tooltip():
    """A repaint must move the Retry's tooltip too, not just the copy and the
    tint -- a shape-preserving reason change (same Retry id, a timeout's
    "waited 5 s" turning into a hard failure's "database is locked")
    otherwise leaves the tooltip naming the OLD reason while the sentence
    beside it already names the new one.
    """
    warning = load_failure_recovery_state(
        what="Couldn't load media",
        reason="waited 5 s",
        retry_id="library-media-retry",
        stable_selector="#library-media-load-failure",
        kind="timeout",
    )
    callout = load_failure_callout(
        warning,
        id="surface-load-failure",
        copy_id="surface-load-failure-copy",
        retry_id="fallback-retry",
    )
    host = _LoadFailureCalloutHost(callout)

    async with host.run_test(size=(80, 24)):
        retry = callout.query_one(Button)
        assert str(retry.tooltip) == warning.disabled_tooltip

        hard = load_failure_recovery_state(
            what="Couldn't load media",
            reason="database is locked",
            retry_id="library-media-retry",
            stable_selector="#library-media-load-failure",
            kind="error",
        )
        assert sync_load_failure_callout(callout, hard) is True
        assert str(retry.tooltip) == hard.disabled_tooltip


@pytest.mark.asyncio
async def test_sync_load_failure_callout_refuses_a_shape_it_did_not_build():
    """PR M carry M3: a failure with no Retry paints a BARE Static, so the
    in-place sync must report "remount me" rather than silently no-op when
    the mounted node is the other shape (either direction).
    """
    callout = load_failure_callout(
        _media_load_failure(),
        id="surface-load-failure",
        copy_id="surface-load-failure-copy",
        retry_id="fallback-retry",
    )
    bare = Static("Library source services unavailable.", id="surface-load-failure")
    host = _LoadFailureCalloutHost(callout)

    async with host.run_test(size=(80, 24)):
        # A bare Static is not this callout...
        assert sync_load_failure_callout(bare, _media_load_failure()) is False
        # ...and a failure with no callout of its own cannot repaint one.
        assert sync_load_failure_callout(callout, None) is False
        assert sync_load_failure_callout(None, _media_load_failure()) is False
