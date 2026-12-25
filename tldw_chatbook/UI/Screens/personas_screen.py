"""Destination-native Personas workbench (Characters mode wired)."""

from __future__ import annotations

from tldw_chatbook.Widgets.Persona_Widgets.personas_character_tts_widget import _character_tts_availability_map
from tldw_chatbook.Widgets.Persona_Widgets.personas_character_tts_widget import _character_tts_presentation_from_snapshot
from tldw_chatbook.Widgets.Persona_Widgets.personas_character_tts_widget import _character_tts_profile_tokens
from tldw_chatbook.UI.Persona_Modules.character_avatar_helpers import _unbound_persona_shared_visual_identity_metadata
from tldw_chatbook.UI.Persona_Modules.character_avatar_helpers import _visual_identity_pack_metadata
from tldw_chatbook.UI.Persona_Modules.character_avatar_helpers import _visual_identity_graph_matches_snapshot
from tldw_chatbook.UI.Persona_Modules.character_avatar_helpers import _visual_identity_resolution_identity
from tldw_chatbook.UI.Persona_Modules.character_avatar_helpers import _visual_identity_direction
from tldw_chatbook.UI.Persona_Modules.character_avatar_helpers import _canonical_visual_identity_assets
from tldw_chatbook.UI.Persona_Modules.character_avatar_helpers import _actor_pack_portrait_name, _eligible_actor_pack_portraits
from tldw_chatbook.UI.Persona_Modules.persona_row_refresh import _delete_still_finishing, _refresh_kind_rows, _wait_unless_superseded
from tldw_chatbook.UI.Persona_Modules.character_avatar_helpers import _actor_pack_export_filename, _actor_pack_import_error_copy, _normalize_actor_pack_destination, _write_text_to_chosen_path
from tldw_chatbook.UI.Persona_Modules.character_avatar_helpers import ROLEPLAY_IMPORT_TITLE, _IMPORT_AS_LABELS, _character_duplicate_payload, _finish_shielded, _roleplay_import_filters
from tldw_chatbook.Widgets.Persona_Widgets.personas_state import (
    _CharacterTTSControlSnapshot,
    _ActorPackExportUIAuthority,
    _CharacterTTSAuthorityUnavailable,
    _CharacterTTSMixedSnapshot,
    _CharacterVisualIdentityLoadSnapshot,
    _VisualIdentityPreviewSnapshot,
    _VisualIdentityAuthorSnapshot,
    _VisualIdentityAuthoringState,
    _PersonaVisualAuthorSnapshot,
    _PersonaSharedVisualIdentityLoadSnapshot,
    _PersonaSharedVisualIdentityAuthorSnapshot,
    _PersonaSharedVisualIdentityAuthoringState,
    _PersonaVisualAuthoringState,
    _CharacterSaveAuthority,
    _ActorPackPortraitChoice,
    _ActorPackCreateSession,
)
from tldw_chatbook.UI.Persona_Modules.personas_preview_coordinator import (
    _DrainedTaskResult as _DrainedTaskResult,  # noqa: PLC0414 -- preserve the original import seam.
    _drain_async,
    _drain_to_thread,
    _join_task,
    _persona_visual_ui_lifetime,
    _visual_identity_ui_lifetime,
)

import asyncio
from collections.abc import Mapping
import dataclasses
import inspect
import json
import os
import re
import sqlite3
import threading
import weakref
from datetime import datetime, timezone
from enum import Enum
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable
from uuid import UUID

from loguru import logger
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import QueryError
from textual.events import Click, DescendantBlur, DescendantFocus, Key
from textual.timer import Timer
from textual.widget import Widget
from textual.worker import Worker, WorkerCancelled, WorkerFailed
from textual.widgets import (
    Button,
    Input,
    ListView,
    Select,
    Static,
    TabbedContent,
    TextArea,
)
from textual.widgets._select import SelectCurrent, SelectOverlay

from tldw_chatbook.UI.Persona_Modules.character_avatar_helpers import (
    AVATAR_THUMB_COLS,  # noqa: F401 -- existing screen API
    AVATAR_THUMB_LINES,  # noqa: F401 -- existing screen API
    _build_avatar_pixels,
    _fit_avatar_cell_size,
    _read_avatar_image_bytes,
    _render_all_character_editor_thumbnails,
)
from ...Widgets.Persona_Widgets.portrait_performance_editor import CharacterPerformanceRequested
from ...Character_Chat.Character_Chat_Lib import (
    CharacterCardImportOutcome,
    CharacterCardTTSInspection,
    count_character_page,
    export_character_card_to_json,
    export_character_card_to_png,
    get_character_page_for_ui,
    list_character_tags,
    validate_character_book,
)
from ...Character_Chat.character_events import CharacterCardChanged
from ...Character_Chat.character_avatar import (
    AVATAR_IMAGE_SUFFIXES as PERSONAS_AVATAR_IMAGE_SUFFIXES,
    AVATAR_MAX_BYTES as PERSONAS_AVATAR_MAX_BYTES,
    AVATAR_MAX_SIZE_COPY as PERSONAS_AVATAR_MAX_SIZE_COPY,
)
from ...Character_Chat.expression_generation import (
    EXPRESSION_PROMPT_STATES,
    canonical_visual_identity_reactions,
    compose_expression_prompt,
    compose_visual_identity_prompt,
)
from ...Character_Chat.persona_list_paging import page_persona_profiles
from ...Character_Chat.persona_visual_identity import (
    LocalPersonaVisualIdentityAuthority,
    capture_local_persona_visual_identity,
    local_persona_visual_identity_is_current,
    resolve_persona_visual_identity,
)
from ...Character_Chat.visual_identity import (
    VisualIdentityCandidate,
    VisualIdentityPublicationError,
    VisualIdentityPublicationResult,
    VisualIdentityResolution,
    cleanup_visual_identity_publication_candidate,
    create_visual_identity_candidate,
    publish_visual_identity_candidate,
    resolve_visual_identity,
)
from ...Character_Chat.world_book_manager import CHARACTER_WORLD_BOOKS_KEY
from ...Actor_Packs.contracts import validate_actor_portrait
from ...Actor_Packs.controller import (
    ActorPackExportControllerError,
    ActorPackExportOutcome,
    ActorPackExportRequest,
)
from ...Actor_Packs.creation import ActorPackCreationError, ActorPackCreationResult
from ...Actor_Packs.export import ActorPackExportError
from ...Actor_Packs.import_controller import (
    ActorPackImportControllerError,
    ActorPackImportOutcome,
)
from ...Actor_Packs.importer import ActorPackImportError, ActorPackImportReview
from ...Actor_Packs.publication import (
    ActorPackPublicationError,
    capture_actor_pack_destination,
)
from ...Chat.chat_handoff_models import ChatHandoffPayload
from ...Utils.fts5_match_forms import quote_fts5_prefix
from ...Chat.console_expression_state import EXPRESSION_IMAGE_STATES
from ...Constants import (
    CHARACTER_NAV_CONTEXT_RETURN_FOCUS,
    ROLEPLAY_NAV_CONTEXT_CHARACTER_CONVERSATION,
    TAB_STTS,
)
from ...DB.ChaChaNotes_DB import ConflictError
from ...DB.VisualIdentity_DB import VisualIdentityRepository
from ...Persona_Visual.assets import load_persona_visual_asset
from ...Persona_Visual.authoring import (
    PersonaVisualAuthoringDraft,
    add_persona_visual_custom_state,
    clear_persona_visual_draft_state,
    create_persona_visual_draft,
    inspect_persona_visual_draft,
    persona_visual_draft_from_graph,
    persona_visual_draft_publication_snapshot,
    replace_persona_visual_draft_state,
)
from ...Persona_Visual.authoring_workspace import (
    PersonaVisualAuthoringWorkspace,
    adopt_persona_visual_draft_sources,
    cleanup_persona_visual_authoring_workspace,
    create_persona_visual_authoring_workspace,
    stage_persona_visual_authoring_asset,
)
from ...Persona_Visual.importer import (
    PersonaVisualImportError,
    PersonaVisualImportReview,
    cleanup_persona_visual_import_review,
    import_persona_visual_pack,
    persona_visual_import_source_root,
)
from ...Persona_Visual.publication import (
    PersonaVisualPublicationError,
    PersonaVisualPublicationResult,
    cleanup_persona_visual_publication_candidate,
    publish_persona_visual,
)
from ...Persona_Visual.repository import PersonaVisualIdentity, PersonaVisualRepository
from ...Persona_Visual.runtime import PersonaVisualCacheIdentity
from ...Persona_Buddy import PersonaBuddySelection, PersonaBuddyVisualSnapshot
from ...TTS import (
    CharacterRef,
    LoadedCharacterTTSAssignment,
    LoadedTTSProfile,
    PortableProfileAvailabilityObservation,
    PortableProfileImportPlan,
    PortableProfileImportResult,
    ProfileRepositoryError,
    TTSProfileAvailabilitySnapshot,
    TTSProfileDraft,
    TTSProfilePageSnapshot,
)
from ...TTS.profile_portability import PortableTTSProfile
from ...tldw_api.character_persona_schemas import (
    LocalPersonaProfileCreate,
    LocalPersonaProfileUpdate,
    PersonaProfileCreate,
    PersonaProfileUpdate,
)
from ...Utils.path_validation import validate_path_simple
from ...Utils.paths import get_user_data_dir
from ...Widgets.destination_rail import DestinationRailHandle
from ...Widgets.Console.console_image_viewer_modal import (
    AvatarViewRequested,
    ConsoleImageViewerModal,
)
from ...Widgets.confirmation_dialog import ConfirmationDialog, UnsavedChangesDialog
from ...Widgets.destination_workbench import DestinationModeStrip
from ...Widgets.Persona_Widgets.persona_profile_card_widget import (
    PersonaProfileCardWidget,
)
from ...Widgets.Persona_Widgets.persona_profile_editor_widget import (
    PersonaProfileEditorWidget,
)
from ...Widgets.Persona_Widgets.personas_policy_rules_editor import (
    PersonaPolicyRulesChanged,
)
from ...Widgets.Persona_Widgets.personas_persona_visual_pack_widget import (
    BuddyCharacterCreateRequested,
    PersonaVisualAddCustomRequested,
    PersonaVisualBuddyManageRequested,
    PersonaVisualCancelRequested,
    PersonaVisualClearRequested,
    PersonaVisualCustomStateDialog,
    PersonaVisualExportRequested,
    PersonaVisualImportRequested,
    PersonaVisualPreviewRequested,
    PersonaVisualReplaceRequested,
    PersonaVisualSaveRequested,
    PersonasPersonaVisualPackWidget,
    PetdexImportRequested,
)
from ...Widgets.Persona_Widgets.personas_character_card_widget import (
    PersonasCharacterCardWidget,
)
from ...Widgets.Persona_Widgets.personas_character_editor_widget import (
    PersonasCharacterEditorWidget,
)
from ...Widgets.Persona_Widgets.personas_visual_identity_pack_widget import (
    PersonasVisualIdentityPackWidget,
    VisualIdentityPackCancelRequested,
    VisualIdentityPackGenerateAllRequested,
)
from ...Widgets.Persona_Widgets.personas_character_tts_widget import (
    CharacterTTSProfileSuggestion,
    CharacterTTSPresentationState,
    PersonasCharacterTTSWidget,
)
from ...Widgets.Persona_Widgets.personas_character_dictionaries import (
    PersonasCharacterDictionariesWidget,
    CharacterDictionaryAttachRequested,
    CharacterDictionaryDetachRequested,
)
from ...Widgets.Persona_Widgets.personas_character_world_books import (
    PersonasCharacterWorldBooksWidget,
    CharacterWorldBookAttachRequested,
    CharacterWorldBookDetachRequested,
)
from ...Widgets.Persona_Widgets.personas_conversation_transcript_widget import (
    PersonasConversationTranscriptWidget,
)
from ...Widgets.Persona_Widgets.personas_inspector_pane import PersonasInspectorPane
from ...Widgets.Persona_Widgets.personas_library_pane import (
    LibraryRow,
    PersonasLibraryPane,
    RoleplayItemList,
    option_id_for,
)
from ...Widgets.Persona_Widgets.personas_messages import (
    ActorPackExportRequested,
    AlsoInRequested,
    PersonaActionRequested,
    PersonaBuddyActionRequested,
    PersonaEntitySelected,
    PersonaMarksChanged,
    PersonaSearchChanged,
    PersonaSearchSubmitted,
    PersonaSortCycleRequested,
    PersonaTagFilterRequested,
)
from ...Widgets.Persona_Widgets.personas_pane_messages import (
    CharacterAvatarGenerateRequested,
    CharacterEditorCancelled,
    CharacterExpressionClearRequested,
    CharacterExpressionGenerateAllRequested,
    CharacterExpressionGenerateRequested,
    CharacterExpressionSetExportRequested,
    CharacterExpressionSetImportRequested,
    CharacterExpressionStylePickRequested,
    CharacterExpressionUploadRequested,
    CharacterImageRemoveRequested,
    CharacterImageUploadRequested,
    CharacterSaveRequested,
    CharacterTTSActionRequested,
    ConversationRowSelected,
    ConversationSearchChanged,
    ConversationsRequested,
    EditCharacterRequested,
    EditorContentChanged,
    EditPersonaProfileRequested,
    OlderConversationsRequested,
    PersonaProfileEditCancelled,
    PersonaProfileSaveRequested,
    PreviewConfigureProviderRequested,
    PreviewGreetingSelected,
    PreviewOpenInConsoleRequested,
    PreviewReplyRequested,
    PreviewResetRequested,
    VisualIdentityAssetMetadata,
    VisualIdentityPackClearRequested,
    VisualIdentityPackGenerateRequested,
    VisualIdentityPackMetadata,
    VisualIdentityPackPreviewRequested,
    VisualIdentityPackReplaceRequested,
    VisualIdentityPackSaveRequested,
)
from ..stts_profile_library import (
    TTSProfileEditorModal,
    profile_action_error_copy,
)
from ..tts_profile_recovery import dependency_recovery_actions
from ..Speech.speech_runtime_status import speech_tts_navigation_context
from ..Speech.speech_settings_contracts import (
    SpeechTTSNavigationIntent,
    SpeechTTSNavigationTarget,
)
from ...Widgets.Persona_Widgets.personas_dictionary_detail import (
    DictionaryAttachRequested,
    DictionaryDetachRequested,
    DictionaryEntriesReorderRequested,
    DictionaryEntryAddRequested,
    DictionaryEntryDeleteRequested,
    DictionaryEntryUpdateRequested,
    DictionaryExportRequested,
    DictionarySettingsEdited,
    DictionarySettingsSaveRequested,
    DictionaryVersionRevertRequested,
    DictionaryVersionViewRequested,
    PersonasDictionaryDetailWidget,
)
from ...Widgets.Persona_Widgets.personas_dictionary_tryit import (
    DictionaryTryItRunRequested,
    PersonasDictionaryTryItWidget,
)
from ...Widgets.Persona_Widgets.personas_lore_detail import (
    LoreAttachRequested,
    LoreBookEnableToggled,
    LoreBookExportRequested,
    LoreBookSettingsSaveRequested,
    LoreDetachRequested,
    LoreEntriesReorderRequested,
    LoreEntryAddRequested,
    LoreEntryDeleteRequested,
    LoreEntryUpdateRequested,
    LoreSettingsEdited,
    PersonasLoreDetailWidget,
)
from ...Widgets.Persona_Widgets.personas_lore_tryit import (
    LoreTryItRunRequested,
    PersonasLoreTryItWidget,
)
from ...Widgets.Persona_Widgets.personas_policy_rules_editor import (
    PersonasPolicyRulesEditor,
)
from ...Widgets.Persona_Widgets.personas_preview_pane import PersonasPreviewPane
from ...Widgets.glyph_fallback import resolve_glyph
from ...Widgets.Persona_Widgets.personas_state import (
    MODE_LABELS,
    PersonasWorkbenchState,
)
from ..Persona_Modules import roleplay_frame_state as frame_state
from ..Workbench.workbench_widgets import FittedText
from ...Widgets.workbench_focus import (
    WorkbenchPaneTarget,
    focus_relative_workbench_pane,
)
from ..CCP_Modules import ccp_character_handler
from ..CCP_Modules.ccp_character_handler import CCPCharacterHandler
from ..CCP_Modules.ccp_enhanced_handlers import setup_ccp_enhancements
from ..CCP_Modules.ccp_messages import CharacterMessage
from ..CCP_Modules.ccp_persona_handler import CCPPersonaHandler
from .destination_recovery import DestinationRecoveryState
from ..Navigation.base_app_screen import BaseAppScreen
from ..Navigation.main_navigation import NavigateToScreen
from ..Navigation.shortcut_context import ShortcutAction, ShortcutContext
from ..Workbench.workbench_widgets import DestinationHeader
from ..Persona_Modules.personas_conversations_controller import (
    _CONVERSATION_VIEW_ID,
    PersonasConversationsController,
)
from ..Persona_Modules.personas_preview_coordinator import (
    get_personas_preview_coordinator,
)
from ...Character_Chat.character_generation import CharacterGenerationError
from ...Character_Chat.world_book_import import format_imported_lorebook_note
from ..Persona_Modules.personas_preview_controller import PersonasPreviewController

if TYPE_CHECKING:
    from ...Character_Chat.character_generation_controller import (
        CharacterGenerationController,
    )
    from ...Character_Chat.expression_set_io import ExpressionSetApplyResult
    from ...Image_Generation.capabilities import ResolvedReferenceImage
    from ...Media_Creation.generation_templates import GenerationTemplate
    from ..Navigation.character_conversation_navigation import (
        RoleplayCharacterConversationLink,
        RoleplayDraftSnapshot,
    )
    from ..Persona_Modules.portrait_performance import PortraitPerformanceController


def get_image_generation_config(*args: Any, **kwargs: Any) -> Any:
    """Load image configuration only when a persona image action runs."""

    from ...Image_Generation.config import get_image_generation_config as load

    return load(*args, **kwargs)


def list_image_models_for_catalog() -> list[dict[str, Any]]:
    """Load the image backend catalog only when persona generation needs it."""

    from ...Image_Generation.listing import list_image_models_for_catalog as load

    return load()


def resolve_backend_reference_image_capability(*args: Any, **kwargs: Any) -> Any:
    """Resolve reference-image support at the generation boundary."""

    from ...Image_Generation.capabilities import (
        resolve_backend_reference_image_capability as resolve,
    )

    return resolve(*args, **kwargs)


def build_request(*args: Any, **kwargs: Any) -> Any:
    """Build an image request only after persona generation is admitted."""

    from ...Image_Generation.worker import build_request as build

    return build(*args, **kwargs)


def run_generation(*args: Any, **kwargs: Any) -> Any:
    """Run image generation only after persona generation is admitted."""

    from ...Image_Generation.worker import run_generation as run

    return run(*args, **kwargs)


def ActorPackImportReviewDialog(*args: Any, **kwargs: Any) -> Any:
    """Load the Actor Pack import review modal only when an import opens it."""

    from ...Widgets.Persona_Widgets.actor_pack_import_review import (
        ActorPackImportReviewDialog as dialog_cls,
    )

    return dialog_cls(*args, **kwargs)


logger = logger.bind(module="PersonasScreen")

#: Modes rendered as chips in the strip; "import_export" is intentionally
#: excluded until import/export is wired as an action rather than a mode.
#: "prompts" is retired (Task 7): prompt management now lives entirely
#: inside Library (see the "prompts" route alias in ``screen_registry`` and
#: ``shell_destinations``), so it is no longer offered as a Personas mode.
MODE_CHIP_ORDER: tuple[str, ...] = ("characters", "personas", "dictionaries", "lore")

#: Single-letter mode hotkeys, zipped against MODE_CHIP_ORDER positionally:
#: c Characters, p Personas, d Dictionaries, l Lore. ADR-299 rule 3 (htop-style
#: printable keys) / ADR-152: the ctrl+digit chords these replaced belong to
#: the app-global shell destination layer, which screens must not bind.
#: Printable keys are consumed first by focused text inputs, so the letters
#: only act from list/button focus. Known shadow: the persona-buddy overlay
#: binds "c" (collapse) while the buddy itself holds DOM focus.
MODE_HOTKEYS: tuple[str, ...] = ("c", "p", "d", "l")

#: Modes genuinely coming to Roleplay — their chips carry the "· soon" marker.
#: Departing modes (prompts) are deliberately excluded: they are leaving, not arriving.
#: Lore (P2a Task 6) is now wired, so nothing remains here.
_COMING_SOON_MODES: frozenset[str] = frozenset()

#: Placeholder body per not-yet-built (or departing) mode; generic fallback for others.
_MODE_PLACEHOLDER_BODY: dict[str, str] = {
    "prompts": "Prompts are moving to the Library — you'll manage them there.",
}
_PLACEHOLDER_FALLBACK = "This mode is coming soon."
#: Onboarding guidance shown in the Characters center pane when nothing is
#: selected (task-436) and the library is TRULY empty (F-035): only then are
#: New/Import the next action. With rows present the picker copy below is
#: shown instead (reachable after a delete or a mode round-trip; first paint
#: auto-selects, F-031).
_CHARACTERS_EMPTY_GUIDANCE = (
    "No characters yet — use [b]New[/b] or [b]Import[/b] to add one."
)
#: No-selection copy when the library HAS characters (F-035): the next
#: action is picking one, not creating one.
_CHARACTERS_EMPTY_PICKER_GUIDANCE = "Pick a character from the list to see it here."
#: Mode-specific empty-selection guidance for the remaining live modes (RP-14).
_MODE_EMPTY_SELECTION_GUIDANCE: dict[str, str] = {
    "personas": "Pick a persona from the list to inspect or edit it.",
    "dictionaries": "Pick a chat dictionary to inspect or edit its replacement rules.",
    "lore": "Pick a lore book to inspect or edit its keyword entries.",
}
#: The items list's recovery copy when a character read fails (spec 1.5.4,
#: with Retry; frame slice B2b). Dev showed "No characters yet" there.
_CHARACTERS_LOAD_FAILED = "Characters could not be loaded."
#: The centre over that failure (TASK-33910.46): dev said "No characters yet".
_CHARACTERS_LOAD_FAILED_GUIDANCE = (
    "Characters could not be loaded — use [b]Retry[/b] to read the list again."
)
#: F-037: reason shown on local-only actions (card Edit, inspector
#: export/delete) while browsing server-owned characters.
_SERVER_READ_ONLY_TOOLTIP = frame_state.SERVER_CHARACTERS_READ_ONLY
PERSONAS_SEARCH_DEBOUNCE_SECONDS = 0.2
#: Debounce for the inspector's conversations search (F14): the same 0.2 s
#: window as the library search above, so a typing burst runs one Keyword
#: generation (via the conversations controller) instead of one per keystroke.
PERSONAS_CONVERSATION_SEARCH_DEBOUNCE_SECONDS = 0.2
#: Rows per local database window (spec 1.5.6). Tests patch this name, and
#: the window worker reads it through this module's globals.
PERSONAS_LIBRARY_PAGE_SIZE = 200
#: Rows per server window. The server search takes no offset (on dev too),
#: so a search shows at most this many and the title reads "100+".
_SERVER_CHARACTER_SEARCH_MAX_RESULTS = 100
#: Every window fetch runs in this exclusive worker group (spec 1.5.6).
_LIST_WINDOW_GROUP = "roleplay-list-window"
#: The other kinds' counts for a search the current kind found nothing for
#: run in this exclusive worker group (frame slice B2b, spec 1.5.4). It is
#: never a "rows pending" group: Enter in the search box never waits on it.
_ALSO_IN_GROUP = "roleplay-also-in"
_MAX_CHARACTER_ID = (1 << 63) - 1
PERSONAS_DICTIONARY_IMPORT_MAX_BYTES = 10 * 1024 * 1024
PERSONAS_WORLDBOOK_IMPORT_MAX_BYTES = 10 * 1024 * 1024
# TASK-32806.6: the two importers above cap at 10 MB before reading;
# character-card import read the picked file unbounded. Same ceiling.
PERSONAS_CHARACTER_IMPORT_MAX_BYTES = 10 * 1024 * 1024
_PERSONAS_CHARACTER_IMPORT_WORKER_GROUP = "personas-character-import"
_CHARACTER_TTS_WORKER_GROUP = "personas-character-tts"
_CHARACTER_TTS_LOADING_COPY = "Loading voice profiles…"
_CHARACTER_TTS_DISABLED_COPY = "Save/reopen before assigning."
_CHARACTER_TTS_CHANGED_COPY = "Voice profiles changed; reselect to retry."


class CharacterConversationLinkOutcome(str, Enum):
    """Disposition of a pending Roleplay deep link."""

    ABSENT = "absent"
    APPLIED = "applied"
    REJECTED = "rejected"
    DEFERRED = "deferred"


def _whole_count(value: Any) -> int | None:
    """A book's entry count as a number, or None when the record's value is not one.

    Dev only formatted the value; B2a's plural scents need a number, and one
    odd value must not fail the whole book list (B2a's final review, M10).
    """
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


# The 2:4:2 split needs its min-widths ($ds-size-24/-40/-30 for library, work
# area, inspector in css/components/_agentic_terminal.tcss) plus the
# workbench's 4 border and padding cells; narrower is compact (test-pinned).
PERSONAS_COMPACT_WORKBENCH_MAX_WIDTH = 24 + 40 + 30 + 4 - 1
# Compact 3-pane min-widths sum to 16 + 34 + 22 + 4 = 76; collapse to single-pane
# at <= 75 cols so 61..75 cols never blow out horizontally, keeping 80 cols 3-pane.
PERSONAS_NARROW_WORKBENCH_MAX_WIDTH = 75
PERSONAS_LIBRARY_RAIL_HANDLE_WIDTH = 13
PERSONAS_INSPECTOR_RAIL_HANDLE_WIDTH = 11


class _HeaderBlockedChip(FittedText):
    """Keyboard-focusable header chip that opens chat provider settings (RP-12)."""

    can_focus = True

    def on_key(self, event: Key) -> None:
        if event.key in ("enter", "space") and self.display:
            event.stop()
            event.prevent_default()
            preview = getattr(self.screen, "preview", None)
            if preview is not None:
                preview.open_provider_settings(defaults_key="chat_defaults")


def _mode_chip_label(mode: str, *, active: bool) -> str:
    """Return a mode chip label with an active marker for NO_COLOR clarity."""
    label = MODE_LABELS.get(mode, mode)
    if mode in _COMING_SOON_MODES:
        label = f"{label} · soon"
    if not active:
        return label
    marker = "*" if resolve_glyph("▸") == ">" else "•"
    return f"{marker} {label}"


#: Center-area widgets toggled by ``_show_center``.
_CHARACTER_DEEP_LINK_RECOVERY_ID = "#personas-character-link-recovery"
_CENTER_VIEW_IDS: tuple[str, ...] = (
    "#personas-dictionary-detail",
    "#personas-lore-detail",
    "#ccp-character-card-view",
    "#ccp-character-editor-view",
    "#ccp-persona-card-view",
    "#ccp-persona-editor-view",
    _CONVERSATION_VIEW_ID,
    _CHARACTER_DEEP_LINK_RECOVERY_ID,
    "#personas-mode-placeholder",
    "#personas-characters-empty",
)

# TASK-31215: the four expensive center bodies keep their established root IDs,
# while these stable lightweight slots preserve the detail stack's document
# order before a workflow first needs them.
_DEMAND_CENTER_VIEW_ROOTS: dict[str, str] = {
    "character-editor": "#ccp-character-editor-view",
    "persona-editor": "#ccp-persona-editor-view",
    "dictionary-detail": "#personas-dictionary-detail",
    "lore-detail": "#personas-lore-detail",
}
_DEMAND_CENTER_VIEW_SLOTS: dict[str, str] = {
    "character-editor": "#personas-character-editor-slot",
    "persona-editor": "#personas-persona-editor-slot",
    "dictionary-detail": "#personas-dictionary-detail-slot",
    "lore-detail": "#personas-lore-detail-slot",
}


class _CenterViewMountUnavailable(RuntimeError):
    """Signal that a restore should retain its intent after a transient mount failure."""


class PersonasScreen(BaseAppScreen):
    """Characters, personas, dictionaries, and behavior profiles."""

    # Escape/Ctrl+S deliberately do NOT use priority=True: on Textual 8.2.7
    # neither Input nor TextArea (with the default tab_behavior="focus")
    # consumes those keys, so they bubble from the editor fields to this
    # screen's bindings; the actions are strict no-ops outside their contexts.
    # Esc inside an editor TextArea is cancel-with-guard by design (the
    # unsaved-changes dialog prompts before anything is discarded).
    BINDINGS = [
        *BaseAppScreen.BINDINGS,
        Binding(
            "f6", "focus_next_workbench_pane", "Next pane", show=False, priority=True
        ),
        Binding(
            "shift+f6",
            "focus_previous_workbench_pane",
            "Previous pane",
            show=False,
            priority=True,
        ),
        Binding("ctrl+n", "personas_new", "New"),
        Binding("ctrl+f", "personas_search", "Search"),
        Binding("ctrl+enter", "personas_attach", "Send to Console draft"),
        Binding("ctrl+s", "personas_save", "Save", show=False),
        Binding("escape", "personas_escape", "Back", show=False),
        # Single-letter mode keys mirror the mode strip order (MODE_CHIP_ORDER
        # + MODE_HOTKEYS), per ADR-299 rule 3 / ADR-152. The ctrl+1..4 chords
        # these replaced shadowed the app-global shell destination hotkeys on
        # this screen, making the nav bar's ⌃1..⌃3 labels lie here.
        *[
            Binding(
                key,
                f"personas_mode('{mode}')",
                MODE_LABELS.get(mode, mode),
                show=False,
            )
            for key, mode in zip(MODE_HOTKEYS, MODE_CHIP_ORDER)
        ],
        # [ / ] cycle the mode strip. They are printable keys, so text widgets
        # consume them as input first; they only act from list/button focus.
        Binding(
            "left_square_bracket", "personas_mode_cycle(-1)", "Prev mode", show=False
        ),
        Binding(
            "right_square_bracket", "personas_mode_cycle(1)", "Next mode", show=False
        ),
    ]
    _WORKBENCH_FOCUS_TARGETS = (
        WorkbenchPaneTarget(
            "personas-library-rail-handle",
            ("personas-library-rail-open",),
        ),
        WorkbenchPaneTarget(
            "personas-library-pane",
            (
                "personas-library-rows",
                "personas-library-search",
                "personas-library-rail-collapse",
                "personas-library-new",
            ),
        ),
        WorkbenchPaneTarget(
            "personas-work-area",
            (
                "personas-conversation-resume",
                "personas-card-edit-character",
                "personas-card-edit-persona",
                "personas-char-editor-name",
                "personas-editor-name",
                "personas-dict-entries-table",
                "personas-lore-entries-table",
                "personas-preview-toggle",
                "personas-preview-input",
            ),
        ),
        WorkbenchPaneTarget(
            "personas-inspector-pane",
            (
                "personas-conversations-list",
                "personas-inspector-rail-collapse",
                "personas-attach-to-console",
            ),
        ),
        WorkbenchPaneTarget(
            "personas-inspector-rail-handle",
            ("personas-inspector-rail-open",),
        ),
    )

    # Baseline workbench geometry so the screen renders correctly even without
    # the app stylesheet (e.g. harness tests). The agentic-terminal TCSS uses
    # equal-specificity selectors and takes precedence when loaded.
    BUNDLED_CSS = """
    PersonasScreen { background: $background; }
    #personas-mode-strip { height: 1; min-height: 1; padding: 0 1; overflow: hidden; }
    #personas-mode-label { width: 8; min-width: 8; height: 1; min-height: 1; }
    Button.personas-mode-chip { width: auto; min-width: 0; height: 1; min-height: 1; padding: 0 1; border: none; }
    .personas-mode-chip.is-active { border: none; text-style: bold reverse; }
    #personas-workbench { height: 1fr; min-height: 10; padding: 1; }
    #personas-workbench .destination-workbench-pane { min-width: 0; height: 100%; min-height: 6; padding: 0 1; }
    #personas-library-pane, #personas-inspector-pane { width: 2fr; }
    #personas-work-area { width: 4fr; min-width: 40; }
    #personas-workbench.personas-workbench-compact { padding: 0; }
    #personas-library-pane.personas-workbench-compact-pane { width: 1fr; min-width: 16; padding: 0 1; }
    #personas-work-area.personas-workbench-compact-pane { width: 3fr; min-width: 34; padding: 0 1; }
    #personas-inspector-pane.personas-workbench-compact-pane { width: 1fr; min-width: 22; padding: 0 1; }
    #personas-detail-stack { width: 100%; height: 1fr; min-height: 0; }
    #personas-character-editor-slot, #personas-persona-editor-slot, #personas-dictionary-detail-slot, #personas-lore-detail-slot { width: 100%; height: 100%; min-height: 6; }
    #personas-characters-empty { width: 1fr; height: 1fr; content-align: left top; text-align: left; padding: 1 2; color: $text-muted; }
    #personas-library-rows { height: 1fr; min-height: 1; }
    #personas-conversation-actions { height: auto; min-height: 0; width: 100%; }
    #personas-conversation-actions Button { min-width: 0; height: 3; margin: 0; }
    #personas-conversation-resume, #personas-conversation-continue-console, #personas-conversation-navigation-actions { width: 100%; height: 3; }
    #personas-conversation-navigation-actions Button { width: 1fr; }
    #personas-character-attachments { height: auto; width: 100%; }
    """

    def __init__(self, app_instance: Any, **kwargs: Any) -> None:
        super().__init__(app_instance, "personas", **kwargs)
        initial_runtime_source = "local"
        for attribute in ("runtime_backend", "current_runtime_backend"):
            candidate = getattr(app_instance, attribute, None)
            if isinstance(candidate, str) and candidate in {"local", "server"}:
                initial_runtime_source = candidate
                break
        self.runtime_backend = initial_runtime_source
        self.state = PersonasWorkbenchState(runtime_source=initial_runtime_source)
        # A selection + preview snapshot captured by save_state() before a
        # navigation round-trip (task-434); consumed once by
        # _apply_pending_restore() at the end of on_mount.
        self._pending_restore: dict | None = None
        self._edit_mode: str = "view"
        self._guard_active: bool = False
        self._center_view_lifecycle_generation = 0
        self._center_view_mount_locks = {
            view_key: asyncio.Lock() for view_key in _DEMAND_CENTER_VIEW_ROOTS
        }
        self._ready_center_views: dict[str, Widget] = {}
        # Refuse-reentry flag for the import/export file dialogs. Cancelling
        # an in-flight dialog worker (exclusive=True) would orphan its modal:
        # on Textual 8.2.8 push_screen_wait shields the result future, so the
        # dialog stays open and closes cleanly, but nothing reads its answer.
        # So a second request is ignored instead (TASK-39146).
        self._io_dialog_active: bool = False
        # The one Import picker's worker is running (frame slice B2b): a
        # second Import says an import is in progress.
        self._roleplay_import_running: bool = False
        # The list the running Also in count was started for (``_start_also_in``).
        self._also_in_fence: frame_state.ListFence | None = None
        # The New chooser is open (frame slice B2b).
        self._new_chooser_open: bool = False
        # Bumped by every guarded transition, kind switch, create and item
        # load; with the list's cursor moves it says whether a newer intent
        # arrived since an import's picker opened (frame slice B2b).
        self._import_intent: int = 0
        # Bumped by every user change to the list (search typing, kind switch,
        # sort cycle, tag pick, Escape's clear): a landing restores the search
        # it cleared only when none came after (TASK-33910.51).
        self._list_state_changes: int = 0
        # Same refuse-reentry idiom for the delete confirmation dialog.
        self._delete_dialog_active: bool = False
        self._character_editor_generation: int = 0
        self._actor_pack_generation: int = 0
        self._actor_pack_session: _ActorPackCreateSession | None = None
        self._actor_pack_operation_task: asyncio.Task[Any] | None = None
        self._actor_pack_cancel_event: threading.Event | None = None
        self._actor_pack_portrait_generation: int = 0
        self._actor_pack_export_operation: int | None = None
        self._actor_pack_export_authority: _ActorPackExportUIAuthority | None = None
        self._actor_pack_import_operation: int | None = None
        self._actor_pack_import_review: ActorPackImportReview | None = None
        # Image-gen P3 Task 3: (character_id, state) pairs with an expression
        # generation worker currently in flight - refuses a re-entrant
        # generate click for the same slot rather than racing two writes.
        # Task 4 widens the key: the avatar state's character_id may be
        # ``None`` (an unsaved character - avatar generation is allowed
        # pre-save), and a Generate-all sweep additionally claims the
        # ``"all"`` pseudo-state for its own single-flight guard.
        self._expression_generate_inflight: set[tuple[int | None, str]] = set()
        # Image-gen P3 Task 4: the style template picked via the "Style…"
        # button, applied to every subsequent avatar/expression generation
        # until changed. ``None`` means no style (plain prompt composition).
        self._expression_generate_style: GenerationTemplate | None = None
        self._visual_identity_authoring: _VisualIdentityAuthoringState | None = None
        self._visual_identity_operation_task: asyncio.Task[Any] | None = None
        self._visual_identity_operation_event: threading.Event | None = None
        self._visual_identity_publication_inflight: bool = False
        self._visual_identity_pending: dict = {}
        self._visual_identity_retained_errors: list = []
        self._persona_shared_visual_identity_authority: (
            LocalPersonaVisualIdentityAuthority | None
        ) = None
        self._persona_shared_visual_identity_authoring: (
            _PersonaSharedVisualIdentityAuthoringState | None
        ) = None
        self._persona_shared_visual_identity_operation_task: (
            asyncio.Task[Any] | None
        ) = None
        self._persona_shared_visual_identity_operation_event: threading.Event | None = (
            None
        )
        self._persona_shared_visual_identity_publication_inflight = False
        self._persona_visual_authoring: _PersonaVisualAuthoringState | None = None
        self._persona_visual_generation = 0
        self._persona_visual_pending = 0
        self._persona_visual_retained_cleanup: list[object] = []
        self._persona_visual_persistence_error: str | None = None
        self._persona_visual_operation_task: asyncio.Task[Any] | None = None
        self._persona_visual_operation_event: threading.Event | None = None
        self._persona_visual_publication_inflight = False
        self._profile_save_inflight: bool = False
        self._profile_save_operation_inflight: bool = False
        self._profile_save_completion: asyncio.Future[None] | None = None
        self._persona_buddy_session_generation: int = 0
        # Mirrors _profile_save_inflight for the character editor: guards
        # against a re-entrant Save (double-click/Ctrl+S) while an earlier
        # save for this session is still persisting.
        self._character_save_inflight: bool = False
        # TASK-32954 final review I1: character ids the Console changed while
        # this editor held unsaved edits. The first Save of such an id is
        # refused (it would silently overwrite the Console's version); the
        # second, deliberate Save proceeds. Cleared when the character loads.
        self._console_changed_character_ids: set[str] = set()
        self._character_save_worker_handle: Any | None = None
        self._actor_pack_save_worker_handle: Any | None = None
        # ``_characters`` now holds only the CURRENT page of the library, not
        # the whole (capped) list; ``_character_total`` is the full-library
        # count for the active (search, tag) filter, cached under
        # ``_count_cache_key`` so page-nav/sort reuse it and only a filter
        # change recomputes it.
        self._characters: list[dict] = []
        self._selected_server_character: tuple[str, dict] | None = None
        self._character_total: int = 0
        # False while a server total is not known ("100+", spec 1.5.6).
        self._character_total_known: bool = True
        # The unfiltered COUNT, the title's "of M" while a search or tag
        # narrows the list; None until known (spec 1.5.1).
        self._character_unfiltered_total: int | None = None
        # The server's last unfiltered (server id, total, known): a server
        # search's "of M" (TASK-33910.37). Dev showed a bare count.
        self._server_unfiltered_total: tuple[str | None, int, bool] | None = None
        # The last character reload failed: the title reads "(?)" (spec 1.4.2).
        self._character_list_failed: bool = False
        # The items list's window state, shared with the list (TASK-33910.34):
        # the page generation, the fence of the list the loaded rows belong
        # to, rows past the loaded end, the owed End or load-through and the
        # reload a leave leaves for the return (spec 1.5.6).
        self._window_state = frame_state.ListWindowState()
        self._count_cache_key: tuple | None = None
        self._character_tags: list[str] = []
        self._profiles: list[dict] = []
        self._profile_total: int = 0
        self._dictionaries_cache: list[dict] = []
        self._dictionary_total = 0
        self._dictionary_matched = 0
        self._selected_dictionary_version: int | None = None
        self._lore_books_cache: list[dict] = []
        self._dictionary_lore_request_generation: int = 0
        # Full record + entries for the currently-selected lore book, kept in
        # memory so Try-it can build a WorldInfoProcessor without a re-fetch.
        self._selected_lore_book: dict | None = None
        self._selected_lore_entries: list[dict] = []
        self._selected_lore_book_version: int | None = None
        self._lore_settings_save_worker_handle: Worker[None] | None = None
        self._lore_settings_save_started = False
        self._dictionary_settings_save_completion: asyncio.Future[None] | None = None
        self._dictionary_settings_save_inflight = False
        self._last_focused_roleplay_widget_id: str | None = None
        self._named_list_sort_explicit = False
        self._profile_lookup_recovery_state: DestinationRecoveryState | None = None
        self._search_debounce_timer: Timer | None = None
        #: Bumped by every set and cancel of the search timer: a callback
        #: delivered for a superseded or stopped timer carries an old serial.
        self._search_timer_serial = 0
        self._conversation_search_debounce_timer: Timer | None = None
        self._console_readiness_poll_timer: Timer | None = None
        self._console_readiness_block_reason: str | None = None
        self._console_handoff_readiness_gate: tuple[Any, ...] | None = None
        self._header_inputs: frame_state.RoleplayHeaderInputs | None = None
        self._character_tts_request_generation = 0
        self._character_tts_snapshot: _CharacterTTSControlSnapshot | None = None
        self._character_tts_presentation = CharacterTTSPresentationState.disabled()
        self._character_tts_profile_suggestion: CharacterTTSProfileSuggestion | None = (
            None
        )
        self._character_tts_suggestion_focus_pending = False
        # Serializes library renders: the pane's update_rows has two
        # suspension points, so interleaved renders could double-mount rows.
        self._render_lock = asyncio.Lock()
        self._workbench_compact: bool | None = None
        self._workbench_narrow: bool | None = None
        self._compact_active_pane = "work"
        self._library_rail_collapsed: bool = False
        self._inspector_rail_collapsed: bool = False
        # Set by restore_state when the mount carries saved navigation state:
        # a Console -> back round-trip keeps its own selection semantics
        # (restored, or deliberately cleared), so first-paint auto-select
        # (F-031) must not fire on those mounts.
        self._restored_from_saved_state: bool = False
        # F-040: the library pane's marked rows ((kind, item_id, name)
        # triples) driving bulk Delete/Export; kept in step via
        # PersonaMarksChanged.
        self._marked_rows: tuple[tuple[str, str, str], ...] = ()
        self.character_handler = CCPCharacterHandler(self)
        self.persona_handler = CCPPersonaHandler(self)
        self.conversations = PersonasConversationsController(self)
        self._pending_character_conversation_link: (
            RoleplayCharacterConversationLink | None
        ) = None
        self._character_conversation_return_target = None
        self._pending_character_return_focus_id: str | None = None
        self.preview = PersonasPreviewController(self)
        setup_ccp_enhancements(self)

    def apply_navigation_context(self, context: Mapping[str, object]) -> None:
        """Accept one bounded Voice Profile suggestion without assigning it."""

        from ..Navigation.character_conversation_navigation import (
            deserialize_roleplay_character_conversation_link,
        )

        if isinstance(context, Mapping) and set(context) == {
            ROLEPLAY_NAV_CONTEXT_CHARACTER_CONVERSATION
        }:
            payload = context.get(ROLEPLAY_NAV_CONTEXT_CHARACTER_CONVERSATION)
            if isinstance(payload, Mapping):
                try:
                    self._pending_character_conversation_link = (
                        deserialize_roleplay_character_conversation_link(payload)
                    )
                except (TypeError, ValueError):
                    logger.warning("Rejected invalid Roleplay conversation deep link")
            return
        if isinstance(context, Mapping) and set(context) == {
            CHARACTER_NAV_CONTEXT_RETURN_FOCUS
        }:
            focus_id = context.get(CHARACTER_NAV_CONTEXT_RETURN_FOCUS)
            if isinstance(focus_id, str) and re.fullmatch(
                r"[A-Za-z][A-Za-z0-9_-]{0,127}", focus_id
            ):
                self._pending_character_return_focus_id = focus_id
            return

        if not isinstance(context, Mapping) or set(context) != {
            "view",
            "voice_profile_suggestion",
        }:
            return
        suggestion = context.get("voice_profile_suggestion")
        if (
            context.get("view") != "characters"
            or type(suggestion) is not CharacterTTSProfileSuggestion
        ):
            return
        self._character_tts_profile_suggestion = suggestion
        self._character_tts_suggestion_focus_pending = True
        if self.is_mounted and self.state.active_mode != "characters":
            self.run_worker(
                self._apply_mode("characters"),
                group="personas_voice_profile_handoff",
                exclusive=True,
                exit_on_error=False,
            )

    def _clear_character_tts_profile_suggestion(self) -> None:
        """Drop only transient handoff guidance, never persisted assignment."""

        self._character_tts_profile_suggestion = None
        self._character_tts_suggestion_focus_pending = False

    # ===== Compose =====

    def compose_content(self) -> ComposeResult:
        """Compose the Personas destination shell and workbench rails.

        Returns:
            Textual compose result for the Personas content tree.
        """
        with Vertical(id="personas-shell"):
            yield DestinationHeader(
                frame_state.initial_header_state(
                    self.state.active_mode, self.state.runtime_source
                ),
                before_status=Widget(
                    FittedText(
                        fit=frame_state.fit_header_item, id="personas-header-item"
                    ),
                    FittedText(hide_when_empty=True, id="personas-header-unsaved"),
                    _HeaderBlockedChip(
                        hide_when_empty=True, id="personas-header-blocked"
                    ),
                    id="personas-header-tail",
                ),
                id="personas-header",
                classes="personas-header-inline",
            )
            # F-033: one line carries both the mode descriptor and the live
            # item count - the old standalone status strip ("Characters: N")
            # and the library pane's duplicate count line are retired.
            yield Static(
                self._purpose_line_text(),
                id="personas-purpose",
                classes="destination-purpose",
            )
            with DestinationModeStrip(
                id="personas-mode-strip", classes="destination-mode-strip"
            ):
                yield Static(
                    "Modes:", id="personas-mode-label", classes="destination-section"
                )
                for index, mode in enumerate(MODE_CHIP_ORDER):
                    active = mode == self.state.active_mode
                    classes = "personas-mode-chip"
                    if active:
                        classes = f"{classes} is-active"
                    label = _mode_chip_label(mode, active=active)
                    yield Button(
                        label,
                        id=f"personas-mode-{mode}",
                        classes=classes,
                        # F-038: the chip tooltip discloses its mode key
                        # (the binding mirrors the strip order via
                        # MODE_HOTKEYS).
                        tooltip=(
                            f"{self._mode_descriptor_text(mode)} ({MODE_HOTKEYS[index]})"
                        ),
                    )
            with Horizontal(
                id="personas-workbench", classes="ds-panel destination-workbench"
            ):
                library_handle = DestinationRailHandle(
                    label="Library",
                    button_id="personas-library-rail-open",
                    badge_id="personas-library-rail-badge",
                    side="left",
                    open_tooltip="Open Library rail",
                    id="personas-library-rail-handle",
                )
                library_handle.add_class("w-13")
                library_handle.styles.min_width = PERSONAS_LIBRARY_RAIL_HANDLE_WIDTH
                library_handle.styles.max_width = PERSONAS_LIBRARY_RAIL_HANDLE_WIDTH
                if not self._library_rail_collapsed:
                    library_handle.display = False
                yield library_handle

                library_pane = PersonasLibraryPane(
                    window_state=self._window_state,
                    id="personas-library-pane",
                    classes="destination-workbench-pane",
                )
                if self._library_rail_collapsed:
                    library_pane.display = False
                yield library_pane

                with Vertical(
                    id="personas-work-area", classes="destination-workbench-pane"
                ):
                    # F-039: the preview toggle anchors the TOP of the center
                    # canvas (immediately above the detail stack) so the
                    # affordance reads as the canvas's own section instead of
                    # a bar stranded at the work-area bottom.
                    yield PersonasPreviewPane(id="personas-preview-pane")
                    # The center canvas is ONE scrollable column
                    # (task-2231): the visible center view (e.g. the
                    # character card) fills the viewport first, and the
                    # character-attachment sections flow below it in
                    # document order - the user scrolls down to them.
                    # Collapsed sections cost one line each, so the card
                    # keeps the whole viewport by default. (This replaced
                    # the old bottom-docked wrapper, which let the two
                    # empty panels displace the card at 100x30 and left a
                    # dead void between them at 170x50.)
                    # TASK-31215: stable, zero-demand slots preserve the
                    # historical document order while their four expensive
                    # bodies remain absent until a workflow first needs one.
                    detail_stack = VerticalScroll(id="personas-detail-stack")
                    detail_stack.can_focus = False
                    with detail_stack:
                        yield PersonasCharacterCardWidget()
                        character_editor_slot = Vertical(
                            id="personas-character-editor-slot"
                        )
                        character_editor_slot.display = False
                        character_editor_slot.add_class("w-full")
                        yield character_editor_slot
                        with Vertical(id="personas-character-attachments"):
                            yield PersonasCharacterDictionariesWidget()
                            yield PersonasCharacterWorldBooksWidget()
                        yield PersonaProfileCardWidget()
                        persona_editor_slot = Vertical(
                            id="personas-persona-editor-slot"
                        )
                        persona_editor_slot.display = False
                        persona_editor_slot.add_class("w-full")
                        yield persona_editor_slot
                        with Vertical(id="personas-conversation-actions"):
                            yield Button(
                                "Resume chat",
                                id="personas-conversation-resume",
                                classes="console-action-primary",
                            )
                            yield Button(
                                # task-2232: the one secondary CTA verbatim -
                                # continue_in_console stages the transcript as
                                # a draft handoff (no auto-send).
                                "Send transcript to Console draft",
                                id="personas-conversation-continue-console",
                                classes="console-action-secondary",
                            )
                            with Horizontal(
                                id="personas-conversation-navigation-actions"
                            ):
                                yield Button(
                                    "Back to conversations",
                                    id="personas-conversation-back",
                                    classes="console-action-subdued personas-conversation-navigation-action",
                                )
                                yield Button(
                                    "Open in Library",
                                    id="personas-conversation-open-library",
                                    classes="console-action-subdued personas-conversation-navigation-action",
                                )
                        dictionary_detail_slot = Vertical(
                            id="personas-dictionary-detail-slot"
                        )
                        dictionary_detail_slot.display = False
                        dictionary_detail_slot.add_class("w-full")
                        yield dictionary_detail_slot
                        lore_detail_slot = Vertical(id="personas-lore-detail-slot")
                        lore_detail_slot.display = False
                        lore_detail_slot.add_class("w-full")
                        yield lore_detail_slot
                        yield PersonasConversationTranscriptWidget()
                        yield Static(
                            self._mode_placeholder_text("prompts"),
                            id="personas-mode-placeholder",
                        )
                        yield Static(
                            _CHARACTERS_EMPTY_GUIDANCE,
                            id="personas-characters-empty",
                            markup=True,
                        )
                        recovery = Vertical(id="personas-character-link-recovery")
                        recovery.display = False
                        with recovery:
                            yield Static(
                                "The requested character conversation is unavailable.",
                                id="personas-character-link-recovery-copy",
                            )
                            yield Button(
                                "Retry / Refresh",
                                id="personas-character-link-retry",
                            )
                    tryit = PersonasDictionaryTryItWidget(id="personas-dict-tryit")
                    tryit.display = False
                    yield tryit
                    lore_tryit = PersonasLoreTryItWidget(id="personas-lore-tryit")
                    lore_tryit.display = False
                    yield lore_tryit

                inspector_pane = PersonasInspectorPane(
                    id="personas-inspector-pane",
                    classes="destination-workbench-pane ds-inspector",
                )
                if self._inspector_rail_collapsed:
                    inspector_pane.display = False
                yield inspector_pane

                inspector_handle = DestinationRailHandle(
                    label="Inspector",
                    button_id="personas-inspector-rail-open",
                    badge_id="personas-inspector-rail-badge",
                    side="right",
                    open_tooltip="Open Inspector rail",
                    id="personas-inspector-rail-handle",
                )
                inspector_handle.add_class("w-11")
                inspector_handle.styles.min_width = PERSONAS_INSPECTOR_RAIL_HANDLE_WIDTH
                inspector_handle.styles.max_width = PERSONAS_INSPECTOR_RAIL_HANDLE_WIDTH
                if not self._inspector_rail_collapsed:
                    inspector_handle.display = False
                yield inspector_handle

    # ===== State persistence (task-434) =====
    #
    # A Personas -> Console -> back round-trip pushes/pops this screen, and
    # ``BaseAppScreen``'s default save_state/restore_state only round-trips
    # ``self.state_data`` (empty for this screen). Capture the workbench
    # selection (``PersonasWorkbenchState``) and the ephemeral preview
    # (greeting + turns, which live outside ``self.state``) so both survive.

    def has_unsaved_editor_state(self) -> bool | None:
        """True for unsaved authoring; None otherwise, for the backup probe.

        Not every editor here has a read-only baseline, so nothing unsaved
        found is not yet proof of none (TASK-41049).
        """
        return (
            self.state.has_unsaved_changes
            or self._persona_visual_has_unsaved_authoring()
            or self._visual_identity_has_unsaved_authoring()
            or None
        )

    def save_state(self) -> dict:
        """Snapshot the workbench selection and preview for a later restore."""
        state = dict(super().save_state() or {})
        state["personas_workbench"] = dataclasses.asdict(self.state)
        preview = getattr(self, "preview", None)
        if preview is not None:
            greeting = ""
            try:
                greeting = self.query_one(PersonasPreviewPane).greeting_text
            except QueryError:
                # Tolerate a save requested before/around the pane's lifetime.
                pass
            state["personas_preview"] = {
                "greeting": greeting,
                "history": [dict(m) for m in preview.history],
                "seeded_for": preview.seeded_for,
                "greeting_index": preview._current_greeting_index,
            }
        return state

    def restore_state(self, state: dict) -> None:
        """Seed ``self.state`` and stash the deferred re-selection payload.

        Runs before this (fresh) screen mounts, so it only seeds state here;
        the actual re-selection is applied by ``_apply_pending_restore`` once
        the screen (and its widgets) exist.

        All chip modes restore (F-040): a saved non-Characters mode seeds
        ``self.state`` here and ``_apply_pending_restore`` runs the full
        ``_apply_mode`` for it before re-selecting, so the mode's library
        rows and mode-specific panes are live when the selection lands.

        The round-trip flag is set only for payloads that can resolve (a
        saved chip mode). An invalid payload, or one whose selection later
        fails to apply, leaves the flag False so first-paint auto-select
        (F-031) still rescues the mount instead of showing a dead paint.
        """
        super().restore_state(state)
        if not isinstance(state, dict):
            self._pending_restore = None
            self._restored_from_saved_state = False
            return
        wb = state.get("personas_workbench")
        # Only a payload that can actually resolve (a saved chip mode) counts
        # as a navigation round-trip. An invalid/unsupported payload is not a
        # restore at all, so first-paint auto-select (F-031) still fires -
        # otherwise a stale saved state would land the user on the dead
        # no-selection paint. A payload that then FAILS to apply its
        # selection clears the flag again in _apply_pending_restore below.
        self._restored_from_saved_state = (
            isinstance(wb, dict) and wb.get("active_mode") in MODE_CHIP_ORDER
        )
        if self._restored_from_saved_state:
            names = {f.name for f in dataclasses.fields(PersonasWorkbenchState)}
            self._advance_persona_buddy_session()
            self.state = PersonasWorkbenchState(
                **{k: v for k, v in wb.items() if k in names}
            )
            self._pending_restore = (
                {
                    "kind": self.state.selected_entity_kind,
                    "id": self.state.selected_entity_id,
                    "name": self.state.selected_entity_name,
                    "preview": state.get("personas_preview"),
                }
                if self.state.selected_entity_id
                else None
            )
        else:
            self._pending_restore = None

    async def _apply_pending_restore(self) -> None:
        """Re-apply a selection saved before a navigation round-trip (task-434)."""
        pending = getattr(self, "_pending_restore", None)
        if not pending or not pending.get("id"):
            return
        kind = pending.get("kind")
        entity_id = str(pending["id"])
        name = str(pending.get("name") or "")
        try:
            # F-040: a saved non-Characters mode needs its full mode apply
            # (library rows, Try-It panes, preview visibility) before the
            # selection lands; ``switch_mode`` inside clears the seeded
            # selection, which the dispatch below re-establishes.
            saved_mode = self.state.active_mode
            if saved_mode != "characters" and saved_mode in MODE_CHIP_ORDER:
                await self._apply_mode(saved_mode)
            if kind == "character":
                await self._select_character(
                    entity_id, name, restore_preview=pending.get("preview")
                )
            elif kind == "persona":
                await self._select_profile(entity_id, name)
            elif kind == "dictionary":
                await self._select_dictionary(
                    entity_id, name, raise_on_mount_failure=True
                )
            elif kind == "lore":
                await self._select_lore_entry(
                    entity_id, name, raise_on_mount_failure=True
                )
            self._pending_restore = None
        except _CenterViewMountUnavailable:
            # A missing record is terminal in the existing selection paths,
            # but a failed Textual mount is transient. Keep the exact payload
            # so an explicit retry can replay it instead of misclassifying the
            # entity as deleted.
            return
        except Exception:
            self._pending_restore = None
            # A stale/deleted entity must degrade to a fully cleared selection,
            # not just a blank center: leaving self.state's selection populated
            # would let _console_action_allowed() keep attach/Start-Chat wrongly
            # enabled and the inspector showing a stale selection. The flag is
            # cleared too: this restore produced nothing, so the mount falls
            # back to first-paint auto-select (F-031) instead of a dead paint.
            logger.opt(exception=True).warning(
                f"Could not restore Personas selection {kind}/{entity_id}; "
                "clearing selection."
            )
            self._advance_persona_buddy_session()
            self.state.clear_selection()
            self._restored_from_saved_state = False
            try:
                await self.query_one(PersonasInspectorPane).clear_selection()
            except QueryError:
                pass
            self._show_center(None)
            self._sync_title_and_console_actions()

    async def _auto_select_first_library_row(self) -> None:
        """Select the first library row on a fresh first paint (F-031).

        A non-empty library that opens with nothing selected paints a void
        center and a disabled inspector; selecting the first row wakes the
        card, actions, and preview instead. Skipped when a selection already
        exists (including a successful restore), on navigation
        round-trips (``restore_state`` payloads keep their own selection
        semantics, even the deliberately-cleared fallbacks), and while a
        dialog or another screen is on top of this one. Runs the exact
        ``_select_character`` path a row click takes, and never moves focus,
        so the focus-steal guards are not involved. Mode switches
        deliberately do NOT auto-select - this is a mount-time onboarding
        behavior only.
        """
        if self._restored_from_saved_state:
            return
        if self._character_tts_profile_suggestion is not None:
            return
        if self.state.selected_entity_id:
            return
        # A fast user can start authoring while the initial library worker is
        # still settling. Never let its onboarding auto-selection replace that
        # newer editor session (demand mounting makes this race easier to hit).
        if self._edit_mode != "view":
            return
        # TASK-47842: nor behind a dialog opened before the load finished.
        if not self.is_active:
            return
        if self.state.active_mode != "characters":
            return
        first = next((r for r in self._characters if r.get("id") is not None), None)
        if first is None:
            return
        try:
            await self._select_character(
                str(first["id"]), str(first.get("name") or "Unnamed")
            )
        except Exception:
            # Auto-select is an onboarding convenience; a row that fails to
            # load must degrade to the pre-selection guidance, never break
            # the mount worker.
            logger.opt(exception=True).warning(
                "Personas first-paint auto-select failed; leaving no selection."
            )
            return
        # _select_character runs outside _run_guarded here, so re-register
        # the header/footer/console-action sync it normally gets from the
        # guarded wrapper - the footer attach hint and header status must
        # reflect the auto-selected row on first paint.
        self._sync_title_and_console_actions()

    def on_mount(self) -> None:
        """Paint the shell now, load the library after (TASK-1320).

        Synchronous by design. Mounting is awaited by the app's own navigation
        handler, so awaiting the character read here ran it on the App's message
        pump -- and `refresh_character_list()` reads every character through the
        blocking `fetch_all_characters()`, so the app stopped responding
        entirely until the library came back.

        Everything that only arranges already-composed widgets stays here, so
        the screen is laid out and readable immediately. Only the library read
        and what genuinely depends on it is deferred, in its original order --
        including the loading-manager setup, which the library read follows.

        No super().on_mount(): the dispatcher already invokes
        BaseAppScreen.on_mount separately for this Mount event.
        """
        self._sync_responsive_workbench()
        self._sync_personas_rails()
        self._set_persona_editor_runtime_source(self.persona_handler.current_mode())
        self._update_title()
        self.query_one(PersonasLibraryPane).set_mode(self.state.active_mode)
        self._sync_local_character_actions()
        self._show_center(None)
        self._console_readiness_poll_timer = self.set_interval(
            0.25, self._poll_console_handoff_readiness
        )
        self.run_worker(
            self._load_after_mount(),
            group="personas_initial_load",
            # A load failure is a broken screen, never a dead app. Textual
            # defaults this to True, so deferring mount work into a worker would
            # otherwise turn a failed library read into an app exit.
            exit_on_error=False,
            exclusive=True,
        )

    @staticmethod
    def _build_center_view(view_key: str) -> Widget:
        """Construct one heavy Personas center body for first-use mounting."""
        if view_key == "character-editor":
            return PersonasCharacterEditorWidget()
        if view_key == "persona-editor":
            return PersonaProfileEditorWidget()
        if view_key == "dictionary-detail":
            return PersonasDictionaryDetailWidget(id="personas-dictionary-detail")
        if view_key == "lore-detail":
            return PersonasLoreDetailWidget(id="personas-lore-detail")
        raise ValueError(f"Unknown Personas center view: {view_key}")

    def _ready_center_view(self, view_key: str) -> Widget | None:
        """Return a requested heavy root only after successful hydration."""
        if view_key not in _DEMAND_CENTER_VIEW_ROOTS:
            raise ValueError(f"Unknown Personas center view: {view_key}")
        existing = self._ready_center_views.get(view_key)
        if existing is not None and existing.is_mounted:
            return existing
        self._ready_center_views.pop(view_key, None)
        return None

    def _hydrate_center_view(self, view_key: str, view: Widget) -> None:
        """Apply screen-owned retained state before a new body is used."""
        if view_key == "character-editor" and isinstance(
            view, PersonasCharacterEditorWidget
        ):
            for control in view.query(PersonasCharacterTTSWidget):
                control.apply_state(self._character_tts_presentation)
        if view_key == "persona-editor" and isinstance(
            view, PersonaProfileEditorWidget
        ):
            view.set_runtime_source(self.persona_handler.current_mode())

    async def _ensure_center_view(self, view_key: str) -> Widget | None:
        """Mount, hydrate, and cache one heavy center view on first use.

        Concurrent requests for one body serialize through its lock and reuse
        the first successful widget. Failures leave no readiness marker, so a
        later user action can retry. A lifecycle-generation check prevents a
        mount that finishes during teardown from hydrating detached UI.
        """
        if view_key not in _DEMAND_CENTER_VIEW_ROOTS:
            raise ValueError(f"Unknown Personas center view: {view_key}")
        existing = self._ready_center_view(view_key)
        if existing is not None:
            return existing

        async with self._center_view_mount_locks[view_key]:
            existing = self._ready_center_view(view_key)
            if existing is not None:
                return existing

            generation = self._center_view_lifecycle_generation
            body = self._build_center_view(view_key)
            body.display = False
            try:
                slot = self.query_one(_DEMAND_CENTER_VIEW_SLOTS[view_key], Vertical)
                await slot.mount(body)
                if (
                    generation != self._center_view_lifecycle_generation
                    or not self.is_mounted
                    or self._pruning  # TASK-47123: is_mounted never resets.
                    or self._closing
                ):
                    if body.is_mounted:
                        await body.remove()
                    return None
                self._hydrate_center_view(view_key, body)
                slot.display = True
                self._ready_center_views[view_key] = body
                return body
            except asyncio.CancelledError:
                if body.is_mounted:
                    await body.remove()
                raise
            except Exception:
                if body.is_mounted:
                    await body.remove()
                logger.opt(exception=True).warning(
                    "Personas center view mount failed (view_key={}).", view_key
                )
                self._notify("Couldn't open this Personas view. Try again.", "error")
                return None

    async def _load_after_mount(self) -> None:
        """Load the character library once the screen is already on screen."""
        try:
            # task-21106: Actor Pack crash recovery must land before this
            # surface reads persona/library state (the coordinator docstring's
            # "before affected surfaces mount"). Once-per-app-session — the
            # guard lives on the coordinator, so re-mounts are a cached no-op —
            # and off-thread, because a non-trivial recovery does real SQLite.
            ensure_recovery = getattr(
                self.app_instance, "ensure_actor_pack_recovery", None
            )
            if callable(ensure_recovery):
                from ...Widgets.Persona_Widgets.actor_pack_recovery_notice import (
                    show_actor_pack_recovery_notice,
                )

                await asyncio.to_thread(ensure_recovery)
                await show_actor_pack_recovery_notice(self)  # TASK-41114
            loading_manager = getattr(self, "loading_manager", None)
            setup_loading = getattr(loading_manager, "setup", None)
            if callable(setup_loading):
                await setup_loading()
            if self._closed or self._parent is None or self.app.screen is not self:
                return
            if self.state.runtime_source == "server":
                await self._reload_character_page()
            else:
                await self.character_handler.refresh_character_list()
            self._sync_title_and_console_actions()
            deep_link_outcome = await self._apply_pending_character_conversation_link()
            if deep_link_outcome is CharacterConversationLinkOutcome.ABSENT:
                await self._apply_pending_restore()
                await self._auto_select_first_library_row()
            self.call_after_refresh(self._restore_character_return_focus)
        except Exception as exc:
            logger.opt(exception=True).error(
                "Personas initial load failed "
                "(mode={}, runtime_backend={}, exception_category={}).",
                getattr(self.state, "active_mode", None),
                getattr(self.state, "runtime_source", None),
                type(exc).__name__,
            )
            try:
                self.notify("Couldn't load the character library.", severity="error")
            except Exception:
                pass

    async def _apply_pending_character_conversation_link(
        self,
        *,
        refresh_revision: bool = False,
    ) -> CharacterConversationLinkOutcome:
        """Consume one validated deep link only after exact authority revalidation."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        link = self._pending_character_conversation_link
        if link is None:
            return CharacterConversationLinkOutcome.ABSENT
        prior_state = dataclasses.replace(self.state)
        prior_return_target = self._character_conversation_return_target
        prior_query = self.conversations._conversation_query
        prior_requested = self.conversations._requested_conversation_id
        prior_compact_pane = self._compact_active_pane
        prior_browse = {
            "_list_character_id": self.conversations._list_character_id,
            "_conversation_rows": dict(self.conversations._conversation_rows),
            "_conversation_activation_requests": dict(
                self.conversations._conversation_activation_requests
            ),
            "_loaded_conversation_ids": set(
                self.conversations._loaded_conversation_ids
            ),
            "_next_conversation_cursor": self.conversations._next_conversation_cursor,
            "_has_more_conversations": self.conversations._has_more_conversations,
            "_conversation_list_phase": self.conversations._conversation_list_phase,
            "_conversation_list_attempt": self.conversations._conversation_list_attempt,
            "_conversation_page_revision": self.conversations._conversation_page_revision,
            "_conversation_attempt_boundaries": list(
                self.conversations._conversation_attempt_boundaries
            ),
        }
        try:
            db = self._character_db()
            # task-32804.12: these reads ran inline while siblings below already
            # thread the same db -- hop them off the loop too.
            authority_id = await asyncio.to_thread(
                run_finite_local_worker, db.get_local_authority_id
            )
            if authority_id != link.character.data_authority_id:
                self._notify("The active Data Profile changed.", "warning")
                self._show_character_link_recovery("The active Data Profile changed.")
                return CharacterConversationLinkOutcome.REJECTED
            card = await asyncio.to_thread(
                run_finite_local_worker,
                db.get_character_card_by_id, link.character.character_id
            )
            if not card:
                self._notify("The saved character is unavailable.", "warning")
                self._show_character_link_recovery(
                    "The saved character is unavailable."
                )
                return CharacterConversationLinkOutcome.REJECTED
            if link.conversation_id is not None:
                if refresh_revision:
                    link = dataclasses.replace(
                        link,
                        data_revision=await asyncio.to_thread(
                            run_finite_local_worker,
                            db.get_character_conversation_search_revision
                        ),
                    )
                    self._pending_character_conversation_link = link
                problem = await asyncio.to_thread(
                    run_finite_local_worker,
                    self.conversations.exact_link_problem, link
                )
                if problem is not None:
                    self._show_character_link_recovery(problem)
                    return CharacterConversationLinkOutcome.REJECTED
            self.state.runtime_source = "local"
            self.state.active_mode = "characters"
            self.conversations._conversation_query = str(link.query or "").strip()
            if link.conversation_id is not None:
                self.conversations.request_conversation_focus(link.conversation_id)
            await self._select_character(
                str(link.character.character_id),
                str(card.get("name") or "Unnamed"),
            )
            self._character_conversation_return_target = link.return_target
            self.conversations.synchronize_deep_link_query(link.query)
            if link.return_target is not None:
                navigation = self.query_one(
                    "#personas-conversation-navigation-actions", Horizontal
                )
                if not self.query("#personas-conversation-back-source"):
                    await navigation.mount(
                        Button(
                            "Back to Console",
                            id="personas-conversation-back-source",
                            classes="console-action-subdued personas-conversation-navigation-action",
                        )
                    )
            for button in self.query("#personas-conversation-back-source"):
                button.display = link.return_target is not None
            if link.return_target is not None and not self._conversation_preview_is_open():
                self._show_center("#ccp-character-card-view")
            self._sync_responsive_workbench()
            self._sync_conversation_actions_layout(
                self.size.width <= PERSONAS_NARROW_WORKBENCH_MAX_WIDTH
            )
            if (
                link.conversation_id is not None
                and self.size.width <= PERSONAS_NARROW_WORKBENCH_MAX_WIDTH
                and not self.query_one(_CHARACTER_DEEP_LINK_RECOVERY_ID).display
            ):
                self._compact_active_pane = "inspector"
                self._sync_personas_rails()
                self.call_after_refresh(self.conversations.reveal_deep_link_row, link)
            if link.conversation_id is None:
                self._pending_character_conversation_link = None
            return CharacterConversationLinkOutcome.APPLIED
        except Exception:  # noqa: BLE001 - restore browse state after any destination callback failure
            self.state = prior_state
            self._character_conversation_return_target = prior_return_target
            self.conversations.synchronize_deep_link_query(prior_query)
            self.conversations._requested_conversation_id = prior_requested
            self._compact_active_pane = prior_compact_pane
            for attribute, value in prior_browse.items():
                setattr(self.conversations, attribute, value)
            self._show_character_link_recovery(
                "The requested conversation could not be loaded."
            )
            logger.opt(exception=True).warning(
                "Could not apply Roleplay conversation deep link"
            )
            return CharacterConversationLinkOutcome.DEFERRED

    def _show_character_link_recovery(self, copy: str) -> None:
        """Render a stable retry state while retaining the immutable link."""

        self.conversations._requested_conversation_id = None
        try:
            self.query_one("#personas-character-link-recovery-copy", Static).update(
                copy
            )
            self._show_center(_CHARACTER_DEEP_LINK_RECOVERY_ID)
            if self.size.width <= PERSONAS_NARROW_WORKBENCH_MAX_WIDTH:
                self._compact_active_pane = "work"
                self._sync_personas_rails()
            self.query_one("#personas-character-link-retry", Button).focus()
        except QueryError:
            pass

    @on(Button.Pressed, "#personas-character-link-retry")
    async def _retry_character_conversation_link(self, event: Button.Pressed) -> None:
        """Retry one retained link against freshly-read authority/card state."""

        event.stop()
        event.button.disabled = True
        try:
            await self._apply_pending_character_conversation_link(refresh_revision=True)
        finally:
            if (
                self.is_mounted
                and self._pending_character_conversation_link is not None
            ):
                event.button.disabled = False

    def _restore_character_return_focus(self) -> None:
        focus_id = self._pending_character_return_focus_id
        if focus_id is None:
            return
        try:
            self.query_one(f"#{focus_id}").focus()
        except QueryError:
            return
        self._pending_character_return_focus_id = None

    def _set_persona_editor_runtime_source(self, runtime_source: str) -> None:
        """Synchronize the screen state and mounted Persona editor source."""
        normalized = str(runtime_source or "").strip().lower()
        if normalized not in {"local", "server"}:
            normalized = "local"
        self.runtime_backend = normalized
        self.state.runtime_source = normalized
        try:
            self.query_one(PersonaProfileEditorWidget).set_runtime_source(normalized)
        except QueryError:
            pass

    async def handle_runtime_backend_changed(self, runtime_backend: str) -> None:
        """Reset source-scoped state and retarget the Persona editor."""
        normalized = str(runtime_backend or "").strip().lower()
        if normalized not in {"local", "server"}:
            return
        await self._drain_actor_pack_creation()
        if getattr(self, "_portrait_performance_controller", None) is not None:
            await self._portrait_performance_controller.close()
        self._advance_persona_buddy_session()
        self._window_state.reload_started()
        active_mode = self.state.active_mode
        self.runtime_backend = normalized
        self._selected_server_character = None
        self.character_handler.current_character_id = None
        self.character_handler.current_character_data = {}
        self.state.reset_for_runtime_source_change(normalized)
        self._clear_character_tts_profile_suggestion()
        self._invalidate_character_tts_controls()
        self._set_persona_editor_runtime_source(normalized)
        self._count_cache_key = None
        self._character_unfiltered_total = None
        self._server_unfiltered_total = None
        self._characters = []
        self._character_total = 0
        self._update_purpose_line()
        self._sync_local_character_actions()
        if self.is_mounted:
            if active_mode == "characters":
                # Blank the list at once: no row of the old source stays on
                # screen while the new source loads.
                await self._apply_character_window(
                    frame_state.ListWindowRequest(
                        fence=self._list_fence(), offset=0, replace=True
                    ),
                    [],
                    total=0,
                    more=False,
                    blank=True,
                )
            await self._apply_mode(active_mode)
            self._sync_title_and_console_actions()

    async def on_unmount(self) -> None:
        """Invalidate deferred Personas work before releasing screen resources."""
        self._end_visit()
        if self._console_readiness_poll_timer is not None:
            self._console_readiness_poll_timer.stop()
            self._console_readiness_poll_timer = None
        self._center_view_lifecycle_generation += 1
        self._ready_center_views.clear()
        self._advance_persona_buddy_session()
        self._cancel_actor_pack_export()
        self._cancel_actor_pack_import()
        self._character_tts_request_generation += 1
        self._character_tts_snapshot = None
        self._clear_character_tts_profile_suggestion()
        await self._drain_actor_pack_creation()
        # No super().on_unmount(): the dispatcher already invokes
        # BaseAppScreen.on_unmount separately for this Unmount event (TASK-31418).
        self._cancel_search_debounce()
        self._cancel_conversation_search_debounce()
        if getattr(self, "_portrait_performance_controller", None) is not None:
            await self._portrait_performance_controller.close()
        await self.preview.close_gateway()

    def on_screen_suspend(self) -> None:
        """A suspend that leaves Roleplay runs the leave hook; a modal on top does not.

        Textual suspends the covered screen on every ``push_screen``, so the
        delete modal, the unsaved guard and the tag picker all suspend
        Roleplay; it stays in the screen stack then. A leave by
        ``switch_screen`` (PERF-22's reusable route) pops it from the stack
        before the suspend is delivered. No ``super()``: the dispatcher calls
        every handler along the MRO (TASK-31418).
        """
        if self.is_attached and self in self.app.screen_stack:
            return
        self._end_visit()

    def _end_visit(self) -> None:
        """The visit-lifecycle leave hook (spec 4.11), with B2a's first duties.

        Clears the marks of every kind (they are never saved, R16), cancels
        the window worker and the ``Also in:`` counts (frame slice B2b, so no
        read or server call runs on) and stops the search debounce. The
        window state's leave fences a window whose read is still running in
        its thread and forgets the owed End or load-through; a list whose
        replace had not landed and painted reloads on the return
        (TASK-33910.34). Runs on unmount and on a suspend that leaves
        Roleplay, and is safe to run twice. Later slices extend it: B5b-2
        closes More actions, B7 ends the work session and flushes the pane
        preferences.
        """
        self._window_state.leave(self._list_fence())
        self.workers.cancel_group(self, _LIST_WINDOW_GROUP)
        self.workers.cancel_group(self, _ALSO_IN_GROUP)
        self._cancel_search_debounce()
        self._marked_rows = ()
        try:
            library = self.query_one(PersonasLibraryPane)
        except QueryError:
            return
        library.end_visit()

    async def on_screen_resume(self) -> None:
        """Return from a leave: reload a list the leave cancelled mid-replace.

        A modal pop also delivers ``ScreenResume``, but only a real leave sets
        the flag. No ``super()``: the dispatcher calls every handler along the
        MRO (TASK-31418). ``Also in:`` counts the leave cut short count again.
        """
        reload = self._window_state.returned()
        self._resume_also_in()
        self.call_after_refresh(self._restore_roleplay_focus_after_resume)
        if not reload:
            return
        if self.state.active_mode == "characters" and self.is_attached:
            await self.refresh_character_library_list(None)

    def _restore_roleplay_focus_after_resume(self) -> None:
        """Recover focus when returning from Console/Settings lands on nav-home (RP-12)."""
        if not self.is_mounted or self.app.screen is not self:
            return
        focused = self.app.focused
        if focused is not None and focused.id != "nav-home":
            return
        target_id = self._last_focused_roleplay_widget_id
        if target_id and target_id != "nav-home":
            try:
                widget = self.query_one(f"#{target_id}")
            except QueryError:
                widget = None
            if widget is not None and widget.display and widget.can_focus:
                widget.focus()
                return
        self._focus_library_list(force=True)

    def on_descendant_focus(self, event: DescendantFocus) -> None:
        widget = event.widget
        if widget.id and widget.id != "nav-home":
            self._last_focused_roleplay_widget_id = widget.id
        if widget.id == "personas-library-rows":
            self._refresh_footer_shortcuts_only()

    def on_descendant_blur(self, event: DescendantBlur) -> None:
        if event.widget.id == "personas-library-rows":
            self._refresh_footer_shortcuts_only()

    def _refresh_footer_shortcuts_only(self) -> None:
        try:
            footer = self.query_one("AppFooterStatus")
        except QueryError:
            return
        set_ctx = getattr(footer, "set_shortcut_context", None)
        if callable(set_ctx):
            set_ctx(self._shortcut_context())

    def on_resize(self, event: Any) -> None:
        """Refresh compact workbench classes after terminal size changes.

        Args:
            event: Textual resize event emitted when the screen size changes.
        """
        self._sync_responsive_workbench()
        self._paint_header()

    def _sync_conversation_actions_layout(self, narrow: bool) -> None:
        """Size conversation action rows for narrow vs standard/compact viewports."""
        try:
            actions = self.query_one("#personas-conversation-actions")
            navigation = self.query_one("#personas-conversation-navigation-actions")
            navigation_rows = sum(button.display for button in navigation.query(Button))
            transcript_active = self._conversation_preview_is_open()
            actions.remove_class("h-9")
            if narrow:
                narrow_height = (2 if transcript_active else 0) + navigation_rows
                # ds-runtime: fit the rows of currently visible conversation buttons.
                actions.set_styles(height=narrow_height)
                actions.styles.min_height = narrow_height
            else:
                actions.set_styles(height=None)
                actions.styles.min_height = 0
            for selector in (
                "#personas-conversation-resume",
                "#personas-conversation-continue-console",
                "#personas-conversation-navigation-actions",
            ):
                row = self.query_one(selector)
                row.remove_class("h-1", "h-3")
                row.add_class("h-1" if narrow else "h-3")
                row.styles.min_height = 1 if narrow else 3
            navigation.remove_class("h-1")
            navigation.set_class(not narrow, "h-3")
            if narrow:
                # ds-runtime: fit the currently visible navigation buttons.
                navigation.set_styles(height=navigation_rows)
            else:
                navigation.set_styles(height=None)
            navigation.styles.min_height = navigation_rows if narrow else 3
            for button in actions.query(Button):
                button.remove_class("h-1", "h-3")
                button.add_class("h-1" if narrow else "h-3")
                button.styles.min_height = 1 if narrow else 3
            self.query_one(PersonasConversationTranscriptWidget).set_compact(narrow)
        except QueryError:
            pass

    def _sync_responsive_workbench(self) -> None:
        if self.size.width <= 0:
            return
        compact = self.size.width <= PERSONAS_COMPACT_WORKBENCH_MAX_WIDTH
        narrow = self.size.width <= PERSONAS_NARROW_WORKBENCH_MAX_WIDTH
        if self._workbench_compact == compact and self._workbench_narrow == narrow:
            return
        try:
            workbench = self.query_one("#personas-workbench")
        except QueryError:
            return
        self._workbench_compact = compact
        self._workbench_narrow = narrow
        self._sync_conversation_actions_layout(narrow)
        workbench.set_class(compact, "personas-workbench-compact")
        workbench.set_class(narrow, "personas-workbench-narrow")
        for pane_id in (
            "#personas-library-pane",
            "#personas-work-area",
            "#personas-inspector-pane",
        ):
            try:
                self.query_one(pane_id).set_class(
                    compact, "personas-workbench-compact-pane"
                )
            except QueryError:
                continue
        for pane_id in (
            "#personas-library-pane",
            "#personas-work-area",
            "#personas-inspector-pane",
        ):
            pane = self.query_one(pane_id)
            pane.set_class(narrow, "w-fill")
            pane.styles.min_width = 0 if narrow else None
        for handle_id, wide_class in (
            ("#personas-library-rail-handle", "w-13"),
            ("#personas-inspector-rail-handle", "w-11"),
        ):
            handle = self.query_one(handle_id)
            handle.remove_class("w-3", "w-11", "w-13")
            handle.add_class("w-3" if narrow else wide_class)
            handle.styles.min_width = 3 if narrow else None
            handle.styles.max_width = 3 if narrow else None
        self._sync_personas_rails()

    def _sync_personas_rails(self) -> None:
        """Mirror Console/Notes collapsible rails for Library and Inspector."""
        if not self.is_mounted:
            return
        try:
            if self.size.width <= PERSONAS_NARROW_WORKBENCH_MAX_WIDTH:
                library_active = self._compact_active_pane == "library"
                inspector_active = self._compact_active_pane == "inspector"
                preview_active = self.query_one(_CONVERSATION_VIEW_ID).display
                self.query_one("#personas-library-pane").display = library_active
                self.query_one("#personas-work-area").display = (
                    self._compact_active_pane == "work"
                )
                self.query_one("#personas-inspector-pane").display = inspector_active
                self.query_one("#personas-library-rail-handle").display = not (
                    library_active or preview_active
                )
                self.query_one("#personas-inspector-rail-handle").display = not (
                    inspector_active or preview_active
                )
                return
            library_open = not self._library_rail_collapsed
            inspector_open = not self._inspector_rail_collapsed
            self.query_one("#personas-work-area").display = True
            self.query_one("#personas-library-pane").display = library_open
            self.query_one("#personas-library-rail-handle").display = not library_open
            self.query_one("#personas-inspector-pane").display = inspector_open
            self.query_one(
                "#personas-inspector-rail-handle"
            ).display = not inspector_open
        except QueryError:
            return

    # ===== Library rendering =====

    async def refresh_character_library_list(
        self, characters: list[dict] | None
    ) -> None:
        """Destination-native hook ``CCPCharacterHandler`` calls after any character write.

        A write, an import or a card saved elsewhere reloads the list from the
        anchor (spec 1.5.6 "Writes"): the run loads through every row that was
        loaded, and the cursor and top row come back by id (a deleted cursor
        row leaves the cursor on its neighbour at the same index). An insert
        or delete ahead of the loaded end can therefore never shift a later
        window into a duplicate or a skipped row (RP-080's class). The cached
        counts are dropped first. ``characters`` is the handler's capped
        Select list, not the items list, and is not used here.
        """
        del characters
        self._count_cache_key = None
        self._character_unfiltered_total = None
        if self.state.active_mode != "characters":
            return
        anchor: frame_state.ListAnchor | None = None
        try:
            anchor = self.query_one(PersonasLibraryPane).list_anchor()
        except QueryError:
            pass
        try:
            await self._reload_character_page(anchor=anchor)
        except Exception:
            # Tolerate refreshes that race screen teardown.
            logger.opt(exception=True).warning(
                "Could not render the character library rows."
            )

    def _list_fence(self) -> frame_state.ListFence:
        """What a window must still match when it arrives (spec 1.5.6 "Window fence")."""
        server = self.state.runtime_source == "server"
        return frame_state.ListFence(
            mode=self.state.active_mode,
            query=self.state.search_query,
            sort_key=self.state.sort_key,
            tag=self.state.tag_filter,
            runtime_source=self.state.runtime_source,
            server_id=self._active_server_target() if server else None,
            generation=self._window_state.generation,
        )

    def _list_fence_is_current(self, fence: frame_state.ListFence) -> bool:
        """Whether a window's fence still matches the live list."""
        return fence == self._list_fence()

    def _window_read_failed(self, fence: frame_state.ListFence) -> None:
        """A window read failed or could not start: End or a load-through it
        was for is owed no more, and the list may ask again (TASK-33910.34)."""
        if self._list_fence_is_current(fence):
            self._window_state.read_failed()

    def _character_title(self) -> str:
        """The items pane's border title for characters (spec 1.5.1, 1.4.2)."""
        if self._character_list_failed:
            return frame_state.items_border_title("character", total=0, failed=True)
        if self.state.runtime_source == "server":
            unfiltered = self._server_unfiltered_total
            if self.state.search_query and unfiltered is not None:
                server, total, known = unfiltered
                matched, exact = self._character_total, self._character_total_known
                # Owner decision 2026-11-05: "12 of 340", or "12 of 100+" when
                # that page was full with no total; no server call. An M the
                # search outgrew, a full page at or past a known M, and
                # "100+ of 100+" say nothing true: the bare count instead.
                if server == self._active_server_target() and (
                    (matched < total or (exact and matched == total))
                    if known
                    else exact
                ):
                    return frame_state.items_border_title(
                        "character",
                        total=total,
                        total_known=known,
                        matched=matched,
                        matched_known=exact,
                    )
            return frame_state.items_border_title(
                "character",
                total=self._character_total,
                total_known=self._character_total_known,
            )
        tag = self.state.tag_filter
        if not (self.state.search_query or tag):
            return frame_state.items_border_title(
                "character", total=self._character_total
            )
        return frame_state.items_border_title(
            "character",
            total=self._character_unfiltered_total,
            matched=self._character_total,
            tag=tag,
        )

    @staticmethod
    def _build_library_rows(
        records: list[dict], kind: str, *, now: datetime | None = None
    ) -> tuple[LibraryRow, ...]:
        """Map id/name records onto library rows, skipping id-less records.

        Line 2 is the v1 scent from fields the page query already returns
        (spec 1.5.2): a character's age, first tag and description snippet; a
        persona's system-prompt words. ``now`` is injectable for tests.
        """
        moment = now or datetime.now(timezone.utc)
        rows: list[LibraryRow] = []
        for record in records:
            if record.get("id") is None:
                continue
            if kind == "character":
                meta = frame_state.character_scent(record, now=moment)
            elif kind == "persona":
                meta = frame_state.persona_scent(record)
            else:
                meta = None
            rows.append(
                LibraryRow(
                    item_id=str(record.get("id")),
                    kind=kind,
                    name=str(record.get("name") or "Unnamed"),
                    meta=meta,
                )
            )
        return tuple(rows)

    def _library_render_snapshot_is_current(
        self,
        *,
        expected_query: str | None = None,
        expected_mode: str | None = None,
    ) -> bool:
        """Return whether a delayed library render still matches live state."""

        has_snapshot = expected_query is not None or expected_mode is not None
        # TASK-47123: is_mounted never resets; a screen being removed is stale.
        if has_snapshot and (not self.is_mounted or self._pruning or self._closing):
            return False
        if expected_mode is not None and expected_mode != self.state.active_mode:
            return False
        if expected_query is not None and expected_query != self.state.search_query:
            return False
        return True

    async def _render_library_rows(
        self,
        *,
        expected_query: str | None = None,
        expected_mode: str | None = None,
    ) -> None:
        """Render the character library page.

        Thin wrapper over :meth:`_reload_character_page` (which owns the paged
        DB query, count cache, and its own post-await freshness re-check). The
        snapshot args only gate a late debounced call before any DB work; they
        are why the existing callers (refresh, mode-apply, debounced search)
        need no changes.
        """
        if not self._library_render_snapshot_is_current(
            expected_query=expected_query,
            expected_mode=expected_mode,
        ):
            return
        await self._reload_character_page()

    def _character_sort_cycle(self) -> list[tuple[str, str]]:
        """Ordered ``(key, label)`` sort options for the character library.

        A "Relevance" option is prepended (and becomes the natural default) only
        while a CHARACTERS-mode search is active, since relevance is FTS
        search-scored and only the character library searches via FTS —
        personas page in-memory and previously showed a "Relevance" option
        that was silently remapped to name_asc (task-463 #4).
        """
        base = [
            (key, frame_state.sort_label(key))
            for key in ("name_asc", "modified_desc", "created_desc")
        ]
        if self.state.search_query and self.state.active_mode == "characters":
            return [("relevance", frame_state.sort_label("relevance")), *base]
        return base

    def _fts_match_query(self) -> str | None:
        """Wrap the raw search term as a quoted FTS5 prefix query, or None."""
        term = (self.state.search_query or "").strip()
        if not term:
            return None
        return quote_fts5_prefix(term)

    def _active_server_target(self) -> str | None:
        """Return the exact active configured-target ID, when usable."""
        value = getattr(self.app_instance, "active_server_id", None)
        if type(value) is str and value and value == value.strip():
            return value
        return None

    def _publish_character_tts_presentation(
        self,
        state: CharacterTTSPresentationState,
    ) -> None:
        """Apply one immutable state to the card and editor controls."""

        self._character_tts_presentation = state
        if not self.is_mounted:
            return
        for control in self.query(PersonasCharacterTTSWidget):
            control.apply_state(state)
        if (
            state.suggested_profile_id is not None
            and self._character_tts_suggestion_focus_pending
        ):
            self._character_tts_suggestion_focus_pending = False
            self.call_after_refresh(self._focus_character_tts_profile_selector)
        try:
            self.query_one(PersonasInspectorPane).set_tts_export_available(
                self._local_character_actions_allowed()
                and state.selected_profile_id is not None
            )
        except QueryError:
            pass

    def _focus_character_tts_profile_selector(self) -> None:
        """Focus the visible explicit assignment control after a valid handoff."""

        try:
            selector = self.query_one(
                "#personas-character-card-tts .personas-character-tts-profile",
                Select,
            )
        except QueryError:
            return
        selector.focus()

    def _disable_character_tts_controls(
        self,
        status: str = _CHARACTER_TTS_DISABLED_COPY,
    ) -> None:
        self._character_tts_snapshot = None
        self._publish_character_tts_presentation(
            CharacterTTSPresentationState.disabled(status)
        )

    def _invalidate_character_tts_controls(
        self,
        status: str = _CHARACTER_TTS_DISABLED_COPY,
    ) -> None:
        self._character_tts_request_generation += 1
        self._disable_character_tts_controls(status)

    def _character_tts_request_is_current(
        self,
        request_generation: int,
        character_id: str,
        runtime_source: str,
    ) -> bool:
        """Return whether one population request still owns the visible character."""

        return (
            self.is_mounted
            and request_generation == self._character_tts_request_generation
            and self.state.active_mode == "characters"
            and self.state.selected_entity_kind == "character"
            and self.state.selected_entity_id == character_id
            and self.state.runtime_source == runtime_source
        )

    async def _resolve_character_tts_authority(
        self,
        request_generation: int,
        character_id: str,
        runtime_source: str,
    ) -> tuple[CharacterRef, str | None, object | None]:
        """Resolve exact local/server authority without guessing identity."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        if not self._character_tts_request_is_current(
            request_generation,
            character_id,
            runtime_source,
        ):
            raise _CharacterTTSAuthorityUnavailable
        if runtime_source == "local":
            db = getattr(self.app_instance, "chachanotes_db", None)
            get_local_authority_id = getattr(db, "get_local_authority_id", None)
            if not callable(get_local_authority_id):
                raise _CharacterTTSAuthorityUnavailable
            try:
                authority_id = await asyncio.to_thread(
                    run_finite_local_worker, get_local_authority_id
                )
                character_ref = CharacterRef(
                    source="local",
                    authority_id=authority_id,
                    character_id=character_id,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                raise _CharacterTTSAuthorityUnavailable from None
            if not self._character_tts_request_is_current(
                request_generation,
                character_id,
                runtime_source,
            ):
                raise _CharacterTTSAuthorityUnavailable
            return character_ref, None, None

        if runtime_source != "server":
            raise _CharacterTTSAuthorityUnavailable
        expected_server_id = self._active_server_target()
        selected = self._selected_server_character
        if (
            expected_server_id is None
            or selected is None
            or selected[0] != expected_server_id
            or str(selected[1].get("id")) != character_id
        ):
            raise _CharacterTTSAuthorityUnavailable
        provider = getattr(self.app_instance, "server_context_provider", None)
        capture_context = getattr(
            provider,
            "capture_character_authority_context",
            None,
        )
        context_is_current = getattr(
            provider,
            "is_character_authority_context_current",
            None,
        )
        resolver = getattr(provider, "resolve_character_authority_id", None)
        if (
            not callable(capture_context)
            or not callable(context_is_current)
            or not callable(resolver)
        ):
            raise _CharacterTTSAuthorityUnavailable
        try:
            capture = capture_context(expected_server_id=expected_server_id)
            if context_is_current(capture) is not True:
                raise _CharacterTTSAuthorityUnavailable
            authority_id = await resolver(
                expected_server_id=expected_server_id,
                context_capture=capture,
            )
            character_ref = CharacterRef(
                source="server",
                authority_id=authority_id,
                character_id=character_id,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            raise _CharacterTTSAuthorityUnavailable from None
        if (
            not self._character_tts_request_is_current(
                request_generation,
                character_id,
                runtime_source,
            )
            or self._active_server_target() != expected_server_id
        ):
            raise _CharacterTTSAuthorityUnavailable
        try:
            context_still_current = context_is_current(capture) is True
        except Exception:
            raise _CharacterTTSAuthorityUnavailable from None
        if not context_still_current:
            raise _CharacterTTSAuthorityUnavailable
        return character_ref, expected_server_id, capture

    def _character_tts_snapshot_context_is_current(
        self,
        snapshot: _CharacterTTSControlSnapshot,
    ) -> bool:
        if not self._character_tts_request_is_current(
            snapshot.request_generation,
            snapshot.character_id,
            snapshot.runtime_source,
        ):
            return False
        if snapshot.runtime_source == "local":
            return snapshot.expected_server_id is None
        if (
            snapshot.runtime_source != "server"
            or self._active_server_target() != snapshot.expected_server_id
            or snapshot.server_context_capture is None
        ):
            return False
        provider = getattr(self.app_instance, "server_context_provider", None)
        context_is_current = getattr(
            provider,
            "is_character_authority_context_current",
            None,
        )
        try:
            return (
                callable(context_is_current)
                and context_is_current(snapshot.server_context_capture) is True
            )
        except Exception:
            return False

    async def _character_tts_authority_context_is_current(
        self,
        snapshot: _CharacterTTSControlSnapshot,
    ) -> bool:
        """Revalidate exact authority before publishing or using a snapshot."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        if not self._character_tts_snapshot_context_is_current(snapshot):
            return False
        if snapshot.runtime_source == "server":
            return True
        db = getattr(self.app_instance, "chachanotes_db", None)
        get_local_authority_id = getattr(db, "get_local_authority_id", None)
        if not callable(get_local_authority_id):
            return False
        try:
            authority_id = await asyncio.to_thread(run_finite_local_worker, get_local_authority_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            return False
        return (
            self._character_tts_snapshot_context_is_current(snapshot)
            and type(authority_id) is str
            and authority_id == snapshot.character_ref.authority_id
        )

    async def _character_tts_profile_service(self) -> Any:
        loader = getattr(
            self.app_instance,
            "_ensure_tts_profile_service",
            None,
        )
        if not callable(loader):
            raise RuntimeError("profile service unavailable")
        service = await loader()
        if service is None:
            raise RuntimeError("profile service unavailable")
        return service

    _character_tts_availability_map = staticmethod(_character_tts_availability_map)

    async def _load_character_tts_snapshot(
        self,
        request_generation: int,
        character_id: str,
        runtime_source: str,
    ) -> _CharacterTTSControlSnapshot | None:
        (
            character_ref,
            expected_server_id,
            capture,
        ) = await self._resolve_character_tts_authority(
            request_generation,
            character_id,
            runtime_source,
        )
        service = await self._character_tts_profile_service()
        if not self._character_tts_request_is_current(
            request_generation,
            character_id,
            runtime_source,
        ):
            return None

        assigned = await service.get_assigned_profile(character_ref)
        page = await service.list_profiles(search=None, offset=0)
        if (
            type(assigned) is not LoadedCharacterTTSAssignment
            or type(page) is not TTSProfilePageSnapshot
            or assigned.repository_generation != page.repository_generation
        ):
            raise _CharacterTTSMixedSnapshot
        if not self._character_tts_request_is_current(
            request_generation,
            character_id,
            runtime_source,
        ):
            return None

        page_availability = await service.observe_availability(page)
        if type(page_availability) is not TTSProfileAvailabilitySnapshot:
            raise _CharacterTTSMixedSnapshot
        availability_by_id = self._character_tts_availability_map(
            page,
            page_availability,
        )
        loaded_profiles = [
            LoadedTTSProfile(
                repository_generation=page.repository_generation,
                profile=profile,
            )
            for profile in page.profiles
        ]

        suggestion = self._character_tts_profile_suggestion
        if (
            suggestion is not None
            and suggestion.repository_generation != page.repository_generation
        ):
            self._clear_character_tts_profile_suggestion()
            suggestion = None
        if suggestion is not None and all(
            loaded.profile.profile_id != suggestion.profile_id
            for loaded in loaded_profiles
        ):
            try:
                suggested_loaded = await service.get_profile(suggestion.profile_id)
                if (
                    type(suggested_loaded) is not LoadedTTSProfile
                    or suggested_loaded.repository_generation
                    != page.repository_generation
                    or suggested_loaded.profile.profile_id != suggestion.profile_id
                    or suggested_loaded.profile.revision != suggestion.profile_revision
                ):
                    self._clear_character_tts_profile_suggestion()
                else:
                    suggested_page = TTSProfilePageSnapshot(
                        repository_generation=page.repository_generation,
                        profiles=(suggested_loaded.profile,),
                        total=1,
                    )
                    suggested_availability = await service.observe_availability(
                        suggested_page
                    )
                    if (
                        type(suggested_availability)
                        is not TTSProfileAvailabilitySnapshot
                        or suggested_availability.configuration_revision
                        != page_availability.configuration_revision
                        or suggested_availability.catalog_revision
                        != page_availability.catalog_revision
                    ):
                        self._clear_character_tts_profile_suggestion()
                    else:
                        availability_by_id.update(
                            self._character_tts_availability_map(
                                suggested_page,
                                suggested_availability,
                            )
                        )
                        loaded_profiles.append(suggested_loaded)
            except asyncio.CancelledError:
                raise
            except Exception:
                self._clear_character_tts_profile_suggestion()

        current = assigned.snapshot
        assignment_count: int | None = None
        if current is not None:
            if current.assignment.character_ref != character_ref:
                raise _CharacterTTSMixedSnapshot
            matching = next(
                (
                    loaded
                    for loaded in loaded_profiles
                    if loaded.profile.profile_id == current.profile.profile_id
                ),
                None,
            )
            if matching is not None and matching.profile != current.profile:
                raise _CharacterTTSMixedSnapshot
            if matching is None:
                matching = LoadedTTSProfile(
                    repository_generation=page.repository_generation,
                    profile=current.profile,
                )
                assigned_page = TTSProfilePageSnapshot(
                    repository_generation=page.repository_generation,
                    profiles=(current.profile,),
                    total=1,
                )
                assigned_availability = await service.observe_availability(
                    assigned_page
                )
                if type(assigned_availability) is not TTSProfileAvailabilitySnapshot:
                    raise _CharacterTTSMixedSnapshot
                if (
                    assigned_availability.configuration_revision
                    != page_availability.configuration_revision
                    or assigned_availability.catalog_revision
                    != page_availability.catalog_revision
                ):
                    raise _CharacterTTSMixedSnapshot
                availability_by_id.update(
                    self._character_tts_availability_map(
                        assigned_page,
                        assigned_availability,
                    )
                )
                loaded_profiles.append(matching)
            assignment_count = await service.assignment_count(matching)
            if type(assignment_count) is not int or assignment_count < 0:
                raise _CharacterTTSMixedSnapshot

        if (
            assigned.repository_generation != page.repository_generation
            or page_availability.repository_generation != page.repository_generation
            or len(availability_by_id) != len(loaded_profiles)
            or not self._character_tts_request_is_current(
                request_generation,
                character_id,
                runtime_source,
            )
        ):
            if not self._character_tts_request_is_current(
                request_generation,
                character_id,
                runtime_source,
            ):
                return None
            raise _CharacterTTSMixedSnapshot
        availability = tuple(
            availability_by_id[loaded.profile.profile_id] for loaded in loaded_profiles
        )
        snapshot = _CharacterTTSControlSnapshot(
            request_generation=request_generation,
            runtime_source=runtime_source,
            character_id=character_id,
            character_ref=character_ref,
            repository_generation=page.repository_generation,
            loaded_profiles=tuple(loaded_profiles),
            availability=availability,
            current=current,
            assignment_count=assignment_count,
            configuration_revision=page_availability.configuration_revision,
            catalog_revision=page_availability.catalog_revision,
            expected_server_id=expected_server_id,
            server_context_capture=capture,
        )
        if not await self._character_tts_authority_context_is_current(snapshot):
            return None
        return snapshot

    _character_tts_presentation_from_snapshot = staticmethod(_character_tts_presentation_from_snapshot)

    def _validated_character_tts_suggestion(
        self,
        snapshot: _CharacterTTSControlSnapshot,
    ) -> UUID | None:
        """Return an exact fresh, assignable suggestion or clear it."""

        suggestion = self._character_tts_profile_suggestion
        if suggestion is None:
            return None
        loaded = next(
            (
                item
                for item in snapshot.loaded_profiles
                if item.profile.profile_id == suggestion.profile_id
            ),
            None,
        )
        availability = next(
            (
                item
                for item in snapshot.availability
                if item.profile_id == suggestion.profile_id
            ),
            None,
        )
        if (
            snapshot.repository_generation != suggestion.repository_generation
            or loaded is None
            or loaded.repository_generation != suggestion.repository_generation
            or loaded.profile.revision != suggestion.profile_revision
            or availability is None
            or availability.state == "unavailable"
            or availability.dependency.reason != "none"
        ):
            self._clear_character_tts_profile_suggestion()
            return None
        return suggestion.profile_id

    async def _character_tts_refresh_worker(
        self,
        request_generation: int,
        character_id: str,
        runtime_source: str,
    ) -> None:
        """Build and publish one coherent character profile snapshot."""

        for attempt in range(2):
            try:
                snapshot = await self._load_character_tts_snapshot(
                    request_generation,
                    character_id,
                    runtime_source,
                )
            except asyncio.CancelledError:
                raise
            except _CharacterTTSAuthorityUnavailable:
                if self._character_tts_request_is_current(
                    request_generation,
                    character_id,
                    runtime_source,
                ):
                    self._disable_character_tts_controls()
                return
            except _CharacterTTSMixedSnapshot:
                if attempt == 0:
                    continue
                if self._character_tts_request_is_current(
                    request_generation,
                    character_id,
                    runtime_source,
                ):
                    self._disable_character_tts_controls(_CHARACTER_TTS_CHANGED_COPY)
                return
            except Exception as error:
                if self._character_tts_request_is_current(
                    request_generation,
                    character_id,
                    runtime_source,
                ):
                    self._disable_character_tts_controls(
                        profile_action_error_copy(error)
                    )
                return
            if snapshot is None:
                return
            if self._character_tts_snapshot_context_is_current(snapshot):
                self._character_tts_snapshot = snapshot
                self._publish_character_tts_presentation(
                    self._character_tts_presentation_from_snapshot(
                        snapshot,
                        self._validated_character_tts_suggestion(snapshot),
                    )
                )
            return

    def _queue_character_tts_refresh(self) -> None:
        """Invalidate prior work and load the selected saved character."""

        self._character_tts_request_generation += 1
        request_generation = self._character_tts_request_generation
        self._character_tts_snapshot = None
        character_id = self.state.selected_entity_id
        runtime_source = self.state.runtime_source
        if (
            not self.is_mounted
            or self.state.active_mode != "characters"
            or self.state.selected_entity_kind != "character"
            or type(character_id) is not str
            or not character_id
            or runtime_source not in {"local", "server"}
        ):
            self._publish_character_tts_presentation(
                CharacterTTSPresentationState.disabled()
            )
            return
        self._publish_character_tts_presentation(
            CharacterTTSPresentationState.disabled(_CHARACTER_TTS_LOADING_COPY)
        )
        self.run_worker(
            self._character_tts_refresh_worker(
                request_generation,
                character_id,
                runtime_source,
            ),
            group=_CHARACTER_TTS_WORKER_GROUP,
            exclusive=True,
            exit_on_error=False,
        )

    _character_tts_profile_tokens = staticmethod(_character_tts_profile_tokens)

    def _publish_character_tts_action_error(
        self,
        snapshot: _CharacterTTSControlSnapshot,
        error: BaseException,
    ) -> None:
        if not self._character_tts_snapshot_context_is_current(snapshot):
            return
        self._publish_character_tts_presentation(
            dataclasses.replace(
                self._character_tts_presentation,
                status=profile_action_error_copy(error),
            )
        )

    def _navigate_to_speech(
        self,
        *,
        preset: object | None = None,
    ) -> None:
        context: dict[str, object] = {"view": "playground"}
        if preset is not None:
            context["profile_preset"] = preset
        self.app.post_message(NavigateToScreen(TAB_STTS, context))

    async def _character_tts_assignment_worker(
        self,
        action: str,
        profile_id: UUID | None,
        snapshot: _CharacterTTSControlSnapshot,
    ) -> None:
        if not await self._character_tts_authority_context_is_current(snapshot):
            return
        current_assignment = (
            None if snapshot.current is None else snapshot.current.assignment
        )
        try:
            service = await self._character_tts_profile_service()
            if not await self._character_tts_authority_context_is_current(snapshot):
                return
            if action == "assign" and profile_id is not None:
                tokens = self._character_tts_profile_tokens(snapshot, profile_id)
                if (
                    tokens is None
                    or tokens[1].state == "unavailable"
                    or tokens[1].dependency.reason != "none"
                ):
                    return
                loaded, _availability = tokens
                await service.set_assignment(
                    snapshot.character_ref,
                    loaded,
                    current_assignment,
                )
            else:
                if current_assignment is None or (
                    profile_id is not None
                    and profile_id != current_assignment.profile_id
                ):
                    return
                await service.detach_assignment(
                    current_assignment,
                    snapshot.repository_generation,
                )
        except asyncio.CancelledError:
            raise
        except Exception as error:
            if isinstance(error, ProfileRepositoryError) and error.code in {
                "conflict",
                "stale",
            }:
                if self._character_tts_snapshot_context_is_current(snapshot):
                    self._notify(
                        "Voice assignment changed; refreshed current state.",
                        "warning",
                    )
                    self._queue_character_tts_refresh()
                return
            self._publish_character_tts_action_error(snapshot, error)
            return
        if self._character_tts_snapshot_context_is_current(snapshot):
            self._queue_character_tts_refresh()

    async def _character_tts_preview_worker(
        self,
        profile_id: UUID,
        snapshot: _CharacterTTSControlSnapshot,
    ) -> None:
        tokens = self._character_tts_profile_tokens(snapshot, profile_id)
        if tokens is None or not await self._character_tts_authority_context_is_current(
            snapshot
        ):
            return
        try:
            service = await self._character_tts_profile_service()
            if not await self._character_tts_authority_context_is_current(snapshot):
                return
            preset = service.preview_preset(*tokens)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self._publish_character_tts_action_error(snapshot, error)
            return
        if await self._character_tts_authority_context_is_current(snapshot):
            self._navigate_to_speech(preset=preset)

    async def _character_tts_edit_worker(
        self,
        profile_id: UUID,
        snapshot: _CharacterTTSControlSnapshot,
    ) -> None:
        tokens = self._character_tts_profile_tokens(snapshot, profile_id)
        if tokens is None or not await self._character_tts_authority_context_is_current(
            snapshot
        ):
            return
        loaded, _availability = tokens
        try:
            service = await self._character_tts_profile_service()
            count = snapshot.assignment_count
            if count is None:
                count = await service.assignment_count(loaded)
            if (
                type(count) is not int
                or count < 0
                or not await self._character_tts_authority_context_is_current(snapshot)
            ):
                return
            draft = await self.app.push_screen_wait(
                TTSProfileEditorModal(
                    loaded,
                    assignment_count=count,
                    mode="edit",
                )
            )
            if (
                draft is None
                or type(draft) is not TTSProfileDraft
                or not await self._character_tts_authority_context_is_current(snapshot)
            ):
                return
            await service.update_profile(loaded, draft)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            if isinstance(error, ProfileRepositoryError) and error.code in {
                "conflict",
                "stale",
            }:
                if self._character_tts_snapshot_context_is_current(snapshot):
                    self._notify(
                        "Voice profile changed; refreshed current state.",
                        "warning",
                    )
                    self._queue_character_tts_refresh()
                return
            self._publish_character_tts_action_error(snapshot, error)
            return
        if self._character_tts_snapshot_context_is_current(snapshot):
            self._queue_character_tts_refresh()

    @on(CharacterTTSActionRequested)
    def _handle_character_tts_action_requested(
        self,
        message: CharacterTTSActionRequested,
    ) -> None:
        message.stop()
        if message.action == "dismiss_suggestion":
            self._clear_character_tts_profile_suggestion()
            self._publish_character_tts_presentation(
                dataclasses.replace(
                    self._character_tts_presentation,
                    suggested_profile_id=None,
                    status=(
                        "Using the global speech default."
                        if self._character_tts_presentation.selected_profile_id is None
                        else self._character_tts_presentation.status
                    ),
                )
            )
            return
        snapshot = self._character_tts_snapshot
        if snapshot is None or not self._character_tts_snapshot_context_is_current(
            snapshot
        ):
            return
        if message.action == "create":
            self._navigate_to_speech()
            return
        if message.action in {
            "open_audio_cpp_settings",
            "open_speech_lab_apply",
            "generate_new_profile",
        }:
            if message.profile_id is None:
                return
            tokens = self._character_tts_profile_tokens(snapshot, message.profile_id)
            if tokens is None or message.action not in {
                action.operation
                for action in dependency_recovery_actions(tokens[1].dependency)
            }:
                return
        if message.action == "open_audio_cpp_settings":
            self.app.post_message(
                NavigateToScreen(
                    "settings",
                    {
                        "category": "speech-tts",
                        **speech_tts_navigation_context(
                            SpeechTTSNavigationTarget(
                                "audio_cpp",
                                SpeechTTSNavigationIntent.CONFIGURE,
                            )
                        ),
                    },
                )
            )
            return
        if message.action in {"assign", "remove"}:
            if message.action == "assign":
                self._clear_character_tts_profile_suggestion()
            self.run_worker(
                self._character_tts_assignment_worker(
                    message.action,
                    message.profile_id,
                    snapshot,
                ),
                group=_CHARACTER_TTS_WORKER_GROUP,
                exclusive=True,
                exit_on_error=False,
            )
            return
        if message.profile_id is None:
            return
        if message.action in {
            "preview",
            "open_speech_lab_apply",
            "generate_new_profile",
        }:
            self.run_worker(
                self._character_tts_preview_worker(
                    message.profile_id,
                    snapshot,
                ),
                group=_CHARACTER_TTS_WORKER_GROUP,
                exclusive=True,
                exit_on_error=False,
            )
        elif message.action == "edit":
            self.run_worker(
                self._character_tts_edit_worker(
                    message.profile_id,
                    snapshot,
                ),
                group=_CHARACTER_TTS_WORKER_GROUP,
                exclusive=True,
                exit_on_error=False,
            )

    def _local_character_actions_allowed(self) -> bool:
        """Return whether local character editor/DB seams still own this screen."""
        return self.state.runtime_source == "local"

    def _sync_local_character_actions(self) -> None:
        """Disable every local-only character action while browsing the server."""
        if not self.is_mounted:
            return
        server_characters = (
            self.state.active_mode == "characters"
            and not self._local_character_actions_allowed()
        )
        try:
            # RP-22: + New stays enabled in Server Characters mode so the New
            # chooser's already-built Server fallback (Personas/Lore/Dict) works.
            self.query_one("#personas-library-new", Button).disabled = False
            tag_btn = self.query_one("#personas-library-tag", Button)
            tag_btn.disabled = server_characters
            if server_characters:
                tag_btn.tooltip = "Tag filtering is only available for local characters."
            elif (
                tag_btn.tooltip
                == "Tag filtering is only available for local characters."
            ):
                tag_btn.tooltip = "Filter characters by tag."

            edit = self.query_one("#personas-card-edit-character", Button)
            if server_characters:
                edit.disabled = True
                edit.tooltip = _SERVER_READ_ONLY_TOOLTIP
            else:
                edit.disabled = not (
                    self.state.selected_entity_kind == "character"
                    and self.state.selected_entity_id is not None
                )
                # Clear a stale server reason when leaving server browsing;
                # the card widget owns the baseline tooltips otherwise.
                if edit.tooltip == _SERVER_READ_ONLY_TOOLTIP:
                    edit.tooltip = (
                        None if not edit.disabled else "Select a character to edit."
                    )

            inspector = self.query_one(PersonasInspectorPane)
            if server_characters:
                for selector in (
                    "#personas-export-json",
                    "#personas-export-png",
                    "#personas-duplicate",
                    "#personas-delete",
                ):
                    # F-037: server browsing force-disables these local-only
                    # actions; each one must say why.
                    button = inspector.query_one(selector, Button)
                    button.disabled = True
                    button.tooltip = _SERVER_READ_ONLY_TOOLTIP
                actor_pack_btn = inspector.query_one(
                    "#personas-export-actor-pack", Button
                )
                actor_pack_btn.disabled = True
                actor_pack_btn.tooltip = (
                    "Export Actor Pack is available for local characters only."
                )
            else:
                # Restore the inspector's existing selection/unsaved gates after
                # leaving server Characters mode.
                inspector.set_unsaved(self.state.has_unsaved_changes)
        except QueryError:
            return

    @staticmethod
    def _character_record_mapping(value: Any) -> dict | None:
        """Return one detached character DTO mapping, if structurally valid."""
        model_dump = getattr(value, "model_dump", None)
        if callable(model_dump):
            try:
                value = model_dump(mode="json")
            except Exception:
                return None
        if not isinstance(value, Mapping):
            return None
        return dict(value)

    @staticmethod
    def _server_character_id(value: Any) -> int | None:
        """Return one server DTO's canonical positive numeric ID."""
        if type(value) is not int or not (1 <= value <= _MAX_CHARACTER_ID):
            return None
        return value

    @classmethod
    def _server_character_rows(cls, response: Any) -> tuple[list[dict], int | None]:
        """Normalize the existing list/query response shapes without widening them."""
        response_mapping = cls._character_record_mapping(response)
        total: int | None = None
        if response_mapping is not None:
            raw_items = response_mapping.get(
                "items", response_mapping.get("characters", [])
            )
            raw_total = response_mapping.get("total")
            if type(raw_total) is int and raw_total >= 0:
                total = raw_total
        elif isinstance(response, (list, tuple)):
            raw_items = response
        else:
            raw_items = ()

        rows: list[dict] = []
        for value in raw_items if isinstance(raw_items, (list, tuple)) else ():
            record = cls._character_record_mapping(value)
            if record is None:
                continue
            character_id = cls._server_character_id(record.get("id"))
            if character_id is None:
                continue
            record["id"] = character_id
            rows.append(record)
        return rows, total

    async def _reload_server_character_page(self) -> None:
        """Reload server-owned characters (windows of 100; the name tests drive)."""
        await self._reload_character_page()

    async def _run_list_window(self, request: frame_state.ListWindowRequest) -> None:
        """Run one window request in the exclusive ``roleplay-list-window`` worker and wait.

        A newer request cancels this one (its result is then never applied;
        the fence drops it too). A screen whose message loop is not running
        (built but never mounted) cannot host a worker, so it runs the same
        request inline under the same fence.
        """
        if not self.is_running:
            await self._list_window(request)
            return
        worker = self._start_list_window(request)
        try:
            await worker.wait()
        except (WorkerCancelled, WorkerFailed):
            return

    def _start_list_window(self, request: frame_state.ListWindowRequest) -> Worker:
        """Start one window request without waiting (scrolling, End, load-through)."""
        return self.run_worker(
            self._list_window(request),
            group=_LIST_WINDOW_GROUP,
            exclusive=True,
            exit_on_error=False,
        )

    @on(RoleplayItemList.WindowWanted)
    def _handle_window_wanted(self, message: RoleplayItemList.WindowWanted) -> None:
        """The list wants the next window, the rest of the list, or a row past its end."""
        message.stop()
        mode = self.state.active_mode
        if mode not in {"characters", "dictionaries"}:
            return
        target = message.target_id or ""
        kind, _, item_id = target.partition(":")
        if message.reason == "id" and kind != frame_state.KIND_FOR_MODE[mode]:
            return
        fence = self._list_fence()
        window = self._window_state
        # End or a load-through belongs to the list the user waits for.
        window.asked_for(message.intent, fence)
        if not window.rows_current(fence):
            # A newer list (a sort, search, tag, source or write reload) has
            # not landed and painted, so the loaded rows are not its rows: an
            # append would lay its rows onto them, and starting it would
            # cancel that reload (one exclusive group). End and a load-through
            # are asked again once a reload of that list lands; a near-end
            # move asks again by itself.
            return
        self._start_list_window(
            frame_state.ListWindowRequest(
                fence=fence,
                offset=len(self._characters if mode == "characters" else self._dictionaries_cache),
                replace=False,
                target_id=item_id or None,
                to_end=message.reason == "end",
            )
        )

    @on(PersonaSearchSubmitted)
    def _handle_search_submitted(self, message: PersonaSearchSubmitted) -> None:
        """Enter in the search box: start a still-pending search now and owe its first match.

        Returns at once (TASK-33910.35): the list takes the cursor to the
        searched list's first match when that list's rows land, and Enter on
        the list opens nothing until then. A pending list Enter is retained
        once for current row publication; newer user/context intent cancels it.
        On dev, Enter within the 0.2 s
        debounce put the cursor on the previous result's first row, so
        ``ctrl+f isolde ⏎ ⏎`` could open the wrong card (spec 1.6's 4-key
        find); B2a waited for the render inside this handler, which held
        every non-priority key (bounded at 2 s, then dev's behaviour). The
        hold exists on dev today (new with B2a) and is removed here.
        """
        message.stop()
        pending = self._search_debounce_timer is not None
        if pending:
            self._cancel_search_debounce()
            self._start_debounced_search_render(
                query=self.state.search_query, mode=self.state.active_mode
            )
        fence = self._list_fence()
        if pending or self._search_rows_pending(fence):
            self._window_state.owe_first(fence)
            return
        self._window_state.user_moved()
        try:
            self.query_one(PersonasLibraryPane).land_on_first()
        except QueryError:
            return

    def _search_rows_pending(self, fence: frame_state.ListFence) -> bool:
        """Whether rows for ``fence``'s list are still on their way to the list."""
        window_running = False
        for worker in self.workers:
            if worker.node is not self or worker.is_finished:
                continue
            if worker.group == "personas-library-search":
                return True
            if worker.group == _LIST_WINDOW_GROUP:
                window_running = True
        # A window run that is only an append leaves the rows current.
        return (
            fence.mode == "characters"
            and window_running
            and not self._window_state.rows_current(fence)
        )

    # ---- Also in: the other kinds' counts (frame slice B2b, spec 1.5.4) ----

    def _start_also_in(self, fence: frame_state.ListFence) -> None:
        """The current kind found nothing for ``fence``'s query: count the other kinds.

        One count per kind, off the event loop, only for an empty result; the
        renders that call this sit behind the search debounce already. A
        count still running for the same query (a sort or tag change
        re-rendered the empty list) is left to land: the other kinds' counts
        depend on the query alone (until B2b's final fix wave it was
        cancelled and counted again).
        """
        if not fence.query or not self.is_running:
            return
        running = self._also_in_fence
        if (
            running is not None
            and self._also_in_same_query(running, fence)
            and any(
                worker.node is self
                and worker.group == _ALSO_IN_GROUP
                and not worker.is_finished
                for worker in self.workers
            )
        ):
            return
        self._also_in_fence = fence
        self.run_worker(
            self._also_in_worker(fence),
            group=_ALSO_IN_GROUP,
            exclusive=True,
            exit_on_error=False,
        )

    @staticmethod
    def _also_in_same_query(a: frame_state.ListFence, b: frame_state.ListFence) -> bool:
        """Whether two lists ask the other kinds the same question (the sort,
        tag and generation do not change their counts)."""
        return (
            a.mode == b.mode
            and a.query == b.query
            and a.runtime_source == b.runtime_source
            and a.server_id == b.server_id
        )

    def _resume_also_in(self) -> None:
        """A return finds the no-match message with no counts over it: count again.

        The leave cancelled the counts, and rows that stayed are not read
        again, so no render restarts them. A modal pop with the counts still
        running leaves them alone.
        """
        if any(
            worker.node is self
            and worker.group == _ALSO_IN_GROUP
            and not worker.is_finished
            for worker in self.workers
        ):
            return
        try:
            library = self.query_one(PersonasLibraryPane)
        except QueryError:
            return
        if library.also_in_owed(self.state.search_query):
            self._start_also_in(self._list_fence())

    def _stop_also_in(self) -> None:
        """The search moved on: stop the counts and hide the old query's targets.

        A target that stayed shown could switch kind with a query it was not
        counted for while the newer one debounces (by a click, or Down then
        Enter on the empty list).
        """
        self.workers.cancel_group(self, _ALSO_IN_GROUP)
        try:
            self.query_one(PersonasLibraryPane).hide_also_in()
        except QueryError:
            pass

    async def _also_in_worker(self, fence: frame_state.ListFence) -> None:
        """Count each other kind's matches; a count that fails is left out."""
        current = frame_state.KIND_FOR_MODE.get(fence.mode)
        counts: dict[str, int] = {}
        failed: set[str] = set()
        capped: set[str] = set()
        for kind in frame_state.ALSO_IN_ORDER:
            if kind == current:
                continue
            try:
                counts[kind], is_capped = await self._count_kind_matches(kind, fence)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.opt(exception=True).debug("An Also in count failed.")
                failed.add(kind)
            else:
                if is_capped:
                    capped.add(kind)
        self._apply_also_in(fence, counts, failed, capped)

    def _apply_also_in(
        self,
        fence: frame_state.ListFence,
        counts: dict[str, int],
        failed: set[str],
        capped: set[str] = frozenset(),
    ) -> None:
        """Show the counts only on the list they were counted for (spec 1.5.6's fence).

        The question is the same across a sort or tag change, so the fence is
        matched on the kind, source and query alone (``_also_in_same_query``).
        """
        if not self._also_in_same_query(fence, self._list_fence()):
            return
        try:
            self.query_one(PersonasLibraryPane).show_also_in(counts, failed, capped)
        except QueryError:
            pass

    async def _count_kind_matches(
        self, kind: str, fence: frame_state.ListFence
    ) -> tuple[int, bool]:
        """How many of ``kind`` the query matches, with that kind's own search.

        Characters count with the list's FTS prefix expression (the database
        method; on dev the wrapper answered 0 on an error, and it raises since
        TASK-38228); the server
        source asks its search once, as its list does. Personas page the
        service as their list does; lore books and chat dictionaries filter
        names as theirs do. Raises when a kind cannot be read.

        Returns:
            The count, and whether it is a lower bound: the server search
            answers at most ``_SERVER_CHARACTER_SEARCH_MAX_RESULTS`` rows and,
            with no total, a full page may hide more (its list says ``100+``;
            the cap exists on dev).
        """
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        query = fence.query.strip()
        needle = query.lower()
        if kind == "character" and fence.runtime_source == "server":
            app_owner = self.app_instance
            try:
                service = app_owner.character_persona_scope_service
            except AttributeError:
                service = None
            response = await service.search_characters(
                query, mode="server", limit=_SERVER_CHARACTER_SEARCH_MAX_RESULTS
            )
            rows, total = self._server_character_rows(response)
            if total is not None:
                return total, False
            return len(rows), len(rows) >= _SERVER_CHARACTER_SEARCH_MAX_RESULTS
        if kind == "character":
            db = self._character_db()
            if db is None:
                raise RuntimeError("No character database.")
            count = await asyncio.to_thread(
                run_finite_local_worker,
                db.count_character_cards, search_term=quote_fts5_prefix(query)
            )
            return count, False
        if kind == "persona":
            records = await self.persona_handler.list_all_persona_profiles()
            matched = page_persona_profiles(
                records,
                search_term=query,
                sort_key="name_asc",
                offset=0,
                page_size=max(1, len(records)),
            )[1]
            return matched, False
        if kind == "dictionary":
            service = self._dictionary_scope_service()
            response = await service.list_dictionaries(
                mode="local", include_inactive=True, query=query, limit=0, with_counts=True,
            )
            if "matched" in response:
                return response["matched"], False
            names = [r.get("name", "") for r in response.get("dictionaries") or []]
        else:
            manager = self._lore_manager()
            if manager is None:
                raise RuntimeError("No lore database.")
            books = await asyncio.to_thread(
                run_finite_local_worker, manager.list_world_books, True
            )
            names = [book.get("name", "") for book in books]
        return sum(1 for name in names if needle in str(name).lower()), False

    @on(AlsoInRequested)
    async def _handle_also_in(self, message: AlsoInRequested) -> None:
        """An ``Also in:`` target: that kind's list with the search applied.

        It is a kind switch, so it goes through the unsaved guard; the
        first-match landing is owed inside the switch, so Stay owes nothing.
        """
        message.stop()
        mode = frame_state.MODE_FOR_KIND.get(message.kind)
        query = self.state.search_query
        if mode is None or not query:
            return
        await self._switch_mode(mode, carry_query=query)

    async def _list_window(self, request: frame_state.ListWindowRequest) -> None:
        """One window run: fetch until the request is met, fence, apply once."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        fence = request.fence
        if fence.mode == "dictionaries":
            await self._append_dictionary_window(request)
            return
        if fence.mode != "characters":
            return
        if fence.runtime_source == "server":
            await self._server_list_window(request)
            return
        db = self._character_db()
        if db is None:
            self._window_read_failed(fence)
            if request.replace:
                await self._apply_character_window(
                    request, [], total=0, more=False, failed=True
                )
            return
        term = fence.query.strip()
        search = quote_fts5_prefix(term) if term else None
        cache_key = (search, fence.tag)
        target_index = (
            request.anchor.loaded - 1
            if request.anchor is not None and request.anchor.loaded
            else None
        )
        records: list[dict] = []
        try:
            if request.replace and self._count_cache_key != cache_key:
                total = await asyncio.to_thread(
                    run_finite_local_worker,
                    count_character_page, db, search_term=search, tag=fence.tag
                )
            else:
                total = self._character_total
            if (search or fence.tag) and self._character_unfiltered_total is None:
                # The title's "of M" (spec 1.5.1); counted once, then cached
                # until a write or a source change.
                self._character_unfiltered_total = await asyncio.to_thread(
                    run_finite_local_worker,
                    count_character_page, db
                )
            offset = request.offset
            while True:
                window = await asyncio.to_thread(
                    run_finite_local_worker,
                    get_character_page_for_ui,
                    db,
                    limit=PERSONAS_LIBRARY_PAGE_SIZE,
                    offset=offset,
                    order_by=fence.sort_key,
                    search_term=search,
                    tag=fence.tag,
                )
                if not self._list_fence_is_current(fence):
                    return
                records.extend(window)
                offset += len(window)
                found = request.target_id is None or any(
                    str(record.get("id")) == request.target_id
                    for record in (
                        *records,
                        *([] if request.replace else self._characters),
                    )
                )
                if not frame_state.window_wants_more(
                    loaded=offset,
                    last_window=len(window),
                    window_rows=PERSONAS_LIBRARY_PAGE_SIZE,
                    total=total,
                    target_index=target_index,
                    target_found=found,
                    to_end=request.to_end,
                ):
                    break
        except Exception as exc:
            if not self._list_fence_is_current(fence):
                return
            # The category only: a database error carries SQL or the file's
            # path. Dev logged and toasted the text; fixed here (TASK-38228).
            logger.warning(
                "Character window load failed (category={}).", type(exc).__name__
            )
            self._window_read_failed(fence)
            if request.replace:
                # A failed reload shows no rows of an older sort, tag or source.
                await self._apply_character_window(
                    request, [], total=0, more=False, failed=True
                )
            self._notify("Could not load characters.", "error")
            return
        if request.replace and not (search or fence.tag):
            self._character_unfiltered_total = total
        loaded = (0 if request.replace else len(self._characters)) + len(records)
        await self._apply_character_window(
            request,
            records,
            total=total,
            more=loaded < total,
            cache_key=cache_key,
        )

    async def _server_list_window(self, request: frame_state.ListWindowRequest) -> None:
        """Server-owned characters in windows of 100 (spec 1.5.6 "Server").

        The list call pages by offset; the search call takes no offset (on dev
        too), so a search reads one window of at most 100 and the title reads
        ``100+`` when it is full. A reload first blanks the list so no row of
        the previous source or server stays on screen.
        """
        fence = request.fence
        if request.replace:
            await self._apply_character_window(
                request, [], total=0, more=False, blank=True
            )
        service = getattr(self.app_instance, "character_persona_scope_service", None)
        query = fence.query
        load = getattr(
            service, "search_characters" if query else "list_characters", None
        )
        if fence.server_id is None or not callable(load):
            # The blank above shows "Loading characters…" once slow: a read
            # that cannot start says so instead (dev showed "No characters yet").
            self._window_read_failed(fence)
            if request.replace:
                await self._apply_character_window(
                    request, [], total=0, more=False, failed=True
                )
            return
        size = _SERVER_CHARACTER_SEARCH_MAX_RESULTS
        records: list[dict] = []
        offset = request.offset
        exact_total: int | None = None
        last = 0
        try:
            while True:
                if query:
                    response = await load(query, mode="server", limit=size)
                else:
                    response = await load(mode="server", limit=size, offset=offset)
                if not self._list_fence_is_current(fence):
                    return
                window, server_total = self._server_character_rows(response)
                if server_total is not None:
                    exact_total = server_total
                records.extend(window)
                offset += len(window)
                last = len(window)
                found = request.target_id is None or any(
                    str(record.get("id")) == request.target_id for record in records
                )
                if query or not frame_state.window_wants_more(
                    loaded=offset,
                    last_window=last,
                    window_rows=size,
                    total=exact_total,
                    target_found=found,
                    to_end=request.to_end,
                ):
                    break
        except asyncio.CancelledError:
            raise
        except Exception:
            if not self._list_fence_is_current(fence):
                return
            logger.warning("Server character page load failed.")
            self._window_read_failed(fence)
            if request.replace:
                await self._apply_character_window(
                    request, [], total=0, more=False, failed=True
                )
            self._notify("Could not load server characters.", "error")
            return
        exhausted = last < size
        if exact_total is not None:
            total, total_known = exact_total, True
        else:
            total, total_known = offset, exhausted
        more = (
            not query
            and not exhausted
            and (exact_total is None or offset < exact_total)
        )
        await self._apply_character_window(
            request, records, total=total, more=more, total_known=total_known
        )

    async def _apply_character_window(
        self,
        request: frame_state.ListWindowRequest,
        records: list[dict],
        *,
        total: int,
        more: bool,
        total_known: bool = True,
        cache_key: tuple | None = None,
        failed: bool = False,
        blank: bool = False,
    ) -> None:
        """Commit one fenced character window to the screen and the list (spec 1.5.6).

        A replace calls ``set_options`` once (through ``update_rows``) and
        restores the cursor and top row by id; an append calls ``add_options``
        once with the ids not yet listed. Screen state is committed before the
        pane is looked up, so a screen without its pane still records it. A
        ``blank`` replace empties the list before a reload reads; the empty
        list is no list's rows yet, so no append extends it (TASK-33910.34).
        """
        fence = request.fence
        window = self._window_state
        async with self._render_lock:
            if not self._list_fence_is_current(fence):
                return
            if request.replace:
                self._count_cache_key = cache_key
                self._characters = [dict(record) for record in records]
                self._character_total = total
                self._character_total_known = total_known
                self._character_list_failed = failed
                if blank:
                    window.forget_rows()
                else:
                    window.landing(fence)
            else:
                other_list = fence != window.rows_fence
                if other_list or request.offset != len(self._characters):
                    # The loaded rows belong to another list, or another
                    # window landed first: an append never extends them.
                    return
                self._characters.extend(dict(record) for record in records)
                # A server list with no total learns it window by window:
                # "100+" until a short window arrives (spec 1.5.6 "Server").
                self._character_total = max(total, len(self._characters))
                self._character_total_known = total_known
            if fence.runtime_source == "server" and not (
                fence.query or failed or blank
            ):
                self._server_unfiltered_total = (
                    fence.server_id,
                    self._character_total,
                    self._character_total_known,
                )
            self._update_purpose_line()
            try:
                library = self.query_one(PersonasLibraryPane)
            except QueryError:
                return
            rows = self._build_library_rows(records, "character")
            filtered = fence.runtime_source != "server" and bool(
                fence.query or fence.tag
            )
            if request.replace and blank:
                # A reload of another source reads: nothing of the old list
                # stays up, and "Loading characters…" shows if it is slow.
                await library.show_loading()
            elif request.replace:
                with window.painting():
                    no_match = await library.update_rows(
                        rows,
                        total=(self._character_unfiltered_total or total)
                        if filtered
                        else total,
                        filtered=filtered,
                        matched=total,
                        title=self._character_title(),
                        recovery_copy=_CHARACTERS_LOAD_FAILED if failed else None,
                        anchor=request.anchor,
                        query=fence.query,
                        tag=fence.tag,
                    )
                if no_match:
                    self._start_also_in(fence)
                # On dev the centre kept "Pick a character…" over a search
                # that listed nothing (TASK-33788 AC#4).
                self._refresh_characters_empty_guidance()
                if not self._list_fence_is_current(fence):
                    # The fence moved while the rows painted (a mode, query,
                    # sort, tag or source change): the screen keeps none of
                    # this window, as on dev. The newer owner paints its own
                    # rows once it takes the render lock.
                    self._count_cache_key = None
                    self._characters = []
                    self._character_total = 0
                    window.forget_rows()
                    self._update_purpose_line()
                    return
            else:
                library.item_list.append_rows(rows)
                library.set_title(self._character_title(), total=self._character_total)
            library.item_list.set_more_available(more)
            if fence.runtime_source == "server":
                library.set_sort_label(frame_state.SERVER_SORT_KEY)
                library.set_tag_active(False)
            else:
                cycle = dict(self._character_sort_cycle())
                key = fence.sort_key if fence.sort_key in cycle else "name_asc"
                library.set_sort_label(key)
                library.set_tag_active(bool(fence.tag))
            selected = self.state.selected_entity_id
            if (
                request.replace
                and self.state.selected_entity_kind == "character"
                and selected
            ):
                # One window per keystroke (AC#8): the open item is marked if
                # this window holds it, never fetched past it.
                library.mark_active_row(
                    "character",
                    selected,
                    move_cursor=request.anchor is None,
                    load_through=False,
                )
            if request.to_end and window.take_end():
                library.item_list.move_to_end()
            if request.replace and not blank:
                from ..Persona_Modules import persona_search_completion
                persona_search_completion.land_first_match(self, fence)
            replay = (
                window.take_replay(fence) if request.replace and not blank else None
            )
            if replay is not None:
                # End or a load-through this list's reload deferred or
                # cancelled, with no newer cursor move or selection since:
                # ask for it again on the landed list (TASK-33910.34).
                library.item_list.ask_again(replay)

    async def _reload_character_page(
        self, *, anchor: frame_state.ListAnchor | None = None
    ) -> None:
        """Reload the character list from row 0 in one window run (spec 1.5.6).

        A keystroke, a sort, a tag, a mode switch or a source change passes no
        anchor and reads one window. A write passes the list's anchor, so the
        run loads through every row that was loaded before applying once.
        """
        self._window_state.reload_started()
        await self._run_list_window(
            frame_state.ListWindowRequest(
                fence=self._list_fence(), offset=0, replace=True, anchor=anchor
            )
        )

    async def _reload_active_library(self) -> None:
        """Reload whichever list the active mode shows (sort or source change)."""
        if self.state.active_mode == "characters":
            await self._reload_character_page()
        elif self.state.active_mode == "personas":
            await self._render_profile_rows()
        elif self.state.active_mode == "dictionaries":
            await self._render_dictionary_rows(query=self.state.search_query)
        elif self.state.active_mode == "lore":
            await self._render_lore_rows(query=self.state.search_query)

    def _profile_list_recovery_state(self, exc: Exception) -> DestinationRecoveryState:
        """Build recovery copy when persona listing is unavailable."""

        reason = str(exc).strip() or "The current backend did not return personas."
        disabled_tooltip = (
            f"{reason} Retry Personas or use Characters until personas are available."
        )
        return DestinationRecoveryState(
            status_label="Personas unavailable",
            unavailable_what="Browse personas in Personas",
            why=reason,
            next_action=(
                "Check the current runtime backend or retry after persona support is available"
            ),
            recovery_action="Retry Personas or use Characters",
            authority_owner="persona scope service",
            stable_selector="personas-service-error",
            disabled_tooltip=disabled_tooltip,
        )

    @work(exclusive=True, group="personas-list-refresh")
    async def _refresh_profile_rows_worker(self) -> None:
        """Fetch persona rows and render them while still in Personas mode."""
        try:
            profiles = await self.persona_handler.refresh_persona_list(
                raise_on_unavailable=True
            )
        except Exception as exc:
            logger.opt(exception=True).warning(
                "Could not refresh the persona profile list."
            )
            self._profile_lookup_recovery_state = self._profile_list_recovery_state(exc)
            profiles = []
        else:
            self._profile_lookup_recovery_state = None
        self._profiles = [dict(record) for record in (profiles or [])]
        self._update_purpose_line()
        if not self.is_mounted or self.state.active_mode != "personas":
            # A late result must not render persona rows into another mode.
            return
        try:
            await self._render_profile_rows()
        except Exception:
            # Tolerate refreshes that race screen teardown.
            logger.opt(exception=True).warning(
                "Could not render the persona profile rows."
            )

    async def _render_profile_rows(
        self,
        *,
        expected_query: str | None = None,
        expected_mode: str | None = None,
    ) -> None:
        """Render every persona: filtered and sorted in memory, one ``set_options``.

        ``_profiles`` holds every persona (paged until exhausted by the
        persona handler, spec 1.5.6), so there is no page to keep.
        """
        if expected_query is None:
            expected_query = self.state.search_query
        if expected_mode is None:
            expected_mode = "personas"
        if not self._library_render_snapshot_is_current(
            expected_query=expected_query,
            expected_mode=expected_mode,
        ):
            return
        # "relevance" is characters-only; personas fall back to name_asc.
        sort_key = (
            self.state.sort_key if self.state.sort_key != "relevance" else "name_asc"
        )
        rows_in_order, matched = page_persona_profiles(
            self._profiles,
            search_term=self.state.search_query,
            sort_key=sort_key,
            offset=0,
            page_size=max(1, len(self._profiles)),
        )
        self._window_state.reload_started()
        fence = self._list_fence()
        async with self._render_lock:
            if not self._library_render_snapshot_is_current(
                expected_query=expected_query,
                expected_mode=expected_mode,
            ):
                return
            self._profile_total = matched
            rows = self._build_library_rows(rows_in_order, "persona")
            library = self.query_one(PersonasLibraryPane)
            recovery_state = self._profile_lookup_recovery_state
            filtered = bool(self.state.search_query)
            total = len(self._profiles)
            no_match = await library.update_rows(
                rows,
                total=total,
                filtered=filtered,
                matched=matched,
                title=frame_state.items_border_title(
                    "persona",
                    total=total,
                    matched=matched if filtered else None,
                    failed=recovery_state is not None,
                ),
                recovery_copy=(
                    recovery_state.visible_copy if recovery_state is not None else None
                ),
                recovery_id=(
                    recovery_state.stable_selector
                    if recovery_state is not None
                    else "personas-library-recovery"
                ),
                query=self.state.search_query,
            )
            if no_match:
                self._start_also_in(self._list_fence())
            library.item_list.set_more_available(False)
            if recovery_state is None:
                library.set_sort_label(sort_key)
            if (
                self.state.selected_entity_kind == "persona"
                and self.state.selected_entity_id
            ):
                library.mark_active_row("persona", self.state.selected_entity_id)
            from ..Persona_Modules import persona_search_completion
            persona_search_completion.publish_first_match(self, library, fence)

    @on(PersonaSearchChanged)
    def _handle_search_changed(self, message: PersonaSearchChanged) -> None:
        message.stop()
        # Search does not change selection or center pane — no unsaved guard needed.
        self._list_state_changes += 1
        previous_query = self.state.search_query
        self.state.search_query = message.query.strip()
        if self.state.search_query != previous_query:
            # The user's own search is a newer intent than an import in
            # flight (frame slice B2b). A programmatic clear (a kind switch,
            # an import's landing) sets the state first, so it never bumps.
            self._bump_import_intent()
        now_searching = bool(self.state.search_query)
        was_searching = bool(previous_query)
        if (
            now_searching
            and not was_searching
            and self.state.active_mode == "characters"
        ):
            # First keystroke of a new character search: relevance ranking is the
            # natural default (it only exists while a search is active).
            self.state.sort_key = "relevance"
        elif not now_searching and self.state.sort_key == "relevance":
            # Search cleared: relevance is search-only, fall back to name.
            self.state.sort_key = "name_asc"
        # A changed search reloads from row 0 and (for characters) recounts.
        self._count_cache_key = None
        self._stop_also_in()
        self._cancel_search_debounce()
        query = self.state.search_query
        mode = self.state.active_mode
        serial = self._search_timer_serial
        self._search_debounce_timer = self.set_timer(
            PERSONAS_SEARCH_DEBOUNCE_SECONDS,
            lambda: self._search_timer_fired(serial=serial, query=query, mode=mode),
        )

    def _search_timer_fired(self, *, serial: int, query: str, mode: str) -> None:
        """A debounce timer fired: start its render unless it was superseded or stopped.

        A timer stopped as it fires can still run its callback, and Enter
        stops the live timer and starts the search itself. Starting a stale
        callback's render would clear ``_search_debounce_timer``, which by
        then names the newer keystroke's live timer (Enter in the search box
        would take the search for done: it owed no landing and put the cursor
        on the previous results' first row), or would read the same search
        twice. Both are on dev today (the first shows under load) and are
        closed here: each set and cancel bumps a serial, and a callback
        carrying an old one starts nothing.
        """
        if serial != self._search_timer_serial:
            return
        self._start_debounced_search_render(query=query, mode=mode)

    @on(PersonaSortCycleRequested)
    async def _handle_sort_cycle(self, message: PersonaSortCycleRequested) -> None:
        """Advance the library sort across all live modes."""
        message.stop()
        if self.state.active_mode not in (
            "characters",
            "personas",
            "dictionaries",
            "lore",
        ):
            return
        await self._cycle_sort()

    @staticmethod
    def _sort_named_records(records: list[dict], sort_key: str) -> list[dict]:
        """Sort dictionary or lore records according to ``sort_key``."""
        if sort_key == "modified_desc":
            return sorted(
                records,
                key=lambda r: (
                    str(
                        r.get("last_modified")
                        or r.get("updated_at")
                        or r.get("created_at")
                        or ""
                    ),
                    str(r.get("name") or "").lower(),
                ),
                reverse=True,
            )
        if sort_key == "created_desc":
            return sorted(
                records,
                key=lambda r: (
                    str(r.get("created_at") or r.get("last_modified") or ""),
                    str(r.get("name") or "").lower(),
                ),
                reverse=True,
            )
        return sorted(records, key=lambda r: str(r.get("name") or "").lower())

    async def _cycle_sort(self) -> None:
        """Move ``sort_key`` to the next option and reload from row 0."""
        self._bump_import_intent()  # the user's sort: a newer intent (B2b)
        self._list_state_changes += 1
        self._named_list_sort_explicit = True
        cycle = [key for key, _ in self._character_sort_cycle()]
        current = self.state.sort_key if self.state.sort_key in cycle else cycle[0]
        self.state.sort_key = cycle[(cycle.index(current) + 1) % len(cycle)]
        await self._reload_active_library()

    @on(PersonaTagFilterRequested)
    async def _handle_tag_filter(self, message: PersonaTagFilterRequested) -> None:
        """Open the tag-filter picker (characters only)."""
        message.stop()
        if (
            self.state.active_mode != "characters"
            or not self._local_character_actions_allowed()
            or self._io_dialog_active
        ):
            return
        self._io_dialog_active = True
        self.run_worker(
            self._tag_filter_worker(), group="personas-io", exit_on_error=False
        )

    async def _tag_filter_worker(self) -> None:
        """List tags off-thread, prompt for one, and apply the pick."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        try:
            if self.state.runtime_source == "server":
                return
            db = self._character_db()
            if db is None:
                return
            from ...Widgets.Persona_Widgets.tag_filter_picker import TagFilterPicker

            tags = await asyncio.to_thread(
                run_finite_local_worker, list_character_tags, db
            )
            picked = await self.app.push_screen_wait(
                TagFilterPicker(tags, self.state.tag_filter)
            )
            if picked is TagFilterPicker.CANCEL:
                # Escape: leave the current filter untouched.
                return
            await self._apply_tag_filter(picked)  # None clears the filter
        except Exception as exc:
            # The category only, as the window read (TASK-38228).
            logger.warning("Tag filter failed (category={}).", type(exc).__name__)
            self._notify("Could not read character tags.", "error")
        finally:
            self._io_dialog_active = False

    async def _apply_tag_filter(self, tag: str | None) -> None:
        """Set the characters tag filter and reload (and recount) from row 0."""
        self._bump_import_intent()  # the user's tag pick: a newer intent (B2b)
        self._list_state_changes += 1
        self.state.tag_filter = tag
        self._count_cache_key = None  # (search, tag) changed → recount
        await self._reload_character_page()

    def _cancel_search_debounce(self) -> None:
        """Cancel a pending search render when newer state supersedes it."""

        self._search_timer_serial += 1
        if self._search_debounce_timer is not None:
            self._search_debounce_timer.stop()
            self._search_debounce_timer = None

    def _start_debounced_search_render(self, *, query: str, mode: str) -> None:
        """Start the debounced render after the active timer has fired."""

        self._search_debounce_timer = None
        self.run_worker(
            self._render_search_query(query=query, mode=mode),
            exclusive=True,
            group="personas-library-search",
        )

    async def _render_search_query(self, *, query: str, mode: str) -> None:
        """Render the latest debounced library search for the active mode."""

        if not self._library_render_snapshot_is_current(
            expected_query=query,
            expected_mode=mode,
        ):
            return
        if mode == "characters":
            try:
                await self._render_library_rows(
                    expected_query=query,
                    expected_mode=mode,
                )
            except Exception:
                logger.opt(exception=True).warning(
                    "Could not re-render character rows after search."
                )
        elif mode == "personas":
            try:
                await self._render_profile_rows(
                    expected_query=query,
                    expected_mode=mode,
                )
            except Exception:
                logger.opt(exception=True).warning(
                    "Could not re-render profile rows after search."
                )
                self._window_state.read_failed()
        elif mode == "dictionaries":
            try:
                await self._render_dictionary_rows(query=query)
            except Exception:
                logger.opt(exception=True).warning(
                    "Could not re-render dictionary rows after search."
                )
                self._window_state.read_failed()
        elif mode == "lore":
            try:
                await self._render_lore_rows(query=query)
            except Exception:
                logger.opt(exception=True).warning(
                    "Could not re-render lore rows after search."
                )
                self._window_state.read_failed()

    def _profile_record(self, item_id: str | None) -> dict | None:
        if item_id is None:
            return None
        for record in self._profiles:
            if str(record.get("id")) == str(item_id):
                return record
        return None

    async def _fetch_profile_record(self, persona_id: str) -> dict:
        """Full profile from the scope service; falls back to the cached list row."""
        record, _complete = await self._fetch_profile_record_checked(persona_id)
        return record

    async def _fetch_profile_record_checked(self, persona_id: str) -> tuple[dict, bool]:
        """Full profile plus whether it actually came from the scope service.

        Returns ``(record, complete)``. ``complete`` is ``True`` only for a
        service-backed record; the cached list-row / bare-id fallback is a
        summary (no ``system_prompt``), so callers that need the full card
        (e.g. Console handoffs) must check the flag, while display paths can
        keep showing the partial record.
        """
        fallback = dict(self._profile_record(persona_id) or {"id": persona_id})
        service = getattr(self.app_instance, "character_persona_scope_service", None)
        if service is None or not hasattr(service, "get_persona_profile"):
            return fallback, False
        try:
            record = await service.get_persona_profile(
                persona_id, mode=self.persona_handler.current_mode()
            )
        except Exception:
            logger.opt(exception=True).warning(
                f"Could not fetch persona profile {persona_id}; using the list row.",
            )
            return fallback, False
        if hasattr(record, "model_dump"):
            record = record.model_dump(mode="json")
        if not isinstance(record, dict):
            return fallback, False
        return dict(record), True

    def _dictionary_scope_service(self) -> Any:
        """The app-level dictionaries scope service, or None when absent."""
        return getattr(self.app_instance, "chat_dictionary_scope_service", None)

    @staticmethod
    def _dictionary_row(record: dict) -> LibraryRow:
        # list_dictionaries() ships a cheap entry_count instead of populated
        # entries; fall back to len(entries) for any caller (e.g. the get
        # path) that only sets the latter.
        count = record.get("entry_count")
        if count is None:
            count = len(record.get("entries") or [])
        rules = _whole_count(count)
        state = "on" if record.get("enabled", record.get("is_active", True)) else "off"
        return LibraryRow(
            item_id=str(record.get("id")),
            kind="dictionary",
            name=str(record.get("name") or "Unnamed"),
            meta=frame_state.dictionary_scent(rules) if rules is not None else None,
            state=state,
        )

    async def _render_dictionary_rows(self, query: str = "") -> None:
        """Fetch and render dictionary rows; degrade to recovery copy on failure."""
        expected_mode = "dictionaries"
        expected_query = query.strip()
        if not self._library_render_snapshot_is_current(
            expected_query=expected_query,
            expected_mode=expected_mode,
        ):
            return
        self._window_state.reload_started()
        fence = self._list_fence()
        self._dictionary_lore_request_generation += 1
        request_generation = self._dictionary_lore_request_generation

        service = self._dictionary_scope_service()
        response = {}
        recovery_copy: str | None = None
        sort_kwargs = {"sort_key": fence.sort_key} if self._named_list_sort_explicit else {}
        if service is None:
            records: list[dict] = []
            recovery_copy = (
                "Dictionaries are unavailable: the service is not configured."
            )
        else:
            try:
                response = await service.list_dictionaries(
                    mode="local",
                    include_inactive=True,
                    query=expected_query,
                    limit=PERSONAS_LIBRARY_PAGE_SIZE,
                    with_counts=True,
                    **sort_kwargs,
                )
                records = list(response.get("dictionaries") or [])
            except Exception:
                logger.warning("Could not list chat dictionaries.")
                records = []
                recovery_copy = "Dictionaries could not be loaded."

        needle = expected_query.lower()
        visible = (
            [r for r in records if needle in str(r.get("name", "")).lower()]
            if needle
            else list(records)
        )
        if self._named_list_sort_explicit and response.get("sorted_by") != fence.sort_key:
            visible = self._sort_named_records(visible, fence.sort_key)
        rows = tuple(self._dictionary_row(r) for r in visible)
        total = response.get("total", len(records))
        matched = response.get("matched", len(visible))
        enabled = response.get("enabled_count")
        if enabled is None:
            enabled = sum(1 for r in records if r.get("enabled", r.get("is_active", True)))
        async with self._render_lock:
            if (
                request_generation != self._dictionary_lore_request_generation
                or not self._list_fence_is_current(fence)
                or not self._library_render_snapshot_is_current(
                    expected_query=expected_query,
                    expected_mode=expected_mode,
                )
            ):
                return
            if recovery_copy is None:
                self._dictionaries_cache = visible
                self._dictionary_total = total
                self._dictionary_matched = matched
                self._window_state.landing(fence)
                self._update_purpose_line()
            library = self.query_one(PersonasLibraryPane)
            library.set_sort_label(fence.sort_key)
            with self._window_state.painting():
                no_match = await library.update_rows(
                    rows,
                    total=total,
                    filtered=bool(needle),
                    matched=matched,
                    title=frame_state.items_border_title(
                        "dictionary",
                        total=total,
                        matched=matched if needle else None,
                        enabled=enabled,
                        failed=recovery_copy is not None,
                    ),
                    recovery_copy=recovery_copy,
                    query=expected_query,
                )
            if not self._list_fence_is_current(fence):
                return
            if no_match:
                self._start_also_in(self._list_fence())
            library.item_list.set_more_available(len(visible) < matched)
            from ..Persona_Modules import persona_search_completion
            persona_search_completion.publish_first_match(self, library, fence, request_generation)
            if (
                recovery_copy is None
                and (replay := self._window_state.take_replay(fence)) is not None
            ):
                library.item_list.ask_again(replay)

    async def _append_dictionary_window(
        self, request: frame_state.ListWindowRequest
    ) -> None:
        """Extend the current dictionary list through the requested cursor target."""
        fence = request.fence
        service = self._dictionary_scope_service()
        offset = request.offset
        records = []
        last_count = 0
        sort_kwargs = {"sort_key": fence.sort_key} if self._named_list_sort_explicit else {}
        try:
            while self._list_fence_is_current(fence):
                response = await service.list_dictionaries(
                    mode="local",
                    include_inactive=True,
                    query=fence.query.strip(),
                    limit=PERSONAS_LIBRARY_PAGE_SIZE,
                    offset=offset,
                    **sort_kwargs,
                )
                batch = response["dictionaries"]
                records.extend(batch)
                last_count = len(batch)
                offset += last_count
                found = request.target_id is None or any(
                    str(row["id"]) == request.target_id for row in batch
                )
                if not frame_state.window_wants_more(
                    loaded=offset,
                    last_window=len(batch),
                    window_rows=PERSONAS_LIBRARY_PAGE_SIZE,
                    total=self._dictionary_matched,
                    target_found=found,
                    to_end=request.to_end,
                ):
                    break
        except Exception:
            if self._list_fence_is_current(fence):
                self._window_read_failed(fence)
                self._notify("Could not load more dictionaries.", "error")
            return
        async with self._render_lock:
            if (
                not self._window_state.rows_current(fence)
                or not self._list_fence_is_current(fence)
                or request.offset != len(self._dictionaries_cache)
            ):
                return
            panes = self.query(PersonasLibraryPane)
            if not panes:
                return
            self._dictionaries_cache.extend(records)
            item_list = panes.first().item_list
            item_list.append_rows(tuple(self._dictionary_row(row) for row in records))
            item_list.set_more_available(
                bool(last_count) and offset < self._dictionary_matched
            )
            if request.to_end and self._window_state.take_end():
                item_list.move_to_end()

    def _lore_manager(self) -> Any:
        """A ``WorldBookManager`` bound to the app's local DB, or None when absent."""
        from ...Character_Chat.world_book_manager import WorldBookManager

        db = getattr(self.app_instance, "chachanotes_db", None)
        return WorldBookManager(db) if db is not None else None

    @staticmethod
    def _lore_row(record: dict) -> LibraryRow:
        count = _whole_count(record.get("entry_count") or 0)
        state = "on" if record.get("enabled", True) else "off"
        return LibraryRow(
            item_id=str(record.get("id")),
            kind="lore",
            name=str(record.get("name") or "Unnamed"),
            meta=frame_state.lore_scent(count) if count is not None else None,
            state=state,
            short=str(count) if count is not None else None,
        )

    @staticmethod
    def _list_world_books_with_counts(manager: Any) -> list[dict]:
        """Sync helper run off-thread: list_world_books() plus batched entry counts.

        Task 19c: one ``count_entries_for_books`` GROUP BY replaces the
        per-book ``get_world_book_entries`` reads (full entry rows fetched
        per book just to take ``len()``) the lore render used to issue.
        """
        books = manager.list_world_books(True)
        counts = manager.count_entries_for_books([book["id"] for book in books])
        for book in books:
            book["entry_count"] = counts.get(str(book["id"]), 0)
        return books

    async def _render_lore_rows(self, query: str = "") -> None:
        """Fetch and render lore/world-book rows; degrade to recovery copy on failure."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        expected_mode = "lore"
        expected_query = query.strip()
        if not self._library_render_snapshot_is_current(
            expected_query=expected_query,
            expected_mode=expected_mode,
        ):
            return
        self._window_state.reload_started()
        fence = self._list_fence()
        self._dictionary_lore_request_generation += 1
        request_generation = self._dictionary_lore_request_generation

        manager = self._lore_manager()
        recovery_copy: str | None = None
        if manager is None:
            records: list[dict] = []
            recovery_copy = "Lore is unavailable: the database is not configured."
        else:
            try:
                records = await asyncio.to_thread(
                    run_finite_local_worker,
                    self._list_world_books_with_counts, manager
                )
            except Exception:
                logger.opt(exception=True).warning("Could not list lore books.")
                records = []
                recovery_copy = "Lore books could not be loaded."

        needle = expected_query.lower()
        visible = (
            [r for r in records if needle in str(r.get("name", "")).lower()]
            if needle
            else list(records)
        )
        if self._named_list_sort_explicit:
            visible = self._sort_named_records(visible, self.state.sort_key)
        rows = tuple(self._lore_row(r) for r in visible)
        enabled = sum(1 for r in records if r.get("enabled", True))
        async with self._render_lock:
            if (
                request_generation != self._dictionary_lore_request_generation
                or not self._library_render_snapshot_is_current(
                    expected_query=expected_query,
                    expected_mode=expected_mode,
                )
            ):
                return
            if recovery_copy is None:
                self._lore_books_cache = records
            library = self.query_one(PersonasLibraryPane)
            library.set_sort_label(self.state.sort_key)
            no_match = await library.update_rows(
                rows,
                total=len(records),
                filtered=bool(needle),
                matched=len(visible),
                title=frame_state.items_border_title(
                    "lore",
                    total=len(records),
                    matched=len(visible) if needle else None,
                    enabled=enabled,
                    failed=recovery_copy is not None,
                ),
                recovery_copy=recovery_copy,
                query=expected_query,
            )
            if no_match:
                self._start_also_in(self._list_fence())
            library.item_list.set_more_available(False)
            from ..Persona_Modules import persona_search_completion
            persona_search_completion.publish_first_match(self, library, fence, request_generation)

    # ===== Mode switching =====

    @on(Button.Pressed, ".personas-mode-chip")
    async def _handle_mode_chip(self, event: Button.Pressed) -> None:
        event.stop()
        mode = str(event.button.id or "").removeprefix("personas-mode-")
        await self._switch_mode(mode)

    async def _switch_mode(self, mode: str, *, carry_query: str | None = None) -> None:
        """A user's kind switch (a chip, a key, ``Also in:``): guarded, its read off the pump.

        The switch runs on the caller's pump up to the new kind's read, which
        runs in the list's worker (TASK-33910.41). On dev a chip's and ``Also
        in:``'s handlers awaited the read on the screen's own pump, so the
        blanked list, the loading line and the next key waited for it (B2b's
        probe P9-1); a key's handler held the App's pump the same way. Fixed
        here for all three.

        Args:
            mode: The workbench mode; an unknown or the active one is a no-op.
            carry_query: ``Also in:``'s query, kept in the box and searched.
        """
        if mode not in MODE_CHIP_ORDER or mode == self.state.active_mode:
            return
        await self._run_guarded(
            lambda: self._apply_mode(mode, carry_query=carry_query, await_read=False)
        )

    @on(Button.Pressed, "#personas-library-rail-collapse")
    def _handle_library_rail_collapse(self, event: Button.Pressed) -> None:
        event.stop()
        self._library_rail_collapsed = True
        if self.size.width <= PERSONAS_NARROW_WORKBENCH_MAX_WIDTH:
            self._compact_active_pane = "work"
        self._sync_personas_rails()

    @on(Button.Pressed, "#personas-library-rail-open")
    def _handle_library_rail_open(self, event: Button.Pressed) -> None:
        event.stop()
        self._library_rail_collapsed = False
        if self.size.width <= PERSONAS_NARROW_WORKBENCH_MAX_WIDTH:
            self._compact_active_pane = "library"
        self._sync_personas_rails()

    @on(Button.Pressed, "#personas-inspector-rail-collapse")
    def _handle_inspector_rail_collapse(self, event: Button.Pressed) -> None:
        event.stop()
        self._inspector_rail_collapsed = True
        if self.size.width <= PERSONAS_NARROW_WORKBENCH_MAX_WIDTH:
            self._compact_active_pane = "work"
        self._sync_personas_rails()

    @on(Button.Pressed, "#personas-inspector-rail-open")
    def _handle_inspector_rail_open(self, event: Button.Pressed) -> None:
        event.stop()
        self._inspector_rail_collapsed = False
        if self.size.width <= PERSONAS_NARROW_WORKBENCH_MAX_WIDTH:
            self._compact_active_pane = "inspector"
        self._sync_personas_rails()

    async def _apply_mode(
        self,
        mode: str,
        *,
        carry_query: str | None = None,
        await_read: bool = True,
    ) -> None:
        """Switch the workbench to ``mode`` (its list unfiltered, or searched).

        Args:
            mode: The workbench mode.
            carry_query: ``Also in:``'s switch (spec 1.5.4): the new kind's
                list is searched for this, and the cursor lands on its first
                match. A plain switch clears the search (on dev, always).
            await_read: Whether to wait for the new kind's list read. The
                user's own switches (a chip, a key, ``Also in:``) pass False
                (TASK-33910.41): the read runs in the list's worker behind
                its fence and this returns, so the pump that called (the
                screen's for a chip or ``Also in:``, the App's for a key) is
                free to paint the blanked list and the 250 ms loading line
                and to handle the next key. On dev a chip click and ``Also
                in:`` painted nothing until the read ended. Callers that go
                on to land on a row (an import's landing, a buddy conversion,
                a saved-mode restore) keep the default and wait.
        """
        self._bump_import_intent()
        self._list_state_changes += 1
        self._advance_persona_buddy_session()
        if mode != "characters":
            self._clear_character_tts_profile_suggestion()
        self.workers.cancel_group(self, _ALSO_IN_GROUP)
        self._cancel_search_debounce()
        self._selected_server_character = None
        # switch_mode resets sort_key/tag_filter for a fresh list.
        self._named_list_sort_explicit = False
        self.state.switch_mode(mode)
        self._invalidate_character_tts_controls()
        self._set_persona_editor_runtime_source(self.persona_handler.current_mode())
        # switch_mode does not reset search_query; clear it explicitly and
        # reset the Input widget so the library starts unfiltered in the new
        # mode. A carried query stays in the box as typed.
        self.state.search_query = carry_query or ""
        if carry_query and mode == "characters":
            self.state.sort_key = "relevance"  # as a first typed key sets it
        # The (search, tag) pair changed, so the character count must be
        # recomputed the next time the characters page loads.
        self._count_cache_key = None
        if carry_query is None:
            try:
                search = self.query_one("#personas-library-search", Input)
            except Exception:
                pass
            else:
                # No Input.Changed: its handler would arm the debounce and
                # read and paint the new kind a second time (TASK-33910.39;
                # on dev a switch from a searched box did). The state above
                # is already cleared, so the handler bumped no import intent.
                with search.prevent(Input.Changed):
                    search.value = ""
        self._edit_mode = "view"
        for chip_mode in MODE_CHIP_ORDER:
            active = chip_mode == mode
            chip = self.query_one(f"#personas-mode-{chip_mode}", Button)
            chip.set_class(active, "is-active")
            chip.label = _mode_chip_label(chip_mode, active=active)
        self._update_purpose_line()
        library = self.query_one(PersonasLibraryPane)
        library.set_mode(mode)
        if carry_query:
            # After set_mode, whose kind switch forgets any owed move.
            self._window_state.owe_first(self._list_fence())
        self._sync_local_character_actions()
        is_dictionaries = mode == "dictionaries"
        is_lore = mode == "lore"
        self.query_one(PersonasPreviewPane).display = not (is_dictionaries or is_lore)
        tryit = self.query_one(PersonasDictionaryTryItWidget)
        tryit.display = is_dictionaries
        if is_dictionaries:
            tryit.set_ready(False, "Select a dictionary to preview substitutions.")
        lore_tryit = self.query_one(PersonasLoreTryItWidget)
        lore_tryit.display = is_lore
        if is_lore:
            lore_tryit.set_ready(False, "Select a lore book to preview injections.")
        if mode in MODE_CHIP_ORDER:
            # Spec 1.5.4 "Loading": the old kind's rows go now; the new
            # kind's read below (or the personas worker) ends the wait.
            await library.show_loading()
        # The character dictionaries/world-books panels are only meaningful
        # in Characters mode; they are not one of the exclusive
        # _CENTER_VIEW_IDS pages (they sit alongside the character card
        # rather than replacing it). They used to need a coarse
        # mode-level toggle here, but every branch below already calls
        # _show_center(...), which now gates
        # #personas-character-attachments itself (single source of truth -
        # see _show_center) - leaving Characters mode always lands on a
        # non-character visible_id, so the wrapper is hidden there too.
        # clear_selection empties the conversations panel; drop the caches too.
        self.conversations.reset()
        await self.preview.reset("")
        if self._pruning or self._closing:  # TASK-47109: removal drops the panes.
            return
        # A mode switch clears the character context; reset the transcript
        # speaker labels so a later reply never renders under a stale previous
        # character's name (task-437). A character selection re-sets them.
        self.query_one(PersonasPreviewPane).reset_speakers()
        await self.query_one(PersonasInspectorPane).clear_selection()
        if mode == "personas":
            self._profile_lookup_recovery_state = None
            self._show_center(None)
            self._refresh_profile_rows_worker()
        elif mode in MODE_CHIP_ORDER:
            if not await_read:
                # The read starts at once in the search worker (the step the
                # debounce timer reaches; Escape's rung 8 starts its clear's
                # read the same way) and lands behind the list fence, so a
                # late window of an older switch is dropped (TASK-33910.41).
                self._start_debounced_search_render(
                    query=self.state.search_query, mode=mode
                )
            elif mode == "characters":
                await self._render_library_rows()
            elif mode == "dictionaries":
                await self._render_dictionary_rows(self.state.search_query)
            else:
                await self._render_lore_rows(self.state.search_query)
            self._show_center(None)
        else:
            async with self._render_lock:
                if self._library_render_snapshot_is_current(
                    expected_query="",
                    expected_mode=mode,
                ):
                    await library.update_rows((), total=0, title="")
            self.query_one("#personas-mode-placeholder", Static).update(
                self._mode_placeholder_text(mode)
            )
            self._show_center("#personas-mode-placeholder")

    def _mode_descriptor_text(self, mode: str) -> str:
        """The visible one-line meaning of a mode (falls back for un-described modes)."""
        return frame_state.mode_descriptor(mode)

    def _mode_placeholder_text(self, mode: str) -> str:
        """The inviting placeholder body for a not-yet-built (or departing) mode."""
        return _MODE_PLACEHOLDER_BODY.get(mode, _PLACEHOLDER_FALLBACK)

    def _update_title(self) -> None:
        """Gather the header's inputs and repaint it (spec 1.3; never "Ready")."""
        self._header_inputs = self._gather_header_inputs()
        self._paint_header()

    def _gather_header_inputs(self) -> frame_state.RoleplayHeaderInputs:
        """Read every header input; the chip follows the ADR-046 aggregate (R24)."""
        ready, _reason = self.preview.console_handoff_readiness()
        return frame_state.RoleplayHeaderInputs(
            mode=self.state.active_mode,
            edit_mode=self._edit_mode,
            item_name=self.state.selected_entity_name or "",
            unsaved=frame_state.roleplay_has_unsaved_work(
                self._aggregate_roleplay_draft_snapshot()
            ),
            provider_blocked=not ready,
            runtime_source=self.state.runtime_source,
            server_label=frame_state.runtime_server_label(self.app_instance),
        )

    def _paint_header(self) -> None:
        """Push the header view for the cached inputs; tolerate teardown races."""
        try:
            header = self.query_one("#personas-header", DestinationHeader)
            # Under the same guard (frame slice B2a hardening, not reproduced:
            # the children compose in the header's own block).
            item = header.query_one("#personas-header-item", FittedText)
            unsaved = header.query_one("#personas-header-unsaved", FittedText)
            blocked = header.query_one("#personas-header-blocked", FittedText)
        except Exception:
            logger.opt(exception=True).debug("Could not update the personas header.")
            return
        if self._header_inputs is None:
            return
        width = header.outer_size.width or self.size.width  # first paint: screen
        view = frame_state.build_header_view(self._header_inputs, width)
        header.sync_state(view.state)
        item.set_value(view.item)
        unsaved.set_value(view.unsaved_chip)
        blocked.set_value(view.blocked_chip)

    def _purpose_line_text(self) -> str:
        """Mode descriptor plus the live item count on one line (F-033).

        The count mirrors what the retired status strip showed: the paged
        total for characters, the loaded profile count for personas, and the
        cached list sizes for dictionaries/lore (empty until that mode's
        first render lands, same as the old strip's pre-load "0").
        """
        mode = self.state.active_mode
        count: int | str | None = None
        if mode == "characters":
            # One page is loaded; ``_character_total`` counts the library. A failed
            # read has no count: "(?)" as in the list title, never 0 (TASK-39101).
            count = "(?)" if self._character_list_failed else self._character_total
        elif mode == "personas":
            count = len(self._profiles)
        elif mode == "dictionaries":
            count = self._dictionary_total
        elif mode == "lore":
            count = len(self._lore_books_cache)
        return frame_state.purpose_line(mode, count)

    def _update_purpose_line(self) -> None:
        """Refresh the merged purpose/count line; tolerate teardown races."""
        try:
            self.query_one("#personas-purpose", Static).update(
                self._purpose_line_text()
            )
        except Exception:
            logger.opt(exception=True).debug(
                "Could not update the personas purpose line."
            )

    # ===== Selection =====

    def _advance_persona_buddy_session(self) -> int:
        """Invalidate every older Buddy action, including ABA transitions."""

        self._persona_buddy_session_generation += 1
        return self._persona_buddy_session_generation

    def _capture_actor_pack_export_ui_authority(
        self,
        *,
        source: str,
        actor_kind: str,
        local_actor_id: str,
        actor_revision: int,
    ) -> _ActorPackExportUIAuthority | None:
        """Capture exact pre-picker Workbench, service, and controller authority."""

        service = getattr(self.app_instance, "actor_pack_export_service", None)
        controller = getattr(self.app_instance, "actor_pack_export_controller", None)
        if (
            source != "local"
            or actor_kind not in {"character", "persona"}
            or type(local_actor_id) is not str
            or not local_actor_id
            or type(actor_revision) is not int
            or actor_revision < 1
            or self.state.runtime_source != source
            or self.state.selected_entity_kind != actor_kind
            or self.state.selected_entity_id != local_actor_id
            or service is None
            or controller is None
            or self._edit_mode != "view"
        ):
            return None
        return _ActorPackExportUIAuthority(
            source=source,
            actor_kind=actor_kind,
            local_actor_id=local_actor_id,
            actor_revision=actor_revision,
            session_generation=self._persona_buddy_session_generation,
            screen=self,
            controller=controller,
            service=service,
        )

    def _actor_pack_export_preflight_is_current(
        self, authority: _ActorPackExportUIAuthority
    ) -> bool:
        """Reject navigation, ABA selection, profile, or owner replacement."""

        return (
            authority.screen is self
            and getattr(self.app_instance, "actor_pack_export_controller", None)
            is authority.controller
            and getattr(self.app_instance, "actor_pack_export_service", None)
            is authority.service
            and self.state.runtime_source == authority.source
            and self.state.selected_entity_kind == authority.actor_kind
            and self.state.selected_entity_id == authority.local_actor_id
            and self._persona_buddy_session_generation == authority.session_generation
            and self._edit_mode == "view"
        )

    def _start_actor_pack_export(
        self,
        request: ActorPackExportRequest,
        authority: _ActorPackExportUIAuthority | None = None,
    ) -> tuple[int, _ActorPackExportUIAuthority]:
        """Submit one immutable request while the app retains task ownership."""

        if self._actor_pack_export_operation is not None:
            raise ValueError("actor_pack_export_busy")
        controller = self.app_instance.actor_pack_export_controller
        if authority is None:
            authority = self._capture_actor_pack_export_ui_authority(
                source=self.state.runtime_source,
                actor_kind=self.state.selected_entity_kind,
                local_actor_id=self.state.selected_entity_id,
                actor_revision=getattr(self.state, "selected_entity_revision", 1),
            )
        if authority is None or not self._actor_pack_export_preflight_is_current(
            authority
        ):
            raise ValueError("actor_pack_export_authority_changed")
        operation = controller.start_export(request)
        self._actor_pack_export_operation = operation
        self._actor_pack_export_authority = authority
        return operation, authority

    async def _wait_actor_pack_export(
        self,
        operation: int,
        authority: _ActorPackExportUIAuthority,
    ) -> ActorPackExportOutcome | None:
        """Return an outcome only to the unchanged submitting screen authority."""

        controller = authority.controller
        try:
            outcome = await controller.wait(operation)
            if not self._actor_pack_export_authority_is_current(authority):
                return None
            return outcome
        finally:
            if self._actor_pack_export_operation == operation:
                self._actor_pack_export_operation = None
                self._actor_pack_export_authority = None

    def _actor_pack_export_authority_is_current(
        self, authority: _ActorPackExportUIAuthority
    ) -> bool:
        """Check screen identity, exact selection, source, and ABA generation."""

        return (
            self._actor_pack_export_preflight_is_current(authority)
            and self._actor_pack_export_authority is authority
        )

    async def _refresh_actor_pack_export_eligibility(
        self,
        *,
        source: str,
        actor_kind: str,
        local_actor_id: str,
        session_generation: int,
    ) -> None:
        """Resolve export eligibility off-loop and publish only to exact selection."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        inspector = self.query_one(PersonasInspectorPane)
        if source != "local":
            inspector.set_actor_pack_export_state(
                source=source,
                actor_kind=actor_kind,
                local_actor_id=local_actor_id,
                actor_revision=1,
                eligible=False,
                reason="Save a local copy first",
            )
            return
        service = getattr(self.app_instance, "actor_pack_export_service", None)
        if service is None:
            inspector.set_actor_pack_export_state(
                source=source,
                actor_kind=actor_kind,
                local_actor_id=local_actor_id,
                actor_revision=1,
                eligible=False,
                reason="Actor or portrait is unavailable. Refresh and try again.",
            )
            return
        try:
            eligibility = await asyncio.to_thread(
                run_finite_local_worker,
                service.capture_eligibility,
                actor_kind,
                local_actor_id,
                source=source,
            )
        except (ActorPackExportError, OSError, ValueError):
            eligibility = None
        if (
            service is not getattr(self.app_instance, "actor_pack_export_service", None)
            or session_generation != self._persona_buddy_session_generation
            or self.state.runtime_source != source
            or self.state.selected_entity_kind != actor_kind
            or self.state.selected_entity_id != local_actor_id
        ):
            return
        if eligibility is None:
            inspector.set_actor_pack_export_state(
                source=source,
                actor_kind=actor_kind,
                local_actor_id=local_actor_id,
                actor_revision=1,
                eligible=False,
                reason="Actor or portrait is unavailable. Refresh and try again.",
            )
            return
        inspector.set_actor_pack_export_state(
            source=source,
            actor_kind=actor_kind,
            local_actor_id=local_actor_id,
            actor_revision=eligibility.actor_revision,
            eligible=True,
        )

    def _cancel_actor_pack_export(self) -> None:
        """Signal the app-owned operation without adopting or awaiting its task."""

        operation = self._actor_pack_export_operation
        authority = self._actor_pack_export_authority
        self._actor_pack_export_operation = None
        self._actor_pack_export_authority = None
        if operation is not None and authority is not None:
            authority.controller.cancel(operation)

    def _cancel_actor_pack_import(self) -> None:
        """Signal only the active import operation during screen teardown."""

        controller = getattr(self.app_instance, "actor_pack_import_controller", None)
        operation = self._actor_pack_import_operation
        if operation is not None and controller is not None:
            controller.cancel(operation)

    @on(ActorPackExportRequested)
    async def _handle_actor_pack_export(
        self, message: ActorPackExportRequested
    ) -> None:
        """Open one fenced save flow for the explicitly selected actor."""

        message.stop()
        if self._io_dialog_active or self._actor_pack_export_operation is not None:
            return
        authority = self._capture_actor_pack_export_ui_authority(
            source=message.source,
            actor_kind=message.actor_kind,
            local_actor_id=message.local_actor_id,
            actor_revision=message.actor_revision,
        )
        if authority is None:
            return
        self._io_dialog_active = True
        self.run_worker(
            self._actor_pack_export_dialog_worker(authority),
            group="personas-io",
        )

    async def _actor_pack_export_dialog_worker(
        self, authority: _ActorPackExportUIAuthority
    ) -> None:
        """Choose, confirm, attest, export, and report without retaining paths."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        from ...Widgets.enhanced_file_picker import EnhancedFileSave, Filters

        try:
            if not self._actor_pack_export_preflight_is_current(authority):
                return
            picker = EnhancedFileSave(
                title="Export Actor Pack",
                default_filename=_actor_pack_export_filename(
                    str(self.state.selected_entity_name or "actor")
                ),
                filters=Filters(
                    (
                        "Actor Packs",
                        lambda path: path.suffix.lower() == ".tldw-actor-pack",
                    ),
                    ("All Files", lambda path: True),
                ),
                context="actor_pack_export",
            )
            selected = await self.app.push_screen_wait(picker)
            if not selected or not self._actor_pack_export_preflight_is_current(
                authority
            ):
                return
            try:
                destination = _normalize_actor_pack_destination(selected)
                exists = await asyncio.to_thread(os.path.lexists, destination)
            except (OSError, TypeError, ValueError):
                self._notify("Actor Pack export destination is unavailable.", "error")
                return
            if exists:
                confirmed = await self.app.push_screen_wait(
                    ConfirmationDialog(
                        title="Replace Actor Pack?",
                        message="Replace the existing Actor Pack archive?",
                        confirm_label="Replace",
                    )
                )
                if confirmed is not True:
                    return
            if not self._actor_pack_export_preflight_is_current(authority):
                return
            try:
                eligibility = await asyncio.to_thread(
                    run_finite_local_worker,
                    authority.service.capture_eligibility,
                    authority.actor_kind,
                    authority.local_actor_id,
                    source=authority.source,
                )
                if (
                    eligibility.actor_revision != authority.actor_revision
                    or not self._actor_pack_export_preflight_is_current(authority)
                ):
                    return
                destination_contract = await asyncio.to_thread(
                    capture_actor_pack_destination, destination
                )
                if not self._actor_pack_export_preflight_is_current(authority):
                    return
                request = authority.controller.create_request(
                    actor_kind=authority.actor_kind,
                    local_actor_id=authority.local_actor_id,
                    source=authority.source,
                    destination=destination_contract,
                )
                operation, active_authority = self._start_actor_pack_export(
                    request, authority
                )
                outcome = await self._wait_actor_pack_export(
                    operation, active_authority
                )
            except asyncio.CancelledError:
                raise
            except (
                ActorPackExportControllerError,
                ActorPackExportError,
                ActorPackPublicationError,
                OSError,
                ValueError,
            ):
                self._notify("Actor Pack export failed.", "error")
                return
            if outcome is None:
                return
            if outcome.result is not None and outcome.result.committed:
                if (
                    outcome.result.durability
                    == "actor_pack_export_durability_uncertain"
                ):
                    self._notify(
                        "Actor Pack exported, but durability confirmation is unavailable.",
                        "warning",
                    )
                else:
                    self._notify(f"Exported {destination.name}.", "information")
                return
            if outcome.error_category == "actor_pack_export_cancelled":
                return
            if outcome.error_category == "actor_pack_export_authority_changed":
                self._notify(
                    "Actor Pack export stopped because the actor changed. Try again.",
                    "warning",
                )
                return
            self._notify("Actor Pack export failed.", "error")
        finally:
            self._io_dialog_active = False

    async def _import_actor_pack_from_path(
        self, selected: Path | str, controller: object, importer: object
    ) -> None:
        """Inspect, review, confirm, and activate one picked pack without retaining paths."""

        review: ActorPackImportReview | None = None
        try:
            archive_path = Path(selected).resolve()
            while True:
                request = controller.create_request(archive_path)
                operation = controller.start_inspection(request)
                self._actor_pack_import_operation = operation
                inspected = await controller.wait(operation)
                self._actor_pack_import_operation = None
                if not isinstance(inspected, ActorPackImportOutcome):
                    self._notify("Actor Pack import failed.", "error")
                    return
                if inspected.error_category is not None:
                    self._notify(
                        _actor_pack_import_error_copy(inspected.error_category), "error"
                    )
                    return
                if type(inspected.review) is not ActorPackImportReview:
                    self._notify("Actor Pack import failed.", "error")
                    return
                review = inspected.review
                self._actor_pack_import_review = review
                preview = await asyncio.to_thread(
                    importer.read_portrait_preview, review
                )
                action = await self.app.push_screen_wait(
                    ActorPackImportReviewDialog(review, preview)
                )
                if action is None:
                    return
                if action == "update_existing":
                    confirmed = await self.app.push_screen_wait(
                        ConfirmationDialog(
                            title="Update existing actor?",
                            message=(
                                "Apply only the portable fields and visual sections "
                                "shown in the review? Omitted visual sections will be "
                                "preserved."
                            ),
                            confirm_label="Update actor",
                        )
                    )
                    if confirmed is not True:
                        return
                operation = controller.start_activation(review, action)
                self._actor_pack_import_operation = operation
                activated = await controller.wait(operation)
                self._actor_pack_import_operation = None
                if not isinstance(activated, ActorPackImportOutcome):
                    self._notify("Actor Pack import failed.", "error")
                    return
                if (
                    activated.result is None
                    and activated.error_category == "actor_pack_import_review_stale"
                ):
                    self._notify(
                        _actor_pack_import_error_copy(activated.error_category),
                        "warning",
                    )
                    await asyncio.to_thread(controller.discard_review, review)
                    review = None
                    self._actor_pack_import_review = None
                    continue
                if activated.result is None:
                    from ...Widgets.Persona_Widgets.actor_pack_recovery_notice import (
                        show_actor_pack_recovery_notice,
                    )

                    self._notify(
                        _actor_pack_import_error_copy(activated.error_category), "error"
                    )
                    await show_actor_pack_recovery_notice(self)  # TASK-41114
                    return
                result = activated.result
                self._actor_pack_import_review = None
                review = None
                refresh_errors = await self._refresh_after_actor_pack_activation(result)
                suffix = (
                    " Some views could not refresh."
                    if activated.refresh_errors or refresh_errors
                    else ""
                )
                self._notify(f"Actor Pack imported.{suffix}", "information")
                return
        except asyncio.CancelledError:
            raise
        except (
            ActorPackImportControllerError,
            ActorPackImportError,
            OSError,
            TypeError,
            ValueError,
        ):
            self._notify("Actor Pack import failed.", "error")
        finally:
            self._actor_pack_import_operation = None
            self._actor_pack_import_review = None
            if review is not None:
                await asyncio.to_thread(controller.discard_review, review)
            self._io_dialog_active = False

    async def _refresh_after_actor_pack_activation(
        self, result: object
    ) -> tuple[str, ...]:
        """Refresh each affected mounted consumer without undoing a commit."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        errors: list[str] = []
        actor_kind = getattr(result, "actor_kind", None)
        actor_id = getattr(result, "local_actor_id", None)
        sections = set(getattr(result, "sections", ()) or ())
        try:
            if actor_kind == "character":
                if self.state.active_mode == "characters":
                    await self.character_handler.refresh_character_list()
                    if (
                        actor_id is not None
                        and self._local_character_actions_allowed()
                        and self._aggregate_roleplay_draft_snapshot().is_clean
                    ):
                        db = self._character_db()
                        card = (
                            await asyncio.to_thread(
                                run_finite_local_worker, db.get_character_card_by_id, int(actor_id)
                            )
                            if db is not None
                            else None
                        )
                        if (
                            self.is_attached
                            and self.state.active_mode == "characters"
                            and self._local_character_actions_allowed()
                            and self._aggregate_roleplay_draft_snapshot().is_clean
                        ):
                            await self._select_character(
                                str(actor_id), str((card or {}).get("name") or "Unnamed")
                            )
            elif actor_kind == "persona":
                if self.state.active_mode == "personas":
                    await _wait_unless_superseded(self._refresh_profile_rows_worker())
                    if (
                        actor_id is not None
                        and self._aggregate_roleplay_draft_snapshot().is_clean
                    ):
                        record = await self._fetch_profile_record(str(actor_id))
                        if (
                            self.is_attached
                            and self.state.active_mode == "personas"
                            and self._aggregate_roleplay_draft_snapshot().is_clean
                        ):
                            await self._select_profile(
                                str(actor_id),
                                str((record or {}).get("name") or "Unnamed"),
                            )
        except Exception:
            errors.append("actor_pack_import_refresh_failed")

        for mounted in tuple(getattr(self.app, "screen_stack", ())):
            session = getattr(mounted, "_session", None)
            callbacks: list[tuple[object, tuple[object, ...]]] = [
                (
                    getattr(session, "invalidate_visual_identity_actor", None),
                    (actor_kind, actor_id),
                )
            ]
            if actor_kind == "persona" and "persona-runtime" in sections:
                callbacks.append(
                    (
                        getattr(session, "invalidate_persona_visual_identity", None),
                        (actor_id,),
                    )
                )
            for callback, arguments in callbacks:
                if not callable(callback):
                    continue
                try:
                    response = callback(*arguments)
                    if inspect.isawaitable(response):
                        await response
                except Exception:
                    errors.append("actor_pack_import_refresh_failed")
        if actor_kind == "persona":
            reconcile = getattr(self.app, "reconcile_persona_buddy_view", None)
            if callable(reconcile):
                try:
                    response = reconcile()
                    if inspect.isawaitable(response):
                        await response
                except Exception:
                    errors.append("actor_pack_import_refresh_failed")
        return tuple(errors)

    @on(PersonaEntitySelected)
    async def _handle_entity_selected(self, message: PersonaEntitySelected) -> None:
        message.stop()
        from ..Persona_Modules import persona_search_completion
        if not persona_search_completion.accept_selection(self, message):
            return
        # Explicit user intent supersedes a restore payload retained after a
        # transient view-mount failure.
        self._pending_restore = None
        if message.entity_kind == "character":
            await self._run_guarded(
                lambda: self._select_character(message.entity_id, message.entity_name)
            )
        elif message.entity_kind == "persona":
            await self._run_guarded(
                lambda: self._select_profile(message.entity_id, message.entity_name)
            )
        elif message.entity_kind == "dictionary":
            await self._run_guarded(
                lambda: self._select_dictionary(message.entity_id, message.entity_name)
            )
        elif message.entity_kind == "lore":
            await self._run_guarded(
                lambda: self._select_lore_entry(message.entity_id, message.entity_name)
            )
        # Prompts are not wired here: prompt management is retired from
        # Personas and lives entirely inside Library (Task 7).

    @on(PersonaMarksChanged)
    def _handle_marks_changed(self, message: PersonaMarksChanged) -> None:
        """Track the list's marks of the current kind (the marks bar acts on them).

        Frame slice B2a (spec 3.6, 3.7): bulk Export and Delete live in the
        marks bar, so the Inspector no longer retargets at marks.
        """
        message.stop()
        self._marked_rows = message.marks

    async def _fetch_server_character(self, entity_id: str) -> tuple[str, dict] | None:
        """Fetch one server card and prove its source target and numeric ID."""
        if (
            type(entity_id) is not str
            or re.fullmatch(r"[1-9][0-9]{0,18}", entity_id) is None
        ):
            return None
        character_id = int(entity_id)
        if character_id > _MAX_CHARACTER_ID:
            return None

        expected_server_id = self._active_server_target()
        if expected_server_id is None:
            return None
        service = getattr(self.app_instance, "character_persona_scope_service", None)
        get_character = getattr(service, "get_character", None)
        if not callable(get_character):
            return None
        try:
            response = await get_character(character_id, mode="server")
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Server character detail load failed.")
            self._notify("Could not load the server character.", "error")
            return None
        if (
            self.state.runtime_source != "server"
            or self._active_server_target() != expected_server_id
        ):
            return None

        record = self._character_record_mapping(response)
        if (
            record is None
            or self._server_character_id(record.get("id")) != character_id
        ):
            return None
        record["id"] = character_id
        return expected_server_id, record

    async def _on_character_card_changed(self, message: CharacterCardChanged) -> None:
        """Reload the shown character after a Console save; never drop edits.

        ``message`` arrives via the app-level ``TldwCli.on_character_card_
        changed`` forwarder (TASK-32954 Task 5): Textual delivers an
        App-posted message to App handlers only, so this method is called
        directly rather than through Textual's own dispatch (see
        ``forward_model_catalog_refreshed`` for the identical constraint).

        Fix round 1 (review): this runs under a worker with
        ``exit_on_error=False`` (a background notification must never crash
        the app), and this method also wraps its own body in a try/except --
        ``_select_character`` performs unguarded ``query_one``/DB/server
        work. The unsaved-work check is the same one ``_run_guarded`` uses
        (``self.state.has_unsaved_changes`` plus the three visual-identity
        authoring predicates), not just the character-editor's private
        ``_dirty_posted`` flag, so an unsaved Persona-visual/lore edit made
        while a *different* pane is showing also blocks the silent reload.
        """
        try:
            state = self.state
            if (
                state.runtime_source != "local"  # event ids are local ids (Qodo #8)
                or state.selected_entity_kind != "character"
                or str(state.selected_entity_id) != str(message.character_id)
            ):
                return
            portrait = getattr(self, "_portrait_performance_controller", None)
            if portrait is not None:
                await portrait.check_saved_source()
            state = self.state
            if (
                state.runtime_source != "local"
                or state.selected_entity_kind != "character"
                or str(state.selected_entity_id) != str(message.character_id)
            ):
                return
            if (
                (portrait is not None and portrait.draft is not None)
                or state.has_unsaved_changes
                or self._visual_identity_has_unsaved_authoring()
                or self._persona_shared_visual_identity_has_unsaved_authoring()
                or self._persona_visual_has_unsaved_authoring()
            ):
                self._console_changed_character_ids.add(str(message.character_id))
                self._notify(
                    "This character was changed from the Console. Your unsaved "
                    "edits are kept: Cancel them to load the new version, or "
                    "Save twice to overwrite it with your edits.",
                    "warning",
                )
                return
            # The fresh card arrives later from a thread worker; until then
            # Edit must see "not loaded yet", not the pre-change card whose
            # Save would silently overwrite the Console's edit (Qodo #1).
            self.character_handler.current_character_data = {}
            await self._select_character(
                str(message.character_id),
                state.selected_entity_name,
                # Preserve the live preview chat instead of letting
                # _select_character reset it to the character's greeting.
                restore_preview=self.save_state().get("personas_preview"),
            )
        except Exception:  # noqa: BLE001 - a background notification must never crash the app
            logger.opt(exception=True).warning(
                "Personas character refresh after a Console save failed "
                "(category=character_card_changed_refresh_failed)."
            )

    async def _select_character(
        self, entity_id: str, entity_name: str, *, restore_preview: dict | None = None
    ) -> None:
        self._bump_import_intent()
        self._console_changed_character_ids.discard(str(entity_id))
        self.conversations.close_conversation_preview()
        if self.size.width <= PERSONAS_NARROW_WORKBENCH_MAX_WIDTH:
            self._compact_active_pane = "work"
            self._sync_personas_rails()
        session_generation = self._advance_persona_buddy_session()
        server_record: dict | None = None
        if self.state.runtime_source == "server":
            fetched = await self._fetch_server_character(entity_id)
            if fetched is None:
                return
            server_target, server_record = fetched
            entity_name = str(server_record.get("name") or entity_name or "Unnamed")
            server_record["name"] = entity_name
            self._selected_server_character = (
                server_target,
                dict(server_record),
            )
        else:
            self._selected_server_character = None

        self.state.select_entity(
            entity_kind="character",
            entity_id=entity_id,
            entity_name=entity_name,
        )
        self.query_one(PersonasPreviewPane).set_speakers(character=entity_name)
        self._edit_mode = "view"
        self.query_one(PersonasLibraryPane).mark_active_row("character", entity_id)
        if server_record is None:
            await self.character_handler.load_character(entity_id)
        else:
            self.query_one(PersonasCharacterCardWidget).load_character(server_record)
        self._queue_character_tts_refresh()
        self._show_center("#ccp-character-card-view")
        inspector = self.query_one(PersonasInspectorPane)
        inspector.show_selection(name=entity_name, kind="character")
        inspector.set_unsaved(False)
        inspector.show_validation(())
        self._sync_inspector_console_actions()

        self.conversations.reset()
        if server_record is None:
            # Local-only auxiliary data stays behind the local boundary.
            self.run_worker(
                self._render_inspector_avatar(),
                group="inspector-avatar",
                exclusive=True,
            )
            await self.conversations.load_conversations(entity_id)
        else:
            inspector.set_avatar_thumbnail(None)
            # F-036: a server character with no saved conversations gets the
            # same empty-state copy the local path renders via the
            # controller, not a bare Conversations header.
            await inspector.show_conversations((), empty_copy="No saved conversations.")
            edit_button = self.query_one("#personas-card-edit-character", Button)
            edit_button.disabled = True
            edit_button.tooltip = _SERVER_READ_ONLY_TOOLTIP

        if restore_preview is not None:
            await self.preview.restore_conversation(
                greeting=str(restore_preview.get("greeting") or ""),
                history=list(restore_preview.get("history") or []),
                seeded_for=entity_id,
                greeting_index=int(restore_preview.get("greeting_index") or 0),
            )
        else:
            await self.preview.reset_for_character(
                character_id=entity_id,
                character_name=entity_name,
                record=server_record or self._full_character_record(entity_id),
            )
        if server_record is None:
            await self._refresh_character_dictionaries()
            await self._refresh_character_worldbooks()
        self._sync_local_character_actions()
        await self._refresh_actor_pack_export_eligibility(
            source=self.state.runtime_source,
            actor_kind="character",
            local_actor_id=entity_id,
            session_generation=session_generation,
        )

    async def _select_profile(self, entity_id: str, entity_name: str) -> None:
        self._bump_import_intent()
        session_generation = self._advance_persona_buddy_session()
        source = self.persona_handler.current_mode()
        scope_service = getattr(
            self.app_instance, "character_persona_scope_service", None
        )
        self.state.select_entity(
            entity_kind="persona",
            entity_id=entity_id,
            entity_name=entity_name,
        )
        self._edit_mode = "view"
        self.query_one(PersonasLibraryPane).mark_active_row("persona", entity_id)
        record, complete = await self._fetch_profile_record_checked(entity_id)
        if (
            session_generation != self._persona_buddy_session_generation
            or getattr(self.app_instance, "character_persona_scope_service", None)
            is not scope_service
            or self.state.active_mode != "personas"
            or self.state.runtime_source != source
            or self.persona_handler.current_mode() != source
            or self.state.selected_entity_kind != "persona"
            or self.state.selected_entity_id != entity_id
        ):
            return
        self.query_one(PersonaProfileCardWidget).show_persona(record)
        self._show_center("#ccp-persona-card-view")
        inspector = self.query_one(PersonasInspectorPane)
        revision = record.get("version")
        inspector.show_selection(
            name=entity_name,
            kind="persona",
            source=source,
            entity_id=entity_id,
            revision=revision if type(revision) is int else None,
            profile_current=complete,
            active=(
                record.get("is_active", True) is True
                and record.get("deleted", False) is False
            ),
        )
        # Drop any previous character's portrait: the rail must never show a
        # face that belongs to a different selection.
        inspector.set_avatar_thumbnail(None)
        inspector.set_unsaved(False)
        inspector.show_validation(())
        self._sync_inspector_buddy_status()
        self._sync_inspector_console_actions()
        # Persona profiles have no conversation linkage in the local data.
        self.conversations.reset()
        await inspector.show_conversations(())
        # Profiles have no first_message concept; start the preview empty.
        await self.preview.reset("")
        await self._refresh_actor_pack_export_eligibility(
            source=source,
            actor_kind="persona",
            local_actor_id=entity_id,
            session_generation=session_generation,
        )

    async def _select_dictionary(
        self,
        entity_id: str,
        entity_name: str,
        *,
        raise_on_mount_failure: bool = False,
    ) -> None:
        """Load one dictionary into the center detail; inspector shows the selection."""
        self._bump_import_intent()
        self._advance_persona_buddy_session()
        service = self._dictionary_scope_service()
        if service is None:
            self._notify("Dictionaries service is not configured.", "error")
            return
        try:
            record = await service.get_dictionary(int(entity_id), mode="local")
        except Exception as exc:
            logger.opt(exception=True).warning(
                f"Could not load dictionary {entity_id}."
            )
            self._notify(f"Could not load dictionary: {exc}", "error")
            return
        detail = await self._ensure_center_view("dictionary-detail")
        if not isinstance(detail, PersonasDictionaryDetailWidget):
            if raise_on_mount_failure:
                raise _CenterViewMountUnavailable("dictionary-detail")
            return
        self._edit_mode = "view"
        self.state.has_unsaved_changes = False
        raw_version = record.get("version")
        self._selected_dictionary_version = (
            int(raw_version) if raw_version is not None else None
        )
        self.state.select_entity(
            entity_kind="dictionary", entity_id=entity_id, entity_name=entity_name
        )
        detail.load_dictionary(record)
        detail.load_statistics(
            self._dictionary_statistics(record, entity_id),
            list(record.get("entries") or []),
        )
        self._show_center("#personas-dictionary-detail")
        library = self.query_one(PersonasLibraryPane)
        library.mark_active_row("dictionary", entity_id)
        inspector = self.query_one(PersonasInspectorPane)
        inspector.show_selection(name=entity_name, kind="dictionary")
        self._sync_dictionary_inspector_validation(detail)
        # Drop any previous character's portrait: the rail must never show a
        # face that belongs to a different selection.
        inspector.set_avatar_thumbnail(None)
        tryit = self.query_one(PersonasDictionaryTryItWidget)
        tryit.set_ready(True, "Run the preview to see what this dictionary changes.")
        tryit.set_unsaved_warning(False)
        self._sync_inspector_console_actions()
        self._update_title()
        self._update_purpose_line()
        await self._refresh_dictionary_versions(record=record)
        await self._refresh_dictionary_attachments()

    @staticmethod
    def _dictionary_statistics(record: dict, entity_id: str | int) -> dict | None:
        """The Stats-tab payload, derived from the record already in hand.

        Selecting a dictionary used to load the same row TWICE -- once for the
        detail and once inside ``get_statistics`` -- so the second load is
        derived here instead (task-15469). Never raises: a malformed record
        degrades to ``None``, which the widget renders as "service stats
        unavailable", exactly as a failed ``get_statistics`` call did.
        """
        try:
            from ...Character_Chat.local_chat_dictionary_service import statistics_from_record

            return statistics_from_record(record, dictionary_id=int(entity_id))
        except Exception:
            logger.warning("Could not derive dictionary statistics")
            return None

    @staticmethod
    def _load_lore_book_and_entries(
        manager: Any, book_id: int
    ) -> tuple[dict | None, list[dict]]:
        """Sync helper run off-thread: the book record plus its entries in one hop."""
        record = manager.get_world_book(book_id)
        if record is None:
            return None, []
        entries = manager.get_world_book_entries(book_id)
        return record, entries

    async def _select_lore_entry(
        self,
        entity_id: str,
        entity_name: str,
        *,
        raise_on_mount_failure: bool = False,
    ) -> None:
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        self._bump_import_intent()
        self._advance_persona_buddy_session()
        """Load one lore/world book into the center detail; inspector shows the selection."""
        manager = self._lore_manager()
        if manager is None:
            self._notify(
                "Lore is not configured: the database is unavailable.", "error"
            )
            return
        try:
            record, entries = await asyncio.to_thread(
                run_finite_local_worker,
                self._load_lore_book_and_entries, manager, int(entity_id)
            )
        except Exception as exc:
            logger.opt(exception=True).warning(f"Could not load lore book {entity_id}.")
            self._notify(f"Could not load lore book: {exc}", "error")
            return
        if record is None:
            self._notify("Lore book not found.", "error")
            return
        detail = await self._ensure_center_view("lore-detail")
        if not isinstance(detail, PersonasLoreDetailWidget):
            if raise_on_mount_failure:
                raise _CenterViewMountUnavailable("lore-detail")
            return
        self._edit_mode = "view"
        self.state.has_unsaved_changes = False
        raw_version = record.get("version")
        self._selected_lore_book_version = (
            int(raw_version) if raw_version is not None else None
        )
        self._selected_lore_book = record
        self._selected_lore_entries = entries
        self.state.select_entity(
            entity_kind="lore", entity_id=entity_id, entity_name=entity_name
        )
        detail.load_book({**record, "entries": entries})
        self._show_center("#personas-lore-detail")
        library = self.query_one(PersonasLibraryPane)
        library.mark_active_row("lore", entity_id)
        inspector = self.query_one(PersonasInspectorPane)
        inspector.show_selection(name=entity_name, kind="lore")
        # Drop any previous character's portrait: the rail must never show a
        # face that belongs to a different selection.
        inspector.set_avatar_thumbnail(None)
        lore_tryit = self.query_one(PersonasLoreTryItWidget)
        lore_tryit.set_ready(
            True, "Run the preview to see what this lore book injects."
        )
        lore_tryit.set_unsaved_warning(False)
        lore_tryit.set_book_disabled_warning(not bool(record.get("enabled", True)))
        self._sync_inspector_console_actions()
        self._update_title()
        self._update_purpose_line()
        await self._refresh_lore_attachments()

    async def _refresh_lore_attachments(self) -> None:
        """Reload the Attachments tab for the selected lore book."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        entity_id = self.state.selected_entity_id
        if self.state.selected_entity_kind != "lore" or not entity_id:
            return
        manager = self._lore_manager()
        if manager is None:
            return
        try:
            rows = await asyncio.to_thread(
                run_finite_local_worker,
                manager.get_conversations_for_world_book, int(entity_id)
            )
        except Exception as exc:
            logger.opt(exception=True).warning("Could not load lore attachments.")
            self._notify(f"Could not load attachments: {exc}", "error")
            rows = []  # clear stale rows on failure rather than leave a lying table
        # Guard against a stale write: if the user switched books while the query
        # was in flight, a newer refresh now owns the table — don't clobber it.
        if (
            self.state.selected_entity_id != entity_id
            or self.state.selected_entity_kind != "lore"
        ):
            return
        try:
            self.query_one(PersonasLoreDetailWidget).load_attachments(rows)
            self.query_one(PersonasInspectorPane).set_attachment_count(len(rows))
        except QueryError:
            pass

    def _sync_dictionary_inspector_validation(
        self, detail: PersonasDictionaryDetailWidget
    ) -> None:
        """Push dictionary entry validation counts to the Inspector (RP-31)."""
        try:
            inspector = self.query_one(PersonasInspectorPane)
        except QueryError:
            return
        valid_count, invalid_count = detail.validation_counts()
        if valid_count or invalid_count:
            inspector.show_validation(
                (), valid_count=valid_count, invalid_count=invalid_count
            )
        else:
            inspector.show_validation(())

    async def _refresh_dictionary_statistics(self, record: dict) -> None:
        """Re-feed the Stats tab for the given loaded record (best-effort).

        Args:
            record: The freshly loaded dictionary record (post save/revert)
                whose entries seed the client-side stats enrichment.
        """
        entity_id = self.state.selected_entity_id
        service = self._dictionary_scope_service()
        if service is None or not entity_id:
            return
        self.query_one(PersonasDictionaryDetailWidget).load_statistics(
            self._dictionary_statistics(record, entity_id),
            list(record.get("entries") or []),
        )

    @on(DictionarySettingsEdited)
    def _handle_dictionary_settings_edited(
        self, message: DictionarySettingsEdited
    ) -> None:
        message.stop()
        if self.state.selected_entity_kind != "dictionary":
            return
        # A Changed message queued behind Save can describe an older baseline.
        is_dirty = self.query_one(PersonasDictionaryDetailWidget).has_unsaved_settings
        try:
            self.query_one(PersonasDictionaryTryItWidget).set_unsaved_warning(is_dirty)
        except QueryError:
            pass
        if self.state.has_unsaved_changes != is_dirty:
            self.state.has_unsaved_changes = is_dirty
            self._sync_title_and_console_actions()

    @on(LoreSettingsEdited)
    def _handle_lore_settings_edited(self, message: LoreSettingsEdited) -> None:
        message.stop()
        if self.state.selected_entity_kind != "lore":
            return
        is_dirty = self.query_one(PersonasLoreDetailWidget).has_unsaved_settings
        try:
            self.query_one(PersonasLoreTryItWidget).set_unsaved_warning(is_dirty)
        except QueryError:
            pass
        if self.state.has_unsaved_changes != is_dirty:
            self.state.has_unsaved_changes = is_dirty
            self._sync_title_and_console_actions()

    @on(DictionarySettingsSaveRequested)
    async def _handle_dictionary_settings_save(
        self, message: DictionarySettingsSaveRequested
    ) -> None:
        message.stop()
        if (
            self.state.selected_entity_kind != "dictionary"
            or not self.state.selected_entity_id
        ):
            return
        detail = self.query_one(PersonasDictionaryDetailWidget)
        payload = dict(message.payload)
        submitted_snapshot = message.submitted_snapshot
        if submitted_snapshot is None:
            submitted_snapshot = detail._settings_snapshot()
        if not payload.get("name"):
            detail.set_status("A name is required.")
            return
        service = self._dictionary_scope_service()
        if service is None:
            self._notify("Dictionaries service is not configured.", "error")
            return
        if self._dictionary_settings_save_inflight:
            return
        entity_id = self.state.selected_entity_id
        completion: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._dictionary_settings_save_completion = completion
        self._dictionary_settings_save_inflight = True
        try:
            try:
                record = await service.update_dictionary(
                    int(entity_id),
                    payload,
                    mode="local",
                    expected_version=self._selected_dictionary_version,
                )
            except ConflictError:
                msg = "Save failed: the dictionary changed since it was loaded. Reselect and try again."
                if detail.is_attached and not detail._pruning and self.state.selected_entity_id == entity_id:
                    detail.set_status(msg)
                else:
                    self._notify(msg, "error")
                return
            except Exception as exc:
                logger.opt(exception=True).warning(f"Could not save dictionary {entity_id}.")
                msg = f"Save failed: {exc}"
                if detail.is_attached and not detail._pruning and self.state.selected_entity_id == entity_id:
                    detail.set_status(msg)
                else:
                    self._notify(msg, "error")
                return
            finally:
                self._dictionary_settings_save_inflight = False
            from ..Persona_Modules.persona_save_completion import (
                finish_dictionary_settings_save,
            )

            await finish_dictionary_settings_save(
                self, detail, record, submitted_snapshot, entity_id
            )
        finally:
            self._dictionary_settings_save_inflight = False
            if not completion.done():
                completion.set_result(None)
            if self._dictionary_settings_save_completion is completion:
                self._dictionary_settings_save_completion = None

    _MARKDOWN_LOSSY_FIELDS = (
        "regex/type, probability, group, max replacements, timed effects, "
        "enabled, case-sensitivity, priority"
    )

    @on(DictionaryExportRequested)
    async def _handle_dictionary_export(
        self, message: DictionaryExportRequested
    ) -> None:
        message.stop()
        if (
            self.state.selected_entity_kind != "dictionary"
            or not self.state.selected_entity_id
        ):
            return
        if self._io_dialog_active:
            return
        self._io_dialog_active = True
        self.run_worker(
            self._dictionary_export_worker(message.fmt), group="personas-io"
        )

    async def _confirm_lossy_markdown_export(self) -> bool:
        """True when the user accepted the lossy-markdown warning."""
        dialog = ConfirmationDialog(
            title="Export Markdown",
            message=(
                "Markdown keeps only pattern and replacement text. These fields "
                f"are DROPPED: {self._MARKDOWN_LOSSY_FIELDS}. Use JSON for a full backup."
            ),
            confirm_label="Export anyway",
            cancel_label="Cancel",
        )
        try:
            return bool(await self.app.push_screen_wait(dialog))
        except Exception:
            logger.opt(exception=True).warning(
                "Could not show the lossy-export dialog."
            )
            return False

    async def _dictionary_export_worker(self, fmt: str) -> None:
        """Export the selected dictionary to a JSON or markdown file.

        Args:
            fmt: Export format - ``"json"`` for a full-fidelity backup or
                ``"markdown"`` for a lossy, human-readable summary.
        """
        try:
            if fmt == "markdown" and not await self._confirm_lossy_markdown_export():
                return
            entity_id = self.state.selected_entity_id
            service = self._dictionary_scope_service()
            if service is None or not entity_id:
                return
            detail = self.query_one(PersonasDictionaryDetailWidget)
            try:
                if fmt == "json":
                    response = await service.export_json(int(entity_id), mode="local")
                    body = json.dumps(response, indent=2, ensure_ascii=False)
                    extension = "json"
                else:
                    response = await service.export_markdown(
                        int(entity_id), mode="local"
                    )
                    body = str(response.get("content") or "")
                    extension = "md"
            except Exception as exc:
                logger.opt(exception=True).warning(
                    f"Could not export dictionary {entity_id}."
                )
                detail.set_status(f"Export failed: {exc}")
                return
            name = str(self.state.selected_entity_name or "dictionary")
            slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "dictionary"
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            exports_dir = get_user_data_dir() / "exports"
            temp = None
            try:
                # task-32804.12: file I/O off the event loop, like the
                # sibling `_lore_export_worker`.
                await asyncio.to_thread(exports_dir.mkdir, parents=True, exist_ok=True)
                target = exports_dir / f"{slug}-{stamp}.{extension}"
                temp = exports_dir / f".{slug}-{stamp}.{extension}.tmp"
                await asyncio.to_thread(temp.write_text, body, "utf-8")
                await asyncio.to_thread(temp.replace, target)
            except OSError as exc:
                logger.opt(exception=True).warning("Could not write the export file.")
                if temp is not None:
                    temp.unlink(missing_ok=True)
                detail.set_status(f"Export failed: {exc}")
                return
            detail.set_status(f"Exported to {target}")
        except Exception as exc:
            logger.opt(exception=True).error(
                f"Unexpected error exporting dictionary {fmt!r}."
            )
            self._notify(f"Export failed: {exc}", "error")
        finally:
            self._io_dialog_active = False

    async def _reload_selected_dictionary_entries(self) -> bool:
        """Re-fetch entries + version after a mutation (positional ids shift).

        Returns:
            True on success; False on an internal failure path (already
            surfaced via ``detail.set_status``), so callers know not to
            clobber that status with a blanket "".
        """
        entity_id = self.state.selected_entity_id
        service = self._dictionary_scope_service()
        if (
            service is None
            or self.state.selected_entity_kind != "dictionary"
            or not entity_id
        ):
            return False
        detail = self.query_one(PersonasDictionaryDetailWidget)
        try:
            record = await service.get_dictionary(int(entity_id), mode="local")
        except Exception as exc:
            logger.opt(exception=True).warning(
                f"Could not reload dictionary {entity_id} entries."
            )
            detail.set_status(f"Reload failed: {exc}")
            return False
        raw_version = record.get("version")
        self._selected_dictionary_version = (
            int(raw_version) if raw_version is not None else None
        )
        detail.update_entries(list(record.get("entries") or []))
        self._sync_dictionary_inspector_validation(detail)
        detail.load_statistics(
            self._dictionary_statistics(record, entity_id),
            list(record.get("entries") or []),
        )
        await self._render_dictionary_rows(query=self.state.search_query)
        self.query_one(PersonasLibraryPane).mark_active_row("dictionary", entity_id)
        await self._refresh_dictionary_versions(record=record)
        return True

    async def _refresh_dictionary_versions(self, *, record: dict | None = None) -> None:
        """Feed the Versions tab for the selected dictionary (best-effort).

        Args:
            record: The record the caller just loaded, when it has one. It
                seeds a missing history baseline so the service does not load
                the same row again (task-15469).
        """
        entity_id = self.state.selected_entity_id
        service = self._dictionary_scope_service()
        if (
            service is None
            or self.state.selected_entity_kind != "dictionary"
            or not entity_id
        ):
            return
        detail = self.query_one(PersonasDictionaryDetailWidget)
        kwargs = {} if record is None else {"record": record}
        try:
            response = await service.list_versions(
                int(entity_id), mode="local", **kwargs
            )
        except Exception:
            logger.opt(exception=True).warning(
                f"Could not list dictionary {entity_id} versions."
            )
            detail.load_versions([])
            return
        detail.load_versions(list(response.get("versions") or []))

    async def _refresh_dictionary_attachments(self) -> None:
        """Re-feed the Attachments tab for the selected dictionary (best-effort)."""
        entity_id = self.state.selected_entity_id
        service = self._dictionary_scope_service()
        if (
            service is None
            or self.state.selected_entity_kind != "dictionary"
            or not entity_id
        ):
            return
        detail = self.query_one(PersonasDictionaryDetailWidget)
        try:
            response = await service.list_dictionary_conversations(
                int(entity_id), mode="local"
            )
        except Exception:
            logger.opt(exception=True).warning(
                f"Could not list conversations for dictionary {entity_id}."
            )
            detail.load_attachments([])
            try:
                self.query_one(PersonasInspectorPane).set_attachment_count(0)
            except QueryError:
                pass
            return
        conversations = list(response.get("conversations") or [])
        detail.load_attachments(conversations)
        try:
            self.query_one(PersonasInspectorPane).set_attachment_count(
                len(conversations)
            )
        except QueryError:
            pass

    @on(DictionaryAttachRequested)
    async def _handle_dictionary_attach(
        self, message: DictionaryAttachRequested
    ) -> None:
        message.stop()
        if (
            self.state.selected_entity_kind != "dictionary"
            or not self.state.selected_entity_id
        ):
            return
        if self._io_dialog_active:
            return
        self._io_dialog_active = True
        self.run_worker(self._dictionary_attach_worker(), group="personas-io")

    async def _dictionary_attach_worker(self) -> None:
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        try:
            entity_id = self.state.selected_entity_id
            service = self._dictionary_scope_service()
            if service is None or not entity_id:
                return
            detail = self.query_one(PersonasDictionaryDetailWidget)
            try:
                convs = await asyncio.to_thread(
                    run_finite_local_worker, self._list_attachable_conversations
                )
            except Exception as exc:
                logger.opt(exception=True).warning(
                    "Could not load conversations for the attach picker."
                )
                detail.set_status(f"Attach failed: {exc}")
                return
            from ...Widgets.Persona_Widgets.dictionary_attach_picker import (
                DictionaryAttachPicker,
            )

            try:
                picked = await self.app.push_screen_wait(DictionaryAttachPicker(convs))
            except Exception:
                logger.warning("Could not show the dictionary attach picker.")
                return
            if not picked:
                return
            try:
                await service.attach_to_conversation(
                    int(entity_id), str(picked), mode="local"
                )
            except ConflictError:
                detail.set_status(
                    "Attach failed: the conversation changed since it was loaded. Try again."
                )
                return
            except Exception as exc:
                logger.opt(exception=True).warning(
                    f"Could not attach dictionary {entity_id}."
                )
                detail.set_status(f"Attach failed: {exc}")
                return
            await self._refresh_dictionary_attachments()
        finally:
            self._io_dialog_active = False

    def _list_attachable_conversations(self) -> list[dict]:
        """Conversations offered by the attach picker (title + string id). Sync DB read."""
        db = getattr(self.app_instance, "chachanotes_db", None)
        if db is None or not hasattr(db, "search_conversations_page"):
            return []
        # search_conversations_page(query, *, limit=50, offset=0, ...) always
        # returns a (rows, total, elapsed_seconds) tuple; unwrap defensively
        # in case a future/alternate DB implementation returns a bare list.
        page = db.search_conversations_page(
            query="", scope_type="all", limit=200, offset=0
        )
        results = page[0] if isinstance(page, tuple) else page
        rows = []
        for conv in results or []:
            if conv.get("id") is None:
                continue
            rows.append(
                {
                    "conversation_id": str(conv.get("id")),
                    "title": str(conv.get("title") or "(untitled)"),
                }
            )
        return rows

    @on(DictionaryDetachRequested)
    async def _handle_dictionary_detach(
        self, message: DictionaryDetachRequested
    ) -> None:
        message.stop()
        entity_id = self.state.selected_entity_id
        service = self._dictionary_scope_service()
        if service is None or not entity_id:
            return
        detail = self.query_one(PersonasDictionaryDetailWidget)
        try:
            await service.detach_from_conversation(
                int(entity_id), str(message.conversation_id), mode="local"
            )
        except Exception as exc:
            logger.opt(exception=True).warning(
                f"Could not detach dictionary {entity_id}."
            )
            detail.set_status(f"Detach failed: {exc}")
            return
        await self._refresh_dictionary_attachments()

    # ===== Character dictionary attach/detach (Roleplay P1f) =====

    async def _refresh_character_dictionaries(self) -> None:
        """Re-feed the character dictionaries panel (best-effort)."""
        if self.state.runtime_source == "server":
            return
        entity_id = self.state.selected_entity_id
        service = self._dictionary_scope_service()
        if (
            service is None
            or self.state.selected_entity_kind != "character"
            or not entity_id
        ):
            return
        panel = self.query_one(PersonasCharacterDictionariesWidget)
        try:
            response = await service.list_character_dictionaries(
                int(entity_id), mode="local"
            )
        except Exception:
            logger.opt(exception=True).warning(
                f"Could not list dictionaries for character {entity_id}."
            )
            panel.load_character_dictionaries([])
            return
        panel.load_character_dictionaries(list(response.get("dictionaries") or []))

    async def _refresh_character_worldbooks(self) -> None:
        """Re-feed the character world-books panel (best-effort)."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        if self.state.runtime_source == "server":
            return
        entity_id = self.state.selected_entity_id
        if self.state.selected_entity_kind != "character" or not entity_id:
            return
        manager = self._lore_manager()
        if manager is None:
            return
        try:
            rows = await asyncio.to_thread(
                run_finite_local_worker,
                manager.get_world_books_for_character, int(entity_id)
            )
        except Exception:
            logger.opt(exception=True).warning(
                f"Could not list world books for character {entity_id}."
            )
            rows = []
        if (
            self.state.selected_entity_id != entity_id
            or self.state.selected_entity_kind != "character"
        ):
            return
        try:
            self.query_one(PersonasCharacterWorldBooksWidget).load_world_books(rows)
        except QueryError:
            pass

    @on(CharacterDictionaryAttachRequested)
    async def _handle_character_dictionary_attach(
        self, message: CharacterDictionaryAttachRequested
    ) -> None:
        message.stop()
        if not self._local_character_actions_allowed():
            return
        if (
            self.state.selected_entity_kind != "character"
            or not self.state.selected_entity_id
        ):
            return
        if self._io_dialog_active:
            return
        self._io_dialog_active = True
        self.run_worker(self._character_dictionary_attach_worker(), group="personas-io")

    async def _character_dictionary_attach_worker(self) -> None:
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        try:
            if not self._local_character_actions_allowed():
                return
            entity_id = self.state.selected_entity_id
            service = self._dictionary_scope_service()
            if service is None or not entity_id:
                return
            char_id = int(entity_id)
            try:
                dicts = await asyncio.to_thread(
                    run_finite_local_worker,
                    self._list_attachable_dictionaries, char_id
                )
            except Exception:
                logger.opt(exception=True).warning(
                    "Could not load dictionaries for the attach picker."
                )
                return
            try:
                from ...Widgets.Persona_Widgets.dictionary_picker import (
                    DictionaryPicker,
                )

                picked = await self.app.push_screen_wait(DictionaryPicker(dicts))
            except Exception:
                logger.opt(exception=True).warning(
                    "Could not show the dictionary picker."
                )
                return
            if not picked:
                return
            if not self._local_character_actions_allowed():
                return
            try:
                await service.attach_to_character(int(picked), char_id, mode="local")
            except ConflictError:
                self._notify(
                    "Attach failed: the character changed since it was loaded. Try again.",
                    "warning",
                )
                return
            except Exception:
                logger.opt(exception=True).warning(
                    f"Could not attach dictionary to character {char_id}."
                )
                return
            await self._refresh_character_dictionaries()
            await self._sync_character_editor_dictionaries(char_id)
        finally:
            self._io_dialog_active = False

    def _list_attachable_dictionaries(self, character_id: int) -> list[dict]:
        """Local dictionaries NOT already attached to this character (sync DB read)."""
        if not self._local_character_actions_allowed():
            return []
        db = getattr(self.app_instance, "chachanotes_db", None)
        if db is None:
            return []
        from ...Character_Chat import Chat_Dictionary_Lib as cdl

        attached = set()
        record = db.get_character_card_by_id(int(character_id))
        for block in cdl.load_character_dictionaries(record):
            attached.add(block.get("name"))
        rows = []
        for d in (
            cdl.list_chat_dictionaries(db, limit=1000, include_disabled=True) or []
        ):
            name = d.get("name")
            did = d.get("id")
            if name in attached:
                continue
            rows.append({"dictionary_id": int(did), "name": str(name)})
        return rows

    async def _sync_character_editor_dictionaries(self, character_id: int) -> None:
        """Keep the editor's base coherent after an out-of-band attach/detach."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        if not self._local_character_actions_allowed():
            return
        db = getattr(self.app_instance, "chachanotes_db", None)
        if db is None:
            return
        try:
            record = await asyncio.to_thread(
                run_finite_local_worker,
                db.get_character_card_by_id, int(character_id)
            )
        except Exception:
            return
        if not record:
            return
        ext = (
            record.get("extensions")
            if isinstance(record.get("extensions"), dict)
            else {}
        )
        try:
            editor = self.query_one(PersonasCharacterEditorWidget)
        except Exception:
            return
        if int(editor._character_data.get("id") or 0) == int(character_id):
            editor.sync_attached_dictionaries(
                ext.get("chat_dictionaries") or [], record.get("version")
            )

    @on(CharacterDictionaryDetachRequested)
    async def _handle_character_dictionary_detach(
        self, message: CharacterDictionaryDetachRequested
    ) -> None:
        message.stop()
        if not self._local_character_actions_allowed():
            return
        entity_id = self.state.selected_entity_id
        service = self._dictionary_scope_service()
        if (
            service is None
            or self.state.selected_entity_kind != "character"
            or not entity_id
        ):
            return
        char_id = int(entity_id)
        try:
            await service.detach_from_character(
                char_id, str(message.dictionary_name), mode="local"
            )
        except ConflictError:
            self._notify(
                "Detach failed: the character changed since it was loaded. Try again.",
                "warning",
            )
            return
        except Exception:
            logger.opt(exception=True).warning(
                f"Could not detach dictionary from character {char_id}."
            )
            return
        await self._refresh_character_dictionaries()
        await self._sync_character_editor_dictionaries(char_id)

    @on(CharacterWorldBookAttachRequested)
    async def _handle_character_worldbook_attach(
        self, message: CharacterWorldBookAttachRequested
    ) -> None:
        message.stop()
        if not self._local_character_actions_allowed():
            return
        if (
            self.state.selected_entity_kind != "character"
            or not self.state.selected_entity_id
        ):
            return
        if self._io_dialog_active:
            return
        self._io_dialog_active = True
        self.run_worker(self._character_worldbook_attach_worker(), group="personas-io")

    async def _character_worldbook_attach_worker(self) -> None:
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        try:
            if not self._local_character_actions_allowed():
                return
            entity_id = self.state.selected_entity_id
            manager = self._lore_manager()
            if manager is None or not entity_id:
                return
            char_id = int(entity_id)
            try:
                books = await asyncio.to_thread(
                    run_finite_local_worker,
                    self._list_attachable_world_books, char_id
                )
            except Exception:
                logger.opt(exception=True).warning(
                    "Could not load world books for the attach picker."
                )
                self._notify("Attach failed: could not list world books.", "error")
                return
            try:
                from ...Widgets.Persona_Widgets.world_book_picker import WorldBookPicker

                picked = await self.app.push_screen_wait(WorldBookPicker(books))
            except Exception:
                logger.opt(exception=True).warning(
                    "Could not show the world-book picker."
                )
                return
            if picked is None:
                return
            if not self._local_character_actions_allowed():
                return
            try:
                await asyncio.to_thread(
                    run_finite_local_worker,
                    manager.attach_world_book_to_character, int(picked), char_id
                )
            except ConflictError:
                self._notify(
                    "Attach failed: the character changed since it was loaded. Try again.",
                    "warning",
                )
                return
            except Exception as exc:
                logger.opt(exception=True).warning(
                    f"Could not attach world book to character {char_id}."
                )
                self._notify(f"Attach failed: {exc}", "error")
                return
            await self._refresh_character_worldbooks()
            await self._sync_character_editor_worldbooks(char_id)
            self._notify("Attached to character.", "information")
        finally:
            self._io_dialog_active = False

    def _list_attachable_world_books(self, character_id: int) -> list[dict]:
        """Standalone world books NOT already attached to this character (sync DB read)."""
        if not self._local_character_actions_allowed():
            return []
        manager = self._lore_manager()
        if manager is None:
            return []
        attached = {
            str(r.get("name"))
            for r in manager.get_world_books_for_character(int(character_id))
        }
        rows = []
        for b in manager.list_world_books(include_disabled=False) or []:
            name = b.get("name")
            if str(name) in attached:
                continue
            rows.append({"world_book_id": int(b.get("id")), "name": str(name)})
        return rows

    async def _sync_character_editor_worldbooks(self, character_id: int) -> None:
        """Keep the editor's base coherent after an out-of-band attach/detach."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        if not self._local_character_actions_allowed():
            return
        db = getattr(self.app_instance, "chachanotes_db", None)
        if db is None:
            return
        try:
            record = await asyncio.to_thread(
                run_finite_local_worker,
                db.get_character_card_by_id, int(character_id)
            )
        except Exception:
            return
        if not record:
            return
        ext = (
            record.get("extensions")
            if isinstance(record.get("extensions"), dict)
            else {}
        )
        try:
            editor = self.query_one(PersonasCharacterEditorWidget)
        except Exception:
            return
        if int(editor._character_data.get("id") or 0) == int(character_id):
            editor.sync_attached_world_books(
                ext.get(CHARACTER_WORLD_BOOKS_KEY) or [], record.get("version")
            )

    @on(CharacterWorldBookDetachRequested)
    async def _handle_character_worldbook_detach(
        self, message: CharacterWorldBookDetachRequested
    ) -> None:
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        message.stop()
        if not self._local_character_actions_allowed():
            return
        entity_id = self.state.selected_entity_id
        if self.state.selected_entity_kind != "character" or not entity_id:
            return
        manager = self._lore_manager()
        if manager is None:
            return
        char_id = int(entity_id)
        try:
            await asyncio.to_thread(
                run_finite_local_worker,
                manager.detach_world_book_from_character, char_id, str(message.name)
            )
        except ConflictError:
            self._notify(
                "Detach failed: the character changed since it was loaded. Try again.",
                "warning",
            )
            return
        except Exception:
            logger.opt(exception=True).warning(
                f"Could not detach world book from character {char_id}."
            )
            return
        await self._refresh_character_worldbooks()
        await self._sync_character_editor_worldbooks(char_id)
        self._notify("Detached from character.", "information")

    @on(DictionaryVersionViewRequested)
    async def _handle_dictionary_version_view(
        self, message: DictionaryVersionViewRequested
    ) -> None:
        message.stop()
        entity_id = self.state.selected_entity_id
        service = self._dictionary_scope_service()
        if service is None or not entity_id:
            return
        detail = self.query_one(PersonasDictionaryDetailWidget)
        try:
            record = await service.get_version(
                int(entity_id), message.revision, mode="local"
            )
        except Exception as exc:
            logger.opt(exception=True).warning(
                f"Could not load version {message.revision}."
            )
            detail.set_status(f"Could not load version: {exc}")
            return
        detail.show_version_snapshot(record)

    @on(DictionaryVersionRevertRequested)
    async def _handle_dictionary_version_revert(
        self, message: DictionaryVersionRevertRequested
    ) -> None:
        message.stop()
        if self._io_dialog_active:
            return
        self._io_dialog_active = True
        self.run_worker(
            self._dictionary_revert_worker(message.revision), group="personas-io"
        )

    async def _confirm_dictionary_revert(self, revision: int) -> bool:
        """True when the user confirmed the revert (worker context required)."""
        dialog = ConfirmationDialog(
            title="Revert",
            message=f"Revert to revision {revision}? Current settings and entries are replaced.",
            confirm_label="Revert",
            cancel_label="Cancel",
        )
        try:
            return bool(await self.app.push_screen_wait(dialog))
        except Exception:
            logger.opt(exception=True).warning(
                "Could not show the revert confirmation dialog."
            )
            return False

    async def _dictionary_revert_worker(self, revision: int) -> None:
        """Confirm, then revert the selected dictionary to a prior version.

        Args:
            revision: The version number to revert the dictionary to.
        """
        try:
            if not await self._confirm_dictionary_revert(revision):
                return
            entity_id = self.state.selected_entity_id
            service = self._dictionary_scope_service()
            if service is None or not entity_id:
                return
            detail = self.query_one(PersonasDictionaryDetailWidget)
            try:
                record = await service.revert_version(
                    int(entity_id), revision, mode="local"
                )
            except ConflictError:
                detail.set_status(
                    "Revert failed: the dictionary changed since it was loaded. Reselect and try again."
                )
                return
            except Exception as exc:
                logger.opt(exception=True).warning(
                    f"Could not revert to revision {revision}."
                )
                detail.set_status(f"Revert failed: {exc}")
                return
            raw_version = record.get("version")
            self._selected_dictionary_version = (
                int(raw_version) if raw_version is not None else None
            )
            self.state.selected_entity_name = str(record.get("name") or "")
            self.query_one(PersonasInspectorPane).show_selection(
                name=self.state.selected_entity_name,
                kind="dictionary",
            )
            detail.load_dictionary(record)
            self._sync_dictionary_inspector_validation(detail)
            await self._refresh_dictionary_statistics(record)
            detail.set_status(f"Reverted to revision {revision}.")
            await self._render_dictionary_rows(query=self.state.search_query)
            self.query_one(PersonasLibraryPane).mark_active_row("dictionary", entity_id)
            await self._refresh_dictionary_versions()
        except Exception as exc:
            # The revert call itself is already guarded above; this covers the
            # post-revert refresh steps (widget/state updates, row re-render),
            # which were previously unguarded and could crash the app.
            logger.opt(exception=True).error(
                f"Unexpected error reverting to revision {revision}."
            )
            self._notify(f"Revert failed: {exc}", "error")
        finally:
            self._io_dialog_active = False

    async def _run_dictionary_entry_op(
        self, op: Callable[[Any], Awaitable[Any]], failure: str
    ) -> None:
        """One guarded service mutation + the mandatory entries reload."""
        service = self._dictionary_scope_service()
        detail = self.query_one(PersonasDictionaryDetailWidget)
        if service is None or self.state.selected_entity_kind != "dictionary":
            return
        try:
            await op(service)
        except ConflictError:
            detail.set_status(
                "Change failed: the dictionary changed since it was loaded. Reselect and try again."
            )
            return
        except Exception as exc:
            logger.opt(exception=True).warning(failure)
            detail.set_status(f"{failure}: {exc}")
            return
        if await self._reload_selected_dictionary_entries():
            detail.set_status("")
        # else: the reload already set its own "Reload failed: ..." status -
        # blanking it here would silently hide that failure from the user.

    @on(DictionaryEntryAddRequested)
    async def _handle_dictionary_entry_add(
        self, message: DictionaryEntryAddRequested
    ) -> None:
        message.stop()
        entity_id = self.state.selected_entity_id
        if not entity_id:
            return
        await self._run_dictionary_entry_op(
            lambda service: service.add_entry(
                int(entity_id), message.payload, mode="local"
            ),
            "Could not add the entry",
        )

    @on(DictionaryEntryUpdateRequested)
    async def _handle_dictionary_entry_update(
        self, message: DictionaryEntryUpdateRequested
    ) -> None:
        message.stop()
        await self._run_dictionary_entry_op(
            lambda service: service.update_entry(
                message.entry_id, message.payload, mode="local"
            ),
            "Could not update the entry",
        )

    @on(DictionaryEntryDeleteRequested)
    async def _handle_dictionary_entry_delete(
        self, message: DictionaryEntryDeleteRequested
    ) -> None:
        message.stop()
        await self._run_dictionary_entry_op(
            lambda service: service.delete_entry(message.entry_id, mode="local"),
            "Could not delete the entry",
        )

    @on(DictionaryEntriesReorderRequested)
    async def _handle_dictionary_entries_reorder(
        self, message: DictionaryEntriesReorderRequested
    ) -> None:
        message.stop()
        entity_id = self.state.selected_entity_id
        if not entity_id:
            return
        await self._run_dictionary_entry_op(
            lambda service: service.reorder_entries(
                int(entity_id), {"entry_ids": list(message.entry_ids)}, mode="local"
            ),
            "Could not reorder entries",
        )

    @on(DictionaryTryItRunRequested)
    async def _handle_dictionary_tryit_run(
        self, message: DictionaryTryItRunRequested
    ) -> None:
        message.stop()
        tryit = self.query_one(PersonasDictionaryTryItWidget)
        entity_id = self.state.selected_entity_id
        service = self._dictionary_scope_service()
        if (
            service is None
            or self.state.selected_entity_kind != "dictionary"
            or not entity_id
        ):
            tryit.show_error("Select a dictionary first.")
            return
        record = next(
            (r for r in self._dictionaries_cache if str(r.get("id")) == str(entity_id)),
            None,
        )
        token_budget = int((record or {}).get("max_tokens") or 1000)
        try:
            response = await service.process_text(
                {
                    "text": message.text,
                    "dictionary_id": int(entity_id),
                    "token_budget": token_budget,
                },
                mode="local",
            )
        except Exception as exc:
            logger.opt(exception=True).warning(
                f"Try-it preview failed for dictionary {entity_id}."
            )
            tryit.show_error(f"Couldn't run the preview: {exc}")
            return
        tryit.render_result(
            str(response.get("text") or message.text),
            str(response.get("processed_text") or ""),
            response.get("diagnostics"),
        )

    # ===== Lore (world books) =====

    async def _reload_selected_lore_entries(self) -> bool:
        """Re-fetch entries for the selected lore book after a mutation.

        Returns:
            True on success; False on an internal failure path (already
            surfaced via ``detail.set_status``), so callers know not to
            clobber that status with a blanket "".
        """
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        entity_id = self.state.selected_entity_id
        manager = self._lore_manager()
        if (
            manager is None
            or self.state.selected_entity_kind != "lore"
            or not entity_id
        ):
            return False
        detail = self.query_one(PersonasLoreDetailWidget)
        try:
            entries = await asyncio.to_thread(
                run_finite_local_worker,
                manager.get_world_book_entries, int(entity_id)
            )
        except Exception as exc:
            logger.opt(exception=True).warning(
                f"Could not reload lore book {entity_id} entries."
            )
            detail.set_status(f"Reload failed: {exc}")
            return False
        self._selected_lore_entries = entries
        detail.update_entries(entries)
        await self._render_lore_rows(query=self.state.search_query)
        self.query_one(PersonasLibraryPane).mark_active_row("lore", entity_id)
        return True

    async def _run_lore_entry_op(
        self, op: Callable[[Any], Awaitable[Any]], failure: str
    ) -> None:
        """One guarded manager mutation (off-thread) + the mandatory entries reload."""
        manager = self._lore_manager()
        detail = self.query_one(PersonasLoreDetailWidget)
        if manager is None or self.state.selected_entity_kind != "lore":
            return
        try:
            await op(manager)
        except ConflictError:
            detail.set_status(
                "Change failed: the lore book changed since it was loaded. Reselect and try again."
            )
            return
        except Exception as exc:
            logger.opt(exception=True).warning(failure)
            detail.set_status(f"{failure}: {exc}")
            return
        if await self._reload_selected_lore_entries():
            detail.set_status("")
        # else: the reload already set its own "Reload failed: ..." status -
        # blanking it here would silently hide that failure from the user.

    @on(LoreEntryAddRequested)
    async def _handle_lore_entry_add(self, message: LoreEntryAddRequested) -> None:
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        message.stop()
        entity_id = self.state.selected_entity_id
        if not entity_id:
            return
        payload = message.payload
        await self._run_lore_entry_op(
            lambda manager: asyncio.to_thread(
                run_finite_local_worker,
                manager.create_world_book_entry,
                int(entity_id),
                keys=payload.get("keys", []),
                content=payload.get("content", ""),
                enabled=payload.get("enabled", True),
                position=payload.get("position", "before_char"),
                insertion_order=payload.get("insertion_order", 0),
                priority=payload.get("priority", 0),
                selective=payload.get("selective", False),
                secondary_keys=payload.get("secondary_keys", []),
                case_sensitive=payload.get("case_sensitive", False),
                regex=payload.get("regex", False),
            ),
            "Could not add the entry",
        )

    @on(LoreEntryUpdateRequested)
    async def _handle_lore_entry_update(
        self, message: LoreEntryUpdateRequested
    ) -> None:
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        message.stop()
        payload = message.payload
        await self._run_lore_entry_op(
            lambda manager: asyncio.to_thread(
                run_finite_local_worker,
                manager.update_world_book_entry, int(message.entry_id), **payload
            ),
            "Could not update the entry",
        )

    @on(LoreEntryDeleteRequested)
    async def _handle_lore_entry_delete(
        self, message: LoreEntryDeleteRequested
    ) -> None:
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        message.stop()
        await self._run_lore_entry_op(
            lambda manager: asyncio.to_thread(
                run_finite_local_worker,
                manager.delete_world_book_entry, int(message.entry_id)
            ),
            "Could not delete the entry",
        )

    @on(LoreEntriesReorderRequested)
    async def _handle_lore_entries_reorder(
        self, message: LoreEntriesReorderRequested
    ) -> None:
        message.stop()
        entity_id = self.state.selected_entity_id
        if not entity_id:
            return
        entry_ids = list(message.entry_ids)

        async def _op(manager: Any) -> None:
            from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
            for index, entry_id in enumerate(entry_ids):
                await asyncio.to_thread(
                    run_finite_local_worker,
                    manager.update_world_book_entry,
                    int(entry_id),
                    insertion_order=index,
                )

        await self._run_lore_entry_op(_op, "Could not reorder entries")

    @on(LoreBookSettingsSaveRequested)
    def _handle_lore_settings_save(
        self, message: LoreBookSettingsSaveRequested
    ) -> None:
        message.stop()
        if self._lore_settings_save_in_flight():
            return
        if (
            self.state.selected_entity_kind != "lore"
            or not self.state.selected_entity_id
        ):
            return
        detail = self.query_one(PersonasLoreDetailWidget)
        payload = dict(message.payload)
        if not payload.get("name"):
            detail.set_status("A name is required.")
            return
        manager = self._lore_manager()
        if manager is None:
            self._notify(
                "Lore is not configured: the database is unavailable.", "error"
            )
            return
        from ..Persona_Modules.persona_save_completion import save_lore_settings

        submitted = message.submitted_snapshot
        if submitted is None:
            submitted = detail.settings_snapshot()
        # Capture authority before dispatch. A cancelled, unstarted worker may
        # be replaced; a running native write owns admission until it drains.
        self._lore_settings_save_started = False
        self._lore_settings_save_worker_handle = self.run_worker(
            partial(
                save_lore_settings,
                self,
                detail,
                manager,
                self.state.selected_entity_id,
                self._selected_lore_book_version,
                payload,
                self._selected_lore_book,
                self.state.selected_entity_name,
                submitted,
            ),
            name="personas-lore-settings-save",
            description="Save Lore settings",
            group="personas-lore-save",
            exclusive=False,
            exit_on_error=False,
        )

    @on(LoreBookExportRequested)
    async def _handle_lore_export(self, message: LoreBookExportRequested) -> None:
        message.stop()
        if (
            self.state.selected_entity_kind != "lore"
            or not self.state.selected_entity_id
        ):
            return
        if self._io_dialog_active:
            return
        self._io_dialog_active = True
        self.run_worker(self._lore_export_worker(), group="personas-io")

    async def _lore_export_worker(self) -> None:
        """Save the selected world book to a user-chosen JSON path."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        from ...Widgets.enhanced_file_picker import EnhancedFileSave, Filters

        try:
            manager = self._lore_manager()
            entity_id = self.state.selected_entity_id
            if manager is None or not entity_id:
                return
            try:
                data = await asyncio.to_thread(
                    run_finite_local_worker,
                    manager.export_world_book, int(entity_id)
                )
            except Exception as exc:
                logger.opt(exception=True).warning(
                    f"Could not export world book {entity_id}."
                )
                self._notify(f"Export failed: {exc}", "error")
                return
            raw_name = str(data.get("name") or "world_book")
            safe_name = "".join(
                c for c in raw_name if c.isalnum() or c in " -_"
            ).rstrip()
            default_filename = f"{safe_name or 'world_book'}.json"
            picker = EnhancedFileSave(
                title="Export World Book",
                default_filename=default_filename,
                filters=Filters(
                    ("JSON Files", lambda p: p.suffix.lower() == ".json"),
                    ("All Files", lambda p: True),
                ),
                context="lore_export",
            )
            try:
                target = await self.app.push_screen_wait(picker)
            except Exception:
                logger.opt(exception=True).warning(
                    "Could not show the export file dialog."
                )
                return
            if not target:
                return
            body = json.dumps(data, indent=2, ensure_ascii=False)
            try:
                validated = validate_path_simple(str(target))
            except (ValueError, OSError) as exc:
                logger.opt(exception=True).warning(
                    f"Rejected world-book export path {target}."
                )
                self._notify(f"Export failed: {exc}", "error")
                return
            # Atomic write: temp file + replace, so an interruption can't leave a
            # truncated/corrupt export (mirrors the dictionary export flow).
            temp = validated.parent / f".{validated.name}.tmp"
            try:
                await asyncio.to_thread(temp.write_text, body, "utf-8")
                await asyncio.to_thread(temp.replace, validated)
            except OSError as exc:
                logger.opt(exception=True).warning(
                    f"Could not write world-book export to {validated}."
                )
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass
                self._notify(f"Export failed: {exc}", "error")
                return
            self._notify(f"Exported to {validated}", "information")
        except Exception as exc:
            logger.opt(exception=True).error(
                f"Unexpected error exporting world book {self.state.selected_entity_id}."
            )
            self._notify(f"Export failed: {exc}", "error")
        finally:
            self._io_dialog_active = False

    @on(LoreBookEnableToggled)
    async def _handle_lore_enable_toggled(self, message: LoreBookEnableToggled) -> None:
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        message.stop()
        if (
            self.state.selected_entity_kind != "lore"
            or not self.state.selected_entity_id
        ):
            return
        manager = self._lore_manager()
        if manager is None:
            return
        entity_id = self.state.selected_entity_id
        detail = self.query_one(PersonasLoreDetailWidget)
        try:
            await asyncio.to_thread(
                run_finite_local_worker,
                manager.update_world_book, int(entity_id), enabled=message.enabled
            )
        except Exception as exc:
            logger.opt(exception=True).warning(
                f"Could not toggle lore book {entity_id}."
            )
            self._notify(f"Toggle failed: {exc}", "error")
            # Revert the switch to the last-known-good value.
            detail.apply_enabled(not message.enabled)
            return
        # update_world_book bumped world_books.version — resync the tracked
        # version (and record) exactly like the settings-save path does, so a
        # subsequent "Save settings" in the same selection doesn't send a stale
        # expected_version and hit a spurious ConflictError.
        try:
            record = await asyncio.to_thread(
                run_finite_local_worker, manager.get_world_book, int(entity_id)
            )
        except Exception:
            logger.opt(exception=True).warning(
                f"Could not reload lore book {entity_id} after toggle."
            )
            record = None
        if record is not None:
            raw_version = record.get("version")
            self._selected_lore_book_version = (
                int(raw_version) if raw_version is not None else None
            )
            self._selected_lore_book = record
        elif self._selected_lore_book is not None:
            self._selected_lore_book["enabled"] = bool(message.enabled)
        try:
            self.query_one(PersonasLoreTryItWidget).set_book_disabled_warning(
                not bool(message.enabled)
            )
        except QueryError:
            pass
        await self._render_lore_rows(query=self.state.search_query)
        self.query_one(PersonasLibraryPane).mark_active_row("lore", entity_id)

    @on(LoreAttachRequested)
    async def _handle_lore_attach(self, message: LoreAttachRequested) -> None:
        message.stop()
        if (
            self.state.selected_entity_kind != "lore"
            or not self.state.selected_entity_id
        ):
            return
        if self._io_dialog_active:
            return
        self._io_dialog_active = True
        self.run_worker(self._lore_attach_worker(), group="personas-io")

    async def _lore_attach_worker(self) -> None:
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        try:
            entity_id = self.state.selected_entity_id
            manager = self._lore_manager()
            if manager is None or not entity_id:
                return
            try:
                convs = await asyncio.to_thread(
                    run_finite_local_worker, self._list_attachable_conversations
                )
            except Exception as exc:
                logger.opt(exception=True).warning(
                    "Could not list conversations for attach."
                )
                self._notify(f"Attach failed: {exc}", "error")
                return
            try:
                from ...Widgets.Persona_Widgets.conversation_attach_picker import (
                    ConversationAttachPicker,
                )

                picked = await self.app.push_screen_wait(
                    ConversationAttachPicker(convs)
                )
            except Exception:
                logger.warning("Could not show the world-book attach picker.")
                return
            if not picked:
                return
            try:
                await asyncio.to_thread(
                    run_finite_local_worker,
                    manager.associate_world_book_with_conversation,
                    str(picked),
                    int(entity_id),
                )
            except Exception as exc:
                logger.warning("Could not attach the world book.")
                self._notify(f"Attach failed: {exc}", "error")
                return
            await self._refresh_lore_attachments()
            self._notify("Attached to conversation.", "information")
        finally:
            self._io_dialog_active = False

    @on(LoreDetachRequested)
    async def _handle_lore_detach(self, message: LoreDetachRequested) -> None:
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        message.stop()
        entity_id = self.state.selected_entity_id
        if self.state.selected_entity_kind != "lore" or not entity_id:
            return
        manager = self._lore_manager()
        if manager is None:
            return
        try:
            await asyncio.to_thread(
                run_finite_local_worker,
                manager.disassociate_world_book_from_conversation,
                str(message.conversation_id),
                int(entity_id),
            )
        except Exception as exc:
            logger.opt(exception=True).warning("Could not detach the world book.")
            self._notify(f"Detach failed: {exc}", "error")
            return
        await self._refresh_lore_attachments()
        self._notify("Detached from conversation.", "information")

    @on(LoreTryItRunRequested)
    async def _handle_lore_tryit_run(self, message: LoreTryItRunRequested) -> None:
        message.stop()
        tryit = self.query_one(PersonasLoreTryItWidget)
        entity_id = self.state.selected_entity_id
        if (
            self.state.selected_entity_kind != "lore"
            or not entity_id
            or self._selected_lore_book is None
        ):
            tryit.show_error("Select a lore book first.")
            return
        book = {**self._selected_lore_book, "entries": self._selected_lore_entries}
        # Recent-turn history is out of P2a's authoring scope: no conversation
        # is trivially available here, so history is always [] regardless of
        # the pull-history switch (message.pull_history).
        history: list[dict] = []
        try:
            result, diagnostics = await asyncio.to_thread(
                self._run_lore_scan, book, message.text, history
            )
        except Exception as exc:
            logger.opt(exception=True).warning(
                f"Try-it preview failed for lore book {entity_id}."
            )
            tryit.show_error(f"Couldn't run the preview: {exc}")
            return
        tryit.render_result(result.get("injections") or {}, diagnostics.to_dict())

    @staticmethod
    def _run_lore_scan(book: dict, text: str, history: list[dict]) -> tuple[dict, Any]:
        """Sync helper run off-thread: build the processor and scan in one hop."""
        from ...Character_Chat.world_info_processor import WorldInfoProcessor

        processor = WorldInfoProcessor(world_books=[book])
        return processor.process_messages_with_diagnostics(text, history)

    # ===== Saved conversations =====

    def _character_db(self) -> Any:
        """Local character DB, from the app's services bundle (ADR-250)."""
        return self.app_instance.services.storage.chachanotes

    @on(ConversationRowSelected)
    async def _handle_conversation_row_selected(
        self, message: ConversationRowSelected
    ) -> None:
        message.stop()
        if (
            self.state.active_mode != "characters"
            or self.state.selected_entity_kind != "character"
        ):
            return
        conversation_id = str(message.conversation_id)
        if self.size.width <= PERSONAS_NARROW_WORKBENCH_MAX_WIDTH:
            self._compact_active_pane = "work"
            self._sync_personas_rails()
        await self._run_guarded(
            lambda: self.conversations.open_conversation(conversation_id)
        )

    @on(OlderConversationsRequested)
    async def _handle_older_conversations_requested(
        self, message: OlderConversationsRequested
    ) -> None:
        message.stop()
        if (
            self.state.active_mode != "characters"
            or self.state.runtime_source != "local"
            or self.state.selected_entity_kind != "character"
            or self.state.selected_entity_id is None
        ):
            return
        await self.conversations.request_older_conversations()

    @on(ConversationsRequested)
    def _handle_conversations_requested(self, message: ConversationsRequested) -> None:
        message.stop()
        self._return_to_conversations()

    @on(ConversationSearchChanged)
    def _handle_conversation_search_changed(
        self, message: ConversationSearchChanged
    ) -> None:
        message.stop()
        # F14: debounce the conversation search like the library search --
        # every Input.Changed re-arms the timer, so only the final query of a
        # typing burst starts a Keyword generation (the controller's search
        # cycle was previously run once per keystroke).
        self._cancel_conversation_search_debounce()
        query = message.query
        self._conversation_search_debounce_timer = self.set_timer(
            PERSONAS_CONVERSATION_SEARCH_DEBOUNCE_SECONDS,
            lambda: self._start_debounced_conversation_search(query),
        )

    def _cancel_conversation_search_debounce(self) -> None:
        """Cancel a pending conversation search when newer input supersedes it."""

        if self._conversation_search_debounce_timer is not None:
            self._conversation_search_debounce_timer.stop()
            self._conversation_search_debounce_timer = None

    def _start_debounced_conversation_search(self, query: str) -> None:
        """Dispatch the debounced conversation search after the timer fires."""

        self._conversation_search_debounce_timer = None
        if not (
            self.state.active_mode == "characters"
            and self.state.runtime_source == "local"
            and self.state.selected_entity_kind == "character"
        ):
            return
        self.run_worker(
            self.conversations.search_conversations(query),
            exclusive=True,
            group="personas-conversations-search",
        )

    @on(Button.Pressed, "#personas-conversation-back")
    def _handle_conversation_back(self, event: Button.Pressed) -> None:
        event.stop()
        self._return_to_conversations()

    def _return_to_conversations(self) -> None:
        """Reveal and focus the conversation list from card or preview."""

        self.conversations.close_conversation_preview()
        self._show_center("#ccp-character-card-view")
        self._sync_title_and_console_actions()
        if self.size.width <= PERSONAS_NARROW_WORKBENCH_MAX_WIDTH:
            # Reveal the destination before hiding the currently focused work
            # pane.  Otherwise Textual repairs focus to the first control in
            # the inspector (the search field) as the Back button disappears.
            self.query_one("#personas-inspector-pane").display = True
            self._focus_conversations_list(force=True)
            self._compact_active_pane = "inspector"
            self._sync_personas_rails()
            self.set_timer(0.01, lambda: self._focus_conversations_list(force=True))
            return
        self._focus_conversations_list(force=True)

    @on(Button.Pressed, "#personas-conversation-back-source")
    def _handle_conversation_back_source(self, event: Button.Pressed) -> None:
        event.stop()
        target = self._character_conversation_return_target
        if target is None:
            return
        self.post_message(
            NavigateToScreen(
                target.screen_id,
                {CHARACTER_NAV_CONTEXT_RETURN_FOCUS: target.focus_id},
            )
        )

    @on(Button.Pressed, "#personas-conversation-open-library")
    def _handle_conversation_open_library(self, event: Button.Pressed) -> None:
        event.stop()
        self.conversations.open_in_library()

    @on(Button.Pressed, "#personas-conversation-resume")
    def _handle_conversation_resume(self, event: Button.Pressed) -> None:
        event.stop()
        self.conversations.resume_in_console()

    @on(Button.Pressed, "#personas-conversation-continue-console")
    def _handle_conversation_continue_console(self, event: Button.Pressed) -> None:
        event.stop()
        self.conversations.continue_in_console()

    # ===== Console handoff (attach / start chat) =====

    def _stage_handoff(
        self,
        *,
        item_type: str,
        title: str,
        body: str,
        body_truncated: bool = False,
        source_id: str | None = None,
        suggested_prompt: str = "",
        display_summary: str = "",
        extra_metadata: dict | None = None,
    ) -> bool:
        """Single seam for staging Personas context into Console.

        Builds a ``ChatHandoffPayload`` with the workbench source/runtime
        identity and the selection metadata from
        ``PersonasWorkbenchState.selected_metadata()``, then hands it to the
        app's ``open_chat_with_handoff``. Returns ``True`` when a payload was
        staged.
        """
        open_handoff = getattr(self.app_instance, "open_chat_with_handoff", None)
        if not callable(open_handoff):
            self._notify("Console handoff is unavailable.", "warning")
            return False
        runtime_source = self.state.runtime_source
        if runtime_source not in {"local", "server"}:
            runtime_source = (
                self.runtime_backend
                if self.runtime_backend in {"local", "server"}
                else "local"
            )
        active_server_profile_id = None
        if runtime_source == "server":
            active_server_profile_id = self._active_server_target()
        payload = ChatHandoffPayload.from_source_content(
            source="personas",
            item_type=item_type,
            title=title,
            body=body,
            body_truncated=body_truncated,
            source_id=source_id,
            suggested_prompt=suggested_prompt,
            display_summary=display_summary,
            runtime_backend=runtime_source,
            source_owner=runtime_source,
            source_selector_state=runtime_source,
            active_server_profile_id=active_server_profile_id,
            metadata={
                **self.state.selected_metadata(),
                "backend": runtime_source,
                **(extra_metadata or {}),
            },
        )
        open_handoff(payload)
        return True

    def _console_action_allowed(self) -> bool:
        """True when a saved character/persona profile selection is attachable."""
        return bool(
            not self._conversation_preview_is_open()
            and self.state.selected_entity_id
            and self.state.selected_entity_kind in ("character", "persona")
            and not frame_state.roleplay_has_unsaved_work(
                self._aggregate_roleplay_draft_snapshot()
            )
        )

    def _conversation_preview_is_open(self) -> bool:
        """Return whether the read-only saved-conversation preview is visible."""
        try:
            return bool(self.query_one(_CONVERSATION_VIEW_ID).display)
        except QueryError:
            return False

    def _console_action_block_reason(self) -> str:
        """Return a readable reason for a blocked screen-owned Console action.

        Returns:
            Human-readable block reason suitable for inspector readiness copy.
        """
        if frame_state.roleplay_has_unsaved_work(
            self._aggregate_roleplay_draft_snapshot()
        ):
            return "unsaved edits"
        if not self.state.selected_entity_id:
            return "select an item"
        if self.state.selected_entity_kind == "dictionary":
            return "attach arrives in a later update"
        if self.state.selected_entity_kind not in ("character", "persona"):
            return "select a character or persona"
        return "unavailable"

    def _provider_send_block_reason(self) -> str | None:
        """Actionable reason the staged Console handoff send would fail, if any.

        Reuses ``PersonasPreviewController.console_handoff_readiness`` - a
        nonblocking snapshot of the provider a fresh Start-Chat/Attach
        Console session actually resolves (chat_defaults; the native Console
        never reads character_defaults) - so this never duplicates
        provider-resolution logic and stays cheap enough to run on every
        selection sync (task-440).

        Returns:
            ``None`` when the handoff provider would answer (or no
            character/persona is staged, so the question does not apply),
            else a short actionable reason suitable for the inspector/header
            readiness copy.
        """
        # Precedence (Qodo #824-2): the provider question is only OPERATIVE
        # when the Console action gate itself passes — otherwise the header
        # would claim provider-"Blocked" while the inspector carries the
        # no-selection/unsaved guidance (two conflicting readiness stories
        # for one staged intent). With the gate closed the inspector carries
        # the action reason and the header keeps its pre-task-440 semantics;
        # provider readiness surfaces the moment the action gate opens.
        if not self._console_action_allowed():
            return None
        if self.state.selected_entity_kind not in ("character", "persona"):
            return None
        ready, reason = self.preview.console_handoff_readiness()
        return None if ready else reason

    def _poll_console_handoff_readiness(self) -> None:
        """Refresh completed or expired credentials for the current selection.

        Recheck the current gate/config instead of capturing a selection for
        an asynchronous callback. Polling status also starts a bounded cache
        refresh after its TTL and notices expiry without a completion revision.
        """
        if getattr(self, "_portrait_performance_controller", None) is not None:
            self._portrait_performance_controller._check_context()
        if not self.is_mounted or not self.is_active:
            return
        header_inputs = self._gather_header_inputs()
        # Cheap gate BEFORE provider resolution (task-34914): the block
        # reason can only change when the action gate, entity kind, header
        # inputs, or the chat_defaults selection changes, or the shared
        # background subscription snapshot goes stale/completes. Selection
        # syncs re-render directly; the poll only covers background
        # credential transitions (the Settings poll gates the same way).
        from ...Chat.provider_readiness import uses_claude_subscription
        from ...LLM_Calls.anthropic_subscription import (
            subscription_credential_status,
            subscription_readiness_revision,
        )

        app_config = getattr(self.app_instance, "app_config", {}) or {}
        chat_defaults = app_config.get("chat_defaults") or {}
        provider = chat_defaults.get("provider")
        gate = (
            self._console_action_allowed(),
            self.state.selected_entity_kind,
            header_inputs,
            (provider, chat_defaults.get("model")),
            # TASK-42478: read only while the handoff's provider uses the subscription.
            subscription_credential_status(background=True)
            if uses_claude_subscription(provider, app_config)
            else None,
            subscription_readiness_revision(),
        )
        if gate == self._console_handoff_readiness_gate:
            return
        self._console_handoff_readiness_gate = gate
        reason = self._provider_send_block_reason()
        # A background read can complete between header and inspector paints;
        # the header also follows the draft aggregate and the destination block.
        if (
            reason == self._console_readiness_block_reason
            and header_inputs == self._header_inputs
        ):
            return
        self._sync_title_and_console_actions()

    def _sync_inspector_console_actions(self) -> None:
        """Push the single screen-owned Console gate into the inspector pane."""
        try:
            inspector = self.query_one(PersonasInspectorPane)
        except QueryError:
            return
        allowed = self._console_action_allowed()
        provider_block_reason = self._provider_send_block_reason()
        # Remember what was painted even if a read finishes before the first poll.
        self._console_readiness_block_reason = provider_block_reason
        inspector.set_console_actions_enabled(
            allowed,
            reason=None if allowed else self._console_action_block_reason(),
            provider_block_reason=provider_block_reason,
        )

    def _sync_inspector_buddy_status(self) -> None:
        """Push exact app-owned Buddy ownership and visibility into Inspector."""

        if self._pruning or self._closing:  # TASK-47109: rows drop before the pane.
            return
        try:
            inspector = self.query_one(PersonasInspectorPane)
        except QueryError:
            return
        controller = getattr(self.app, "persona_buddy_controller", None)
        snapshot = controller.snapshot() if controller is not None else None
        selection = getattr(snapshot, "selection", None)
        inspector.set_buddy_status(
            source=(
                selection.source if type(selection) is PersonaBuddySelection else None
            ),
            persona_id=(
                selection.local_persona_id
                if type(selection) is PersonaBuddySelection
                else None
            ),
            enabled=getattr(snapshot, "enabled", False) is True,
            open=getattr(snapshot, "open", True) is True,
        )

    def sync_persona_buddy_reconciled_state(self) -> None:
        """Refresh Inspector affordances for this mounted active Workbench."""

        if not self.is_mounted or not self.is_active:
            return
        self._sync_inspector_buddy_status()

    async def _selection_handoff_body(self) -> str | None:
        """Readable card summary for the selected item, or ``None`` when stale."""
        kind = self.state.selected_entity_kind
        entity_id = str(self.state.selected_entity_id or "")
        name = self.state.selected_entity_name or "Unnamed"
        if kind == "character":
            record = self._full_character_record(entity_id)
            if record is None:
                self._notify("Character data is not loaded yet.", "warning")
                return None
            field_specs = (
                ("Description", "description"),
                ("Personality", "personality"),
                ("Scenario", "scenario"),
                ("System prompt", "system_prompt"),
            )
        else:
            # List rows are summaries; the full record carries system_prompt.
            # A degraded (fallback) record must fail the handoff loudly, the
            # same way a not-yet-loaded character does, rather than staging a
            # body that silently lacks the system prompt.
            record, complete = await self._fetch_profile_record_checked(entity_id)
            if not complete:
                self._notify(
                    "Persona is not fully loaded; try reselecting it.",
                    "warning",
                )
                return None
            field_specs = (
                ("Description", "description"),
                ("System prompt", "system_prompt"),
            )
        lines = [f"Name: {name}"]
        for label, key in field_specs:
            value = str(record.get(key) or "").strip()
            if value:
                lines.append(f"{label}: {value}")
        return "\n".join(lines)

    async def _attach_selection_to_console(self, *, intent: str) -> None:
        """Stage the selected card in Console (intent: "attach" or "start_chat").

        The inspector labels these by intent (F-032): "attach" is the
        "Send to Console draft" button, "start_chat" is "Chat now".
        """
        if not self._console_action_allowed():
            # The inspector disables these buttons without a saved selection;
            # this is a defensive re-check (and the ctrl+enter guard).
            self._notify("Select a saved item before using Console actions.", "warning")
            return
        if intent == "start_chat":
            # Chat now needs a ready handoff provider (task-523 per-intent);
            # defense-in-depth against a press racing a config change.
            block = self._provider_send_block_reason()
            if block:
                self._notify(f"Chat now blocked: {block}", "warning")
                return
        kind = str(self.state.selected_entity_kind)
        name = self.state.selected_entity_name or "Unnamed"
        body = await self._selection_handoff_body()
        if body is None:
            return
        if intent == "start_chat":
            suggested_prompt = f"Respond as {name}."
            extra_metadata: dict | None = {"intent": "start_chat"}
            display_summary = f"{name} staged to start a Console chat."
            success_copy = "Started chat in Console."
        else:
            suggested_prompt = f"Use {name} to guide the next response."
            extra_metadata = None
            display_summary = f"{name} ({kind}) staged."
            success_copy = "Staged in Console."
        staged = self._stage_handoff(
            item_type=f"{kind}-card",
            title=f"{name} ({kind})",
            body=body,
            source_id=str(self.state.selected_entity_id or ""),
            suggested_prompt=suggested_prompt,
            display_summary=display_summary,
            extra_metadata=extra_metadata,
        )
        if staged:
            self._notify(success_copy, "information")

    @on(Button.Pressed, "#personas-attach-to-console")
    async def _handle_attach_to_console(self, event: Button.Pressed) -> None:
        event.stop()
        await self._attach_selection_to_console(intent="attach")

    @on(Button.Pressed, "#personas-start-chat")
    async def _handle_start_chat(self, event: Button.Pressed) -> None:
        # The legacy CCP route launched a blank main-chat tab directly via the
        # chat tab container, but that container is only queryable while the
        # chat screen is mounted - never true from a pushed destination
        # screen. The workbench therefore routes Chat now through the
        # app-level open_chat_with_handoff API with an explicit intent marker.
        event.stop()
        await self._attach_selection_to_console(intent="start_chat")

    @on(PersonaVisualBuddyManageRequested)
    def _handle_persona_visual_buddy_manage(
        self, message: PersonaVisualBuddyManageRequested
    ) -> None:
        message.stop()
        state = self._persona_visual_authoring
        if (
            state is None
            or self.app.screen is not self
            or self._io_dialog_active
            or self._persona_visual_has_unsaved_authoring()
            or message.browser is not state.snapshot.browser_ref()
            or not self._persona_visual_snapshot_is_current(state.snapshot)
            or message.inventory is None
            or message.inventory is not message.browser.saved_inventory
        ):
            return
        from ..Navigation.buddy_management import open_buddy_management

        open_buddy_management(self.app)

    @on(PersonaBuddyActionRequested)
    def _handle_persona_buddy_action(
        self, message: PersonaBuddyActionRequested
    ) -> None:
        """Route legacy inspector messages to independent Buddy management."""
        message.stop()
        from ..Navigation.buddy_management import get_buddy_management

        get_buddy_management(self.app).request_visibility(
            "manage" if message.action == "use" else message.action
        )

    @on(CharacterMessage.Loaded)
    async def _handle_character_loaded(self, message: CharacterMessage.Loaded) -> None:
        message.stop()
        if self.state.runtime_source == "server":
            cached = self._selected_server_character
            if cached is not None:
                target, record = cached
            else:
                target, record = None, None
            if (
                target == self._active_server_target()
                and record is not None
                and str(record.get("id")) == str(self.state.selected_entity_id)
            ):
                self.character_handler.current_character_id = record["id"]
                self.character_handler.current_character_data = dict(record)
                self.query_one(PersonasCharacterCardWidget).load_character(record)
            return
        await self.preview.handle_character_loaded(
            character_id=str(message.character_id),
            card_data=message.card_data,
        )

    @on(PreviewReplyRequested)
    def _handle_preview_reply(self, message: PreviewReplyRequested) -> None:
        message.stop()
        self.preview.handle_reply_requested(message.user_message)

    @on(PreviewResetRequested)
    def _handle_preview_reset(self, message: PreviewResetRequested) -> None:
        message.stop()
        self.preview.handle_reset()

    @on(PreviewOpenInConsoleRequested)
    def _handle_preview_open_console(
        self, message: PreviewOpenInConsoleRequested
    ) -> None:
        message.stop()
        self.preview.open_in_console()

    @on(PreviewConfigureProviderRequested)
    def _handle_preview_configure(
        self, message: PreviewConfigureProviderRequested
    ) -> None:
        message.stop()
        self.preview.open_provider_settings()

    @on(Click, "#personas-header-blocked")
    def _open_chat_provider_settings(self, event: Click) -> None:
        """The blocked chip opens Settings for the provider a chat would use."""
        event.stop()
        self.preview.open_provider_settings(defaults_key="chat_defaults")

    @on(PreviewGreetingSelected)
    async def _handle_preview_greeting_selected(
        self, message: PreviewGreetingSelected
    ) -> None:
        message.stop()
        await self.preview.handle_greeting_selected(message.index)

    # ===== Create / edit =====

    @on(PersonaActionRequested)
    async def _handle_action_requested(self, message: PersonaActionRequested) -> None:
        message.stop()
        if message.action == "new":
            self._open_new_chooser()
        elif message.action == "create":
            if self.state.active_mode == "characters":
                if not self._local_character_actions_allowed():
                    return
                await self._run_guarded(self._begin_create_character)
            elif self.state.active_mode == "personas":
                await self._run_guarded(self._begin_create_profile)
            elif self.state.active_mode == "dictionaries":
                await self._run_guarded(self._begin_create_dictionary)
            elif self.state.active_mode == "lore":
                await self._run_guarded(self._begin_create_lore)
            # Creation in the remaining modes is wired in follow-up tasks.
            # "From a portrait" is the New chooser's (_run_new_choice); dev's
            # separate New Actor Pack action left with its toolbar button.
        elif message.action == "import":
            self._open_roleplay_import()
        elif message.action == "duplicate":
            if self.state.active_mode == "characters":
                if not self._local_character_actions_allowed():
                    return
                await self._run_guarded(self._duplicate_selected_character)
            elif self.state.active_mode == "dictionaries":
                await self._run_guarded(self._duplicate_selected_dictionary)
            elif self.state.active_mode == "lore":
                await self._run_guarded(self._duplicate_selected_lore)
        elif message.action == "toggle_enabled":
            if self.state.active_mode == "dictionaries" and message.entity_id:
                await self._toggle_dictionary_enabled(message.entity_id)
            elif self.state.active_mode == "lore" and message.entity_id:
                await self._toggle_lore_enabled(message.entity_id)
        elif message.action == "delete_marked":
            # The marks bar's Delete… (spec 1.5.5, R32): one modal that names the marked
            # items; a delete still finishing, then the unsaved guard, as for every delete.
            if self._marked_rows and not _delete_still_finishing(self):
                await self._run_guarded(self._begin_delete_marked)
        elif message.action == "export_marked":
            self._begin_export_marked()
        elif message.action == "retry":
            await self._retry_items_list()
        # The open item's Delete is the Inspector's "#personas-delete"
        # (_begin_delete_selection / _delete_entity). The rest are wired in
        # follow-up tasks.

    async def _retry_items_list(self) -> None:
        """The recovery row's Retry (spec 1.5.4): read the active kind's list again.

        Dev had no Retry: its copy said "Switch modes and back to retry".
        """
        mode = self.state.active_mode
        if mode == "characters":
            self._count_cache_key = None
            self._character_unfiltered_total = None
            await self._reload_character_page()
        elif mode == "personas":
            self._refresh_profile_rows_worker()
        elif mode == "dictionaries":
            await self._render_dictionary_rows(self.state.search_query)
        elif mode == "lore":
            await self._render_lore_rows(self.state.search_query)

    def _open_new_chooser(self) -> None:
        """``+ New`` and Ctrl+N open the one New chooser (frame slice B2b, spec 1.4.6).

        On dev both created a blank item of the current kind at once, and New
        Actor Pack was a second toolbar button. Server Characters keeps dev's
        rule: New is disabled there and Ctrl+N does nothing. The chooser has
        its own reentrancy flag: a durable character import holds the file
        dialog slot until it ends, and dev's Ctrl+N created during one. The
        one Import picker's own run (its picker, the sniff, "Import as:", a
        lore or dictionary import) refuses it instead, so the chooser never
        stacks on "Import X as:" (new with B2b, closed in its final fix wave).
        """
        if self._new_chooser_open or self._roleplay_import_running:
            return
        self._new_chooser_open = True
        self.run_worker(
            self._new_chooser_worker(), group="personas-io", exit_on_error=False
        )

    async def _new_chooser_worker(self) -> None:
        """Ask which create variant, then start it (the guard asks after the pick)."""
        # Lazy: the modal is not on the Roleplay route's pre-import path.
        from ...Widgets.Persona_Widgets.roleplay_choice_modal import (
            ChoiceOption,
            RoleplayChoiceModal,
        )

        choices = frame_state.new_chooser_options(
            self.state.active_mode,
            local_characters=self._local_character_actions_allowed(),
            local_runtime=self.persona_handler.current_mode() == "local",
        )
        # The slot is held until the picked create ends, so a Ctrl+N during it
        # is ignored (dev awaited the clean create inline, which queued it);
        # the dirty path returns once the guard's own worker starts.
        try:
            picked = await self.app.push_screen_wait(
                RoleplayChoiceModal(
                    "New",
                    [
                        ChoiceOption(c.choice_id, c.label, c.hint, c.enabled, c.reason)
                        for c in choices
                    ],
                    preselect=next(c.choice_id for c in choices if c.preselected),
                )
            )
            choice = next((c for c in choices if c.choice_id == picked), None)
            if choice is None or not choice.enabled:
                return
            # The rows were computed before the modal opened: a runtime that
            # went server meanwhile left "Character · Blank" pickable, and the
            # create then silently did nothing (new with B2b, closed in its
            # final fix wave). Re-check the variant now and say why.
            current = next(
                c
                for c in frame_state.new_chooser_options(
                    self.state.active_mode,
                    local_characters=self._local_character_actions_allowed(),
                    local_runtime=self.persona_handler.current_mode() == "local",
                )
                if c.choice_id == choice.choice_id
            )
            if not current.enabled:
                self._notify(current.reason or "", "warning")
                return
            try:
                await self._run_new_choice(choice)
            except Exception as exc:
                # The worker runs with exit_on_error=False, so a create that
                # raised showed nothing (new with B2b: on dev the create ran
                # inline and Textual surfaced the error). The category only:
                # the message may carry a user's text.
                logger.warning(
                    "Starting a new {} failed (category={}).",
                    choice.choice_id,
                    type(exc).__name__,
                )
                noun = frame_state.ITEM_KINDS[frame_state.KIND_FOR_MODE[choice.mode]][0]
                self._notify(f"Could not start a new {noun}.", "error")
        finally:
            self._new_chooser_open = False

    async def _run_new_choice(self, choice: frame_state.NewChoice) -> None:
        """Start ``choice`` in its own kind, through one unsaved guard.

        A variant of another kind switches kind first, inside the same guarded
        continuation, so a dirty draft is asked about once for both.
        """
        begin = {
            "character:blank": self._begin_create_character,
            "character:concept": self._begin_create_character_from_concept,
            "character:portrait": self._begin_create_actor_pack,
            "persona:blank": self._begin_create_profile,
            "persona:portrait": self._begin_create_actor_pack,
            "lore": self._begin_create_lore,
            "dictionary": self._begin_create_dictionary,
        }[choice.choice_id]

        async def continuation() -> None:
            if self.state.active_mode != choice.mode:
                await self._apply_mode(choice.mode)
                if self._pruning or self._closing:  # TASK-47109: left mid-switch.
                    return
            await begin()

        await self._run_guarded(continuation)

    async def _begin_create_character_from_concept(self) -> None:
        """New › Character · From a concept: a blank draft, concept row focused.

        The same row the editor's "Generate whole character…" opens; focused
        after ``_begin_create_character``'s own name focus (both run after
        the next refresh, in order).
        """
        await self._begin_create_character()
        if self._edit_mode != "create":
            return
        editor = await self._ensure_center_view("character-editor")
        if isinstance(editor, PersonasCharacterEditorWidget):
            self.call_after_refresh(editor.set_concept_row_visible, True)

    async def _begin_create_character(self, *, actor_pack: bool = False) -> None:
        if not self._local_character_actions_allowed():
            return
        editor = await self._ensure_center_view("character-editor")
        if not isinstance(editor, PersonasCharacterEditorWidget):
            return
        self._advance_persona_buddy_session()
        self._discard_visual_identity_authoring()
        self._character_editor_generation += 1
        # A picked image-gen style is scoped to the editor session that
        # picked it (fix round 1) - must not bleed into this new one.
        self._reset_expression_generate_style()
        self._edit_mode = "create"
        self.state.clear_selection()
        self._invalidate_character_tts_controls()
        # A new session starts unclaimed - re-arms the save-in-place dedup
        # guard (see _handle_save_requested) even if the previous session
        # ended on a successful save.
        self._character_save_inflight = False
        # Change-based dirty tracking: the session starts clean; the editor
        # posts EditorContentChanged on the first real modification.
        editor.new_character(actor_pack=actor_pack)
        if actor_pack:
            self._actor_pack_generation += 1
            self._actor_pack_session = _ActorPackCreateSession(
                generation=self._actor_pack_generation,
                actor_kind="character",
                source="local",
                editor_generation=self._character_editor_generation,
                editor_session_token=editor.visual_identity_session_token,
            )
        else:
            self._invalidate_actor_pack_session()
        # A new character never has an avatar or expression images, but a
        # stale thumbnail from the previous editor session must not linger
        # under the new one. A brand-new character has no id yet, so the
        # expression slots render empty (and stay disabled - see
        # PersonasCharacterEditorWidget._sync_expression_slots_enabled).
        await self._render_all_character_editor_thumbnails(None)
        if self._pruning or self._closing:  # TASK-47123: removal drops the Inspector.
            return
        self._show_center("#ccp-character-editor-view")
        inspector = self.query_one(PersonasInspectorPane)
        # Create mode: the previous selection's identity (and conversation
        # rows) must not linger in the inspector. clear_selection also resets
        # the unsaved gating, which is correct for a pristine session.
        await inspector.clear_selection()
        # While an editor is open the editor footer owns validation detail;
        # the inspector line must not claim "OK".
        inspector.show_validation_editing()
        self.call_after_refresh(self._focus_editor_name)

    async def _begin_create_profile(self) -> None:
        editor = await self._ensure_center_view("persona-editor")
        if not isinstance(editor, PersonaProfileEditorWidget):
            return
        self._invalidate_actor_pack_session()
        self._advance_persona_buddy_session()
        await self._drain_persona_shared_visual_identity_authoring()
        self._persona_shared_visual_identity_authority = None
        await self._discard_persona_visual_authoring_async()
        if self._pruning or self._closing:  # TASK-47123: left during a drain.
            return
        self._persona_visual_generation += 1
        self._edit_mode = "create"
        self.state.clear_selection()
        # A new session starts unclaimed - re-arms the save-in-place dedup
        # guard (see _handle_profile_save_requested) even if the previous
        # session ended on a successful save.
        self._profile_save_inflight = False
        self._profile_save_operation_inflight = False
        # Change-based dirty tracking: the session starts clean (see
        # _begin_create_character).
        editor.new_persona(runtime_source=self.persona_handler.current_mode())
        self._show_center("#ccp-persona-editor-view")
        inspector = self.query_one(PersonasInspectorPane)
        # Same identity reset as _begin_create_character: no stale selection.
        await inspector.clear_selection()
        inspector.show_validation_editing()
        self.call_after_refresh(self._focus_editor_name)

    async def _begin_create_actor_pack(self) -> None:
        """Open the canonical editor in one local pack-ready creation mode."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        if self.state.active_mode == "characters":
            if not self._local_character_actions_allowed():
                return
            await self._begin_create_character(actor_pack=True)
            return
        if self.state.active_mode != "personas":
            return
        if self.persona_handler.current_mode() != "local":
            self._notify("Save a local copy first", "warning", timeout=None)
            return
        request_generation = self._actor_pack_generation
        database = getattr(self.app_instance, "chachanotes_db", None)
        list_cards = getattr(database, "list_character_cards", None)
        if not callable(list_cards):
            self._notify("No eligible local portrait Character.", "warning")
            return
        outcome = await _drain_to_thread(
            run_finite_local_worker,
            list_cards,
            limit=256,
            offset=0,
            include_image=True,
            task_name="personas-actor-pack-portrait-list",
        )
        if outcome.cancellation is not None:
            raise outcome.cancellation
        if (
            request_generation != self._actor_pack_generation
            or self.state.active_mode != "personas"
            or self.persona_handler.current_mode() != "local"
            or self._pruning  # TASK-47109: left during the read; start nothing more.
            or self._closing
        ):
            return
        if outcome.error is not None or not isinstance(outcome.value, list):
            self._notify("Portrait Characters are unavailable.", "error")
            return
        eligibility = await _drain_to_thread(
            run_finite_local_worker,
            self._eligible_actor_pack_portraits,
            outcome.value,
            task_name="personas-actor-pack-portrait-validation",
        )
        if eligibility.cancellation is not None:
            raise eligibility.cancellation
        if (
            request_generation != self._actor_pack_generation
            or self.state.active_mode != "personas"
            or self.persona_handler.current_mode() != "local"
            or self._pruning  # TASK-47109: removal drops the editor and Inspector.
            or self._closing
        ):
            return
        if eligibility.error is not None:
            self._notify("Portrait Characters are unavailable.", "error")
            return
        choices = eligibility.value
        if not isinstance(choices, tuple):
            self._notify("Portrait Characters are unavailable.", "error")
            return
        if not choices:
            self._notify("No eligible local portrait Character.", "warning")
            return
        editor = await self._ensure_center_view("persona-editor")
        if not isinstance(editor, PersonaProfileEditorWidget):
            return
        self._advance_persona_buddy_session()
        await self._drain_persona_shared_visual_identity_authoring()
        self._persona_shared_visual_identity_authority = None
        await self._discard_persona_visual_authoring_async()
        if self._pruning or self._closing:  # TASK-47109: left during a drain.
            return
        self._persona_visual_generation += 1
        self._edit_mode = "create"
        self.state.clear_selection()
        self._profile_save_inflight = False
        self._profile_save_operation_inflight = False
        editor.begin_actor_pack_creation(
            tuple((choice.name, choice.character_id) for choice in choices)
        )
        self._actor_pack_generation += 1
        self._actor_pack_session = _ActorPackCreateSession(
            generation=self._actor_pack_generation,
            actor_kind="persona",
            source="local",
            editor_generation=self._persona_visual_generation,
            editor_session_token=editor.persona_visual_session_token,
            portrait_choices=choices,
        )
        self._show_center("#ccp-persona-editor-view")
        inspector = self.query_one(PersonasInspectorPane)
        await inspector.clear_selection()
        inspector.show_validation_editing()
        self.call_after_refresh(self._focus_editor_name)

    @staticmethod
    def _eligible_actor_pack_portraits(
        records: list[object],
    ) -> tuple[_ActorPackPortraitChoice, ...]:
        return _eligible_actor_pack_portraits(
            records, validate_actor_portrait=validate_actor_portrait
        )

    def _invalidate_actor_pack_session(self) -> None:
        self._actor_pack_generation += 1
        self._actor_pack_session = None
        if self._actor_pack_cancel_event is not None:
            self._actor_pack_cancel_event.set()

    def _actor_pack_session_is_current(self, session: _ActorPackCreateSession) -> bool:
        if (
            self._actor_pack_session is not session
            or session.generation != self._actor_pack_generation
            or session.source != "local"
            or self._edit_mode != "create"
            or not self.is_mounted
        ):
            return False
        if session.actor_kind == "character":
            editor = self._editor_or_none()
            return (
                self.state.active_mode == "characters"
                and self._local_character_actions_allowed()
                and editor is not None
                and session.editor_generation == self._character_editor_generation
                and session.editor_session_token == editor.visual_identity_session_token
            )
        if session.actor_kind == "persona":
            try:
                editor = self.query_one(PersonaProfileEditorWidget)
            except QueryError:
                return False
            return (
                self.state.active_mode == "personas"
                and self.persona_handler.current_mode() == "local"
                and session.editor_generation == self._persona_visual_generation
                and session.editor_session_token == editor.persona_visual_session_token
            )
        return False

    def _begin_actor_pack_operation(
        self,
        session: _ActorPackCreateSession,
        *,
        portrait_generation: int | None,
    ) -> tuple[asyncio.Task[Any], threading.Event] | None:
        task = asyncio.current_task()
        active = self._actor_pack_operation_task
        if (
            task is None
            or (active is not None and not active.done())
            or not self._actor_pack_session_is_current(session)
            or (
                session.actor_kind == "character"
                and portrait_generation != self._actor_pack_portrait_generation
            )
        ):
            return None
        event = threading.Event()
        self._actor_pack_operation_task = task
        self._actor_pack_cancel_event = event
        return task, event

    def _finish_actor_pack_operation(self, task: asyncio.Task[Any]) -> None:
        if self._actor_pack_operation_task is task:
            self._actor_pack_operation_task = None
            self._actor_pack_cancel_event = None
        self._character_save_inflight = False
        self._profile_save_inflight = False
        self._profile_save_operation_inflight = False

    async def _refresh_stale_actor_pack_commit(
        self,
        result: ActorPackCreationResult,
        session: _ActorPackCreateSession,
    ) -> None:
        """Surface a committed result without retargeting newer UI authority."""

        if self._actor_pack_session is session:
            self._actor_pack_generation += 1
            self._actor_pack_session = None
        if result.actor_kind == "character":
            await self.character_handler.refresh_character_list()
        elif result.actor_kind == "persona":
            try:
                profiles = await self.persona_handler.refresh_persona_list(
                    raise_on_unavailable=True
                )
            except Exception:
                profiles = []
            self._profiles = [dict(record) for record in (profiles or [])]
            self._update_purpose_line()
            if self.is_mounted and self.state.active_mode == "personas":
                await self._render_profile_rows()
        self._notify("Actor Pack created in background.", "information")

    async def _drain_actor_pack_creation(self) -> None:
        event = self._actor_pack_cancel_event
        task = self._actor_pack_operation_task
        cancellation: asyncio.CancelledError | None = None
        if event is not None:
            event.set()
        if task is not None and task is not asyncio.current_task() and not task.done():
            outcome = await _drain_async(
                _join_task(task), task_name="personas-actor-pack-operation-drain"
            )
            cancellation = outcome.cancellation
        self._invalidate_actor_pack_session()
        if cancellation is not None:
            raise cancellation

    @work(exclusive=True, group="personas-actor-pack-create")
    async def _create_actor_pack_worker(
        self,
        data: dict[str, Any],
        session: _ActorPackCreateSession,
        portrait: bytes | None = None,
        portrait_generation: int | None = None,
    ) -> None:
        admitted = self._begin_actor_pack_operation(
            session, portrait_generation=portrait_generation
        )
        if admitted is None:
            self._character_save_inflight = False
            self._profile_save_inflight = False
            self._profile_save_operation_inflight = False
            return
        task, cancel_event = admitted
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        service = getattr(self.app_instance, "actor_pack_creation_service", None)
        if service is None:
            self._notify("Actor Pack creation is unavailable.", "error")
            self._finish_actor_pack_operation(task)
            return
        try:
            if session.actor_kind == "character":
                if type(portrait) is not bytes:
                    self._notify("Portrait required.", "warning")
                    return
                request = dict(data)
                request.pop("image", None)
                request.pop("avatar", None)
                if "first_mes" in request and "first_message" not in request:
                    request["first_message"] = request.pop("first_mes")
                outcome = await _drain_to_thread(
                    run_finite_local_worker,
                    service.create_character,
                    request,
                    portrait_name=_actor_pack_portrait_name(portrait),
                    portrait_bytes=bytes(portrait),
                    cancel_requested=cancel_event.is_set,
                    authority_guard=lambda: not cancel_event.is_set(),
                    task_name="personas-create-character-actor-pack",
                )
            else:
                character_id = data.get("character_card_id")
                choice = next(
                    (
                        item
                        for item in session.portrait_choices
                        if item.character_id == character_id
                    ),
                    None,
                )
                if choice is None:
                    self._notify("Portrait Character required.", "warning")
                    return
                outcome = await _drain_to_thread(
                    run_finite_local_worker,
                    service.create_persona,
                    dict(data),
                    source="local",
                    expected_portrait_revision=choice.revision,
                    expected_portrait_sha256=choice.sha256,
                    cancel_requested=cancel_event.is_set,
                    authority_guard=lambda: not cancel_event.is_set(),
                    task_name="personas-create-persona-actor-pack",
                )
            if outcome.cancellation is not None:
                raise outcome.cancellation
            if outcome.error is not None:
                self._show_actor_pack_creation_error(outcome.error, session)
                return
            result = outcome.value
            result_is_current = (
                type(result) is ActorPackCreationResult
                and self._actor_pack_session_is_current(session)
                and (
                    session.actor_kind != "character"
                    or self._actor_pack_portrait_is_current(
                        portrait, portrait_generation
                    )
                )
            )
            if type(result) is ActorPackCreationResult and not result_is_current:
                await self._refresh_stale_actor_pack_commit(result, session)
                return
            if not result_is_current:
                return
            if session.actor_kind == "character":
                editor = self._editor_or_none()
                authority = (
                    _CharacterSaveAuthority(
                        editor_ref=weakref.ref(editor),
                        selected_id=None,
                        edit_mode="create",
                        screen_generation=self._character_editor_generation,
                        editor_session_token=editor.visual_identity_session_token,
                    )
                    if editor is not None
                    else None
                )
                if authority is None:
                    return
                await self._after_character_save(
                    result.local_actor_id,
                    str(data.get("name") or ""),
                    authority=authority,
                )
                if (
                    not self.is_mounted
                    or editor.parent is None
                    or self.state.active_mode != "characters"
                    or self.state.selected_entity_id != result.local_actor_id
                    or self._edit_mode != "edit"
                ):
                    return
                editor.mark_actor_pack_created(result.portable_uuid)
            else:
                saved = dict(data)
                saved.update({"id": result.local_actor_id, "version": 1})
                await self._after_profile_save(saved, source="local")
                editor = self.query_one(PersonaProfileEditorWidget)
                if (
                    not self.is_mounted
                    or editor.parent is None
                    or self.state.active_mode != "personas"
                    or self.state.selected_entity_id != result.local_actor_id
                    or self.persona_handler.current_mode() != "local"
                    or self._edit_mode != "edit"
                ):
                    return
                editor.mark_actor_pack_created(result.portable_uuid)
            self._actor_pack_generation += 1
            self._actor_pack_session = None
            self._notify("Actor Pack identity created.", "information")
        except (ActorPackCreationError, ValueError) as exc:
            self._show_actor_pack_creation_error(exc, session)
        finally:
            self._finish_actor_pack_operation(task)

    def _show_actor_pack_creation_error(
        self, error: BaseException, session: _ActorPackCreateSession
    ) -> None:
        if not self._actor_pack_session_is_current(session):
            return
        copy = "Actor Pack creation failed."
        if (
            isinstance(error, ActorPackCreationError)
            and error.user_message == "Save a local copy first"
        ):
            copy = error.user_message
        elif getattr(error, "category", None) == "actor_pack_creation_blocked":
            from ...Widgets.Persona_Widgets.actor_pack_recovery_notice import (
                show_actor_pack_recovery_notice,
            )

            copy = _actor_pack_import_error_copy("actor_pack_import_creation_blocked")
            self.call_later(show_actor_pack_recovery_notice, self)  # TASK-41114
        self._notify(copy, "error")

    def _note_actor_pack_portrait_change(self) -> None:
        """Fence a running Character creation when its staged portrait changes."""

        self._actor_pack_portrait_generation += 1
        session = self._actor_pack_session
        if (
            session is not None
            and session.actor_kind == "character"
            and self._actor_pack_cancel_event is not None
        ):
            self._actor_pack_cancel_event.set()

    def _actor_pack_portrait_is_current(
        self, portrait: bytes | None, generation: int | None
    ) -> bool:
        editor = self._editor_or_none()
        return (
            type(portrait) is bytes
            and generation == self._actor_pack_portrait_generation
            and editor is not None
            and editor.current_avatar_bytes() == portrait
        )

    async def _dictionary_names_matching(self, query: str) -> set[str]:
        """Find names for create/copy/import independently of the visible page."""
        service = self._dictionary_scope_service()
        offset = 0
        names = set()
        while True:
            response = await service.list_dictionaries(
                mode="local",
                include_inactive=True,
                query=query,
                limit=PERSONAS_LIBRARY_PAGE_SIZE,
                offset=offset,
                with_counts=True,
            )
            records = response.get("dictionaries") or []
            names.update(str(record.get("name") or "") for record in records)
            offset += len(records)
            if not records or offset >= response.get("matched", len(records)):
                return names

    async def _unique_dictionary_name(self, base: str) -> str:
        """Disambiguate the proposed name across the catalog."""
        existing = await self._dictionary_names_matching(base)
        if base not in existing:
            return base
        suffix = 2
        while f"{base} {suffix}" in existing:
            suffix += 1
        return f"{base} {suffix}"

    async def _begin_create_dictionary(self) -> None:
        service = self._dictionary_scope_service()
        if service is None:
            self._notify("Dictionaries service is not configured.", "error")
            return
        detail = await self._ensure_center_view("dictionary-detail")
        if not isinstance(detail, PersonasDictionaryDetailWidget):
            return
        try:
            name = await self._unique_dictionary_name("Untitled dictionary")
            record = await service.create_dictionary({"name": name}, mode="local")
        except ConflictError:
            self._notify("A dictionary with that name already exists.", "error")
            return
        except Exception as exc:
            logger.opt(exception=True).warning("Could not create a dictionary.")
            self._notify(f"Create failed: {exc}", "error")
            return
        await self._render_dictionary_rows(query=self.state.search_query)
        await self._select_dictionary(
            str(record.get("id")), str(record.get("name") or name)
        )
        # Land the user in Settings to rename immediately.
        try:
            self.query_one(
                "#personas-dict-tabs", TabbedContent
            ).active = "personas-dict-tab-settings"
            self.query_one("#personas-dict-name", Input).focus()
        except QueryError:
            pass

    async def _duplicate_selected_character(self) -> None:
        """Copy the selected character card under a disambiguated name.

        Task-443 AC2: characters had no Duplicate seam (only dictionaries and
        lore did). Mirrors ``_duplicate_selected_dictionary``/
        ``_duplicate_selected_lore``: read the full source record off the UI
        thread, disambiguate the name against the cached list, and reuse the
        existing create seam (``ccp_character_handler.create_character`` -
        the same helper Save-as-new-character already calls) rather than a
        new duplication engine.
        """
        # TASK-47508: a leave cancels the guard's worker; the copy still lands.
        await _finish_shielded(
            self._copy_selected_character(), self._notify, "Duplicate"
        )

    async def _copy_selected_character(self) -> None:
        """The Duplicate's body, run shielded by ``_duplicate_selected_character``."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        if not self._local_character_actions_allowed():
            return
        entity_id = self.state.selected_entity_id
        if self.state.selected_entity_kind != "character" or not entity_id:
            self._notify("Select a character to duplicate.", "warning")
            return
        try:
            source = await asyncio.to_thread(
                run_finite_local_worker,
                ccp_character_handler.fetch_character_by_id, self._character_db(), entity_id
            )
        except Exception as exc:
            logger.opt(exception=True).warning(
                f"Could not load character {entity_id} to duplicate."
            )
            self._notify(f"Duplicate failed: {exc}", "error")
            return
        if not source:
            self._notify(f"Could not load character {entity_id} to duplicate.", "error")
            return
        if not self._local_character_actions_allowed():
            return
        payload = _character_duplicate_payload(
            source, self.character_handler.character_list
        )
        try:
            if not self._local_character_actions_allowed():
                return
            new_id = await asyncio.to_thread(
                run_finite_local_worker,
                ccp_character_handler.create_character, self._character_db(), payload
            )
        except ConflictError:
            self._notify("A character with that name already exists.", "error")
            return
        except Exception as exc:
            logger.opt(exception=True).warning("Could not duplicate the character.")
            self._notify(f"Duplicate failed: {exc}", "error")
            return
        if not new_id:
            self._notify(
                "Duplicate failed: character creation returned no id.", "error"
            )
            return
        if not self._local_character_actions_allowed():
            return
        await self.character_handler.refresh_character_list()
        if not (self._pruning or self._closing):  # TASK-47508: left; the copy landed.
            await self._select_character(str(new_id), payload["name"])

    async def _duplicate_selected_dictionary(self) -> None:
        service = self._dictionary_scope_service()
        entity_id = self.state.selected_entity_id
        if (
            service is None
            or self.state.selected_entity_kind != "dictionary"
            or not entity_id
        ):
            self._notify("Select a dictionary to duplicate.", "warning")
            return
        try:
            source = await service.get_dictionary(int(entity_id), mode="local")
        except Exception as exc:
            logger.opt(exception=True).warning(
                f"Could not load dictionary {entity_id} to duplicate."
            )
            self._notify(f"Duplicate failed: {exc}", "error")
            return
        base = f"{source.get('name') or 'Dictionary'} (copy)"
        try:
            existing = await self._dictionary_names_matching(
                f"{source.get('name') or 'Dictionary'} (copy"
            )
        except Exception:
            self._notify("Could not look up dictionary names.", "error")
            return
        name = base
        suffix = 2
        while name in existing:
            name = f"{source.get('name') or 'Dictionary'} (copy {suffix})"
            suffix += 1
        payload = {
            "name": name,
            "description": source.get("description") or "",
            "max_tokens": source.get("max_tokens") or 1000,
            "enabled": bool(source.get("enabled", source.get("is_active", True))),
            "entries": [
                {
                    "pattern": e.get("pattern"),
                    "replacement": e.get("replacement"),
                    "probability": e.get("probability"),
                    "group": e.get("group"),
                    "timed_effects": e.get("timed_effects"),
                    "max_replacements": e.get("max_replacements"),
                    "type": e.get("type"),
                    "enabled": e.get("enabled", True),
                    "case_sensitive": e.get("case_sensitive", False),
                    "priority": e.get("priority", 0),
                }
                for e in source.get("entries") or []
            ],
        }
        try:
            record = await service.create_dictionary(payload, mode="local")
        except ConflictError:
            self._notify("A dictionary with that name already exists.", "error")
            return
        except Exception as exc:
            logger.opt(exception=True).warning("Could not duplicate the dictionary.")
            self._notify(f"Duplicate failed: {exc}", "error")
            return
        # create_dictionary ignores strategy (column default); set it after.
        source_strategy = str(source.get("strategy") or "sorted_evenly")
        if source_strategy != "sorted_evenly":
            try:
                record = await service.update_dictionary(
                    int(record["id"]), {"strategy": source_strategy}, mode="local"
                )
            except Exception as exc:
                logger.opt(exception=True).warning(
                    "Could not copy the strategy onto the duplicate."
                )
                self._notify(
                    f"Duplicated, but the strategy could not be copied ({exc}). Set it in Settings.",
                    "warning",
                )
        await self._render_dictionary_rows(query=self.state.search_query)
        await self._select_dictionary(
            str(record.get("id")), str(record.get("name") or name)
        )

    def _unique_lore_name(self, base: str) -> str:
        """Disambiguate against the loaded list (world_books.name is UNIQUE)."""
        existing = {str(r.get("name") or "") for r in self._lore_books_cache}
        if base not in existing:
            return base
        suffix = 2
        while f"{base} {suffix}" in existing:
            suffix += 1
        return f"{base} {suffix}"

    async def _begin_create_lore(self) -> None:
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        manager = self._lore_manager()
        if manager is None:
            self._notify(
                "Lore is not configured: the database is unavailable.", "error"
            )
            return
        detail = await self._ensure_center_view("lore-detail")
        if not isinstance(detail, PersonasLoreDetailWidget):
            return
        name = self._unique_lore_name("Untitled world book")
        try:
            book_id = await asyncio.to_thread(
                run_finite_local_worker, manager.create_world_book, name
            )
        except ConflictError:
            self._notify("A lore book with that name already exists.", "error")
            return
        except Exception as exc:
            logger.opt(exception=True).warning("Could not create a lore book.")
            self._notify(f"Create failed: {exc}", "error")
            return
        await self._render_lore_rows(query=self.state.search_query)
        await self._select_lore_entry(str(book_id), name)
        # Land the user in Settings to rename immediately.
        try:
            self.query_one(
                "#personas-lore-tabs", TabbedContent
            ).active = "personas-lore-tab-settings"
            self.query_one("#personas-lore-name", Input).focus()
        except QueryError:
            pass

    async def _duplicate_selected_lore(self) -> None:
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        manager = self._lore_manager()
        entity_id = self.state.selected_entity_id
        if (
            manager is None
            or self.state.selected_entity_kind != "lore"
            or not entity_id
        ):
            self._notify("Select a lore book to duplicate.", "warning")
            return
        try:
            source = await asyncio.to_thread(
                run_finite_local_worker, manager.export_world_book, int(entity_id)
            )
        except Exception as exc:
            logger.opt(exception=True).warning(
                f"Could not load lore book {entity_id} to duplicate."
            )
            self._notify(f"Duplicate failed: {exc}", "error")
            return
        base = f"{source.get('name') or 'World book'} (copy)"
        existing = {str(r.get("name") or "") for r in self._lore_books_cache}
        name = base
        suffix = 2
        while name in existing:
            name = f"{source.get('name') or 'World book'} (copy {suffix})"
            suffix += 1
        try:
            new_id = await asyncio.to_thread(
                run_finite_local_worker,
                manager.import_world_book, source, name_override=name
            )
        except ConflictError:
            self._notify("A lore book with that name already exists.", "error")
            return
        except Exception as exc:
            logger.opt(exception=True).warning("Could not duplicate the lore book.")
            self._notify(f"Duplicate failed: {exc}", "error")
            return
        await self._render_lore_rows(query=self.state.search_query)
        await self._select_lore_entry(str(new_id), name)

    async def _toggle_dictionary_enabled(self, entity_id: str) -> None:
        """Flip a dictionary's enabled flag from the list (space on the row).

        Turning one off toasts R33's undo string; Space again turns it back on.
        """
        service = self._dictionary_scope_service()
        if service is None:
            return
        record = next(
            (r for r in self._dictionaries_cache if str(r.get("id")) == str(entity_id)),
            None,
        )
        if record is None:
            return
        target = not bool(record.get("enabled", record.get("is_active", True)))
        try:
            # expected_version is deliberately omitted: this write only ever
            # sets the enabled column, so last-write-wins is safe for a
            # boolean flip (no risk of clobbering an unrelated field edit).
            updated = await service.update_dictionary(
                int(entity_id), {"enabled": target}, mode="local"
            )
        except Exception as exc:
            logger.opt(exception=True).warning(
                f"Could not toggle dictionary {entity_id}."
            )
            self._notify(f"Toggle failed: {exc}", "error")
            return
        if not target:
            self._notify(
                frame_state.turned_off_toast(str(record.get("name") or "Unnamed")),
                "information",
            )
        is_selected = str(self.state.selected_entity_id) == str(entity_id)
        if is_selected:
            raw_version = updated.get("version")
            self._selected_dictionary_version = (
                int(raw_version) if raw_version is not None else None
            )
            self.query_one(PersonasDictionaryDetailWidget).apply_enabled(
                bool(updated.get("enabled", updated.get("is_active", True)))
            )
        await self._render_dictionary_rows(query=self.state.search_query)
        library = self.query_one(PersonasLibraryPane)
        if self.state.selected_entity_id:
            library.mark_active_row("dictionary", self.state.selected_entity_id)
        if not is_selected:
            # The user was browsing an unselected row; keep the cursor there
            # instead of letting the selected-row re-mark above steal it.
            library.highlight_row("dictionary", entity_id)

    async def _toggle_lore_enabled(self, entity_id: str) -> None:
        """Flip a lore book's enabled flag from the list (space on the row).

        Frame slice B2a (spec 4.6): on dev Space toggled only dictionary rows.
        Turning one off toasts R33's undo string; Space again turns it back
        on. An open book's detail switch and tracked version follow, as
        ``_handle_lore_enable_toggled`` does for the switch itself.
        """
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        manager = self._lore_manager()
        if manager is None:
            return
        record = next(
            (r for r in self._lore_books_cache if str(r.get("id")) == str(entity_id)),
            None,
        )
        if record is None:
            return
        target = not bool(record.get("enabled", True))
        try:
            await asyncio.to_thread(
                run_finite_local_worker,
                manager.update_world_book, int(entity_id), enabled=target
            )
        except Exception as exc:
            logger.opt(exception=True).warning(
                f"Could not toggle lore book {entity_id}."
            )
            self._notify(f"Toggle failed: {exc}", "error")
            return
        if not target:
            self._notify(
                frame_state.turned_off_toast(str(record.get("name") or "Unnamed")),
                "information",
            )
        is_selected = self.state.selected_entity_kind == "lore" and str(
            self.state.selected_entity_id
        ) == str(entity_id)
        if is_selected:
            try:
                fresh = await asyncio.to_thread(
                    run_finite_local_worker, manager.get_world_book, int(entity_id)
                )
            except Exception:
                logger.opt(exception=True).warning(
                    f"Could not reload lore book {entity_id} after toggle."
                )
                fresh = None
            if fresh is not None:
                raw_version = fresh.get("version")
                self._selected_lore_book_version = (
                    int(raw_version) if raw_version is not None else None
                )
                self._selected_lore_book = fresh
            try:  # resumed after an await: the detail may have left
                detail = self.query_one(PersonasLoreDetailWidget)
            except QueryError:
                return
            detail.apply_enabled(target)
            try:
                self.query_one(PersonasLoreTryItWidget).set_book_disabled_warning(
                    not target
                )
            except QueryError:
                pass
        await self._render_lore_rows(query=self.state.search_query)
        try:
            library = self.query_one(PersonasLibraryPane)
        except QueryError:
            return
        if self.state.selected_entity_kind == "lore" and self.state.selected_entity_id:
            library.mark_active_row("lore", self.state.selected_entity_id)
        if not is_selected:
            library.highlight_row("lore", entity_id)

    @on(EditPersonaProfileRequested)
    async def _handle_persona_edit_requested(
        self, message: EditPersonaProfileRequested
    ) -> None:
        message.stop()
        if str(message.persona_id) != (self.state.selected_entity_id or ""):
            self._notify("Selection out of sync; reselect the persona.", "warning")
            return
        self._advance_persona_buddy_session()
        record = await self._fetch_profile_record(str(message.persona_id))
        editor = await self._ensure_center_view("persona-editor")
        if not isinstance(editor, PersonaProfileEditorWidget):
            return
        self._edit_mode = "edit"
        # A new session starts unclaimed (see _begin_create_profile).
        self._profile_save_inflight = False
        self._profile_save_operation_inflight = False
        # Change-based dirty tracking: the session starts clean; the editor
        # posts EditorContentChanged on the first real modification.
        await self._drain_persona_shared_visual_identity_authoring()
        self._persona_shared_visual_identity_authority = None
        await self._discard_persona_visual_authoring_async()
        self._persona_visual_generation += 1
        editor.load_persona(
            record,
            runtime_source=self.persona_handler.current_mode(),
        )
        self._persona_shared_visual_identity_authority = None
        shared_identity_snapshot = self._persona_shared_visual_identity_snapshot(editor)
        if shared_identity_snapshot is not None:
            self.run_worker(
                self._configure_persona_shared_visual_identity(
                    shared_identity_snapshot
                ),
                group="personas-shared-visual-identity-load",
                exit_on_error=False,
                exclusive=True,
            )
        # Task 11: reflect the loaded record's policy rules in the
        # inspector's read-only summary (the editor owns editing).
        try:
            self.query_one(PersonasInspectorPane).show_policy_rules(
                record.get("policy_rules") or []
            )
        except QueryError:
            pass
        visual_snapshot = self._persona_visual_snapshot(editor)
        if visual_snapshot is not None:
            self.run_worker(
                self._configure_persona_visual(visual_snapshot),
                group="personas-persona-visual-load",
                exit_on_error=False,
                exclusive=True,
            )
        self._show_center("#ccp-persona-editor-view")
        inspector = self.query_one(PersonasInspectorPane)
        inspector.set_unsaved(False)
        inspector.show_validation_editing()
        self._sync_title_and_console_actions()
        self.call_after_refresh(self._focus_editor_name)

    def _persona_shared_visual_identity_snapshot(
        self, editor: PersonaProfileEditorWidget | None = None
    ) -> _PersonaSharedVisualIdentityLoadSnapshot | None:
        """Capture one saved local Persona editor before metadata I/O."""

        if self._edit_mode != "edit" or self.persona_handler.current_mode() != "local":
            return None
        try:
            editor = editor or self.query_one(PersonaProfileEditorWidget)
            data = editor.collect()
        except (QueryError, ValueError):
            return None
        persona_id = data.get("id")
        persona_revision = data.get("version")
        db = getattr(self.app_instance, "chachanotes_db", None)
        scope = getattr(self.app_instance, "character_persona_scope_service", None)
        local_service = getattr(scope, "local_service", None)
        if (
            type(persona_id) is not str
            or not persona_id
            or type(persona_revision) is not int
            or persona_revision < 1
            or db is None
            or local_service is None
        ):
            return None
        return _PersonaSharedVisualIdentityLoadSnapshot(
            editor_ref=weakref.ref(editor),
            db=db,
            local_service=local_service,
            persona_id=persona_id,
            persona_revision=persona_revision,
            screen_generation=self._persona_visual_generation,
            editor_session_token=editor.persona_visual_session_token,
        )

    def _persona_shared_visual_identity_snapshot_is_current(
        self,
        snapshot: _PersonaSharedVisualIdentityLoadSnapshot,
    ) -> bool:
        """Fence local source, editor, revision, profile, and service identity."""

        editor = snapshot.editor_ref()
        scope = getattr(self.app_instance, "character_persona_scope_service", None)
        if (
            editor is None
            or not self.is_mounted
            or self._edit_mode != "edit"
            or self.state.active_mode != "personas"
            or self.persona_handler.current_mode() != "local"
            or self._persona_visual_generation != snapshot.screen_generation
            or getattr(self.app_instance, "chachanotes_db", None) is not snapshot.db
            or getattr(scope, "local_service", None) is not snapshot.local_service
            or editor.persona_visual_session_token != snapshot.editor_session_token
        ):
            return False
        try:
            current_editor = self.query_one(PersonaProfileEditorWidget)
            data = current_editor.collect()
        except (QueryError, ValueError):
            return False
        if (
            current_editor is not editor
            or not editor.display
            or data.get("id") != snapshot.persona_id
            or data.get("version") != snapshot.persona_revision
        ):
            return False
        return True

    _unbound_persona_shared_visual_identity_metadata = staticmethod(_unbound_persona_shared_visual_identity_metadata)

    async def _configure_persona_shared_visual_identity(
        self, snapshot: _PersonaSharedVisualIdentityLoadSnapshot
    ) -> None:
        """Mount one bound or canonical-unbound local Persona pack browser."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        if not self._persona_shared_visual_identity_snapshot_is_current(snapshot):
            return
        try:
            authority = await asyncio.to_thread(
                run_finite_local_worker,
                capture_local_persona_visual_identity,
                snapshot.local_service,
                snapshot.persona_id,
            )
            graph = await asyncio.to_thread(
                run_finite_local_worker,
                VisualIdentityRepository(snapshot.db).get_active_actor_pack,
                "persona",
                snapshot.persona_id,
            )
            checked_authority = await asyncio.to_thread(
                run_finite_local_worker,
                capture_local_persona_visual_identity,
                snapshot.local_service,
                snapshot.persona_id,
            )
            metadata = (
                self._visual_identity_pack_metadata(graph)
                if graph is not None
                else self._unbound_persona_shared_visual_identity_metadata()
            )
        except (sqlite3.Error, TypeError, ValueError, OverflowError):
            authority = None
            metadata = None
        editor = snapshot.editor_ref()
        if (
            authority is None
            or authority.persona_revision != snapshot.persona_revision
            or checked_authority != authority
            or metadata is None
            or editor is None
            or not self._persona_shared_visual_identity_snapshot_is_current(snapshot)
        ):
            if (
                editor is not None
                and self._persona_shared_visual_identity_snapshot_is_current(snapshot)
            ):
                await editor.show_shared_visual_identity_unavailable()
            return
        mounted = await editor.show_shared_visual_identity_pack(metadata)
        if not self._persona_shared_visual_identity_snapshot_is_current(snapshot):
            await editor.discard_shared_visual_identity_pack(mounted)
            return
        try:
            mounted_authority = await asyncio.to_thread(
                run_finite_local_worker,
                capture_local_persona_visual_identity,
                snapshot.local_service,
                snapshot.persona_id,
            )
            final_graph = await asyncio.to_thread(
                run_finite_local_worker,
                VisualIdentityRepository(snapshot.db).get_active_actor_pack,
                "persona",
                snapshot.persona_id,
            )
            final_authority = await asyncio.to_thread(
                run_finite_local_worker,
                capture_local_persona_visual_identity,
                snapshot.local_service,
                snapshot.persona_id,
            )
            final_metadata = (
                self._visual_identity_pack_metadata(final_graph)
                if final_graph is not None
                else self._unbound_persona_shared_visual_identity_metadata()
            )
        except (sqlite3.Error, TypeError, ValueError, OverflowError):
            final_metadata = None
        if (
            final_metadata != metadata
            or mounted_authority != authority
            or final_authority != authority
            or not self._persona_shared_visual_identity_snapshot_is_current(snapshot)
        ):
            await editor.discard_shared_visual_identity_pack(mounted)
            if self._persona_shared_visual_identity_snapshot_is_current(snapshot):
                await editor.show_shared_visual_identity_unavailable()
            return
        self._persona_shared_visual_identity_authority = authority

    def _persona_shared_visual_identity_author_snapshot(
        self,
    ) -> _PersonaSharedVisualIdentityAuthorSnapshot | None:
        """Capture the active local Persona reaction editor without service I/O."""

        authority = self._persona_shared_visual_identity_authority
        if authority is None:
            return None
        try:
            editor = self.query_one(PersonaProfileEditorWidget)
            browser = editor.query_one(PersonasVisualIdentityPackWidget)
            data = editor.collect()
        except (QueryError, ValueError):
            return None
        pack = browser.pack
        db = getattr(self.app_instance, "chachanotes_db", None)
        scope = getattr(self.app_instance, "character_persona_scope_service", None)
        local_service = getattr(scope, "local_service", None)
        if (
            pack is None
            or db is None
            or local_service is None
            or not self.is_mounted
            or self.state.active_mode != "personas"
            or self._edit_mode != "edit"
            or self.persona_handler.current_mode() != "local"
            or not editor.display
            or data.get("id") != authority.persona_id
            or data.get("version") != authority.persona_revision
        ):
            return None
        return _PersonaSharedVisualIdentityAuthorSnapshot(
            editor_ref=weakref.ref(editor),
            browser_ref=weakref.ref(browser),
            db=db,
            local_service=local_service,
            persona_id=authority.persona_id,
            persona_revision=authority.persona_revision,
            persona_authority=authority,
            screen_generation=self._persona_visual_generation,
            editor_session_token=editor.persona_visual_session_token,
            binding_id=pack.binding_id,
            pack_id=pack.pack_id,
            pack_version_id=pack.pack_version_id,
        )

    def _persona_shared_visual_identity_author_snapshot_is_current(
        self, snapshot: _PersonaSharedVisualIdentityAuthorSnapshot
    ) -> bool:
        """Fence the mounted Persona reaction editor without blocking I/O."""

        editor = snapshot.editor_ref()
        browser = snapshot.browser_ref()
        scope = getattr(self.app_instance, "character_persona_scope_service", None)
        if (
            editor is None
            or browser is None
            or not self.is_mounted
            or self.state.active_mode != "personas"
            or self._edit_mode != "edit"
            or self.persona_handler.current_mode() != "local"
            or self._persona_visual_generation != snapshot.screen_generation
            or getattr(self.app_instance, "chachanotes_db", None) is not snapshot.db
            or getattr(scope, "local_service", None) is not snapshot.local_service
            or editor.persona_visual_session_token != snapshot.editor_session_token
            or self._persona_shared_visual_identity_authority
            != snapshot.persona_authority
            or not editor.display
            or not browser.is_mounted
        ):
            return False
        try:
            data = editor.collect()
            current_browser = editor.query_one(PersonasVisualIdentityPackWidget)
        except (QueryError, ValueError):
            return False
        pack = browser.pack
        return bool(
            current_browser is browser
            and data.get("id") == snapshot.persona_id
            and data.get("version") == snapshot.persona_revision
            and pack is not None
            and (pack.binding_id, pack.pack_id, pack.pack_version_id)
            == (snapshot.binding_id, snapshot.pack_id, snapshot.pack_version_id)
        )

    async def _persona_shared_visual_identity_authority_is_current(
        self, snapshot: _PersonaSharedVisualIdentityAuthorSnapshot
    ) -> bool:
        """Re-read exact local Persona authority off-loop after an await."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        if not self._persona_shared_visual_identity_author_snapshot_is_current(
            snapshot
        ):
            return False
        current = await asyncio.to_thread(
            run_finite_local_worker,
            capture_local_persona_visual_identity,
            snapshot.local_service,
            snapshot.persona_id,
        )
        return current == snapshot.persona_authority and (
            self._persona_shared_visual_identity_author_snapshot_is_current(snapshot)
        )

    def _begin_persona_shared_visual_identity_operation(
        self, snapshot: _PersonaSharedVisualIdentityAuthorSnapshot
    ) -> tuple[asyncio.Task[Any], threading.Event] | None:
        """Admit one Persona reaction operation without overlapping work."""

        task = asyncio.current_task()
        active = self._persona_shared_visual_identity_operation_task
        state = self._persona_shared_visual_identity_authoring
        if (
            task is None
            or self._profile_save_operation_inflight
            or (active is not None and not active.done())
            or (state is not None and state.snapshot != snapshot)
        ):
            return None
        event = state.cancel_event if state is not None else threading.Event()
        self._persona_shared_visual_identity_operation_task = task
        self._persona_shared_visual_identity_operation_event = event
        browser = snapshot.browser_ref()
        if browser is not None and browser.parent is not None:
            browser.set_preparing(True)
        return task, event

    def _finish_persona_shared_visual_identity_operation(
        self,
        task: asyncio.Task[Any],
        browser: PersonasVisualIdentityPackWidget | None,
    ) -> None:
        """Release serialization only after the admitted operation drains."""

        if self._persona_shared_visual_identity_operation_task is not task:
            return
        self._persona_shared_visual_identity_operation_task = None
        if self._persona_shared_visual_identity_authoring is None:
            self._persona_shared_visual_identity_operation_event = None
        if (
            browser is not None
            and browser.parent is not None
            and self._persona_shared_visual_identity_author_snapshot() is not None
        ):
            browser.set_preparing(False)

    def _persona_shared_visual_identity_has_unsaved_authoring(self) -> bool:
        task = self._persona_shared_visual_identity_operation_task
        return self._persona_shared_visual_identity_authoring is not None or (
            task is not None and not task.done()
        )

    async def _drain_persona_shared_visual_identity_authoring(self) -> None:
        """Signal and drain Persona reaction work before discarding its draft."""

        event = self._persona_shared_visual_identity_operation_event
        state = self._persona_shared_visual_identity_authoring
        if event is None and state is not None:
            event = state.cancel_event
        if event is not None:
            event.set()
        task = self._persona_shared_visual_identity_operation_task
        cancellation: asyncio.CancelledError | None = None
        if task is not None and task is not asyncio.current_task() and not task.done():
            drained = await _drain_async(
                _join_task(task),
                task_name="personas-persona-reaction-pack-drain",
            )
            cancellation = drained.cancellation
        self._discard_persona_shared_visual_identity_authoring()
        if cancellation is not None:
            raise cancellation

    def _discard_persona_shared_visual_identity_authoring(self) -> None:
        """Discard only the unpublished Persona reaction candidate."""

        state = self._persona_shared_visual_identity_authoring
        self._persona_shared_visual_identity_authoring = None
        if state is None:
            return
        state.cancel_event.set()
        try:
            state.candidate.cancel()
        except VisualIdentityPublicationError:
            pass
        browser = state.snapshot.browser_ref()
        if (
            browser is not None
            and browser.parent is not None
            and self._persona_shared_visual_identity_author_snapshot_is_current(
                state.snapshot
            )
        ):
            browser.pack = state.authoritative_pack
            browser.apply_filter(
                browser.query_one("#personas-visual-identity-filter", Input).value
            )
            browser.reset_staged()

    async def _persona_shared_visual_identity_candidate(
        self,
        snapshot: _PersonaSharedVisualIdentityAuthorSnapshot,
        event: threading.Event,
    ) -> _PersonaSharedVisualIdentityAuthoringState | None:
        """Create one authority-fenced Persona reaction candidate off-loop."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        current = self._persona_shared_visual_identity_authoring
        if current is not None and current.snapshot == snapshot:
            return current
        self._discard_persona_shared_visual_identity_authoring()
        try:
            candidate = await asyncio.to_thread(
                run_finite_local_worker,
                create_visual_identity_candidate,
                snapshot.db,
                actor_kind="persona",
                actor_id=snapshot.persona_id,
                actor_authority=snapshot.persona_authority.cache_identity,
                actor_guard=lambda: local_persona_visual_identity_is_current(
                    snapshot.local_service, snapshot.persona_authority
                ),
            )
        except (ValueError, sqlite3.Error, RuntimeError):
            return None
        expected = (
            snapshot.binding_id or None,
            snapshot.pack_id or None,
            snapshot.pack_version_id or None,
        )
        actual = (
            candidate.old_binding_id,
            candidate.old_pack_id,
            candidate.old_version_id,
        )
        if (
            actual != expected
            or event.is_set()
            or not await self._persona_shared_visual_identity_authority_is_current(
                snapshot
            )
        ):
            event.set()
            candidate.cancel()
            return None
        browser = snapshot.browser_ref()
        authoritative_pack = browser.pack if browser is not None else None
        if authoritative_pack is None:
            candidate.cancel()
            return None
        state = _PersonaSharedVisualIdentityAuthoringState(
            snapshot=snapshot,
            candidate=candidate,
            cancel_event=event,
            authoritative_pack=authoritative_pack,
        )
        self._persona_shared_visual_identity_authoring = state
        return state

    async def _stage_persona_shared_visual_identity_replacement(
        self, asset: VisualIdentityAssetMetadata, data: bytes
    ) -> bool:
        snapshot = self._persona_shared_visual_identity_author_snapshot()
        browser = snapshot.browser_ref() if snapshot is not None else None
        if snapshot is None or browser is None or asset not in browser.pack.assets:
            return False
        admission = self._begin_persona_shared_visual_identity_operation(snapshot)
        if admission is None:
            return False
        task, event = admission
        try:
            state = await self._persona_shared_visual_identity_candidate(
                snapshot, event
            )
            if state is None:
                return False
            await asyncio.to_thread(
                state.candidate.stage_replacement,
                asset.expression_key,
                data,
                source="upload",
            )
            if (
                event.is_set()
                or not await self._persona_shared_visual_identity_authority_is_current(
                    snapshot
                )
            ):
                self._discard_persona_shared_visual_identity_authoring()
                return False
            browser.set_staged_change(asset.expression_key, "replace")
            return True
        except (ValueError, VisualIdentityPublicationError):
            return False
        finally:
            self._finish_persona_shared_visual_identity_operation(task, browser)

    async def _stage_persona_shared_visual_identity_clear(
        self, asset: VisualIdentityAssetMetadata
    ) -> bool:
        snapshot = self._persona_shared_visual_identity_author_snapshot()
        browser = snapshot.browser_ref() if snapshot is not None else None
        if snapshot is None or browser is None or asset not in browser.pack.assets:
            return False
        admission = self._begin_persona_shared_visual_identity_operation(snapshot)
        if admission is None:
            return False
        task, event = admission
        try:
            state = await self._persona_shared_visual_identity_candidate(
                snapshot, event
            )
            if state is None:
                return False
            await asyncio.to_thread(state.candidate.stage_clear, asset.expression_key)
            if (
                event.is_set()
                or not await self._persona_shared_visual_identity_authority_is_current(
                    snapshot
                )
            ):
                self._discard_persona_shared_visual_identity_authoring()
                return False
            browser.set_staged_change(asset.expression_key, "clear")
            return True
        except (ValueError, VisualIdentityPublicationError):
            return False
        finally:
            self._finish_persona_shared_visual_identity_operation(task, browser)

    async def _save_persona_shared_visual_identity_pack(self) -> bool:
        """Publish one Persona reaction candidate and reconcile exact consumers."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        state = self._persona_shared_visual_identity_authoring
        if (
            state is None
            or not await self._persona_shared_visual_identity_authority_is_current(
                state.snapshot
            )
        ):
            return False
        admission = self._begin_persona_shared_visual_identity_operation(state.snapshot)
        if admission is None:
            return False
        task, _event = admission
        browser = state.snapshot.browser_ref()
        published = False
        cancellation: asyncio.CancelledError | None = None
        try:
            if browser is not None:
                browser.set_saving(True)
            self._persona_shared_visual_identity_publication_inflight = True
            outcome = await _drain_to_thread(
                run_finite_local_worker,
                publish_visual_identity_candidate,
                state.snapshot.db,
                state.candidate,
                user_data_dir=get_user_data_dir(),
                task_name="personas-persona-reaction-pack-publish",
            )
            cancellation = outcome.cancellation
            error = outcome.error
            if isinstance(error, VisualIdentityPublicationError):
                token = error.cleanup_candidate_relpath
                if token is not None:
                    cleanup = await _drain_to_thread(
                        run_finite_local_worker,
                        cleanup_visual_identity_publication_candidate,
                        state.snapshot.db,
                        token,
                        user_data_dir=get_user_data_dir(),
                        task_name="personas-persona-reaction-pack-cleanup",
                    )
                    if cancellation is None:
                        cancellation = cleanup.cancellation
            if outcome.error is not None or not isinstance(
                outcome.value, VisualIdentityPublicationResult
            ):
                if await self._persona_shared_visual_identity_authority_is_current(
                    state.snapshot
                ):
                    self._notify("Reaction pack was not saved.", "error")
                return False
            result = outcome.value
            published = True
            self._persona_shared_visual_identity_authoring = None

            async def reconcile() -> None:
                await self._invalidate_visual_identity_publication(result)
                if not await self._persona_shared_visual_identity_authority_is_current(
                    state.snapshot
                ):
                    return
                editor = state.snapshot.editor_ref()
                if editor is None:
                    return
                await self._configure_persona_shared_visual_identity(
                    _PersonaSharedVisualIdentityLoadSnapshot(
                        editor_ref=weakref.ref(editor),
                        db=state.snapshot.db,
                        local_service=state.snapshot.local_service,
                        persona_id=state.snapshot.persona_id,
                        persona_revision=state.snapshot.persona_revision,
                        screen_generation=state.snapshot.screen_generation,
                        editor_session_token=state.snapshot.editor_session_token,
                    )
                )

            reconciled = await _drain_async(
                reconcile(), task_name="personas-persona-reaction-pack-reconcile"
            )
            if cancellation is None:
                cancellation = reconciled.cancellation
            return True
        finally:
            self._persona_shared_visual_identity_publication_inflight = False
            if browser is not None and browser.parent is not None:
                if published:
                    browser.reset_staged()
                elif self._persona_shared_visual_identity_author_snapshot_is_current(
                    state.snapshot
                ):
                    browser.set_saving(False)
            self._finish_persona_shared_visual_identity_operation(task, browser)
            if cancellation is not None:
                raise cancellation

    def _request_persona_shared_visual_identity_cancel(self) -> None:
        """Signal in-flight draft work or discard an idle unpublished draft."""

        if self._persona_shared_visual_identity_publication_inflight:
            return
        event = self._persona_shared_visual_identity_operation_event
        task = self._persona_shared_visual_identity_operation_task
        if event is not None and task is not None and not task.done():
            event.set()
            return
        self._discard_persona_shared_visual_identity_authoring()
        self._persona_shared_visual_identity_operation_event = None

    @_persona_visual_ui_lifetime
    def _persona_visual_snapshot(
        self, editor: PersonaProfileEditorWidget | None = None
    ) -> _PersonaVisualAuthorSnapshot | None:
        """Capture one saved local Persona editor and its persistence authority."""

        if self._edit_mode != "edit" or self.persona_handler.current_mode() != "local":
            return None
        try:
            editor = editor or self.query_one(PersonaProfileEditorWidget)
            browser = editor.query_one(PersonasPersonaVisualPackWidget)
            data = editor.collect()
        except (QueryError, ValueError):
            return None
        persona_id = data.get("id")
        persona_revision = data.get("version")
        db = getattr(self.app_instance, "chachanotes_db", None)
        scope = getattr(self.app_instance, "character_persona_scope_service", None)
        local_service = getattr(scope, "local_service", None)
        if (
            type(persona_id) is not str
            or not persona_id
            or type(persona_revision) is not int
            or isinstance(persona_revision, bool)
            or persona_revision < 0
            or db is None
            or local_service is None
        ):
            return None
        return _PersonaVisualAuthorSnapshot(
            editor_ref=weakref.ref(editor),
            browser_ref=weakref.ref(browser),
            db=db,
            local_service=local_service,
            persona_id=persona_id,
            persona_revision=persona_revision,
            screen_generation=self._persona_visual_generation,
            editor_session_token=editor.persona_visual_session_token,
        )

    def _persona_visual_snapshot_is_current(
        self, snapshot: _PersonaVisualAuthorSnapshot
    ) -> bool:
        """Return whether the exact local editor/browser authority still owns UI."""

        editor = snapshot.editor_ref()
        browser = snapshot.browser_ref()
        if editor is None or browser is None or not self.is_mounted:
            return False
        if (
            self._persona_visual_generation != snapshot.screen_generation
            or self._edit_mode != "edit"
            or self.state.active_mode != "personas"
            or self.persona_handler.current_mode() != "local"
            or editor.persona_visual_session_token != snapshot.editor_session_token
        ):
            return False
        try:
            current_editor = self.query_one(PersonaProfileEditorWidget)
            current_browser = current_editor.query_one(PersonasPersonaVisualPackWidget)
            data = current_editor.collect()
        except (QueryError, ValueError):
            return False
        return (
            current_editor is editor
            and current_browser is browser
            and data.get("id") == snapshot.persona_id
            and data.get("version") == snapshot.persona_revision
        )

    @staticmethod
    def _load_persona_visual_authoring_draft(
        snapshot: _PersonaVisualAuthorSnapshot,
    ) -> PersonaVisualAuthoringDraft:
        repository = PersonaVisualRepository(snapshot.db)
        graph = repository.get_active_persona_pack(snapshot.persona_id)
        if graph is None:
            return create_persona_visual_draft(
                persona_id=snapshot.persona_id,
                persona_revision=snapshot.persona_revision,
                title="Persona Visual",
            )
        source_keys = {
            asset.asset_key: repository._get_active_asset_storage_key(
                graph.identity, asset
            )
            for asset in graph.assets
        }
        exported = repository.get_active_persona_pack_for_export(snapshot.persona_id)
        if exported is None or exported.graph.identity != graph.identity:
            raise ValueError("persona_visual_source_changed")
        return persona_visual_draft_from_graph(
            graph,
            source_storage_keys=source_keys,
            source_context=dict(exported.source_context),
        )

    @_persona_visual_ui_lifetime
    async def _configure_persona_visual(
        self, snapshot: _PersonaVisualAuthorSnapshot
    ) -> None:
        """Load path-free draft metadata off-loop and mount only if still current."""

        browser = snapshot.browser_ref()
        if browser is not None:
            browser.set_availability("loading")
        try:
            outcome = await self._persona_visual_thread(
                self._load_persona_visual_authoring_draft,
                snapshot,
                task_name="personas-persona-visual-configure",
            )
            if outcome.error is not None:
                raise outcome.error
            if outcome.cancellation is not None:
                raise outcome.cancellation
            if not outcome.completed:
                return
            draft = outcome.value
            inventory = inspect_persona_visual_draft(draft)
        except Exception:
            logger.warning(
                "Persona Visual draft load failed (category=repository_read_failed)."
            )
            if self._persona_visual_snapshot_is_current(snapshot):
                browser = snapshot.browser_ref()
                if browser is not None:
                    browser.set_availability("unavailable")
            return
        if not self._persona_visual_snapshot_is_current(snapshot):
            return
        state = _PersonaVisualAuthoringState(
            snapshot=snapshot,
            draft=draft,
            source_root=get_user_data_dir(),
        )
        self._persona_visual_authoring = state
        browser = snapshot.browser_ref()
        if browser is not None:
            browser.show_inventory(inventory, dirty=False)

    def _persona_visual_has_unsaved_authoring(self) -> bool:
        state = self._persona_visual_authoring
        task = self._persona_visual_operation_task
        return bool(
            (state is not None and state.dirty)
            or self._persona_visual_publication_inflight
            or (task is not None and not task.done())
        )

    def _cleanup_persona_visual_state(
        self, state: _PersonaVisualAuthoringState
    ) -> bool:
        complete = True
        if state.workspace is not None:
            if cleanup_persona_visual_authoring_workspace(state.workspace):
                state.workspace = None
            else:
                complete = False
                logger.warning(
                    "Persona Visual draft cleanup refused (category=cleanup_failed)."
                )
        if state.import_review is not None:
            try:
                if cleanup_persona_visual_import_review(
                    state.import_review,
                    staging_root=get_user_data_dir() / "persona_visual" / "imports",
                ):
                    state.import_review = None
                else:
                    complete = False
                    logger.warning(
                        "Persona Visual import cleanup refused (category=cleanup_failed)."
                    )
            except Exception:
                complete = False
        return complete

    def _retain_persona_visual_cleanup(self, value: object) -> None:
        if not any(item is value for item in self._persona_visual_retained_cleanup):
            self._persona_visual_retained_cleanup.append(value)

    def _discard_persona_visual_authoring(self) -> None:
        state = self._persona_visual_authoring
        if state is not None:
            try:
                if self._cleanup_persona_visual_state(state):
                    self._persona_visual_authoring = None
                else:
                    self._retain_persona_visual_cleanup(state)
            except Exception:
                self._retain_persona_visual_cleanup(state)
                logger.warning(
                    "Persona Visual draft cleanup failed (category=cleanup_failed)."
                )

    @_persona_visual_ui_lifetime
    async def _discard_persona_visual_authoring_async(self) -> None:
        state = self._persona_visual_authoring
        if state is None:
            return
        outcome = await self._persona_visual_thread(
            self._cleanup_persona_visual_state,
            state,
            task_name="personas-persona-visual-draft-cleanup",
        )
        if outcome.completed and outcome.value is True:
            if self._persona_visual_authoring is state:
                self._persona_visual_authoring = None
        else:
            self._retain_persona_visual_cleanup(state)
        if outcome.cancellation is not None:
            raise outcome.cancellation

    def persona_visual_maintenance_state(self) -> str:
        """Inspect this editor without cancelling jobs or discarding user drafts."""
        if self._persona_visual_pending or self._persona_visual_publication_inflight:
            return "pending"
        state = self._persona_visual_authoring
        if state is not None and state.dirty:
            return "needs-user-save/discard"
        if (
            self._persona_visual_retained_cleanup
            or self._persona_visual_persistence_error
        ):
            return "incomplete"
        from ...Backup_Recovery import persona_visual_participants as visual

        config = visual.sys.modules.get("tldw_chatbook.config")
        if config is None or config._CONFIG_CACHE is None:
            return "unqualified"
        return visual.safe_point(
            visual.profile_paths.user_data_dir(config._CONFIG_CACHE)
        )

    @_persona_visual_ui_lifetime
    async def _persona_visual_thread(self, function, /, *args, task_name, **kwargs):
        """Exact Persona source jobs acquire IO only on the actual worker thread."""
        from ...Backup_Recovery import persona_visual_participants as visual
        from ...DB.ChaChaNotes_DB import CharactersRAGDB
        from ...Persona_Visual import assets, authoring_workspace, importer, publication

        allowed = (
            assets.load_persona_visual_asset,
            authoring_workspace.create_persona_visual_authoring_workspace,
            authoring_workspace.stage_persona_visual_authoring_asset,
            authoring_workspace.cleanup_persona_visual_authoring_workspace,
            importer.import_persona_visual_pack,
            importer.persona_visual_import_source_root,
            importer.cleanup_persona_visual_import_review,
            publication.publish_persona_visual,
            publication.cleanup_persona_visual_publication_candidate,
            PersonasScreen._load_persona_visual_authoring_draft,
            PersonasScreen._prepare_persona_visual_workspace,
            PersonasScreen._cleanup_persona_visual_state,
        )
        actual = getattr(function, "__func__", function)
        state = self._persona_visual_authoring
        snapshot = state.snapshot if state is not None else None
        for value in args:
            if isinstance(value, _PersonaVisualAuthoringState):
                snapshot = value.snapshot
            elif isinstance(value, _PersonaVisualAuthorSnapshot):
                snapshot = value
        db = snapshot.db if snapshot is not None else None
        if args and type(args[0]) is publication.PersonaVisualRepository:
            db = args[0].db
        supported = any(actual is item for item in allowed)
        concrete_db = type(db) is CharactersRAGDB
        binding = (
            visual.repository_source(publication.PersonaVisualRepository(db))
            if concrete_db
            else None
        )
        if binding is not None and not supported:
            # Preview rendering consumes already materialized raster bytes only.
            from ...Chat.console_image_view import ConsoleImageRenderCache

            if (
                actual is not ConsoleImageRenderCache.prepare
                or type(getattr(function, "__self__", None))
                is not ConsoleImageRenderCache
            ):
                raise RuntimeError("persona_visual_job_source_changed")
        captured_snapshot = visual.value_shape(snapshot) if snapshot is not None else None

        def work():
            from contextlib import ExitStack

            previous = getattr(db._local, "conn", None) if concrete_db else None
            result = None
            try:
                if (
                    snapshot is not None
                    and visual.value_shape(snapshot) != captured_snapshot
                ):
                    raise RuntimeError("persona_visual_job_source_changed")
                with ExitStack() as sources:
                    if (
                        actual is publication.publish_persona_visual
                        and binding is not None
                        and snapshot is not None
                    ):
                        from ...Backup_Recovery import chat_source_participants as chat
                        from ...Character_Chat.local_character_persona_service import (
                            LocalCharacterPersonaService,
                        )

                        actor = snapshot.local_service
                        if type(actor) is LocalCharacterPersonaService:
                            actor_binding = chat.validate(actor)
                            if actor_binding is not None:
                                if (
                                    actor.db is not db
                                    or actor_binding.config is not binding.config
                                    or actor_binding.path.parent != binding.profile
                                ):
                                    raise RuntimeError(
                                        "persona_visual_actor_source_changed"
                                    )
                                sources.enter_context(chat.operation(actor))
                    result = function(*args, **kwargs)
                return result
            finally:
                if supported and concrete_db and previous is None:
                    from ...Backup_Recovery.participants import repository_participant

                    try:
                        db.close_connection()
                        if getattr(db._local, "conn", None) is not None or (
                            not db.is_memory_db
                            and threading.current_thread()
                            in repository_participant(db).retiring_threads
                        ):
                            raise RuntimeError("persona_visual_job_native_not_retired")
                    except BaseException as error:
                        error.result = result
                        raise

        outcome = await _drain_to_thread(work, task_name=task_name)
        if (
            getattr(actual, "__name__", "").startswith("cleanup_")
            or actual is PersonasScreen._cleanup_persona_visual_state
        ):
            candidate = (
                args[1]
                if actual is publication.cleanup_persona_visual_publication_candidate
                and len(args) > 1
                else (args[0] if args else None)
            )
            if (
                outcome.error is not None
                or not outcome.completed
                or outcome.value is False
            ):
                if candidate is not None:
                    self._retain_persona_visual_cleanup(candidate)
            elif candidate is not None:
                self._persona_visual_retained_cleanup = [
                    item
                    for item in self._persona_visual_retained_cleanup
                    if item is not candidate
                    and not (
                        actual
                        is publication.cleanup_persona_visual_publication_candidate
                        and getattr(item, "cleanup_candidate", None) is candidate
                    )
                ]
        if outcome.error is not None:
            if getattr(outcome.error, "cleanup_candidate", None):
                self._retain_persona_visual_cleanup(outcome.error)
            if getattr(outcome.error, "result", None) is not None:
                self._retain_persona_visual_cleanup(outcome.error.result)
        return outcome

    def _begin_persona_visual_operation(
        self, snapshot: _PersonaVisualAuthorSnapshot
    ) -> tuple[asyncio.Task[Any], threading.Event] | None:
        current = asyncio.current_task()
        if (
            current is None
            or self._profile_save_operation_inflight
            or self._persona_visual_publication_inflight
            or not self._persona_visual_snapshot_is_current(snapshot)
        ):
            if self._profile_save_operation_inflight:
                self._notify(
                    "Wait for Persona Save to finish before editing visuals.",
                    "warning",
                )
            return None
        active = self._persona_visual_operation_task
        if active is not None and not active.done():
            return None
        event = threading.Event()
        self._persona_visual_operation_task = current
        self._persona_visual_operation_event = event
        return current, event

    def _finish_persona_visual_operation(
        self, task: asyncio.Task[Any], browser: PersonasPersonaVisualPackWidget | None
    ) -> None:
        if self._persona_visual_operation_task is task:
            self._persona_visual_operation_task = None
            self._persona_visual_operation_event = None
        if browser is not None and browser.parent is not None:
            browser.set_busy(None)

    async def _drain_persona_visual_authoring(self) -> None:
        event = self._persona_visual_operation_event
        task = self._persona_visual_operation_task
        cancellation: asyncio.CancelledError | None = None
        if event is not None:
            event.set()
        if task is not None and task is not asyncio.current_task() and not task.done():
            outcome = await _drain_async(
                _join_task(task), task_name="personas-persona-visual-operation-drain"
            )
            cancellation = outcome.cancellation
        await self._discard_persona_visual_authoring_async()
        if cancellation is not None:
            raise cancellation

    def _show_persona_visual_state(self, state: _PersonaVisualAuthoringState) -> bool:
        if (
            self._persona_visual_authoring is not state
            or not self._persona_visual_snapshot_is_current(state.snapshot)
        ):
            return False
        browser = state.snapshot.browser_ref()
        if browser is None:
            return False
        # Task 11 fix round 1: surface the imported pack's carried
        # policy-rule count on every re-render of an import-backed state
        # (and clear it when the review is gone — e.g. a local edit or a
        # fresh authoring draft replaced the import).
        browser.show_policy_rule_notice(
            review.policy_rule_count
            if (review := state.import_review) is not None
            else 0
        )
        browser.show_inventory(
            inspect_persona_visual_draft(state.draft),
            dirty=state.dirty,
        )
        return True

    @staticmethod
    def _prepare_persona_visual_workspace(
        state: _PersonaVisualAuthoringState,
        profile_root: Path,
    ) -> tuple[PersonaVisualAuthoringWorkspace, PersonaVisualAuthoringDraft]:
        workspace = create_persona_visual_authoring_workspace(profile_root)
        if not state.draft.assets:
            return workspace, state.draft
        return adopt_persona_visual_draft_sources(
            workspace,
            state.draft,
            source_root=state.source_root,
        )

    @_persona_visual_ui_lifetime
    async def _stage_persona_visual_clear(self, state_key: str) -> bool:
        state = self._persona_visual_authoring
        if state is None:
            return False
        admission = self._begin_persona_visual_operation(state.snapshot)
        if admission is None:
            return False
        task, event = admission
        browser = state.snapshot.browser_ref()
        try:
            if browser is not None:
                browser.set_busy("preparing")
            draft = clear_persona_visual_draft_state(state.draft, state=state_key)
            if event.is_set() or not self._persona_visual_snapshot_is_current(
                state.snapshot
            ):
                return False
            state.draft = draft
            state.dirty = True
            return self._show_persona_visual_state(state)
        except Exception:
            self._notify("Persona Visual draft could not be changed.", "error")
            return False
        finally:
            self._finish_persona_visual_operation(task, browser)

    @_persona_visual_ui_lifetime
    async def _stage_persona_visual_custom(
        self, state_key: str, label: str, kind: str
    ) -> bool:
        state = self._persona_visual_authoring
        if state is None:
            return False
        admission = self._begin_persona_visual_operation(state.snapshot)
        if admission is None:
            return False
        task, event = admission
        browser = state.snapshot.browser_ref()
        try:
            if browser is not None:
                browser.set_busy("preparing")
            draft = add_persona_visual_custom_state(
                state.draft,
                state=state_key,
                label=label,
                kind=kind,
            )
            if event.is_set() or not self._persona_visual_snapshot_is_current(
                state.snapshot
            ):
                return False
            state.draft = draft
            state.dirty = True
            return self._show_persona_visual_state(state)
        except Exception:
            self._notify("Custom Persona Visual state is invalid.", "error")
            return False
        finally:
            self._finish_persona_visual_operation(task, browser)

    @_persona_visual_ui_lifetime
    async def _stage_persona_visual_replacement(
        self, state_key: str, data: bytes
    ) -> bool:
        state = self._persona_visual_authoring
        if state is None:
            return False
        admission = self._begin_persona_visual_operation(state.snapshot)
        if admission is None:
            return False
        task, event = admission
        browser = state.snapshot.browser_ref()
        profile_root = get_user_data_dir()
        cancellation: asyncio.CancelledError | None = None
        pending_workspace: PersonaVisualAuthoringWorkspace | None = None
        try:
            if browser is not None:
                browser.set_busy("preparing")
            preparation = await self._persona_visual_thread(
                self._prepare_persona_visual_workspace,
                state,
                profile_root,
                task_name="personas-persona-visual-workspace-prepare",
            )
            cancellation = preparation.cancellation
            if preparation.error is not None:
                raise preparation.error
            if not preparation.completed or not isinstance(preparation.value, tuple):
                return False
            workspace, draft = preparation.value
            pending_workspace = workspace
            if (
                cancellation is not None
                or event.is_set()
                or not self._persona_visual_snapshot_is_current(state.snapshot)
            ):
                cleanup = await self._persona_visual_thread(
                    cleanup_persona_visual_authoring_workspace,
                    workspace,
                    task_name="personas-persona-visual-workspace-cleanup",
                )
                cancellation = cancellation or cleanup.cancellation
                pending_workspace = None
                return False
            staging = await self._persona_visual_thread(
                stage_persona_visual_authoring_asset,
                workspace,
                data,
                state=state_key,
                task_name="personas-persona-visual-asset-stage",
            )
            cancellation = cancellation or staging.cancellation
            if staging.error is not None:
                raise staging.error
            if not staging.completed or not isinstance(staging.value, tuple):
                return False
            workspace, asset = staging.value
            draft = replace_persona_visual_draft_state(
                draft,
                state=state_key,
                asset=asset,
            )
            if (
                cancellation is not None
                or event.is_set()
                or not self._persona_visual_snapshot_is_current(state.snapshot)
            ):
                cleanup = await self._persona_visual_thread(
                    cleanup_persona_visual_authoring_workspace,
                    workspace,
                    task_name="personas-persona-visual-workspace-cleanup",
                )
                cancellation = cancellation or cleanup.cancellation
                pending_workspace = None
                return False
            old_workspace = state.workspace
            old_review = state.import_review
            state.workspace = workspace
            pending_workspace = None
            state.import_review = None
            state.source_root = profile_root
            state.draft = draft
            state.dirty = True
            if old_workspace is not None:
                cleanup = await self._persona_visual_thread(
                    cleanup_persona_visual_authoring_workspace,
                    old_workspace,
                    task_name="personas-persona-visual-old-workspace-cleanup",
                )
                cancellation = cancellation or cleanup.cancellation
            if old_review is not None:
                cleanup = await self._persona_visual_thread(
                    cleanup_persona_visual_import_review,
                    old_review,
                    staging_root=profile_root / "persona_visual" / "imports",
                    task_name="personas-persona-visual-old-import-cleanup",
                )
                cancellation = cancellation or cleanup.cancellation
                if cleanup.error is not None:
                    logger.warning(
                        "Persona Visual import cleanup refused "
                        "(category=cleanup_failed)."
                    )
            return self._show_persona_visual_state(state)
        except Exception:
            logger.warning(
                "Persona Visual replacement failed (category=image_invalid)."
            )
            self._notify(
                "Persona Visual replacement failed. Choose another image.", "error"
            )
            return False
        finally:
            if pending_workspace is not None:
                cleanup = await self._persona_visual_thread(
                    cleanup_persona_visual_authoring_workspace,
                    pending_workspace,
                    task_name="personas-persona-visual-failed-workspace-cleanup",
                )
                cancellation = cancellation or cleanup.cancellation
                if cleanup.error is not None or cleanup.value is not True:
                    logger.warning(
                        "Persona Visual workspace cleanup refused "
                        "(category=cleanup_failed)."
                    )
            self._finish_persona_visual_operation(task, browser)
            if cancellation is not None:
                raise cancellation

    @_persona_visual_ui_lifetime
    async def _preview_persona_visual_state(self, state_key: str) -> bool:
        state = self._persona_visual_authoring
        if state is None:
            return False
        admission = self._begin_persona_visual_operation(state.snapshot)
        if admission is None:
            return False
        task, event = admission
        browser = state.snapshot.browser_ref()
        cancellation: asyncio.CancelledError | None = None
        try:
            if browser is not None:
                browser.set_busy("previewing")
            inventory = inspect_persona_visual_draft(state.draft)
            row = next(
                (item for item in inventory.rows if item.state == state_key), None
            )
            if row is None or row.asset_key is None:
                if browser is not None:
                    browser.set_preview_unavailable(state=state_key)
                return False
            asset = next(
                item
                for item in state.draft.assets
                if item.metadata.asset_key == row.asset_key
            )
            loading = await self._persona_visual_thread(
                load_persona_visual_asset,
                state.source_root,
                storage_key=asset.source_storage_key,
                metadata=asset.metadata,
                selected_frame=0,
                task_name="personas-persona-visual-preview-load",
            )
            cancellation = loading.cancellation
            if loading.error is not None:
                raise loading.error
            if not loading.completed:
                return False
            loaded = loading.value
            if (
                cancellation is not None
                or event.is_set()
                or not self._persona_visual_snapshot_is_current(state.snapshot)
            ):
                return False
            from ...Chat.console_image_view import ConsoleImageRenderCache

            if getattr(self, "_avatar_render_cache", None) is None:
                self._avatar_render_cache = ConsoleImageRenderCache()
            cache = self._avatar_render_cache
            cache_key = (
                f"persona-visual-{state.snapshot.persona_id}-"
                f"{state.draft.revision}-{state_key}"
            )
            preparation = await self._persona_visual_thread(
                cache.prepare,
                cache_key,
                loaded.data,
                task_name="personas-persona-visual-preview-prepare",
            )
            cancellation = cancellation or preparation.cancellation
            if preparation.error is not None:
                raise preparation.error
            ok = bool(preparation.value) if preparation.completed else False
            if (
                not ok
                or cancellation is not None
                or event.is_set()
                or not self._persona_visual_snapshot_is_current(state.snapshot)
            ):
                if browser is not None:
                    browser.set_preview_unavailable(state=state_key)
                return False
            renderable = self._build_avatar_pixels(cache, cache_key)
            if browser is None or renderable is None:
                return False
            browser.set_preview(renderable, state=state_key)
            return True
        except Exception:
            if browser is not None and self._persona_visual_snapshot_is_current(
                state.snapshot
            ):
                browser.set_preview_unavailable(state=state_key)
            return False
        finally:
            self._finish_persona_visual_operation(task, browser)
            if cancellation is not None:
                raise cancellation

    @_persona_visual_ui_lifetime
    async def _import_persona_visual_from_path(
        self,
        path: str,
        *,
        source_guard: Callable[[], bool] | None = None,
        destination_guard: Callable[[], bool] | None = None,
    ) -> bool:
        state = self._persona_visual_authoring
        if state is None or Path(path).suffix.lower() != ".tldw-persona-vpack":
            if state is not None:
                self._notify("Choose a Persona Visual pack file.", "warning")
            return False
        admission = self._begin_persona_visual_operation(state.snapshot)
        if admission is None:
            return False
        task, event = admission
        browser = state.snapshot.browser_ref()
        profile_root = get_user_data_dir()
        staging_root = profile_root / "persona_visual" / "imports"
        cancellation: asyncio.CancelledError | None = None

        async def cleanup_review(review: PersonaVisualImportReview) -> None:
            nonlocal cancellation
            cleanup = await self._persona_visual_thread(
                cleanup_persona_visual_import_review,
                review,
                staging_root=staging_root,
                task_name="personas-persona-visual-import-cleanup",
            )
            cancellation = cancellation or cleanup.cancellation
            if cleanup.error is not None:
                logger.warning(
                    "Persona Visual import cleanup refused (category=cleanup_failed)."
                )

        try:
            if browser is not None:
                browser.set_busy("importing")
            outcome = await self._persona_visual_thread(
                import_persona_visual_pack,
                path,
                staging_root=staging_root,
                persona_id=state.snapshot.persona_id,
                persona_revision=state.snapshot.persona_revision,
                expected_identity=state.draft.expected_identity,
                cancel_event=event,
                task_name="personas-persona-visual-import",
            )
            cancellation = outcome.cancellation
            if outcome.error is not None or not isinstance(
                outcome.value, PersonaVisualImportReview
            ):
                category = (
                    outcome.error.category
                    if isinstance(outcome.error, PersonaVisualImportError)
                    else "persona_visual_import_failed"
                )
                self._notify(f"Persona Visual import failed ({category}).", "error")
                return False
            review = outcome.value
            if (
                cancellation is not None
                or event.is_set()
                or not outcome.completed
                or not self._persona_visual_snapshot_is_current(state.snapshot)
            ):
                await cleanup_review(review)
                return False
            source = await self._persona_visual_thread(
                persona_visual_import_source_root,
                review,
                staging_root=staging_root,
                task_name="personas-persona-visual-import-source",
            )
            cancellation = cancellation or source.cancellation
            if source.error is not None or not source.completed:
                await cleanup_review(review)
                return False
            source_root = source.value
            if (
                cancellation is not None
                or event.is_set()
                or not self._persona_visual_snapshot_is_current(state.snapshot)
            ):
                await cleanup_review(review)
                return False
            if source_guard is not None:
                from tldw_chatbook.Backup_Recovery.participants import (
                    run_finite_local_worker,
                )

                checked = await _drain_to_thread(
                    run_finite_local_worker,
                    source_guard,
                    task_name="personas-persona-visual-source-guard",
                )
                cancellation = cancellation or checked.cancellation
                if (
                    checked.error is not None
                    or checked.value is not True
                    or cancellation is not None
                    or event.is_set()
                    or not self._persona_visual_snapshot_is_current(state.snapshot)
                    or (destination_guard is not None and not destination_guard())
                ):
                    await cleanup_review(review)
                    return False
            if destination_guard is not None and not destination_guard():
                await cleanup_review(review)
                return False
            old_workspace = state.workspace
            old_review = state.import_review
            state.workspace = None
            state.import_review = review
            state.source_root = source_root
            state.draft = review.draft
            state.dirty = True
            if old_workspace is not None:
                cleanup = await self._persona_visual_thread(
                    cleanup_persona_visual_authoring_workspace,
                    old_workspace,
                    task_name="personas-persona-visual-old-workspace-cleanup",
                )
                cancellation = cancellation or cleanup.cancellation
            if old_review is not None:
                await cleanup_review(old_review)
            return self._show_persona_visual_state(state)
        finally:
            self._finish_persona_visual_operation(task, browser)
            if cancellation is not None:
                raise cancellation

    def _persona_visual_authority_guard(
        self, snapshot: _PersonaVisualAuthorSnapshot
    ) -> bool:
        """Re-read exact local Persona eligibility for publication."""

        try:
            record = snapshot.local_service.get_persona_profile(snapshot.persona_id)
        except Exception:
            return False
        return bool(
            isinstance(record, Mapping)
            and str(record.get("id") or "") == snapshot.persona_id
            and type(record.get("version")) is int
            and record.get("version") == snapshot.persona_revision
            and not bool(record.get("deleted", False))
            and bool(record.get("is_active", True))
        )

    async def _invalidate_persona_visual_publication(
        self, result: PersonaVisualPublicationResult
    ) -> None:
        """Invalidate only exact old/new Persona identities in mounted consumers."""

        identities = tuple(
            identity
            for identity in (result.old_identity, result.new_identity)
            if isinstance(identity, PersonaVisualIdentity)
        )
        for screen in tuple(getattr(self.app, "screen_stack", ())):
            session = getattr(screen, "_session", None)
            invalidate = getattr(session, "invalidate_persona_visual_identities", None)
            if not callable(invalidate):
                continue
            try:
                response = invalidate(result.new_identity.persona_id, identities)
                if asyncio.iscoroutine(response):
                    await response
            except Exception:
                logger.warning(
                    "Persona Visual invalidation failed "
                    "(category=cache_invalidation_failed)."
                )
        controller = getattr(self.app, "persona_buddy_controller", None)
        if controller is None:
            return
        snapshot = controller.snapshot()
        selection = getattr(snapshot, "selection", None)
        if type(selection) is not PersonaBuddySelection or selection.source != "local":
            return
        actor_identities = tuple(
            identity
            for identity in identities
            if identity.persona_id == selection.local_persona_id
        )
        if not actor_identities:
            return
        scope_service = getattr(
            self.app_instance, "character_persona_scope_service", None
        )
        getter = getattr(scope_service, "get_persona_profile", None)
        if not callable(getter):
            return
        try:
            record = await getter(selection.local_persona_id, mode="local")
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(
                "Persona Buddy publication authority refresh failed "
                "(category=profile_unavailable)."
            )
            return
        if hasattr(record, "model_dump"):
            record = record.model_dump(mode="json")
        revision = record.get("version") if isinstance(record, Mapping) else None
        if (
            not isinstance(record, Mapping)
            or str(record.get("id") or "") != selection.local_persona_id
            or type(revision) is not int
            or record.get("is_active", True) is not True
            or record.get("deleted", False) is not False
            or result.new_identity.persona_id != selection.local_persona_id
            or result.new_identity.persona_revision != revision
        ):
            return
        latest = controller.snapshot()
        if (
            getattr(self.app, "persona_buddy_controller", None) is not controller
            or getattr(self.app_instance, "character_persona_scope_service", None)
            is not scope_service
            or latest.selection != selection
            or latest.generation != snapshot.generation
            or latest.preferences_generation != snapshot.preferences_generation
            or latest.profile_generation != snapshot.profile_generation
        ):
            return
        visual = latest.visual
        if visual is not None and type(visual) is not PersonaBuddyVisualSnapshot:
            return
        if visual is not None and visual.available:
            captured_visual = snapshot.visual
            if (
                type(captured_visual) is not PersonaBuddyVisualSnapshot
                or not captured_visual.available
                or visual.graph_identity != captured_visual.graph_identity
                or visual.cache_identity != captured_visual.cache_identity
                or visual.persona_id != selection.local_persona_id
                or visual.persona_revision != revision
                or type(visual.graph_identity) is not PersonaVisualIdentity
                or visual.graph_identity not in actor_identities
                or type(visual.cache_identity) is not PersonaVisualCacheIdentity
                or visual.cache_identity.graph != visual.graph_identity
                or visual.cache_identity.requested_state != visual.requested_state
                or visual.cache_identity.resolved_state != visual.resolved_state
                or visual.cache_identity.animation_id != visual.animation_id
            ):
                return
        elif visual is not None:
            if (
                visual != snapshot.visual
                or visual.persona_id != selection.local_persona_id
                or visual.persona_revision != revision
                or visual.graph_identity is not None
                or visual.cache_identity is not None
            ):
                return
        elif snapshot.visual is not None:
            return
        controller.invalidate_profile()
        reconcile = getattr(self.app, "reconcile_persona_buddy_view", None)
        if callable(reconcile):
            try:
                await reconcile()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning(
                    "Persona Buddy publication refresh failed "
                    "(category=view_refresh_failed)."
                )

    @_persona_visual_ui_lifetime
    async def _save_persona_visual_pack(self) -> bool:
        state = self._persona_visual_authoring
        if state is None or not state.dirty:
            return False
        admission = self._begin_persona_visual_operation(state.snapshot)
        if admission is None:
            return False
        task, _event = admission
        browser = state.snapshot.browser_ref()
        profile_root = get_user_data_dir()
        cancellation: asyncio.CancelledError | None = None
        published = False
        try:
            if browser is not None:
                browser.set_busy("saving")
            self._persona_visual_publication_inflight = True
            try:
                publication = persona_visual_draft_publication_snapshot(state.draft)
            except Exception:
                self._notify("Persona Visual draft is incomplete.", "warning")
                return False
            outcome = await self._persona_visual_thread(
                publish_persona_visual,
                PersonaVisualRepository(state.snapshot.db),
                publication,
                source_root=state.source_root,
                profile_root=profile_root,
                authority_guard=lambda: self._persona_visual_authority_guard(
                    state.snapshot
                ),
                task_name="personas-persona-visual-publish",
            )
            cancellation = outcome.cancellation
            durable_result = getattr(outcome.error, "result", None)
            if isinstance(durable_result, PersonaVisualPublicationResult):
                self._persona_visual_persistence_error = (
                    "persona_visual_native_not_retired"
                )
                self._retain_persona_visual_cleanup(state)
                outcome = dataclasses.replace(
                    outcome, completed=True, value=durable_result, error=None
                )
            if isinstance(outcome.error, PersonaVisualPublicationError):
                cleanup_candidate = outcome.error.cleanup_candidate
                if cleanup_candidate is not None:
                    cleanup = await self._persona_visual_thread(
                        cleanup_persona_visual_publication_candidate,
                        PersonaVisualRepository(state.snapshot.db),
                        cleanup_candidate,
                        profile_root=profile_root,
                        task_name="personas-persona-visual-cleanup",
                    )
                    cancellation = cancellation or cleanup.cancellation
                if self._persona_visual_snapshot_is_current(state.snapshot):
                    self._notify(
                        f"Persona Visual pack was not saved ({outcome.error.category}).",
                        "error",
                    )
                return False
            if outcome.error is not None:
                logger.warning(
                    "Persona Visual publication failed (category=publication_failed)."
                )
                if self._persona_visual_snapshot_is_current(state.snapshot):
                    self._notify("Persona Visual pack was not saved.", "error")
                return False
            if not outcome.completed or not isinstance(
                outcome.value, PersonaVisualPublicationResult
            ):
                return False
            result = outcome.value
            published = True
            self._persona_visual_authoring = None

            async def reconcile() -> None:
                await self._invalidate_persona_visual_publication(result)
                if self._persona_visual_snapshot_is_current(state.snapshot):
                    await self._configure_persona_visual(state.snapshot)

            reconciliation = await _drain_async(
                reconcile(), task_name="personas-persona-visual-reconcile"
            )
            cancellation = cancellation or reconciliation.cancellation
            if reconciliation.error is not None:
                logger.warning(
                    "Persona Visual publication committed but refresh failed "
                    "(category=refresh_failed)."
                )
                self._notify(
                    "Persona Visual pack saved, but the editor could not refresh.",
                    "warning",
                )
            else:
                self._notify("Persona Visual pack saved.", "information")
            return True
        finally:
            self._persona_visual_publication_inflight = False
            if published:
                cleanup = await self._persona_visual_thread(
                    self._cleanup_persona_visual_state,
                    state,
                    task_name="personas-persona-visual-source-cleanup",
                )
                cancellation = cancellation or cleanup.cancellation
                if cleanup.error is not None:
                    logger.warning(
                        "Persona Visual source cleanup failed "
                        "(category=cleanup_failed)."
                    )
            self._finish_persona_visual_operation(task, browser)
            if cancellation is not None:
                raise cancellation

    @_persona_visual_ui_lifetime
    async def _cancel_persona_visual_authoring(self) -> None:
        event = self._persona_visual_operation_event
        task = self._persona_visual_operation_task
        cancellation: asyncio.CancelledError | None = None
        if self._persona_visual_publication_inflight:
            return
        if event is not None:
            event.set()
        if task is not None and task is not asyncio.current_task() and not task.done():
            outcome = await _drain_async(
                _join_task(task), task_name="personas-persona-visual-cancel-drain"
            )
            cancellation = outcome.cancellation
        state = self._persona_visual_authoring
        snapshot = state.snapshot if state is not None else None
        await self._discard_persona_visual_authoring_async()
        if snapshot is not None and self._persona_visual_snapshot_is_current(snapshot):
            await self._configure_persona_visual(snapshot)
        if cancellation is not None:
            raise cancellation

    @on(PersonaVisualPreviewRequested)
    def _handle_persona_visual_preview_requested(
        self, message: PersonaVisualPreviewRequested
    ) -> None:
        message.stop()
        self.run_worker(
            self._preview_persona_visual_state(message.state),
            group="personas-persona-visual-preview",
            exit_on_error=False,
        )

    @on(PersonaVisualClearRequested)
    def _handle_persona_visual_clear_requested(
        self, message: PersonaVisualClearRequested
    ) -> None:
        message.stop()
        self.run_worker(
            self._stage_persona_visual_clear(message.state),
            group="personas-persona-visual-authoring",
            exit_on_error=False,
        )

    @on(PersonaVisualReplaceRequested)
    def _handle_persona_visual_replace_requested(
        self, message: PersonaVisualReplaceRequested
    ) -> None:
        message.stop()
        if self._io_dialog_active:
            return
        self._io_dialog_active = True
        self.run_worker(
            self._persona_visual_replace_dialog(message.state),
            group="personas-io",
            exit_on_error=False,
        )

    async def _persona_visual_replace_dialog(self, state_key: str) -> None:
        from ...Widgets.enhanced_file_picker import EnhancedFileOpen, Filters

        try:
            path = await self.app.push_screen_wait(
                EnhancedFileOpen(
                    title=f"Replace {state_key} Persona Visual",
                    filters=Filters(
                        (
                            "Image Files",
                            lambda value: (
                                value.suffix.lower()
                                in {".png", ".jpg", ".jpeg", ".webp", ".gif"}
                            ),
                        )
                    ),
                    context="persona_visual_replacement",
                )
            )
            if not path:
                return
            try:
                data = await asyncio.to_thread(self._read_avatar_image_bytes, str(path))
            except (OSError, ValueError) as exc:
                logger.warning(
                    "Persona Visual replacement read failed "
                    "(category=image_read_failed, error_type={}).",
                    type(exc).__name__,
                )
                self._notify(
                    "Persona Visual replacement failed. Choose another image.",
                    "error",
                )
                return
            await self._stage_persona_visual_replacement(state_key, data)
        finally:
            self._io_dialog_active = False

    @on(PersonaVisualAddCustomRequested)
    def _handle_persona_visual_add_custom_requested(
        self, message: PersonaVisualAddCustomRequested
    ) -> None:
        message.stop()
        if self._io_dialog_active:
            return
        self._io_dialog_active = True
        self.run_worker(
            self._persona_visual_custom_dialog(),
            group="personas-io",
            exit_on_error=False,
        )

    async def _persona_visual_custom_dialog(self) -> None:
        try:
            result = await self.app.push_screen_wait(PersonaVisualCustomStateDialog())
            if result is None:
                return
            state_key, label, kind = result
            await self._stage_persona_visual_custom(state_key, label, kind)
        finally:
            self._io_dialog_active = False

    @on(BuddyCharacterCreateRequested)
    def _handle_buddy_character_create(
        self, message: BuddyCharacterCreateRequested
    ) -> None:
        message.stop()
        if self._io_dialog_active:
            return
        from ..Persona_Modules.buddy_conversion import review_buddy_character

        self._io_dialog_active = True
        self.run_worker(
            review_buddy_character(self, archive=message.archive),
            group="personas-buddy-character",
            exclusive=True,
            exit_on_error=False,
        )

    @on(PetdexImportRequested)
    def _handle_petdex_import_requested(self, message: PetdexImportRequested) -> None:
        message.stop()
        if self._io_dialog_active:
            return
        from ...Petdex.review import review_petdex_import

        self._io_dialog_active = True
        self.run_worker(
            review_petdex_import(self),
            group="personas-petdex",
            exclusive=True,
            exit_on_error=False,
        )

    @on(PersonaVisualExportRequested)
    def _handle_persona_visual_export_requested(
        self, message: PersonaVisualExportRequested
    ) -> None:
        message.stop()
        if self._io_dialog_active:
            return
        from ...Petdex.review import export_native_buddy

        self._io_dialog_active = True
        self.run_worker(
            export_native_buddy(self),
            group="personas-native-export",
            exclusive=True,
            exit_on_error=False,
        )

    @on(PersonaVisualImportRequested)
    def _handle_persona_visual_import_requested(
        self, message: PersonaVisualImportRequested
    ) -> None:
        message.stop()
        if self._io_dialog_active:
            return
        self._io_dialog_active = True
        self.run_worker(
            self._persona_visual_import_dialog(),
            group="personas-io",
            exit_on_error=False,
        )

    async def _persona_visual_import_dialog(self) -> None:
        from ...Widgets.enhanced_file_picker import EnhancedFileOpen, Filters

        try:
            path = await self.app.push_screen_wait(
                EnhancedFileOpen(
                    title="Import Persona Visual Pack (.tldw-persona-vpack)",
                    filters=Filters(
                        (
                            "Persona Visual Packs",
                            lambda value: value.suffix.lower() == ".tldw-persona-vpack",
                        )
                    ),
                    context="persona_visual_pack_import",
                )
            )
            if path:
                await self._import_persona_visual_from_path(str(path))
        finally:
            self._io_dialog_active = False

    @on(PersonaVisualSaveRequested)
    def _handle_persona_visual_save_requested(
        self, message: PersonaVisualSaveRequested
    ) -> None:
        message.stop()
        self.run_worker(
            self._save_persona_visual_pack(),
            group="personas-persona-visual-save",
            exit_on_error=False,
        )

    @on(PersonaVisualCancelRequested)
    def _handle_persona_visual_cancel_requested(
        self, message: PersonaVisualCancelRequested
    ) -> None:
        message.stop()
        self.run_worker(
            self._cancel_persona_visual_authoring(),
            group="personas-persona-visual-cancel",
            exit_on_error=False,
        )

    @on(EditCharacterRequested)
    async def _handle_edit_requested(self, message: EditCharacterRequested) -> None:
        message.stop()
        if not self._local_character_actions_allowed():
            return
        if str(message.character_id) != (self.state.selected_entity_id or ""):
            self._notify("Selection out of sync; reselect the character.", "warning")
            return
        record = self._full_character_record(str(message.character_id))
        if record is None:
            self._notify("Character data is not loaded yet.", severity="warning")
            return
        editor = await self._ensure_center_view("character-editor")
        if not isinstance(editor, PersonasCharacterEditorWidget):
            return
        self._discard_visual_identity_authoring()
        self._character_editor_generation += 1
        # A picked image-gen style is scoped to the editor session that
        # picked it (fix round 1) - opening this (possibly different)
        # character must not silently inherit the previous session's style.
        self._reset_expression_generate_style()
        self._edit_mode = "edit"
        # A new session starts unclaimed (see _begin_create_character).
        self._character_save_inflight = False
        # Change-based dirty tracking: the session starts clean; the editor
        # posts EditorContentChanged on the first real modification.
        editor.load_character(record, visual_identity_pending=True)
        # Read only active-pack metadata first. Bound characters mount the
        # lazy pack browser; unbound characters take the legacy three-slot
        # path byte-for-behavior. DB work stays off the message pump.
        character_id = editor.expression_character_id()
        snapshot = _CharacterVisualIdentityLoadSnapshot(
            editor_ref=weakref.ref(editor),
            db=getattr(self.app_instance, "chachanotes_db", None),
            character_id=character_id,
            screen_generation=self._character_editor_generation,
            editor_session_token=editor.visual_identity_session_token,
        )
        # The load skips a hidden editor, and the app's eager tasks start it inside run_worker.
        self._show_center("#ccp-character-editor-view")
        self.run_worker(
            self._configure_character_visual_identity(snapshot),
            group="personas-visual-identity-load",
            exit_on_error=False,
            exclusive=True,
        )
        inspector = self.query_one(PersonasInspectorPane)
        inspector.set_unsaved(False)
        inspector.show_validation_editing()
        self._sync_title_and_console_actions()
        self.call_after_refresh(self._focus_editor_name)

    @_visual_identity_ui_lifetime
    async def _configure_character_visual_identity(
        self,
        snapshot: _CharacterVisualIdentityLoadSnapshot,
    ) -> None:
        """Mount pack metadata or preserve the legacy expression controls."""

        editor = snapshot.editor_ref()
        if editor is None or not self._character_visual_identity_load_is_current(
            snapshot
        ):
            return
        read_ok, graph = await self._read_character_visual_identity_graph(snapshot)
        if not read_ok:
            await self._show_visual_identity_unavailable(snapshot)
            return
        if not self._character_visual_identity_load_is_current(snapshot):
            return
        try:
            metadata = self._visual_identity_pack_metadata(graph)
        except (KeyError, TypeError, ValueError, OverflowError):
            logger.debug(
                "Personas Visual Identity metadata unavailable (category=validation)."
            )
            await self._show_visual_identity_unavailable(snapshot)
            return
        read_ok, live_graph = await self._read_character_visual_identity_graph(snapshot)
        if not read_ok:
            await self._show_visual_identity_unavailable(snapshot)
            return
        try:
            live_metadata = self._visual_identity_pack_metadata(live_graph)
        except (KeyError, TypeError, ValueError, OverflowError):
            logger.debug(
                "Personas Visual Identity metadata unavailable (category=validation)."
            )
            await self._show_visual_identity_unavailable(snapshot)
            return
        if not self._character_visual_identity_load_is_current(snapshot):
            return
        if metadata != live_metadata:
            await self._show_visual_identity_unavailable(snapshot)
            return

        mounted = await editor.show_visual_identity_pack(metadata)
        if not self._character_visual_identity_load_is_current(snapshot):
            await editor.discard_visual_identity_pack(mounted)
            return
        read_ok, final_graph = await self._read_character_visual_identity_graph(
            snapshot
        )
        if not read_ok:
            await editor.discard_visual_identity_pack(mounted)
            await self._show_visual_identity_unavailable(snapshot)
            return
        try:
            final_metadata = self._visual_identity_pack_metadata(final_graph)
        except (KeyError, TypeError, ValueError, OverflowError):
            logger.debug(
                "Personas Visual Identity metadata unavailable (category=validation)."
            )
            await editor.discard_visual_identity_pack(mounted)
            await self._show_visual_identity_unavailable(snapshot)
            return
        if not self._character_visual_identity_load_is_current(snapshot):
            await editor.discard_visual_identity_pack(mounted)
            return
        if final_metadata != metadata:
            await editor.discard_visual_identity_pack(mounted)
            await self._show_visual_identity_unavailable(snapshot)
            return
        if metadata is None:
            await self._render_all_character_editor_thumbnails(snapshot.character_id)
            if not self._character_visual_identity_load_is_current(snapshot):
                return

    @_visual_identity_ui_lifetime
    async def _read_character_visual_identity_graph(
        self,
        snapshot: _CharacterVisualIdentityLoadSnapshot,
    ) -> tuple[bool, dict[str, Any] | None]:
        """Read one graph with fixed-category, privacy-safe failure logging."""

        if snapshot.character_id is None or snapshot.db is None:
            return True, None
        try:
            graph = await self._visual_identity_thread_value(
                VisualIdentityRepository(snapshot.db).get_active_actor_pack,
                "character",
                snapshot.character_id,
                task_name="personas-reaction-graph",
            )
        except sqlite3.Error:
            logger.debug(
                "Personas Visual Identity metadata unavailable (category=database)."
            )
            return False, None
        except (TypeError, ValueError, OverflowError):
            logger.debug(
                "Personas Visual Identity metadata unavailable (category=validation)."
            )
            return False, None
        return True, graph

    async def _show_visual_identity_unavailable(
        self, snapshot: _CharacterVisualIdentityLoadSnapshot
    ) -> None:
        """Present a fenced, non-authoring metadata failure state."""

        editor = snapshot.editor_ref()
        if editor is None or not self._character_visual_identity_load_is_current(
            snapshot
        ):
            return
        status = await editor.show_visual_identity_unavailable()
        if not self._character_visual_identity_load_is_current(snapshot):
            await editor.discard_visual_identity_pack(status)

    def _character_visual_identity_load_is_current(
        self, snapshot: _CharacterVisualIdentityLoadSnapshot
    ) -> bool:
        """Check the complete editor authority captured before metadata I/O."""

        editor = snapshot.editor_ref()
        return bool(
            editor is not None
            and self.is_mounted
            and self.state.active_mode == "characters"
            and self._character_editor_generation == snapshot.screen_generation
            and getattr(self.app_instance, "chachanotes_db", None) is snapshot.db
            and editor.display
            and editor.expression_character_id() == snapshot.character_id
            and editor.visual_identity_session_token == snapshot.editor_session_token
            and self._editor_or_none() is editor
        )

    _visual_identity_pack_metadata = staticmethod(_visual_identity_pack_metadata)

    @on(EditorContentChanged)
    def _handle_editor_content_changed(self, message: EditorContentChanged) -> None:
        """First real modification of an editing session: mark it unsaved.

        The editors post this once per load/new session; the screen owns the
        ``has_unsaved_changes`` flag, the inspector gating, the title state,
        the footer hints, and the library row badge.
        """
        message.stop()
        if self._edit_mode not in ("create", "edit"):
            # A stray Changed outside an editing session (e.g. racing a
            # save/cancel finisher) must not resurrect the dirty flag.
            return
        # A genuinely new edit re-arms the save-in-place dedup guard (see
        # _handle_profile_save_requested) - harmless no-op for a character
        # edit, which does not use this flag.
        self._profile_save_inflight = False
        if self.state.has_unsaved_changes:
            return
        self.state.has_unsaved_changes = True
        try:
            self.query_one(PersonasInspectorPane).set_unsaved(True)
        except QueryError:
            pass
        # Attach availability changed (unsaved edits block Console actions),
        # and the title gains the "- unsaved" segment.
        self._sync_title_and_console_actions()

    def _full_character_record(self, character_id: str) -> dict | None:
        """Return the selected source's fully-loaded card, or ``None`` when stale.

        The list rows in ``_characters`` are id/name-only; falling back to
        them would feed the editor (and a later save) empty fields, so a
        mismatch deliberately returns ``None``.
        """
        if self.state.runtime_source == "server":
            cached = self._selected_server_character
            if cached is None:
                return None
            target, record = cached
            if (
                target == self._active_server_target()
                and str(record.get("id")) == character_id
            ):
                return dict(record)
            return None
        loaded = self.character_handler.current_character_data
        if loaded and str(self.character_handler.current_character_id) == character_id:
            return dict(loaded)
        return None

    def _portrait_performance(self) -> PortraitPerformanceController:
        controller = getattr(self, "_portrait_performance_controller", None)
        if controller is None:
            from ..Persona_Modules.portrait_performance import (
                PortraitPerformanceController,
            )

            controller = self._portrait_performance_controller = (
                PortraitPerformanceController(self, _drain_to_thread)
            )
        return controller

    @on(CharacterPerformanceRequested)
    def _handle_character_performance(
        self, message: CharacterPerformanceRequested
    ) -> None:
        message.stop()
        self.run_worker(
            self._portrait_performance().handle(message),
            group="personas-portrait-performance",
            exit_on_error=False,
        )

    def _character_editor_is_active(self) -> bool:
        """Return whether the visible edit session is the character editor."""
        if self._edit_mode not in ("create", "edit"):
            return False
        try:
            editor = self.query_one(PersonasCharacterEditorWidget)
        except QueryError:
            return False
        return editor.display is True

    def _character_editor_session_token(
        self,
    ) -> tuple[int, str, str, str | None, str | None] | None:
        """Return the current character edit session identity, if visible."""
        if not self._character_editor_is_active():
            return None
        return (
            self._character_editor_generation,
            self._edit_mode,
            self.state.active_mode,
            self.state.selected_entity_kind,
            self.state.selected_entity_id,
        )

    _read_avatar_image_bytes = _read_avatar_image_bytes

    async def _stage_character_avatar_from_path(self, path: str) -> None:
        if not self._local_character_actions_allowed():
            return
        session_token = self._character_editor_session_token()
        if session_token is None:
            self._notify(
                "Open a character editor before uploading an avatar.", "warning"
            )
            return
        try:
            image_data = await asyncio.to_thread(self._read_avatar_image_bytes, path)
        except ValueError as exc:
            self._notify(str(exc), "error")
            return
        except OSError as exc:
            logger.opt(exception=True).error(
                f"Error reading avatar image from {path}: {exc}"
            )
            self._notify(f"Avatar upload failed: {exc}", "error")
            return
        if self._character_editor_session_token() != session_token:
            logger.debug(
                "Avatar upload result ignored because the character editor session "
                f"changed. path={path!r}, original_session={session_token!r}, "
                f"current_session={self._character_editor_session_token()!r}"
            )
            return
        if not self._local_character_actions_allowed():
            return
        try:
            self.query_one(PersonasCharacterEditorWidget).set_avatar_image(image_data)
            self._note_actor_pack_portrait_change()
        except Exception as exc:
            logger.opt(exception=True).error(
                "Could not stage avatar image in editor. "
                f"path={path!r}, edit_mode={self._edit_mode!r}, "
                f"active_mode={self.state.active_mode!r}, "
                f"selected_kind={self.state.selected_entity_kind!r}, "
                f"selected_id={self.state.selected_entity_id!r}, "
                f"image_size_bytes={len(image_data)}: {exc}",
            )
            self._notify(f"Avatar upload failed: {exc}", "error")
            return
        self._notify("Avatar staged. Save the character to persist it.", "information")
        await self._render_character_editor_avatar()

    # --- LLM-assisted character generation ---------------------------------------

    def _character_generation_controller(self) -> CharacterGenerationController:
        """Return the controller used to generate character text.

        Generation goes through the Console provider gateway, so it uses
        whatever provider and model Console is already configured with; the
        author never configures a second one. Tests substitute
        ``_generation_controller_override``.
        """
        override = getattr(self, "_generation_controller_override", None)
        if override is not None:
            return override
        from ...Character_Chat.character_generation_controller import (
            CharacterGenerationController,
            build_gateway_runner,
        )

        runner = build_gateway_runner(
            gateway_factory=self.preview.ensure_gateway,
            selection_factory=lambda: (
                PersonasPreviewController._selection_from_defaults(
                    getattr(self.app_instance, "app_config", {}) or {}, "chat_defaults"
                )
            ),
        )
        return CharacterGenerationController(runner=runner)

    def _editor_or_none(self) -> "PersonasCharacterEditorWidget | None":
        try:
            return self.query_one(PersonasCharacterEditorWidget)
        except QueryError:
            return None

    async def _run_field_generation(self, field: str) -> None:
        """Generate one field and offer the result as a preview.

        The field itself is never written here: the editor shows the result and
        the author accepts or discards it.
        """
        if not self._local_character_actions_allowed():
            return
        editor = self._editor_or_none()
        if editor is None:
            return
        # Live editor values, not the saved record: an author generating a
        # personality right after typing a description expects that description
        # to inform it.
        record = editor.get_character_data()
        controller = self._character_generation_controller()
        editor.set_generation_busy(field, True)
        # Show the text as it arrives: a long generation otherwise leaves the
        # preview blank behind a disabled button with nothing to read.
        editor.show_generation_preview(field, "")
        try:
            text = await controller.generate_field(
                field,
                record,
                context_mode=editor.generation_context_mode,
                on_chunk=lambda partial: editor.update_generation_preview(
                    field, partial
                ),
            )
        except CharacterGenerationError as exc:
            editor.clear_generation_preview()
            self._notify(f"Could not generate: {exc}", "error")
            return
        except Exception as exc:  # defensive: never leave the button stuck
            logger.opt(exception=True).warning("Character field generation failed.")
            editor.clear_generation_preview()
            self._notify(f"Could not generate: {exc}", "error")
            return
        finally:
            editor.set_generation_busy(field, False)
        editor.show_generation_preview(field, text)

    @on(Button.Pressed, ".personas-generate-button")
    def _generate_field_pressed(self, event: Button.Pressed) -> None:
        """Start a generation for the field whose button was pressed."""
        event.stop()
        if not self._local_character_actions_allowed():
            return
        field = PersonasCharacterEditorWidget.field_for_generate_button(
            str(event.button.id or "")
        )
        if field is None:
            return
        self.run_worker(
            self._run_field_generation(field),
            group="character-generation",
            exclusive=True,
        )

    async def _run_whole_character_generation(self, concept: str) -> None:
        """Draft a whole character and fill the editor's empty fields."""
        if not self._local_character_actions_allowed():
            return
        editor = self._editor_or_none()
        if editor is None:
            return
        controller = self._character_generation_controller()
        try:
            fields = await controller.generate_whole_character(concept)
        except CharacterGenerationError as exc:
            self._notify(f"Could not generate: {exc}", "error")
            return
        except Exception as exc:  # defensive: never leave the author stuck
            logger.opt(exception=True).warning("Whole-character generation failed.")
            self._notify(f"Could not generate: {exc}", "error")
            return
        filled = editor.apply_generated_character(fields)
        editor.set_concept_row_visible(False)
        if filled:
            self._notify(f"Filled {len(filled)} empty field(s).", "information")
        else:
            # Honest: the request succeeded, it just had nowhere to land.
            self._notify(
                "Nothing was filled: every generated field already has content.",
                "warning",
            )

    @on(Button.Pressed, "#personas-char-editor-concept-run")
    def _concept_run_pressed(self, event: Button.Pressed) -> None:
        """Draft a whole character from the concept the author typed."""
        event.stop()
        if not self._local_character_actions_allowed():
            return
        editor = self._editor_or_none()
        concept = editor.concept_text if editor is not None else ""
        if not concept:
            self._notify("Describe the character first, in a line or two.", "warning")
            return
        self.run_worker(
            self._run_whole_character_generation(concept),
            group="character-generation",
            exclusive=True,
        )

    @on(Button.Pressed, "#personas-char-editor-generate-regenerate")
    def _regenerate_pressed(self, event: Button.Pressed) -> None:
        """Re-run the generation for the field currently being previewed."""
        event.stop()
        if not self._local_character_actions_allowed():
            return
        editor = self._editor_or_none()
        field = editor.pending_generation_field if editor is not None else None
        if field is None:
            return
        self.run_worker(
            self._run_field_generation(field),
            group="character-generation",
            exclusive=True,
        )

    @on(AvatarViewRequested)
    def _handle_avatar_view_requested(self, message: AvatarViewRequested) -> None:
        """Open the full-size portrait viewer for the Inspector thumb (task-1534)."""
        message.stop()
        cache = getattr(self, "_avatar_render_cache", None)
        selected_id = str(self.state.selected_entity_id or "")
        pil = None
        if cache is not None and selected_id:
            pil = cache.get_pil(f"inspector-avatar-{selected_id}")
        if pil is None:
            return
        self.app.push_screen(
            ConsoleImageViewerModal(
                pil,
                title=self.state.selected_entity_name or "Character portrait",
            )
        )

    async def _render_inspector_avatar(self) -> None:
        """Decode and mount the selected character's Inspector portrait.

        Reuses the editor thumbnail's decode path (off-thread via
        ``ConsoleImageRenderCache``, then ``_fit_avatar_cell_size`` /
        ``_build_avatar_pixels``), so the Inspector cannot reintroduce the
        oversized-Pixels cropping those helpers already solve. Clears the box
        for selections with no embedded portrait.
        """
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        try:
            inspector = self.query_one(PersonasInspectorPane)
        except QueryError:
            return
        if self.state.runtime_source == "server":
            inspector.set_avatar_thumbnail(None)
            return
        if self.state.selected_entity_kind != "character":
            inspector.set_avatar_thumbnail(None)
            return
        selected_id_raw = self.state.selected_entity_id
        # Read the portrait straight from the DB rather than from the card
        # widget: `load_character` fills that widget through the character
        # handler (worker + call_from_thread), so reading it here races the
        # load and yields no bytes on the first selection.
        db = self._character_db()
        if db is None or selected_id_raw is None:
            inspector.set_avatar_thumbnail(None)
            return
        try:
            record = await asyncio.to_thread(
                run_finite_local_worker,
                db.get_character_card_by_id, int(selected_id_raw)
            )
        except Exception:
            logger.opt(exception=True).debug("Inspector portrait fetch failed.")
            inspector.set_avatar_thumbnail(None)
            return
        image = (record or {}).get("image")
        data = image if isinstance(image, (bytes, bytearray)) else None
        if not data:
            inspector.set_avatar_thumbnail(None)
            return
        from ...Chat.console_image_view import (
            ConsoleImageRenderCache,
            resolve_default_mode,
        )

        if getattr(self, "_avatar_render_cache", None) is None:
            self._avatar_render_cache = ConsoleImageRenderCache()
        cache = self._avatar_render_cache
        app_config = getattr(self.app_instance, "app_config", {}) or {}
        mode = resolve_default_mode(app_config)
        selected_id = str(self.state.selected_entity_id or "")
        cache_key = f"inspector-avatar-{selected_id}"
        try:
            ok = await asyncio.to_thread(cache.prepare, cache_key, bytes(data))
        except Exception:
            logger.opt(exception=True).debug("Inspector portrait decode failed.")
            ok = False
        # The selection can change while the decode is in flight; a late
        # render must not paint another character's face into the rail -- and
        # a late FAILURE must not blank the portrait of whoever is selected
        # now, so the staleness check comes before any clearing.
        if (
            self.state.runtime_source != "local"
            or str(self.state.selected_entity_id or "") != selected_id
        ):
            return
        if not ok or not self.is_mounted:
            inspector.set_avatar_thumbnail(None)
            return
        renderable = None
        if mode == "graphics":
            try:
                from textual_image.widget import Image as _GraphicsImage

                pil = cache.get_pil(cache_key)
                if pil is not None:
                    renderable = _GraphicsImage(pil)
                    w_cells, h_cells = self._fit_avatar_cell_size(pil.width, pil.height)
                    # ds-runtime: size the avatar to its fitted image cell dimensions.
                    renderable.set_styles(width=w_cells)
                    # ds-runtime: size the avatar to its fitted image cell dimensions.
                    renderable.set_styles(height=h_cells)
            except Exception:
                renderable = self._build_avatar_pixels(cache, cache_key)
        else:
            renderable = self._build_avatar_pixels(cache, cache_key)
        inspector.set_avatar_thumbnail(renderable)

    async def _render_character_editor_avatar(self) -> None:
        """Decode and mount the character editor's avatar thumbnail off-thread.

        Also re-syncs the editor's text status Static (``_set_avatar_status_
        from_record``), since the Remove path clears ``image`` directly
        without going through ``set_avatar_image``. A session-token guard
        drops a late render if a different editor session (a new
        create/edit, a save-in-place, or a cancel) started while the decode
        was in flight.
        """
        try:
            editor = self.query_one(PersonasCharacterEditorWidget)
        except QueryError:
            return
        editor._set_avatar_status_from_record()
        data = editor.current_avatar_bytes()
        if not data:
            editor.set_avatar_thumbnail(None)
            return
        token = self._character_editor_generation
        from ...Chat.console_image_view import (
            ConsoleImageRenderCache,
            resolve_default_mode,
        )

        if getattr(self, "_avatar_render_cache", None) is None:
            self._avatar_render_cache = ConsoleImageRenderCache()
        cache = self._avatar_render_cache
        # Accessor confirmed against chat_screen.py's own
        # resolve_default_mode call site and this file's existing
        # app_config reads (e.g. _provider_readiness_app_config): screen
        # instances always carry a real app_instance (set in
        # BaseAppScreen.__init__), so a plain getattr default is enough.
        app_config = getattr(self.app_instance, "app_config", {}) or {}
        mode = resolve_default_mode(app_config)
        # Per-session cache key: avoids one character's decode racing
        # another's under the same slot if a second editor session opens
        # before the first's off-thread decode finishes (the fixed-key
        # alternative would let a slower A-session overwrite a faster
        # B-session's cache entry after B's own token check already passed).
        cache_key = f"char-editor-avatar-{token}"
        try:
            ok = await asyncio.to_thread(cache.prepare, cache_key, bytes(data))
        except Exception:
            logger.opt(exception=True).debug("Character avatar decode failed.")
            ok = False
        if token != self._character_editor_generation or not self.is_mounted:
            return  # a different editor session started while decoding
        renderable = None
        if ok:
            if mode == "graphics":
                try:
                    from textual_image.widget import Image as _GraphicsImage

                    pil = cache.get_pil(cache_key)
                    if pil is not None:
                        renderable = _GraphicsImage(pil)
                        # Fixed cell size (matches the thumb box CSS), not just
                        # max-width/max-height: textual_image's "auto" sizing resolves its
                        # render region from the parent container's settled layout, and mounting
                        # a widget at runtime (vs. compose-time) can paint one tick before that
                        # settles, asking the renderer to scale to a transient 0-width/height
                        # region - which PIL's resize() raises on. A fixed size is resolvable
                        # without waiting on parent layout, so it sidesteps the race outright.
                        # Both dims must stay explicit ints (not "auto") to avoid reintroducing
                        # that crash, so the fit below is computed in cells rather than left to
                        # the renderer.
                        w_cells, h_cells = self._fit_avatar_cell_size(
                            pil.width, pil.height
                        )
                        # ds-runtime: size the avatar to its fitted image cell dimensions.
                        renderable.set_styles(width=w_cells)
                        # ds-runtime: size the avatar to its fitted image cell dimensions.
                        renderable.set_styles(height=h_cells)
                except Exception:
                    renderable = self._build_avatar_pixels(cache, cache_key)
            else:
                renderable = self._build_avatar_pixels(cache, cache_key)
        editor.set_avatar_thumbnail(renderable)

    _fit_avatar_cell_size = staticmethod(_fit_avatar_cell_size)

    _build_avatar_pixels = staticmethod(_build_avatar_pixels)

    _render_all_character_editor_thumbnails = _render_all_character_editor_thumbnails

    @on(VisualIdentityPackPreviewRequested)
    def _handle_visual_identity_preview_requested(
        self, message: VisualIdentityPackPreviewRequested
    ) -> None:
        """Decode only the selected pack asset in a fenced screen worker."""

        message.stop()
        if self.state.active_mode == "personas":
            snapshot = self._persona_shared_visual_identity_author_snapshot()
            browser = snapshot.browser_ref() if snapshot is not None else None
            if (
                snapshot is not None
                and browser is not None
                and browser.selected_asset == message.asset
            ):
                self.run_worker(
                    self._render_persona_shared_visual_identity_preview(
                        snapshot, message.asset
                    ),
                    group="personas-shared-visual-identity-preview",
                    exit_on_error=False,
                    exclusive=True,
                )
            return
        editor = self._editor_or_none()
        if editor is None:
            return
        character_id = editor.expression_character_id()
        if character_id is None:
            return
        try:
            browser = editor.query_one(PersonasVisualIdentityPackWidget)
        except QueryError:
            return
        pack = browser.pack
        if pack is None or browser.selected_asset != message.asset:
            return
        db = getattr(self.app_instance, "chachanotes_db", None)
        if db is None:
            return
        snapshot = _VisualIdentityPreviewSnapshot(
            editor_ref=weakref.ref(editor),
            browser_ref=weakref.ref(browser),
            db=db,
            character_id=character_id,
            screen_generation=self._character_editor_generation,
            editor_session_token=editor.visual_identity_session_token,
            binding_id=pack.binding_id,
            pack_id=pack.pack_id,
            pack_version_id=pack.pack_version_id,
            source_kind=pack.source_kind,
            asset=message.asset,
        )
        self.run_worker(
            self._render_visual_identity_pack_preview(snapshot),
            group="personas-visual-identity-preview",
            exit_on_error=False,
            exclusive=True,
        )

    async def _render_persona_shared_visual_identity_preview(
        self,
        snapshot: _PersonaSharedVisualIdentityAuthorSnapshot,
        asset: VisualIdentityAssetMetadata,
    ) -> None:
        """Resolve and paint one Persona reaction under complete authority."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

        browser = snapshot.browser_ref()
        if browser is None or snapshot.pack_version_id == 0:
            if browser is not None:
                browser.set_preview_unavailable(asset_id=asset.asset_id)
            return
        try:
            resolution = await asyncio.to_thread(
                run_finite_local_worker,
                resolve_persona_visual_identity,
                snapshot.db,
                snapshot.local_service,
                persona_id=snapshot.persona_id,
                requested_state="idle",
                manual_expression_key=asset.expression_key,
            )
        except (TypeError, ValueError, OverflowError, sqlite3.Error):
            browser.set_preview_unavailable(asset_id=asset.asset_id)
            return
        if (
            browser.selected_asset != asset
            or resolution.pack_id != snapshot.pack_id
            or resolution.pack_version_id != snapshot.pack_version_id
            or resolution.asset_id != asset.asset_id
            or not resolution.image_bytes
            or not await self._persona_shared_visual_identity_authority_is_current(
                snapshot
            )
        ):
            browser.set_preview_unavailable(asset_id=asset.asset_id)
            return
        from ...Chat.console_image_view import ConsoleImageRenderCache

        if getattr(self, "_avatar_render_cache", None) is None:
            self._avatar_render_cache = ConsoleImageRenderCache()
        cache = self._avatar_render_cache
        cache_key = (
            "personas-persona-shared-visual-preview-"
            f"{snapshot.screen_generation}-{hash(resolution.cache_identity)}"
        )
        try:
            decoded = await asyncio.to_thread(
                cache.prepare, cache_key, bytes(resolution.image_bytes)
            )
        except Exception:
            decoded = False
        if (
            not decoded
            or not await self._persona_shared_visual_identity_authority_is_current(
                snapshot
            )
        ):
            browser.set_preview_unavailable(asset_id=asset.asset_id)
            return
        latest = await asyncio.to_thread(
            run_finite_local_worker,
            resolve_persona_visual_identity,
            snapshot.db,
            snapshot.local_service,
            persona_id=snapshot.persona_id,
            requested_state="idle",
            manual_expression_key=asset.expression_key,
        )
        if (
            latest.cache_identity != resolution.cache_identity
            or latest.image_bytes != resolution.image_bytes
            or browser.selected_asset != asset
            or not await self._persona_shared_visual_identity_authority_is_current(
                snapshot
            )
        ):
            browser.set_preview_unavailable(asset_id=asset.asset_id)
            return
        renderable = self._build_avatar_pixels(cache, cache_key)
        if renderable is None:
            browser.set_preview_unavailable(asset_id=asset.asset_id)
            return
        browser.set_preview(renderable, asset_id=asset.asset_id)

    def _visual_identity_snapshot_is_current(
        self,
        snapshot: _VisualIdentityPreviewSnapshot,
        resolution: VisualIdentityResolution | None = None,
    ) -> bool:
        """Check editor session, active browser, and selected metadata identity."""

        editor = snapshot.editor_ref()
        browser = snapshot.browser_ref()
        if (
            editor is None
            or browser is None
            or not self.is_mounted
            or self.state.active_mode != "characters"
            or self._character_editor_generation != snapshot.screen_generation
            or getattr(self.app_instance, "chachanotes_db", None) is not snapshot.db
            or not editor.display
            or editor.expression_character_id() != snapshot.character_id
            or editor.visual_identity_session_token != snapshot.editor_session_token
            or not browser.is_mounted
        ):
            return False
        try:
            current_browser = editor.query_one(PersonasVisualIdentityPackWidget)
        except QueryError:
            return False
        pack = browser.pack
        if (
            current_browser is not browser
            or pack is None
            or pack.binding_id != snapshot.binding_id
            or pack.pack_id != snapshot.pack_id
            or pack.pack_version_id != snapshot.pack_version_id
            or pack.source_kind != snapshot.source_kind
            or browser.selected_asset != snapshot.asset
        ):
            return False
        if resolution is None:
            return True
        return (
            resolution.actor_kind == "character"
            and resolution.actor_id == str(snapshot.character_id)
            and resolution.manual_expression_key == snapshot.asset.expression_key
            and resolution.resolved_expression_key == snapshot.asset.expression_key
            and resolution.pack_id == snapshot.pack_id
            and resolution.pack_version_id == snapshot.pack_version_id
            and resolution.asset_id == snapshot.asset.asset_id
            and resolution.storage_source == snapshot.source_kind
            and resolution.content_type == snapshot.asset.content_type
            and resolution.is_animated == snapshot.asset.is_animated
            and bool(resolution.image_bytes)
        )

    _visual_identity_graph_matches_snapshot = staticmethod(_visual_identity_graph_matches_snapshot)

    _visual_identity_resolution_identity = staticmethod(_visual_identity_resolution_identity)

    @_visual_identity_ui_lifetime
    async def _render_visual_identity_pack_preview(
        self,
        snapshot: _VisualIdentityPreviewSnapshot,
    ) -> None:
        """Resolve and decode one selected preview without exposing paths."""

        def show_unavailable() -> None:
            if not self._visual_identity_snapshot_is_current(snapshot):
                return
            browser = snapshot.browser_ref()
            if browser is not None:
                browser.set_preview_unavailable(asset_id=snapshot.asset.asset_id)

        coordinator = get_personas_preview_coordinator(self.app_instance)
        async with coordinator.serialize():
            if not self._visual_identity_snapshot_is_current(snapshot):
                return
            try:
                resolution = await self._visual_identity_thread_value(
                    resolve_visual_identity,
                    snapshot.db,
                    actor_kind="character",
                    actor_id=snapshot.character_id,
                    requested_state="idle",
                    manual_expression_key=snapshot.asset.expression_key,
                    task_name="personas-reaction-preview-resolve",
                )
            except (TypeError, ValueError, OverflowError):
                logger.opt(exception=True).debug(
                    "Personas Visual Identity preview resolution failed for character {}.",
                    snapshot.character_id,
                )
                show_unavailable()
                return
            if not self._visual_identity_snapshot_is_current(snapshot, resolution):
                show_unavailable()
                return

            from ...Chat.console_image_view import (
                ConsoleImageRenderCache,
                resolve_default_mode,
            )

            if getattr(self, "_avatar_render_cache", None) is None:
                self._avatar_render_cache = ConsoleImageRenderCache()
            cache = self._avatar_render_cache
            cache_key = (
                "personas-visual-identity-preview-"
                f"{snapshot.screen_generation}-{resolution.pack_version_id}-"
                f"{snapshot.asset.asset_id}-{hash(resolution.cache_identity)}"
            )
            try:
                ok = await self._visual_identity_thread_value(
                    cache.prepare,
                    cache_key,
                    bytes(resolution.image_bytes),
                    task_name="personas-reaction-preview-decode",
                )
            except Exception:
                logger.opt(exception=True).debug(
                    "Personas Visual Identity preview decode failed."
                )
                show_unavailable()
                return
            if not ok or not self._visual_identity_snapshot_is_current(
                snapshot, resolution
            ):
                show_unavailable()
                return
            try:
                graph = await self._visual_identity_thread_value(
                    VisualIdentityRepository(snapshot.db).get_active_actor_pack,
                    "character",
                    snapshot.character_id,
                    task_name="personas-reaction-preview-graph",
                )
            except (TypeError, ValueError, OverflowError):
                show_unavailable()
                return
            if not self._visual_identity_snapshot_is_current(
                snapshot, resolution
            ) or not self._visual_identity_graph_matches_snapshot(snapshot, graph):
                show_unavailable()
                return
            try:
                latest = await self._visual_identity_thread_value(
                    resolve_visual_identity,
                    snapshot.db,
                    actor_kind="character",
                    actor_id=snapshot.character_id,
                    requested_state="idle",
                    manual_expression_key=snapshot.asset.expression_key,
                    task_name="personas-reaction-preview-resolve",
                )
            except (TypeError, ValueError, OverflowError):
                show_unavailable()
                return
            if not self._visual_identity_snapshot_is_current(
                snapshot, latest
            ) or self._visual_identity_resolution_identity(
                latest
            ) != self._visual_identity_resolution_identity(resolution):
                show_unavailable()
                return

            mode = resolve_default_mode(
                getattr(self.app_instance, "app_config", {}) or {}
            )
            renderable = None
            if mode == "graphics":
                try:
                    from textual_image.widget import Image as GraphicsImage

                    pil = cache.get_pil(cache_key)
                    if pil is not None:
                        renderable = GraphicsImage(pil)
                        width, height = self._fit_avatar_cell_size(
                            pil.width, pil.height
                        )
                        # ds-runtime: size the avatar to its fitted image cell dimensions.
                        renderable.set_styles(width=width)
                        # ds-runtime: size the avatar to its fitted image cell dimensions.
                        renderable.set_styles(height=height)
                except Exception:
                    renderable = self._build_avatar_pixels(cache, cache_key)
            else:
                renderable = self._build_avatar_pixels(cache, cache_key)
            if renderable is None or not self._visual_identity_snapshot_is_current(
                snapshot, latest
            ):
                show_unavailable()
                return
            browser = snapshot.browser_ref()
            if browser is not None:
                browser.set_preview(renderable, asset_id=snapshot.asset.asset_id)

    @_visual_identity_ui_lifetime
    def _visual_identity_author_snapshot(self) -> _VisualIdentityAuthorSnapshot | None:
        """Capture the active bound editor and immutable pack identity."""

        editor = self._editor_or_none()
        if editor is None or not self._character_editor_is_active():
            return None
        character_id = editor.expression_character_id()
        db = getattr(self.app_instance, "chachanotes_db", None)
        if character_id is None or db is None:
            return None
        try:
            browser = editor.query_one(PersonasVisualIdentityPackWidget)
        except QueryError:
            return None
        pack = browser.pack
        if pack is None:
            return None
        return _VisualIdentityAuthorSnapshot(
            editor_ref=weakref.ref(editor),
            browser_ref=weakref.ref(browser),
            db=db,
            character_id=character_id,
            screen_generation=self._character_editor_generation,
            editor_session_token=editor.visual_identity_session_token,
            binding_id=pack.binding_id,
            pack_id=pack.pack_id,
            pack_version_id=pack.pack_version_id,
        )

    def _visual_identity_author_snapshot_is_current(
        self, snapshot: _VisualIdentityAuthorSnapshot
    ) -> bool:
        current = self._visual_identity_author_snapshot()
        return current == snapshot

    def _begin_visual_identity_operation(
        self, snapshot: _VisualIdentityAuthorSnapshot
    ) -> tuple[asyncio.Task[Any], threading.Event] | None:
        """Admit one screen-wide authoring operation without queuing duplicates."""

        if self._character_save_inflight:
            self._notify(
                "Wait for Character Save to finish before editing reactions.",
                "warning",
            )
            return None
        task = asyncio.current_task()
        active = self._visual_identity_operation_task
        state = self._visual_identity_authoring
        if (
            task is None
            or (active is not None and not active.done())
            or (state is not None and state.snapshot != snapshot)
        ):
            return None
        event = state.cancel_event if state is not None else threading.Event()
        self._visual_identity_operation_task = task
        self._visual_identity_operation_event = event
        browser = snapshot.browser_ref()
        if browser is not None and browser.parent is not None:
            browser.set_preparing(True)
        return task, event

    def _finish_visual_identity_operation(
        self,
        task: asyncio.Task[Any],
        browser: PersonasVisualIdentityPackWidget | None = None,
    ) -> None:
        if self._visual_identity_operation_task is task:
            self._visual_identity_operation_task = None
            if self._visual_identity_authoring is None:
                self._visual_identity_operation_event = None
            current = self._visual_identity_author_snapshot()
            if (
                browser is not None
                and browser.parent is not None
                and current is not None
                and current.browser_ref() is browser
            ):
                try:
                    browser.set_preparing(False)
                except QueryError:
                    pass

    def _visual_identity_has_unsaved_authoring(self) -> bool:
        task = self._visual_identity_operation_task
        return self._visual_identity_authoring is not None or (
            task is not None and not task.done()
        )

    async def _drain_visual_identity_authoring(self) -> None:
        """Signal, drain, then discard the one unpublished operation."""

        event = self._visual_identity_operation_event
        state = self._visual_identity_authoring
        if event is None and state is not None:
            event = state.cancel_event
        if event is not None:
            event.set()
        task = self._visual_identity_operation_task
        if task is not None and task is not asyncio.current_task() and not task.done():
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self._discard_visual_identity_authoring()

    def _discard_visual_identity_authoring(self) -> None:
        """Cancel provider work and discard only the unpublished candidate."""

        state = getattr(self, "_visual_identity_authoring", None)
        self._visual_identity_authoring = None
        if state is None:
            return
        state.cancel_event.set()
        try:
            state.candidate.cancel()
        except VisualIdentityPublicationError:
            pass
        browser = state.snapshot.browser_ref()
        if (
            browser is not None
            and browser.parent is not None
            and self._visual_identity_author_snapshot_is_current(state.snapshot)
        ):
            try:
                browser.pack = state.authoritative_pack
                browser.apply_filter(
                    browser.query_one("#personas-visual-identity-filter", Input).value
                )
                browser.reset_staged()
            except QueryError:
                pass

    @_visual_identity_ui_lifetime
    async def _visual_identity_candidate(
        self,
        snapshot: _VisualIdentityAuthorSnapshot,
        event: threading.Event,
    ) -> _VisualIdentityAuthoringState | None:
        current = self._visual_identity_authoring
        if current is not None and current.snapshot == snapshot:
            return current
        self._discard_visual_identity_authoring()
        try:
            candidate = await self._visual_identity_thread_value(
                create_visual_identity_candidate,
                snapshot.db,
                actor_kind="character",
                actor_id=snapshot.character_id,
                task_name="personas-reaction-candidate",
            )
        except (ValueError, sqlite3.Error, RuntimeError):
            logger.debug("Visual Identity candidate unavailable (category=validation).")
            self._notify(
                "Reaction pack is no longer available; reopen the editor.", "warning"
            )
            return None
        authority = (
            candidate.old_binding_id,
            candidate.old_pack_id,
            candidate.old_version_id,
        )
        expected = (snapshot.binding_id, snapshot.pack_id, snapshot.pack_version_id)
        if (
            authority != expected
            or event.is_set()
            or not self._visual_identity_author_snapshot_is_current(snapshot)
        ):
            event.set()
            candidate.cancel()
            return None
        browser = snapshot.browser_ref()
        authoritative_pack = browser.pack if browser is not None else None
        if authoritative_pack is None:
            event.set()
            candidate.cancel()
            return None
        state = _VisualIdentityAuthoringState(
            snapshot=snapshot,
            candidate=candidate,
            cancel_event=event,
            authoritative_pack=authoritative_pack,
        )
        self._visual_identity_authoring = state
        return state

    @_visual_identity_ui_lifetime
    async def _stage_visual_identity_replacement(
        self,
        asset: VisualIdentityAssetMetadata,
        data: bytes,
        *,
        source: str,
    ) -> bool:
        """Validate and stage one upload/generated result, never activate it."""

        snapshot = self._visual_identity_author_snapshot()
        browser = snapshot.browser_ref() if snapshot is not None else None
        if (
            snapshot is None
            or browser is None
            or asset not in (browser.pack.assets if browser.pack else ())
        ):
            return False
        admission = self._begin_visual_identity_operation(snapshot)
        if admission is None:
            return False
        task, event = admission
        try:
            state = await self._visual_identity_candidate(snapshot, event)
            if state is None:
                return False
            try:
                await asyncio.to_thread(
                    state.candidate.stage_replacement,
                    asset.expression_key,
                    data,
                    source=source,
                )
            except (ValueError, VisualIdentityPublicationError) as exc:
                self._notify(f"Reaction image was not staged: {exc}", "error")
                return False
            if event.is_set() or not self._visual_identity_author_snapshot_is_current(
                snapshot
            ):
                self._discard_visual_identity_authoring()
                return False
            browser.set_staged_change(
                asset.expression_key,
                "generate" if source == "generated" else "replace",
            )
            return True
        finally:
            self._finish_visual_identity_operation(task, browser)

    @_visual_identity_ui_lifetime
    async def _stage_visual_identity_clear(
        self, asset: VisualIdentityAssetMetadata
    ) -> bool:
        """Stage one intentional omission while leaving the active version intact."""

        snapshot = self._visual_identity_author_snapshot()
        browser = snapshot.browser_ref() if snapshot is not None else None
        if (
            snapshot is None
            or browser is None
            or asset not in (browser.pack.assets if browser.pack else ())
        ):
            return False
        admission = self._begin_visual_identity_operation(snapshot)
        if admission is None:
            return False
        task, event = admission
        try:
            state = await self._visual_identity_candidate(snapshot, event)
            if state is None:
                return False
            try:
                await asyncio.to_thread(
                    state.candidate.stage_clear, asset.expression_key
                )
            except (ValueError, VisualIdentityPublicationError) as exc:
                self._notify(f"Reaction image was not cleared: {exc}", "error")
                return False
            if event.is_set() or not self._visual_identity_author_snapshot_is_current(
                snapshot
            ):
                self._discard_visual_identity_authoring()
                return False
            browser.set_staged_change(asset.expression_key, "clear")
            return True
        finally:
            self._finish_visual_identity_operation(task, browser)

    _visual_identity_direction = staticmethod(_visual_identity_direction)

    _canonical_visual_identity_assets = staticmethod(_canonical_visual_identity_assets)

    @staticmethod
    def _restore_candidate_reaction_rows(
        candidate: VisualIdentityCandidate,
        assets: tuple[VisualIdentityAssetMetadata, ...],
    ) -> None:
        """Make canonical rows omitted by a user version stageable again."""

        from ...Backup_Recovery import visual_identity_participants as life

        with life.restoring_rows(candidate, assets):
            known = {str(row["expression_key"]) for row in candidate.assets}
            directions = {
                reaction.expression_key: reaction.visual_direction
                for reaction in canonical_visual_identity_reactions()
            }
            missing = tuple(
                {
                    "id": asset.asset_id,
                    "expression_key": asset.expression_key,
                    "original_expression_key": asset.original_label,
                    "display_label": asset.display_label,
                    "bytes": 0,
                    "source_context_json": json.dumps(
                        {"visual_direction": directions[asset.expression_key]}
                    ),
                }
                for asset in assets
                if asset.expression_key not in known
            )
            if missing:
                candidate.assets += missing

    @_visual_identity_ui_lifetime
    async def _visual_identity_reference(
        self, snapshot: _VisualIdentityAuthorSnapshot
    ) -> ResolvedReferenceImage:
        resolution = await self._visual_identity_thread_value(
            resolve_visual_identity,
            snapshot.db,
            actor_kind="character",
            actor_id=snapshot.character_id,
            requested_state="idle",
            task_name="personas-reaction-reference",
        )
        if (
            not self._visual_identity_author_snapshot_is_current(snapshot)
            or resolution.actor_kind != "character"
            or resolution.actor_id != str(snapshot.character_id)
            or resolution.pack_id != snapshot.pack_id
            or resolution.pack_version_id != snapshot.pack_version_id
            or not resolution.image_bytes
            or not resolution.content_type
        ):
            raise ValueError("visual_identity_reference_changed")
        from ...Image_Generation.capabilities import ResolvedReferenceImage

        return ResolvedReferenceImage(
            file_id=resolution.asset_id or f"pack-{snapshot.pack_version_id}",
            filename=None,
            mime_type=resolution.content_type,
            width=None,
            height=None,
            bytes_len=len(resolution.image_bytes),
            content=bytes(resolution.image_bytes),
            temp_path=None,
        )

    async def _run_visual_identity_generation_request(self, request: Any) -> Any:
        """Shield and drain one blocking adapter call when its task is cancelled."""

        task = asyncio.create_task(asyncio.to_thread(run_generation, request))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            request.cancel_event.set()
            try:
                await task
            except Exception:
                pass
            raise

    @_visual_identity_ui_lifetime
    async def _generate_visual_identity_assets(
        self, assets: tuple[VisualIdentityAssetMetadata, ...]
    ) -> bool:
        snapshot = self._visual_identity_author_snapshot()
        browser = snapshot.browser_ref() if snapshot is not None else None
        if snapshot is None or browser is None or not assets:
            return False
        admission = self._begin_visual_identity_operation(snapshot)
        if admission is None:
            return False
        task, event = admission
        try:
            return await self._generate_visual_identity_assets_admitted(
                snapshot, browser, assets, event
            )
        finally:
            self._finish_visual_identity_operation(task, browser)

    async def _generate_visual_identity_assets_admitted(
        self,
        snapshot: _VisualIdentityAuthorSnapshot,
        browser: PersonasVisualIdentityPackWidget,
        assets: tuple[VisualIdentityAssetMetadata, ...],
        event: threading.Event,
    ) -> bool:
        cfg = get_image_generation_config()
        backend = str(getattr(cfg, "default_backend", "") or "")
        capability = resolve_backend_reference_image_capability(backend, config=cfg)
        if not capability.supported:
            self._notify(
                f"Image backend '{backend}' does not support a reference image.",
                "warning",
            )
            return False
        try:
            reference = await self._visual_identity_reference(snapshot)
        except (TypeError, ValueError, sqlite3.Error, RuntimeError):
            self._notify("The current character reference is unavailable.", "warning")
            return False
        if event.is_set():
            return False
        state = await self._visual_identity_candidate(snapshot, event)
        if state is None:
            return False
        self._restore_candidate_reaction_rows(state.candidate, assets)
        semaphore = asyncio.Semaphore(3)
        editor = snapshot.editor_ref()
        if editor is None:
            self._discard_visual_identity_authoring()
            return False
        name = editor._input("name").value
        description = editor._area("description").text
        personality = editor._area("personality").text
        style = getattr(self, "_expression_generate_style", None)

        async def generate(asset: VisualIdentityAssetMetadata) -> None:
            if event.is_set() or not self._visual_identity_author_snapshot_is_current(
                snapshot
            ):
                raise RuntimeError("visual_identity_generation_cancelled")
            prompt, negative, params = compose_visual_identity_prompt(
                name=name,
                description=description,
                personality=personality,
                label=asset.display_label,
                visual_direction=self._visual_identity_direction(
                    state.candidate, asset
                ),
                style_template=style,
            )
            request = build_request(
                backend=backend,
                prompt=prompt,
                negative_prompt=negative or None,
                seed=-1,
                image_format="png",
                width=params.get("width"),
                height=params.get("height"),
                steps=params.get("steps"),
                cfg_scale=params.get("cfg_scale"),
                reference_image=reference,
                cancel_event=event,
            )
            async with semaphore:
                if (
                    event.is_set()
                    or not self._visual_identity_author_snapshot_is_current(snapshot)
                ):
                    raise RuntimeError("visual_identity_generation_cancelled")
                try:
                    result = await self._run_visual_identity_generation_request(request)
                except Exception:
                    event.set()
                    raise
            if event.is_set() or not self._visual_identity_author_snapshot_is_current(
                snapshot
            ):
                raise RuntimeError("visual_identity_generation_cancelled")
            await asyncio.to_thread(
                state.candidate.stage_replacement,
                asset.expression_key,
                result.content,
                source="generated",
            )

        browser.set_generating(True)
        failed = False
        provider_failed = False
        try:
            try:
                async with asyncio.TaskGroup() as group:
                    for asset in assets:
                        group.create_task(generate(asset))
            except* Exception as group:
                failed = True
                provider_failed = any(
                    not (
                        isinstance(exc, RuntimeError)
                        and str(exc) == "visual_identity_generation_cancelled"
                    )
                    for exc in group.exceptions
                )
        except asyncio.CancelledError:
            event.set()
            self._discard_visual_identity_authoring()
            raise
        if (
            failed
            or event.is_set()
            or not self._visual_identity_author_snapshot_is_current(snapshot)
        ):
            if provider_failed and self._visual_identity_author_snapshot_is_current(
                snapshot
            ):
                logger.warning(
                    "Visual Identity generation failed (category=provider_failed)."
                )
                self._notify("Reaction generation failed. Try again.", "error")
            self._discard_visual_identity_authoring()
            if browser.is_mounted:
                browser.set_generating(False)
            return False
        pack = browser.pack
        if pack is not None:
            existing = {asset.expression_key for asset in pack.assets}
            restored = tuple(
                asset for asset in assets if asset.expression_key not in existing
            )
            if restored:
                browser.pack = dataclasses.replace(pack, assets=pack.assets + restored)
                browser.apply_filter(
                    browser.query_one("#personas-visual-identity-filter", Input).value
                )
        for asset in assets:
            browser.set_staged_change(asset.expression_key, "generate")
        browser.set_generating(False)
        return True

    @_visual_identity_ui_lifetime
    async def _generate_visual_identity_pack_all(self) -> bool:
        """Confirm and stage one bounded 31-call generation sweep."""

        snapshot = self._visual_identity_author_snapshot()
        browser = snapshot.browser_ref() if snapshot is not None else None
        pack = browser.pack if browser is not None else None
        if pack is None:
            return False
        admission = self._begin_visual_identity_operation(snapshot)
        if admission is None:
            return False
        task, event = admission
        try:
            dialog = ConfirmationDialog(
                title="Generate all reactions",
                message="Generate All makes 31 provider calls. Continue?",
                confirm_label="Generate 31",
                cancel_label="Cancel",
            )
            try:
                confirmed = bool(await self.app.push_screen_wait(dialog))
            except Exception:
                confirmed = False
            if (
                not confirmed
                or event.is_set()
                or not self._visual_identity_author_snapshot_is_current(snapshot)
            ):
                return False
            try:
                assets = self._canonical_visual_identity_assets()
            except (KeyError, TypeError, ValueError, RuntimeError):
                self._notify("The reaction catalog is unavailable.", "warning")
                return False
            return await self._generate_visual_identity_assets_admitted(
                snapshot, browser, assets, event
            )
        finally:
            self._finish_visual_identity_operation(task, browser)

    def _request_visual_identity_generation_cancel(self) -> None:
        if self._visual_identity_publication_inflight:
            return
        event = self._visual_identity_operation_event
        task = self._visual_identity_operation_task
        if event is not None and task is not None and not task.done():
            event.set()
        else:
            self._discard_visual_identity_authoring()
            self._visual_identity_operation_event = None

    def visual_identity_maintenance_state(self) -> str:
        """Inspect reaction work and dirty drafts without navigation cancellation."""
        if self._visual_identity_pending or self._visual_identity_publication_inflight:
            return "pending"
        if self._visual_identity_retained_errors:
            return "incomplete"
        if self._visual_identity_authoring is not None:
            return "needs-user-save/discard"
        task = self._visual_identity_operation_task
        if task is not None and not task.done():
            return "pending"
        from ...Backup_Recovery import visual_identity_participants as life

        db = getattr(self.app_instance, "chachanotes_db", None)
        source = life.db_source(db)
        return life.safe_point(source.profile) if source is not None else "unqualified"

    @_visual_identity_ui_lifetime
    async def _visual_identity_thread(self, function, /, *args, task_name, **kwargs):
        """Only actual Shared Visual source jobs retire newly created DB borrowers."""
        from ...Backup_Recovery import visual_identity_participants as life
        from ...DB.ChaChaNotes_DB import CharactersRAGDB
        from ...Character_Chat import visual_identity as source_module

        actual = getattr(function, "__func__", function)
        repository = getattr(function, "__self__", None)
        db = (
            repository.db
            if type(repository) is VisualIdentityRepository
            else (args[0] if args else None)
        )
        concrete_db = type(db) is CharactersRAGDB
        source = life.db_source(db) if concrete_db else None
        allowed = (
            source_module.create_visual_identity_candidate,
            source_module.publish_visual_identity_candidate,
            source_module.cleanup_visual_identity_publication_candidate,
            source_module.resolve_visual_identity,
            VisualIdentityRepository.get_active_actor_pack,
        )
        supported = any(actual is item for item in allowed) and life.installed_code(
            actual
        )
        if source is not None and not supported:
            raise RuntimeError("visual_identity_job_source_changed")
        state = self._visual_identity_authoring
        snapshot = state.snapshot if state is not None else None
        snapshot_shape = life.value_shape(snapshot)

        def work():
            previous = getattr(db._local, "conn", None) if concrete_db else None
            result = None
            source_error = None
            try:
                if source is not None and life.db_source(db) is not source:
                    raise RuntimeError("visual_identity_job_source_changed")
                if snapshot is not None and (
                    state.snapshot is not snapshot
                    or life.value_shape(snapshot) != snapshot_shape
                ):
                    raise RuntimeError("visual_identity_job_source_changed")
                result = function(*args, **kwargs)
                return result
            except BaseException as error:
                source_error = error
                raise
            finally:
                if supported and concrete_db and previous is None:
                    from ...Backup_Recovery.participants import repository_participant

                    try:
                        db.close_connection()
                        if getattr(db._local, "conn", None) is not None or (
                            not db.is_memory_db
                            and threading.current_thread()
                            in repository_participant(db).retiring_threads
                        ):
                            raise RuntimeError("visual_identity_job_native_not_retired")
                    except BaseException as error:
                        error.source_error = source_error
                        error.result = getattr(source_error, "result", result)
                        error.cleanup_candidate_relpath = getattr(
                            source_error, "cleanup_candidate_relpath", None
                        )
                        error._visual_identity_retirement_error = True
                        raise

        outcome = await _drain_to_thread(work, task_name=task_name)
        if outcome.error is not None and (
            getattr(outcome.error, "cleanup_candidate_relpath", None) is not None
            or getattr(outcome.error, "result", None) is not None
            or getattr(outcome.error, "_visual_identity_retirement_error", False)
        ):
            self._visual_identity_retained_errors.append(outcome.error)
        if (
            actual is source_module.cleanup_visual_identity_publication_candidate
            and outcome.error is None
            and outcome.value is True
            and len(args) > 1
        ):
            token = args[1]
            self._visual_identity_retained_errors = [
                error
                for error in self._visual_identity_retained_errors
                if getattr(error, "cleanup_candidate_relpath", None) is not token
            ]
        return outcome

    async def _visual_identity_thread_value(
        self, function, /, *args, task_name, **kwargs
    ):
        outcome = await self._visual_identity_thread(
            function, *args, task_name=task_name, **kwargs
        )
        if outcome.cancellation is not None:
            raise outcome.cancellation
        if outcome.error is not None:
            raise outcome.error
        return outcome.value

    @_visual_identity_ui_lifetime
    async def _save_visual_identity_pack(
        self, pack: VisualIdentityPackMetadata | None
    ) -> bool:
        state = self._visual_identity_authoring
        if (
            state is None
            or pack is None
            or (pack.pack_id, pack.pack_version_id)
            != (state.snapshot.pack_id, state.snapshot.pack_version_id)
            or not self._visual_identity_author_snapshot_is_current(state.snapshot)
        ):
            return False
        admission = self._begin_visual_identity_operation(state.snapshot)
        if admission is None:
            return False
        task, _event = admission
        browser = state.snapshot.browser_ref()
        published = False
        saved = False
        cancellation: asyncio.CancelledError | None = None
        unexpected_error: Exception | None = None
        try:
            if browser is not None:
                browser.set_saving(True)
            self._visual_identity_publication_inflight = True
            user_root = get_user_data_dir()
            outcome = await self._visual_identity_thread(
                publish_visual_identity_candidate,
                state.snapshot.db,
                state.candidate,
                user_data_dir=user_root,
                task_name="personas-reaction-pack-publish",
            )
            cancellation = outcome.cancellation
            error = outcome.error
            committed_result = getattr(error, "result", None)
            if isinstance(committed_result, VisualIdentityPublicationResult):
                # The durable activation succeeded; retain its native uncertainty
                # while reconciling the actual committed identity.
                outcome.value = committed_result
                outcome.completed = True
                error = None
            if isinstance(error, VisualIdentityPublicationError):
                exc = error
                token = exc.cleanup_candidate_relpath
                if token is not None:
                    cleanup = await self._visual_identity_thread(
                        cleanup_visual_identity_publication_candidate,
                        state.snapshot.db,
                        token,
                        user_data_dir=user_root,
                        task_name="personas-reaction-pack-cleanup",
                    )
                    if cancellation is None:
                        cancellation = cleanup.cancellation
                    if cleanup.error is not None:
                        logger.debug(
                            "Visual Identity orphan cleanup refused "
                            "(category=cleanup_failed)."
                        )
                if self._visual_identity_author_snapshot_is_current(state.snapshot):
                    self._notify(
                        f"Reaction pack was not saved ({exc.category}).", "error"
                    )
            elif isinstance(error, (ValueError, sqlite3.Error)):
                if self._visual_identity_author_snapshot_is_current(state.snapshot):
                    self._notify(
                        "Reaction pack was not saved (visual_identity_save_failed).",
                        "error",
                    )
            elif error is not None:
                unexpected_error = error
            elif not outcome.completed:
                pass
            elif not isinstance(outcome.value, VisualIdentityPublicationResult):
                if self._visual_identity_author_snapshot_is_current(state.snapshot):
                    self._notify(
                        "Reaction pack was not saved (visual_identity_save_failed).",
                        "error",
                    )
            else:
                result = outcome.value
                published = True
                self._visual_identity_authoring = None

                async def reconcile_publication() -> None:
                    await self._invalidate_visual_identity_publication(result)
                    if self._visual_identity_author_snapshot_is_current(state.snapshot):
                        editor = state.snapshot.editor_ref()
                        if editor is not None:
                            await self._configure_character_visual_identity(
                                _CharacterVisualIdentityLoadSnapshot(
                                    editor_ref=weakref.ref(editor),
                                    db=state.snapshot.db,
                                    character_id=state.snapshot.character_id,
                                    screen_generation=state.snapshot.screen_generation,
                                    editor_session_token=state.snapshot.editor_session_token,
                                )
                            )

                reconciliation = await _drain_async(
                    reconcile_publication(),
                    task_name="personas-reaction-pack-reconcile",
                )
                if cancellation is None:
                    cancellation = reconciliation.cancellation
                if reconciliation.error is not None:
                    logger.warning(
                        "Visual Identity publication committed but presentation "
                        "failed (category=refresh_failed)."
                    )
                    self._notify(
                        "Reaction pack saved, but the editor could not refresh.",
                        "warning",
                    )
                saved = True
        finally:
            self._visual_identity_publication_inflight = False
            if browser is not None and browser.parent is not None:
                try:
                    if published:
                        browser.reset_staged()
                    elif self._visual_identity_author_snapshot_is_current(
                        state.snapshot
                    ):
                        browser.set_saving(False)
                except QueryError:
                    pass
            self._finish_visual_identity_operation(task, browser)
        if cancellation is not None:
            raise cancellation
        if unexpected_error is not None:
            raise unexpected_error
        return saved

    async def _invalidate_visual_identity_publication(
        self, result: VisualIdentityPublicationResult
    ) -> None:
        """Invalidate all mounted Console sessions for the published actor."""

        for screen in tuple(getattr(self.app, "screen_stack", ())):
            session = getattr(screen, "_session", None)
            invalidate = getattr(session, "invalidate_visual_identity_actor", None)
            if callable(invalidate):
                try:
                    await invalidate(result.actor_kind, result.actor_id)
                except Exception:
                    logger.warning(
                        "Visual Identity Console invalidation failed "
                        "(category=cache_invalidation_failed)."
                    )

    @on(VisualIdentityPackClearRequested)
    def _handle_visual_identity_clear_requested(
        self, message: VisualIdentityPackClearRequested
    ) -> None:
        message.stop()
        operation = (
            self._stage_persona_shared_visual_identity_clear(message.asset)
            if self.state.active_mode == "personas"
            else self._stage_visual_identity_clear(message.asset)
        )
        self.run_worker(
            operation,
            group="personas-visual-identity-authoring",
            exit_on_error=False,
        )

    @on(VisualIdentityPackGenerateRequested)
    def _handle_visual_identity_generate_requested(
        self, message: VisualIdentityPackGenerateRequested
    ) -> None:
        message.stop()
        if self.state.active_mode == "personas":
            return
        self.run_worker(
            self._generate_visual_identity_assets((message.asset,)),
            group="personas-visual-identity-authoring",
            exit_on_error=False,
        )

    @on(VisualIdentityPackGenerateAllRequested)
    def _handle_visual_identity_generate_all_requested(
        self, message: VisualIdentityPackGenerateAllRequested
    ) -> None:
        message.stop()
        if self.state.active_mode == "personas":
            return
        self.run_worker(
            self._generate_visual_identity_pack_all(),
            group="personas-visual-identity-authoring",
            exit_on_error=False,
        )

    @on(VisualIdentityPackCancelRequested)
    def _handle_visual_identity_cancel_requested(
        self, message: VisualIdentityPackCancelRequested
    ) -> None:
        message.stop()
        if self.state.active_mode == "personas":
            self._request_persona_shared_visual_identity_cancel()
            return
        self._request_visual_identity_generation_cancel()

    @on(VisualIdentityPackSaveRequested)
    def _handle_visual_identity_save_requested(
        self, message: VisualIdentityPackSaveRequested
    ) -> None:
        message.stop()
        if self.state.active_mode == "personas":
            self.run_worker(
                self._save_persona_shared_visual_identity_pack(),
                group="personas-persona-shared-visual-identity-save",
                exit_on_error=False,
            )
            return
        snapshot = self._visual_identity_author_snapshot()
        browser = snapshot.browser_ref() if snapshot is not None else None
        self.run_worker(
            self._save_visual_identity_pack(browser.pack if browser else None),
            group="personas-visual-identity-save",
            exit_on_error=False,
        )

    @on(VisualIdentityPackReplaceRequested)
    def _handle_visual_identity_replace_requested(
        self, message: VisualIdentityPackReplaceRequested
    ) -> None:
        message.stop()
        if self._io_dialog_active:
            return
        self._io_dialog_active = True
        self.run_worker(
            self._visual_identity_replace_dialog(
                message.asset, persona_mode=self.state.active_mode == "personas"
            ),
            group="personas-io",
            exit_on_error=False,
        )

    async def _visual_identity_replace_dialog(
        self, asset: VisualIdentityAssetMetadata, *, persona_mode: bool = False
    ) -> None:
        from ...Widgets.enhanced_file_picker import EnhancedFileOpen, Filters

        try:
            path = await self.app.push_screen_wait(
                EnhancedFileOpen(
                    title=f"Replace {asset.display_label} reaction",
                    filters=Filters(
                        (
                            "Image Files",
                            lambda value: (
                                value.suffix.lower() in PERSONAS_AVATAR_IMAGE_SUFFIXES
                            ),
                        ),
                    ),
                    context="visual_identity_replacement",
                )
            )
            if not path:
                return
            data = await asyncio.to_thread(self._read_avatar_image_bytes, str(path))
            if persona_mode:
                await self._stage_persona_shared_visual_identity_replacement(
                    asset, data
                )
            else:
                await self._stage_visual_identity_replacement(
                    asset, data, source="upload"
                )
        except (OSError, ValueError) as exc:
            logger.warning(
                "Reaction replacement failed (category=image_read_failed, error_type={}).",
                type(exc).__name__,
            )
            self._notify("Reaction replacement failed. Choose another image.", "error")
        finally:
            self._io_dialog_active = False

    async def _render_character_expression_slot(
        self, character_id: int, state: str
    ) -> None:
        """Decode and mount one expression slot's thumbnail off-thread.

        Mirrors ``_render_character_editor_avatar``'s token-capture /
        off-thread decode / post-await token re-check, scoped to a single
        (character, state) pair read from ``character_expression_images``
        (Task 1's DB seam) rather than the staged avatar bytes on the
        character record. Reading the DB is itself an extra off-thread await
        beyond the avatar path, so the token is re-checked after that read
        too, not just after the image decode.

        Args:
            character_id: The character's row id.
            state: One of ``EXPRESSION_IMAGE_STATES``.
        """
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        try:
            editor = self.query_one(PersonasCharacterEditorWidget)
        except QueryError:
            return
        db = getattr(self.app_instance, "chachanotes_db", None)
        if db is None:
            editor.set_expression_thumbnail(state, None)
            return
        token = self._character_editor_generation
        try:
            data = await asyncio.to_thread(
                run_finite_local_worker,
                db.get_character_expression_image, character_id, state
            )
        except Exception:
            logger.opt(exception=True).debug(
                f"Could not read the {state} expression image for character "
                f"{character_id}."
            )
            data = None
        if token != self._character_editor_generation or not self.is_mounted:
            return  # a different editor session started while reading
        if not data:
            editor.set_expression_thumbnail(state, None)
            return
        from ...Chat.console_image_view import (
            ConsoleImageRenderCache,
            resolve_default_mode,
        )

        if getattr(self, "_avatar_render_cache", None) is None:
            self._avatar_render_cache = ConsoleImageRenderCache()
        cache = self._avatar_render_cache
        app_config = getattr(self.app_instance, "app_config", {}) or {}
        mode = resolve_default_mode(app_config)
        # Per-session, per-state cache key: same rationale as the avatar's
        # own cache_key (avoid one session's decode racing another's, or one
        # state's racing another's, under the same cache slot).
        cache_key = f"char-editor-expr-{state}-{token}"
        try:
            ok = await asyncio.to_thread(cache.prepare, cache_key, bytes(data))
        except Exception:
            logger.opt(exception=True).debug(f"{state} expression image decode failed.")
            ok = False
        if token != self._character_editor_generation or not self.is_mounted:
            return  # a different editor session started while decoding
        renderable = None
        if ok:
            if mode == "graphics":
                try:
                    from textual_image.widget import Image as _GraphicsImage

                    pil = cache.get_pil(cache_key)
                    if pil is not None:
                        renderable = _GraphicsImage(pil)
                        # Fixed cell size - same rationale as the avatar's own
                        # render (see _render_character_editor_avatar): both
                        # dims must stay explicit ints to avoid a transient
                        # 0-width/height resize() crash.
                        w_cells, h_cells = self._fit_avatar_cell_size(
                            pil.width, pil.height
                        )
                        # ds-runtime: size the avatar to its fitted image cell dimensions.
                        renderable.set_styles(width=w_cells)
                        # ds-runtime: size the avatar to its fitted image cell dimensions.
                        renderable.set_styles(height=h_cells)
                except Exception:
                    renderable = self._build_avatar_pixels(cache, cache_key)
            else:
                renderable = self._build_avatar_pixels(cache, cache_key)
        editor.set_expression_thumbnail(state, renderable)

    @on(CharacterImageRemoveRequested)
    def _handle_character_image_remove(
        self, message: CharacterImageRemoveRequested
    ) -> None:
        message.stop()
        if not self._local_character_actions_allowed():
            return
        try:
            editor = self.query_one(PersonasCharacterEditorWidget)
        except QueryError:
            return
        editor._character_data["image"] = None
        editor._character_data.pop("avatar", None)
        self._note_actor_pack_portrait_change()
        editor._mark_dirty()
        # A discrete user action (Remove button) - validate immediately, no
        # debounce, so an avatar-oversize error clears at once on removal.
        editor._user_touched = True
        editor._run_validation()
        # Bump the generation BEFORE dispatching this render (rather than relying on the render
        # below to be the last word): an earlier in-flight render from before Remove was clicked
        # shares this session's token and would otherwise complete afterwards and re-mount the
        # just-removed image, visually undoing Remove. Bumping first makes that stale render's
        # token mismatch (dropped), while this dispatch below captures the NEW token and
        # correctly clears the thumbnail (image is now None).
        self._character_editor_generation += 1
        self.run_worker(
            self._render_character_editor_avatar(),
            group="personas-avatar-render",
            exit_on_error=False,
        )

    # ===== Expression authoring slots (Roleplay P3d-1 Task 4) =====
    #
    # Independent of the character card's own optimistic-lock version: these
    # write straight to character_expression_images (Task 1's DB seam), never
    # to character_cards - no card save, no version bump.

    async def _apply_expression_set(
        self, character_id: int, images: dict
    ) -> "ExpressionSetApplyResult":
        """Apply a resolved expression set: idle staged in the editor (persists on
        card save), the three reactive states written immediately. Bumps the render
        token ONCE, then re-renders the affected slots + the avatar thumbnail.

        Does NOT call ``_apply_expression_upload`` per state - that bumps the
        generation token each time and would drop the prior slot's in-flight
        render (the P3d-1 render-race). Every write here shares a single fresh
        token before the (single) re-render pass.
        """
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        from ...Character_Chat.expression_set_io import (
            apply_expression_images_to_db,
            ExpressionSetApplyResult,
        )

        if not self._local_character_actions_allowed():
            return ExpressionSetApplyResult(applied=[], skipped=[])
        applied: list[str] = []
        skipped: list = []
        db = getattr(self.app_instance, "chachanotes_db", None)
        # idle -> stage in the editor (like a manual avatar upload)
        idle = images.get("idle")
        try:
            editor = self.query_one(PersonasCharacterEditorWidget)
        except QueryError:
            editor = None
        if idle and editor is not None:
            # Guard the stage so the orchestrator NEVER raises into its caller
            # (the import worker runs with exit_on_error=True, and P3d-3's .vpack
            # extractor will reuse this too). Callers are expected to pass
            # PIL-validated bytes; a bad idle degrades to a skip, not a crash.
            try:
                editor.set_avatar_image(idle)
                self._note_actor_pack_portrait_change()
                applied.append("idle")
            except Exception as exc:
                skipped.append(("idle", f"could not stage avatar: {exc}"))
        # three -> DB (immediate), off-thread
        if db is not None:
            db_applied, db_skipped = await asyncio.to_thread(
                run_finite_local_worker,
                apply_expression_images_to_db, db, character_id, images
            )
            applied.extend(db_applied)
            skipped.extend(db_skipped)
        # single generation bump, then ONE re-render of the avatar + all 3 slots
        self._character_editor_generation += 1
        await self._render_all_character_editor_thumbnails(character_id)
        return ExpressionSetApplyResult(applied=applied, skipped=skipped)

    async def _apply_expression_upload(
        self, character_id: int, state: str, image: bytes, mime: str | None = None
    ) -> bool:
        """Write an uploaded expression-state image and re-render its slot.

        Returns:
            ``True`` when the DB write actually persisted, ``False`` on a
            missing-database or write failure (already notified here).
            Task-563 AC4: a caller that aggregates multiple slots (the
            Generate-all sweep) must count only genuinely persisted slots
            rather than treating "this call didn't raise" as success -
            without this return value, a swallowed DB-write failure here
            was invisible to the caller and the sweep's summary silently
            overstated its count even though the user already saw this
            method's own error notify.
        """
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        if not self._local_character_actions_allowed():
            return False
        db = getattr(self.app_instance, "chachanotes_db", None)
        if db is None:
            self._notify("Database is not available.", "error")
            return False
        try:
            await asyncio.to_thread(
                run_finite_local_worker,
                db.set_character_expression_image, character_id, state, image, mime
            )
        except Exception as exc:
            logger.opt(exception=True).error(
                f"Could not save the {state} expression image for character "
                f"{character_id}: {exc}"
            )
            self._notify(f"Expression upload failed: {exc}", "error")
            return False
        self._character_editor_generation += 1
        self._notify(f"{state.capitalize()} expression image saved.", "information")
        await self._render_character_expression_slot(character_id, state)
        return True

    async def _clear_expression_slot(self, character_id: int, state: str) -> None:
        """Soft-delete an expression-state image and clear its slot's thumbnail."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        if not self._local_character_actions_allowed():
            return
        db = getattr(self.app_instance, "chachanotes_db", None)
        if db is None:
            self._notify("Database is not available.", "error")
            return
        try:
            await asyncio.to_thread(
                run_finite_local_worker,
                db.delete_character_expression_image, character_id, state
            )
        except Exception as exc:
            logger.opt(exception=True).error(
                f"Could not clear the {state} expression image for character "
                f"{character_id}: {exc}"
            )
            self._notify(f"Could not clear the {state} expression image.", "error")
            return
        self._character_editor_generation += 1
        try:
            editor = self.query_one(PersonasCharacterEditorWidget)
        except QueryError:
            return
        editor.set_expression_thumbnail(state, None)

    @on(CharacterExpressionUploadRequested)
    def _handle_character_expression_upload_requested(
        self, message: CharacterExpressionUploadRequested
    ) -> None:
        message.stop()
        if not self._local_character_actions_allowed():
            return
        if not self._character_editor_is_active():
            self._notify(
                "Open a character editor before uploading an expression image.",
                "warning",
            )
            return
        editor = self.query_one(PersonasCharacterEditorWidget)
        character_id = editor.expression_character_id()
        if character_id is None:
            self._notify("Save the character to add expressions.", "warning")
            return
        if self._io_dialog_active:
            logger.debug(
                "Import/export dialog already active; ignoring expression "
                "upload request."
            )
            return
        self._io_dialog_active = True
        self.run_worker(
            self._expression_upload_dialog_worker(character_id, message.state),
            group="personas-io",
        )

    def _image_generation_backend_warning(self) -> str | None:
        """Return a warning string if no usable image-gen backend is
        configured, else ``None``.

        Image-gen P3 Task 4: factored out of the single-slot generate
        handler so the avatar and Generate-all handlers share the exact
        same check + copy (matches the Console's own ``/generate-image``
        refusal text) instead of three near-duplicate blocks.
        """
        cfg = get_image_generation_config()
        backend = cfg.default_backend
        if not backend:
            return (
                "No image generation backend configured. Set "
                "[image_generation].default_backend."
            )
        catalog = list_image_models_for_catalog()
        entry = next((item for item in catalog if item.get("name") == backend), None)
        if entry is None or not entry.get("is_configured"):
            return (
                f"Image backend '{backend}' is not enabled/configured. "
                "Check [image_generation] settings."
            )
        return None

    @on(CharacterExpressionGenerateRequested)
    def _handle_character_expression_generate_requested(
        self, message: CharacterExpressionGenerateRequested
    ) -> None:
        """Dispatch an AI-generation worker for one expression-state slot.

        Image-gen P3 Task 3: mirrors ``_handle_character_expression_upload_
        requested``'s gate sequence (editor active -> saved character ->
        not-already-busy) with two extra gates specific to generation: the
        live description must be non-empty (there's nothing to prompt from
        otherwise), and the configured backend must actually be usable
        (same check + copy as the Console's ``/generate-image`` command).
        """
        message.stop()
        if not self._local_character_actions_allowed():
            return
        if not self._character_editor_is_active():
            self._notify(
                "Open a character editor before generating an expression image.",
                "warning",
            )
            return
        editor = self.query_one(PersonasCharacterEditorWidget)
        character_id = editor.expression_character_id()
        if character_id is None:
            self._notify("Save the character to add expressions.", "warning")
            return
        if not editor._area("description").text.strip():
            self._notify("Add a description first.", "warning")
            return
        backend_warning = self._image_generation_backend_warning()
        if backend_warning:
            self._notify(backend_warning, "warning")
            return
        key = (character_id, message.state)
        if key in self._expression_generate_inflight:
            self._notify(
                f"Already generating the {message.state} expression image.",
                "warning",
            )
            return
        # task-563 AC5: the "all" key is held for the sweep's ENTIRE
        # duration (added at dispatch, discarded in the sweep worker's own
        # finally after the loop) - unlike a per-slot key, which is freed
        # the instant THAT slot's own generation finishes while the sweep
        # keeps going. Without this check, a click here for a state the
        # sweep just finished (or hasn't reached yet) would race an
        # independent, redundant regeneration against the still-running
        # sweep instead of being refused outright.
        if (character_id, "all") in self._expression_generate_inflight:
            self._notify(
                "Generate all is already running for this character.", "warning"
            )
            return
        self._expression_generate_inflight.add(key)
        # task-563 AC2: the in-slot busy affordance (spec §1) - set here,
        # at the same moment the in-flight key is claimed; cleared from
        # _generate_one_slot's own finally (success AND failure alike).
        editor.set_expression_generating(message.state, True)
        self.run_worker(
            self._generate_expression_image_worker(character_id, message.state),
            group="personas-io",
            exit_on_error=False,
        )

    @on(CharacterAvatarGenerateRequested)
    def _handle_character_avatar_generate_requested(
        self, message: CharacterAvatarGenerateRequested
    ) -> None:
        """Dispatch an AI-generation worker for the avatar image.

        Image-gen P3 Task 4: mirrors ``_handle_character_expression_generate_
        requested``'s gate sequence, but WITHOUT the saved-character gate -
        a generated avatar stages into the editor exactly like a manually
        uploaded one (``PersonasCharacterEditorWidget.set_avatar_image``),
        persisting only once the character is Saved, so an unsaved
        (id-less) session is allowed to generate one. The in-flight key
        therefore carries ``character_id`` (``None`` when unsaved) rather
        than requiring it non-``None``.
        """
        message.stop()
        if not self._local_character_actions_allowed():
            return
        if not self._character_editor_is_active():
            self._notify(
                "Open a character editor before generating an avatar image.",
                "warning",
            )
            return
        editor = self.query_one(PersonasCharacterEditorWidget)
        if not editor._area("description").text.strip():
            self._notify("Add a description first.", "warning")
            return
        backend_warning = self._image_generation_backend_warning()
        if backend_warning:
            self._notify(backend_warning, "warning")
            return
        character_id = editor.expression_character_id()
        key = (character_id, "avatar")
        if key in self._expression_generate_inflight:
            self._notify("Already generating the avatar image.", "warning")
            return
        # task-563 AC5: same narrow-race guard as the expression-slot
        # handler above - the avatar is itself one of the sweep's four
        # states, so it must also be refused while a sweep is running.
        if (character_id, "all") in self._expression_generate_inflight:
            self._notify(
                "Generate all is already running for this character.", "warning"
            )
            return
        self._expression_generate_inflight.add(key)
        editor.set_avatar_generating(True)  # task-563 AC2
        self.run_worker(
            self._generate_expression_image_worker(character_id, "avatar"),
            group="personas-io",
            exit_on_error=False,
        )

    @on(CharacterExpressionGenerateAllRequested)
    def _handle_character_expression_generate_all_requested(
        self, message: CharacterExpressionGenerateAllRequested
    ) -> None:
        """Dispatch a single worker that generates avatar + all 3 expression
        states sequentially.

        Image-gen P3 Task 4: gates once, up front, exactly like the
        single-slot handler (a saved character IS required here - unlike
        the avatar-only handler, the sweep also covers the three DB-backed
        expression states, which always require an id). The ``"all"``
        pseudo-state claims its own in-flight key so a second Generate-all
        click is refused independent of any individual slot's own key.
        """
        message.stop()
        if not self._local_character_actions_allowed():
            return
        if not self._character_editor_is_active():
            self._notify(
                "Open a character editor before generating expression images.",
                "warning",
            )
            return
        editor = self.query_one(PersonasCharacterEditorWidget)
        character_id = editor.expression_character_id()
        if character_id is None:
            self._notify("Save the character to add expressions.", "warning")
            return
        if not editor._area("description").text.strip():
            self._notify("Add a description first.", "warning")
            return
        backend_warning = self._image_generation_backend_warning()
        if backend_warning:
            self._notify(backend_warning, "warning")
            return
        all_key = (character_id, "all")
        if all_key in self._expression_generate_inflight:
            self._notify("Already generating all expression images.", "warning")
            return
        self._expression_generate_inflight.add(all_key)
        self.run_worker(
            self._generate_all_expression_images_worker(character_id),
            group="personas-io",
            exit_on_error=False,
        )

    @on(CharacterExpressionStylePickRequested)
    def _handle_expression_style_pick_requested(
        self, message: CharacterExpressionStylePickRequested
    ) -> None:
        """Open the style picker to set the AI-generation style template.

        Image-gen P3 Task 4: same io-dialog convention as
        ``_handle_character_expression_upload_requested``
        (``_io_dialog_active`` refuse-reentry, since this too pushes a
        modal via ``push_screen_wait``), but distinct from the whole
        upload/generate/import/export family - it never touches the DB or
        an in-flight generation key, only the picked-style state consulted
        by the next generation.
        """
        message.stop()
        if not self._local_character_actions_allowed():
            return
        if not self._character_editor_is_active():
            return
        if self._io_dialog_active:
            logger.debug(
                "Import/export dialog already active; ignoring style pick request."
            )
            return
        self._io_dialog_active = True
        self.run_worker(
            self._expression_style_pick_dialog_worker(),
            group="personas-io",
            exit_on_error=False,
        )

    @on(CharacterExpressionClearRequested)
    def _handle_character_expression_clear_requested(
        self, message: CharacterExpressionClearRequested
    ) -> None:
        message.stop()
        if not self._local_character_actions_allowed():
            return
        if not self._character_editor_is_active():
            return
        editor = self.query_one(PersonasCharacterEditorWidget)
        character_id = editor.expression_character_id()
        if character_id is None:
            return
        self.run_worker(
            self._clear_expression_slot(character_id, message.state),
            group="personas-avatar-render",
            exit_on_error=False,
        )

    async def _expression_upload_dialog_worker(
        self, character_id: int, state: str
    ) -> None:
        from ...Widgets.enhanced_file_picker import EnhancedFileOpen, Filters

        try:
            if not self._local_character_actions_allowed():
                return
            picker = EnhancedFileOpen(
                title=f"Upload {state.capitalize()} Expression Image",
                filters=Filters(
                    (
                        "Image Files",
                        lambda p: p.suffix.lower() in PERSONAS_AVATAR_IMAGE_SUFFIXES,
                    ),
                    ("PNG Files", lambda p: p.suffix.lower() == ".png"),
                    ("JPEG Files", lambda p: p.suffix.lower() in (".jpg", ".jpeg")),
                    ("WEBP Files", lambda p: p.suffix.lower() == ".webp"),
                    ("GIF Files", lambda p: p.suffix.lower() == ".gif"),
                ),
                context="character_expression_upload",
            )
            try:
                file_path = await self.app.push_screen_wait(picker)
            except Exception:
                logger.opt(exception=True).warning(
                    "Could not show the expression image upload file dialog."
                )
                return
            if file_path:
                if not self._local_character_actions_allowed():
                    return
                await self._stage_character_expression_from_path(
                    character_id, state, str(file_path)
                )
        finally:
            self._io_dialog_active = False

    async def _stage_character_expression_from_path(
        self, character_id: int, state: str, path: str
    ) -> None:
        if not self._local_character_actions_allowed():
            return
        session_token = self._character_editor_session_token()
        if session_token is None:
            self._notify(
                "Open a character editor before uploading an expression image.",
                "warning",
            )
            return
        try:
            # Reuses the avatar's own read (suffix allowlist + size cap +
            # non-empty check) - the same constraints apply to expression
            # images.
            image_data = await asyncio.to_thread(self._read_avatar_image_bytes, path)
        except ValueError as exc:
            self._notify(str(exc), "error")
            return
        except OSError as exc:
            logger.opt(exception=True).error(
                f"Error reading expression image from {path}: {exc}"
            )
            self._notify(f"Expression upload failed: {exc}", "error")
            return
        if self._character_editor_session_token() != session_token:
            logger.debug(
                "Expression upload result ignored because the character "
                f"editor session changed. path={path!r}, state={state!r}, "
                f"original_session={session_token!r}, "
                f"current_session={self._character_editor_session_token()!r}"
            )
            return
        if not self._local_character_actions_allowed():
            return
        import mimetypes

        mime = mimetypes.guess_type(path)[0]
        await self._apply_expression_upload(character_id, state, image_data, mime)

    async def _generate_one_slot(
        self,
        character_id: int | None,
        state: str,
        style_template: GenerationTemplate | None,
    ) -> bool:
        """Generate one avatar/expression-state image and stage/write it.

        Image-gen P3 Task 4: the shared core both
        ``_generate_expression_image_worker`` (single-slot, including the
        avatar) and ``_generate_all_expression_images_worker`` (the
        sequential Generate-all sweep) call per state - the original Task 3
        worker's body, factored out so both share one implementation.

        Reads live (unsaved) form values straight from the editor's
        widgets - never ``_character_data`` - since the user may be
        generating from text they haven't saved yet. The blocking adapter
        call runs off-thread via ``asyncio.to_thread``; the session token
        is captured immediately before that await and re-checked
        immediately after, mirroring ``_stage_character_expression_from_
        path``'s stale-write guard so a Cancel/new-session/save-in-place
        that happens mid-generation drops the result instead of writing it
        into the wrong (or no-longer-open) character.

        The ``"avatar"`` state stages the result into the editor (persists on the next Save)
        exactly like a manual avatar upload - rejecting an oversized result the same way
        ``_read_avatar_image_bytes`` rejects an oversized upload - then kicks the same
        off-thread thumbnail render an upload does. The three DB-backed expression states write
        straight through ``_apply_expression_upload`` (the same seam a manual upload uses).

        Never raises: every failure path (prompt composition, request
        validation, adapter call, oversized avatar, DB write) notifies once
        and returns ``False`` instead of propagating into the worker's
        default panic-on-exception behavior - so a Generate-all sweep can
        keep going through the remaining slots after one fails.

        Args:
            character_id: The character's row id, or ``None`` for the
                avatar state on an unsaved (id-less) session.
            state: ``"avatar"`` or one of ``EXPRESSION_IMAGE_STATES``.
            style_template: The style template to compose the prompt with,
                or ``None`` for a plain (unstyled) composition.

        Returns:
            ``True`` if the image was generated and applied/staged,
            ``False`` on any failure.
        """
        key = (character_id, state)
        try:
            if not self._local_character_actions_allowed():
                return False
            editor = self.query_one(PersonasCharacterEditorWidget)
            name = editor._input("name").value
            description = editor._area("description").text
            personality = editor._area("personality").text
            prompt, negative_prompt, params = compose_expression_prompt(
                name=name,
                description=description,
                personality=personality,
                state=state,
                style_template=style_template,
            )
            cfg = get_image_generation_config()
            request = build_request(
                backend=cfg.default_backend,
                prompt=prompt,
                negative_prompt=negative_prompt or None,
                seed=-1,
                image_format="png",
                width=params.get("width"),
                height=params.get("height"),
                steps=params.get("steps"),
                cfg_scale=params.get("cfg_scale"),
            )
            session_token = self._character_editor_session_token()
            if session_token is None:
                logger.debug(
                    "Image generation skipped because no character editor "
                    f"session is open. character_id={character_id!r}, "
                    f"state={state!r}"
                )
                return False
            result = await asyncio.to_thread(run_generation, request)
            if self._character_editor_session_token() != session_token:
                logger.debug(
                    "Image generation result ignored because the character "
                    f"editor session changed. character_id={character_id!r}, "
                    f"state={state!r}, original_session={session_token!r}, "
                    f"current_session={self._character_editor_session_token()!r}"
                )
                return False
            if not self._local_character_actions_allowed():
                return False
            if state == "avatar":
                if len(result.content) > PERSONAS_AVATAR_MAX_BYTES:
                    self._notify(
                        "Generated avatar image must be "
                        f"{PERSONAS_AVATAR_MAX_SIZE_COPY} or smaller.",
                        "error",
                    )
                    return False
                editor.set_avatar_image(result.content)
                self._note_actor_pack_portrait_change()
                self.run_worker(
                    self._render_character_editor_avatar(),
                    group="personas-avatar-render",
                    exit_on_error=False,
                )
                self._notify("Avatar image generated — Save to keep it.", "information")
                return True
            # Propagate the write's real outcome (task-563 AC4) - a DB-write
            # failure here already notified via _apply_expression_upload's
            # own error path and must not be double-counted as a success by
            # an aggregating caller (the Generate-all sweep's k/N summary).
            return await self._apply_expression_upload(
                character_id, state, result.content, result.content_type
            )
        except Exception as exc:
            logger.opt(exception=True).error(
                f"Image generation failed for character {character_id!r} "
                f"state={state!r}: {exc}"
            )
            self._notify(f"Image generation failed for {state}: {exc}", "error")
            return False
        finally:
            self._expression_generate_inflight.discard(key)
            # task-563 AC2: clear the busy affordance on BOTH the success
            # and failure paths above (this finally runs either way).
            self._clear_slot_generating_indicator(character_id, state)

    def _set_slot_generating(
        self, editor: "PersonasCharacterEditorWidget", state: str, busy: bool
    ) -> None:
        """Route to the avatar or per-state expression busy-indicator
        setter (task-563 AC2) - ``"avatar"`` is one of
        ``EXPRESSION_PROMPT_STATES`` but has its own Static
        (``avatar-status``), not a per-state ``-hint``.
        """
        if state == "avatar":
            editor.set_avatar_generating(busy)
        else:
            editor.set_expression_generating(state, busy)

    def _clear_slot_generating_indicator(
        self, character_id: int | None, state: str
    ) -> None:
        """Clear the in-slot "Generating…" affordance set at dispatch
        (task-563 AC2), but only into the still-open editor session for the
        SAME character.

        Mirrors ``_generate_all_expression_images_worker``'s own per-
        iteration identity re-check (character id, not the session token -
        the token's generation counter is bumped by ``_apply_expression_
        upload`` on every successful write, which would make a token
        captured before this call already look stale for this call's own
        success). Without this guard, a character switch mid-generation
        (the same race ``_generate_all_expression_images_worker`` already
        defends the DB writes against) could paint this slot's stale busy
        state onto whatever a DIFFERENT character now has loaded in the
        same-named slot; the switch's own ``_sync_expression_slots_enabled``/
        ``_set_avatar_status_from_record`` call already reset the widget for
        real, and a currently-generating slot on that OTHER character must
        not be clobbered either.
        """
        if not self._character_editor_is_active():
            return
        try:
            editor = self.query_one(PersonasCharacterEditorWidget)
        except QueryError:
            return
        if editor.expression_character_id() != character_id:
            return
        self._set_slot_generating(editor, state, False)

    async def _generate_expression_image_worker(
        self, character_id: int | None, state: str
    ) -> None:
        """Single-slot generate worker: a thin wrapper over
        ``_generate_one_slot`` using the currently-picked style template
        (Image-gen P3 Task 4's refactor of the original Task 3 worker
        body - this method's behavior is unchanged, only its
        implementation moved).
        """
        if not self._local_character_actions_allowed():
            self._expression_generate_inflight.discard((character_id, state))
            return
        await self._generate_one_slot(
            character_id, state, getattr(self, "_expression_generate_style", None)
        )

    async def _generate_all_expression_images_worker(self, character_id: int) -> None:
        """Generate avatar + all 3 expression-state images sequentially.

        Image-gen P3 Task 4: reuses ``_generate_one_slot`` per state, so
        each slot gets the exact same per-slot in-flight guard,
        session-token guard, and error isolation as a single-slot
        generate - one state's failure does not abort the sweep. A slot
        already claimed by an independent single-slot generate click
        (started just before this sweep) is skipped rather than raced.
        Reports a single "k/N generated" summary at the end (N =
        len(EXPRESSION_PROMPT_STATES)) - counting only
        the slots that actually completed before any session-identity
        mismatch stopped the sweep (see below).

        Re-checks session identity at the TOP of every iteration (not just
        once up front) and stops the sweep the moment it no longer matches
        the character this sweep was launched for - the user may cancel the
        editor and open a different character in the same widget between
        slots, and each slot's own generation can take long enough for that
        to happen mid-sweep. This deliberately does NOT reuse
        ``_character_editor_session_token()`` for that check: the token's
        generation counter is bumped by ``_apply_expression_upload`` on every successful write
        (Task 1's staleness signal for OTHER seams), so a token captured before the loop would
        already mismatch after this sweep's own first successful slot. Comparing the
        freshly-resolved editor's loaded character id is immune to that self-inflicted bump.

        Task-563 AC3: before the loop, checks whether the sweep would
        overwrite anything already present (a staged avatar or any of the
        3 DB-backed expression states) and, only then, confirms via
        ``_confirm_generate_all_overwrite`` - the sweep's blast radius (up
        to 4 slots) exceeds the per-slot regenerate-by-click contract, so a
        single click here should not silently clobber existing images. A
        decline aborts with no writes and no "k/N generated" summary
        (which would misleadingly read as an attempt that under-performed
        rather than a request the user actively withdrew).
        """
        if not self._local_character_actions_allowed():
            self._expression_generate_inflight.discard((character_id, "all"))
            return
        style_template = getattr(self, "_expression_generate_style", None)
        succeeded = 0
        cancelled = False
        try:
            try:
                editor = self.query_one(PersonasCharacterEditorWidget)
            except QueryError:
                return
            if await self._generate_all_would_overwrite(character_id, editor):
                if not await self._confirm_generate_all_overwrite():
                    cancelled = True
                    return
            for state in EXPRESSION_PROMPT_STATES:
                if not self._character_editor_is_active():
                    break
                try:
                    editor = self.query_one(PersonasCharacterEditorWidget)
                except QueryError:
                    break
                if editor.expression_character_id() != character_id:
                    break
                slot_key = (character_id, state)
                if slot_key in self._expression_generate_inflight:
                    continue
                self._expression_generate_inflight.add(slot_key)
                self._set_slot_generating(editor, state, True)  # task-563 AC2
                if await self._generate_one_slot(character_id, state, style_template):
                    succeeded += 1
        finally:
            self._expression_generate_inflight.discard((character_id, "all"))
        if not cancelled:
            self._notify(
                f"{succeeded}/{len(EXPRESSION_PROMPT_STATES)} generated.",
                "information",
            )

    async def _generate_all_would_overwrite(
        self, character_id: int, editor: "PersonasCharacterEditorWidget"
    ) -> bool:
        """True when a Generate-all sweep would overwrite an existing
        avatar or expression image (task-563 AC3).

        Checks the editor's staged/persisted avatar first (cheap, no DB
        round trip), then each of the 3 DB-backed expression states
        (mirrors ``_render_character_expression_slot``'s own read) -
        stopping at the first hit.
        """
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        if not self._local_character_actions_allowed():
            return True
        if editor.has_avatar_image():
            return True
        db = getattr(self.app_instance, "chachanotes_db", None)
        if db is None:
            return False
        for state in EXPRESSION_IMAGE_STATES:
            try:
                data = await asyncio.to_thread(
                    run_finite_local_worker,
                    db.get_character_expression_image, character_id, state
                )
            except Exception:
                # Fail CLOSED: unknown overwrite status must force the
                # confirmation, never silently skip a consent gate.
                logger.opt(exception=True).debug(
                    f"Could not check the existing {state} expression image "
                    f"for character {character_id}; forcing the Generate-all "
                    "overwrite confirmation."
                )
                return True
            if data:
                return True
        return False

    async def _confirm_generate_all_overwrite(self) -> bool:
        """True when the user confirmed overwriting existing images
        (task-563 AC3; requires a worker context, same as ``_confirm_
        delete``/``_confirm_dictionary_revert``)."""
        dialog = ConfirmationDialog(
            title="Generate all",
            message=(
                "This will overwrite the existing avatar and/or expression "
                "images. Continue?"
            ),
            confirm_label="Generate all",
            cancel_label="Cancel",
        )
        try:
            return bool(await self.app.push_screen_wait(dialog))
        except Exception:
            logger.opt(exception=True).warning(
                "Could not show the Generate-all overwrite confirmation "
                "dialog; skipping the sweep."
            )
            self._notify(
                "Could not show the overwrite confirmation; Generate-all cancelled.",
                "warning",
            )
            return False

    async def _expression_style_pick_dialog_worker(self) -> None:
        """Show the style picker; keep the previous style on Cancel.

        The modal only dismisses itself, so the caller restores focus.
        The finally block clears dialog ownership and restores the style
        button even after permission refusal or picker failure. The
        dispatching worker uses exit_on_error=False so an unexpected failure
        ends this dialog worker without terminating the app.
        """
        try:
            if not self._local_character_actions_allowed():
                return
            try:
                from ...Widgets.Console.console_style_picker_modal import ConsoleStylePickerModal
                choice = await self.app.push_screen_wait(ConsoleStylePickerModal())
            except Exception:
                logger.opt(exception=True).warning(
                    "Could not show the image-generation style picker."
                )
                return
            if choice is not None:
                from ...Media_Creation.generation_templates import get_template

                style_id = str(choice.get("id") or "")
                self._expression_generate_style = get_template(style_id)
                self._update_expression_style_readout()
        finally:
            self._io_dialog_active = False
            try:
                self.query_one("#personas-char-editor-style-pick", Button).focus()
            except QueryError:
                pass

    def _update_expression_style_readout(self) -> None:
        """Sync the editor's "Style: {name}" / "Style: Custom" readout to
        ``self._expression_generate_style``."""
        try:
            editor = self.query_one(PersonasCharacterEditorWidget)
        except QueryError:
            return
        template = self._expression_generate_style
        text = f"Style: {template.name}" if template is not None else "Style: Custom"
        editor.set_style_readout(text)

    def _reset_expression_generate_style(self) -> None:
        """Clear the picked style template at a genuine editor-session
        boundary (fix round 1).

        The picked style is scoped to "this editor session, not persisted"
        (Task 4's spec) - without this, a style picked while editing
        character A silently bleeds into character B once opened in the
        same screen session, since ``_expression_generate_style`` is
        otherwise screen-lifetime state.

        Called only from the 3 sites where ``_character_editor_generation``
        bumps to mark a genuinely NEW/ended character-editor session
        (``_begin_create_character``, ``_handle_edit_requested``,
        ``_finish_cancel_edit``) - NOT from the other bump sites in this
        file (avatar Remove, expression-set apply, expression upload/clear,
        save-in-place), which bump the same counter merely to invalidate a
        stale in-flight render within the SAME session and must leave a
        picked style untouched.
        """
        self._expression_generate_style = None
        self._update_expression_style_readout()

    # ===== Expression SET import/export (Roleplay P3d-2 Task 4) =====
    #
    # Distinct from the per-slot upload/clear above: these move the whole
    # idle/thinking/speaking/error set at once, as a .zip built by
    # expression_set_io (Tasks 1-2) and applied via _apply_expression_set
    # (Task 3). Same dialog-worker / dialog-free-path-method split as the
    # rest of the screen's import/export flows.

    @on(CharacterExpressionSetImportRequested)
    def _handle_expression_set_import_requested(self, message) -> None:
        message.stop()
        if not self._local_character_actions_allowed():
            return
        if not self._character_editor_is_active():
            self._notify(
                "Open a character editor before importing an expression set.",
                "warning",
            )
            return
        editor = self.query_one(PersonasCharacterEditorWidget)
        character_id = editor.expression_character_id()
        if character_id is None:
            self._notify("Save the character to import an expression set.", "warning")
            return
        if self._io_dialog_active:
            logger.debug(
                "Import/export dialog already active; ignoring expression "
                "set import request."
            )
            return
        self._io_dialog_active = True
        self.run_worker(
            self._expression_set_import_dialog_worker(character_id),
            group="personas-io",
        )

    async def _expression_set_import_dialog_worker(self, character_id: int) -> None:
        from ...Widgets.enhanced_file_picker import EnhancedFileOpen, Filters

        try:
            if not self._local_character_actions_allowed():
                return
            picker = EnhancedFileOpen(
                title="Import Expression Set (.zip)",
                filters=Filters(
                    (
                        "Archives",
                        lambda p: p.suffix.lower() == ".zip",
                    ),
                ),
                context="character_expression_set_import",
            )
            try:
                file_path = await self.app.push_screen_wait(picker)
            except Exception:
                logger.opt(exception=True).warning(
                    "Could not show the expression-set import dialog."
                )
                return
            if file_path:
                if not self._local_character_actions_allowed():
                    return
                await self._import_expression_set_from_path(
                    character_id, str(file_path)
                )
        finally:
            self._io_dialog_active = False

    async def _import_expression_set_from_path(
        self, character_id: int, path: str
    ) -> None:
        """Resolve an expression-set ``.zip`` at ``path`` and apply it.

        Dialog-free (directly testable): the path is validated at this
        screen boundary (the pure ``expression_set_io`` module never imports
        ``path_validation``), then resolution happens off-thread via
        ``asyncio.to_thread`` since it decodes/validates images, then
        delegates to ``_apply_expression_set`` (Task 3) for the actual
        idle-staged/three-immediate application.
        """
        if not self._local_character_actions_allowed():
            return
        from ...Character_Chat.expression_set_io import resolve_local_expression_set

        try:
            candidate = validate_path_simple(path, require_exists=True)
        except (ValueError, OSError) as exc:
            self._notify(f"Import failed: {exc}", "error")
            return

        res = await asyncio.to_thread(resolve_local_expression_set, [candidate])
        if not self._local_character_actions_allowed():
            return
        if not res.images:
            reason = (
                "; ".join(n for n, _ in res.skipped[:2])
                or "; ".join(res.notes[:1])
                or "no matching images"
            )
            self._notify(f"Nothing imported ({reason}).", "warning")
            return
        result = await self._apply_expression_set(character_id, res.images)
        applied = ", ".join(result.applied) or "nothing"
        note = " — save the character to keep idle" if "idle" in result.applied else ""
        self._notify(f"Imported: {applied}.{note}", "information")

    @on(CharacterExpressionSetExportRequested)
    def _handle_expression_set_export_requested(self, message) -> None:
        message.stop()
        if not self._local_character_actions_allowed():
            return
        if not self._character_editor_is_active():
            return
        editor = self.query_one(PersonasCharacterEditorWidget)
        character_id = editor.expression_character_id()
        if character_id is None:
            self._notify(
                "Save the character before exporting its expression set.", "warning"
            )
            return
        if self._io_dialog_active:
            logger.debug(
                "Import/export dialog already active; ignoring expression "
                "set export request."
            )
            return
        self._io_dialog_active = True
        # Screen state, not the editor: the editor widget has no name
        # accessor (mirrors _dictionary_export_worker's own name source).
        name = str(self.state.selected_entity_name or "character")
        self.run_worker(
            self._export_expression_set_worker(character_id, name),
            group="personas-io",
            exit_on_error=False,
        )

    async def _export_expression_set_worker(self, character_id: int, name: str) -> None:
        try:
            if not self._local_character_actions_allowed():
                return
            target = await self._export_expression_set(character_id, name)
            if target:
                self._notify(f"Expression set exported to {target}.", "information")
        except Exception as exc:
            logger.opt(exception=True).error(f"Expression-set export failed: {exc}")
            self._notify(f"Export failed: {exc}", "error")
        finally:
            self._io_dialog_active = False

    async def _export_expression_set(self, character_id: int, name: str) -> str | None:
        """Build the export .zip and write it to the exports dir (atomic).

        Dialog-free (directly testable). Collects the idle image from the
        editor's staged/loaded avatar bytes plus the three reactive states
        from the DB, then mirrors ``_dictionary_export_worker``'s exports-dir
        + atomic temp-replace pattern (bytes here, not text, since this is a
        zip archive).

        Returns:
            The written file's path, or ``None`` when there is nothing to
            export (already surfaced via ``_notify``).
        """
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        if not self._local_character_actions_allowed():
            return None
        from ...Character_Chat.expression_set_io import build_expression_set_zip

        images: dict[str, bytes] = {}
        try:
            editor = self.query_one(PersonasCharacterEditorWidget)
            idle = editor.current_avatar_bytes()
            if idle:
                images["idle"] = idle
        except QueryError:
            pass
        db = getattr(self.app_instance, "chachanotes_db", None)
        if db is not None:
            for state in EXPRESSION_IMAGE_STATES:
                data = await asyncio.to_thread(
                    run_finite_local_worker,
                    db.get_character_expression_image, character_id, state
                )
                if data:
                    images[state] = data
        if not images:
            self._notify(
                "This character has no expression images to export.", "warning"
            )
            return None
        blob = await asyncio.to_thread(build_expression_set_zip, name, images)
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "character"
        # Microsecond precision (not _dictionary_export_worker's second
        # precision): concurrent exports of the same character within one
        # second would otherwise collide on the target/temp filenames.
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        exports_dir = get_user_data_dir() / "exports"
        # task-32804.12: file I/O off the event loop, like `_lore_export_worker`.
        await asyncio.to_thread(exports_dir.mkdir, parents=True, exist_ok=True)
        target = exports_dir / f"{slug}-expressions-{stamp}.zip"
        temp = exports_dir / f".{slug}-expressions-{stamp}.zip.tmp"
        try:
            await asyncio.to_thread(temp.write_bytes, blob)
            await asyncio.to_thread(temp.replace, target)
        except OSError:
            temp.unlink(missing_ok=True)
            raise
        return str(target)

    # ===== Import / export =====
    #
    # Dialog flows run in workers (push_screen_wait requires one); the
    # path-based methods below them are dialog-free so tests can call them
    # directly. Sync DB/file work runs via asyncio.to_thread instead of a
    # threaded Textual worker because import and export need their result
    # awaited inline for the follow-up selection/notification steps.

    @on(CharacterImageUploadRequested)
    def _handle_character_image_upload_requested(
        self, message: CharacterImageUploadRequested
    ) -> None:
        message.stop()
        if not self._local_character_actions_allowed():
            return
        if not self._character_editor_is_active():
            self._notify(
                "Open a character editor before uploading an avatar.", "warning"
            )
            return
        if self._io_dialog_active:
            logger.debug(
                "Import/export dialog already active; ignoring avatar upload request."
            )
            return
        self._io_dialog_active = True
        self.run_worker(self._avatar_upload_dialog_worker(), group="personas-io")

    async def _avatar_upload_dialog_worker(self) -> None:
        from ...Widgets.enhanced_file_picker import EnhancedFileOpen, Filters

        try:
            if not self._local_character_actions_allowed():
                return
            picker = EnhancedFileOpen(
                title="Upload Character Avatar",
                filters=Filters(
                    (
                        "Image Files",
                        lambda p: p.suffix.lower() in PERSONAS_AVATAR_IMAGE_SUFFIXES,
                    ),
                    ("PNG Files", lambda p: p.suffix.lower() == ".png"),
                    ("JPEG Files", lambda p: p.suffix.lower() in (".jpg", ".jpeg")),
                    ("WEBP Files", lambda p: p.suffix.lower() == ".webp"),
                    ("GIF Files", lambda p: p.suffix.lower() == ".gif"),
                ),
                context="character_avatar_upload",
            )
            try:
                file_path = await self.app.push_screen_wait(picker)
            except Exception:
                logger.opt(exception=True).warning(
                    "Could not show the avatar upload file dialog."
                )
                return
            if file_path:
                if not self._local_character_actions_allowed():
                    return
                await self._stage_character_avatar_from_path(str(file_path))
        finally:
            self._io_dialog_active = False

    def _open_roleplay_import(self) -> None:
        """Import in any kind opens the one Import picker (frame slice B2b, spec 1.4.6).

        Unguarded (owner decision D1, 2026-10-26): a dirty draft stays open
        and the import lands beside it. On dev Import asked the unsaved guard
        before its picker, each kind opened a picker of its own, Personas had
        none, and a press during a lore or dictionary import was ignored
        without a word; B2b changes all four.
        """
        if self._import_in_progress():
            self._notify("An import is already in progress.", "information")
            return
        if self._io_dialog_active or self._new_chooser_open:
            # The New chooser holds its own slot: an import request that
            # arrives while it is open would stack the picker on it (new
            # with B2b, closed in its final fix wave).
            logger.debug("A dialog is already open; ignoring the import request.")
            return
        self._io_dialog_active = True
        self._roleplay_import_running = True
        self.run_worker(self._roleplay_import_worker(), group="personas-io")

    def _import_in_progress(self) -> bool:
        """Whether an import holds the one picker: its worker, a durable
        character import, or an Actor Pack inspection or activation."""
        return bool(
            self._roleplay_import_running
            or self._active_character_import_worker() is not None
            or self._actor_pack_import_operation is not None
        )

    async def _roleplay_import_worker(self) -> None:
        """Pick one file in the one Import picker, then route it to its kind."""
        from ...Widgets.enhanced_file_picker import EnhancedFileOpen
        from ..Persona_Modules.buddy_conversion import capture_buddy_import_guard

        durable_import_started = False
        try:
            buddy_import_guard: Callable[[], bool] | None
            try:
                # Pinned before the picker opens, as on dev's Characters picker.
                buddy_import_guard = capture_buddy_import_guard(self)
            except (ValueError, OSError, RuntimeError) as exc:
                # The profile folder cannot be read. On dev this escaped the
                # Characters picker's worker and closed the app; the one picker
                # serves every kind, so only a Buddy pick is refused (B2b).
                logger.warning(
                    "Buddy import destination unavailable (category={}).",
                    type(exc).__name__,
                )
                buddy_import_guard = None
            intent = self._import_intent_now()
            picker = EnhancedFileOpen(
                title=ROLEPLAY_IMPORT_TITLE,
                filters=_roleplay_import_filters(),
                # One remembered folder for every kind (OQ3 iv): Characters'
                # (dev kept four; lore, dictionary and Actor Pack's go unused).
                context="character_import",
            )
            try:
                file_path = await self.app.push_screen_wait(picker)
            except Exception:
                logger.opt(exception=True).warning(
                    "Could not show the import file dialog."
                )
                return
            if not file_path:
                return
            try:
                durable_import_started = await self._route_roleplay_import(
                    Path(file_path), buddy_import_guard, intent
                )
            except Exception as exc:
                logger.opt(exception=True).error(
                    "Unexpected error in the Roleplay import worker."
                )
                self._notify(f"Import failed: {exc}", "error")
        finally:
            self._roleplay_import_running = False
            if not durable_import_started:
                self._io_dialog_active = False

    async def _route_roleplay_import(
        self,
        path: Path,
        buddy_import_guard: Callable[[], bool] | None,
        intent: tuple[int, int],
    ) -> bool:
        """Sniff ``path`` and hand it to its kind's importer (spec 1.4.6).

        Args:
            path: The picked file.
            buddy_import_guard: The Buddy destination pinned when the picker
                opened, or None when it could not be captured.
            intent: ``_import_intent_now()`` when the picker opened.

        Returns:
            True when a durable character import took over the dialog slot
            (it releases the slot when it ends).
        """
        # Lazy: not on the Roleplay route's pre-import path (spec 5.10).
        from ..Persona_Modules.roleplay_import_sniff import sniff_import_file

        name = path.name
        try:
            sniffed = await asyncio.to_thread(
                sniff_import_file, path, max_bytes=PERSONAS_CHARACTER_IMPORT_MAX_BYTES
            )
        except (ValueError, OSError) as exc:
            logger.warning(
                "Import file refused before the sniff (category={}).",
                type(exc).__name__,
            )
            self._notify(f"{name} could not be imported: {exc}", "error")
            return False
        if sniffed.verdict == "too_large":
            # Dev's character path said only "verify the file and retry".
            self._notify(
                f"{name} is larger than "
                f"{PERSONAS_CHARACTER_IMPORT_MAX_BYTES // (1024 * 1024)} MB; "
                "nothing was imported.",
                "error",
            )
            return False
        if sniffed.verdict == "not_roleplay":
            reason_suffix = f" ({sniffed.reason})" if sniffed.reason else ""
            self._notify(
                f"{name} is not a Roleplay file{reason_suffix}; nothing was imported.",
                "error",
            )
            return False
        if sniffed.verdict == "ask":
            kind = await self._ask_import_kind(name, sniffed.kinds, sniffed.preselect)
            if kind is None:
                return False
        else:
            kind = sniffed.kinds[0]
        if kind == "character" and not self._local_character_actions_allowed():
            # Character cards land in the local DB; the list shows the server's.
            self._notify(
                f"{frame_state.SERVER_CHARACTERS_READ_ONLY} {name} was not imported.",
                "warning",
            )
            return False
        if kind == "character":
            return self._start_character_import(str(path), intent=intent) is not None
        if kind == "persona":
            await self._import_persona_from_path(path, intent=intent)
        elif kind == "lore":
            await self._import_world_book_from_path(str(path), intent=intent)
        elif kind == "dictionary":
            await self._import_dictionary_from_path(str(path), intent=intent)
        elif kind == "actor_pack":
            controller = getattr(
                self.app_instance, "actor_pack_import_controller", None
            )
            importer = getattr(self.app_instance, "actor_pack_import_service", None)
            if controller is None or importer is None:
                self._notify("Actor Pack import is unavailable.", "error")
                return False
            await self._import_actor_pack_from_path(path, controller, importer)
        elif kind == "buddy":
            if buddy_import_guard is None:
                self._notify("Buddy source or destination is unavailable.", "error")
                return False
            if self._local_character_actions_allowed() and not buddy_import_guard():
                if not (self._pruning or self._closing):  # TASK-47123: a leave is quiet.
                    self._notify(
                        "Destination changed. Start a fresh Buddy import.", "warning"
                    )
                return False
            await PersonasScreen._route_vpack_import(self, path, buddy_import_guard)
        return False

    async def _route_vpack_import(
        self, path: Path, buddy_import_guard: Callable[[], bool] | None
    ) -> None:
        """Disambiguate .tldw-persona-vpack between Visual Pack install and Character conversion."""
        from ...Widgets.Persona_Widgets.roleplay_choice_modal import (
            ChoiceOption,
            RoleplayChoiceModal,
        )

        local = self._local_character_actions_allowed()
        options = [
            ChoiceOption(
                "visual_pack",
                "Install as Persona / Buddy Visual Pack",
                "Open Buddy or Persona visual pack installer",
                enabled=True,
                reason=None,
            ),
            ChoiceOption(
                "character_card",
                "Convert to Character Card",
                "Create a local character card from this pack",
                enabled=local,
                reason=None if local else frame_state.SERVER_CHARACTERS_READ_ONLY,
            ),
        ]
        picked = await self.app.push_screen_wait(
            RoleplayChoiceModal(f"Import {path.name}:", options, preselect="visual_pack")
        )
        if picked == "visual_pack":
            if self._persona_visual_authoring is not None:
                await self._import_persona_visual_from_path(str(path))
            else:
                from ..Navigation.buddy_management import get_buddy_management

                get_buddy_management(self.app).request_open(initial_import_path=str(path))
            return
        if picked != "character_card":
            return
        if not self._local_character_actions_allowed():
            self._notify(
                f"{frame_state.SERVER_CHARACTERS_READ_ONLY} {path.name} was not imported.",
                "warning",
            )
            return
        if buddy_import_guard is None or not buddy_import_guard():
            if not (self._pruning or self._closing):  # TASK-47123: a leave is quiet.
                self._notify(
                    "Destination changed. Start a fresh Buddy import.", "warning"
                )
            return
        from ..Persona_Modules.buddy_conversion import review_buddy_character

        await review_buddy_character(self, archive=True, archive_path=path)

    async def _import_persona_from_path(
        self, path: Path, *, intent: tuple[int, int]
    ) -> None:
        """Import one exported Persona JSON payload via the persona scope service."""
        service = getattr(self.app_instance, "character_persona_scope_service", None)
        if service is None:
            self._notify("Persona import is unavailable.", "error")
            return
        try:
            raw_text = await asyncio.to_thread(path.read_text, encoding="utf-8")
            payload = json.loads(raw_text)
        except Exception as exc:
            self._notify(f"Could not read persona JSON: {exc}", "error")
            return
        if not isinstance(payload, dict):
            self._notify("Persona JSON must be an object.", "error")
            return
        persona_name = str(payload.get("name") or "").strip()
        if not persona_name:
            self._notify("Persona JSON is missing a name.", "error")
            return
        mode = self.persona_handler.current_mode()
        try:
            if mode == "local":
                raw_rules = payload.get("policy_rules")
                parsed_rules = None
                if isinstance(raw_rules, list) and raw_rules:
                    from ...tldw_api.character_persona_schemas import PersonaPolicyRule

                    parsed_rules = [
                        PersonaPolicyRule.model_validate(rule) for rule in raw_rules
                    ]
                request = LocalPersonaProfileCreate(
                    name=persona_name,
                    description=payload.get("description"),
                    mode=str(payload.get("mode") or "session_scoped"),
                    system_prompt=payload.get("system_prompt"),
                    is_active=bool(payload.get("is_active", True)),
                    personality_traits=str(payload.get("personality_traits") or ""),
                    policy_rules=parsed_rules,
                )
            else:
                request = PersonaProfileCreate(
                    name=persona_name,
                    mode=str(payload.get("mode") or "session_scoped"),
                    system_prompt=payload.get("system_prompt"),
                    is_active=bool(payload.get("is_active", True)),
                )
            created = await service.create_persona_profile(request, mode=mode)
        except Exception as exc:
            logger.opt(exception=True).warning("Could not import persona JSON.")
            self._notify(f"Persona import failed: {exc}", "error")
            return
        if hasattr(created, "model_dump"):
            created = created.model_dump(mode="json")
        created_dict = dict(created) if isinstance(created, Mapping) else {}
        created_id = str(created_dict.get("id") or "")
        created_name = str(created_dict.get("name") or persona_name)
        try:
            profiles = await self.persona_handler.refresh_persona_list()
            self._profiles = [dict(r) for r in (profiles or [])]
        except Exception:
            pass
        if created_id and await self._land_import("persona", created_id, created_name, intent):
            self._notify(frame_state.imported_toast(created_name), "information", timeout=8.0)
        else:
            self._notify(
                frame_state.import_landed_toast(created_name, "persona"),
                "information",
                timeout=8.0,
            )

    async def _ask_import_kind(
        self, name: str, kinds: tuple[str, ...], preferred: str | None = None
    ) -> str | None:
        """Ask "Import as:" for a file that fits more than one kind (spec 1.4.6).

        Args:
            name: The file name the title quotes.
            kinds: The candidate kinds, in row order.
            preferred: The row to open on when it is enabled (the sniff's
                ``preselect``, owner decision D8); else the first enabled row.

        Returns:
            The picked kind, or None (Escape).
        """
        from ...Widgets.Persona_Widgets.roleplay_choice_modal import (
            ChoiceOption,
            RoleplayChoiceModal,
        )

        local = self._local_character_actions_allowed()
        options = [
            ChoiceOption(
                kind,
                _IMPORT_AS_LABELS[kind],
                None,
                enabled=kind != "character" or local,
                reason=(
                    None
                    if kind != "character" or local
                    else frame_state.SERVER_CHARACTERS_READ_ONLY
                ),
            )
            for kind in kinds
        ]
        enabled = [option.id for option in options if option.enabled]
        if not enabled:
            return None
        preselect = preferred if preferred in enabled else enabled[0]
        picked = await self.app.push_screen_wait(
            RoleplayChoiceModal(f"Import {name} as:", options, preselect=preselect)
        )
        return picked if picked in _IMPORT_AS_LABELS else None

    def _bump_import_intent(self) -> None:
        """A newer user intent: an import in flight no longer auto-selects."""
        self._import_intent += 1

    def _import_intent_now(self) -> tuple[int, int]:
        """The user's intent so far: screen transitions and list cursor moves."""
        return self._import_intent, self._window_state.moves

    def _import_presentation_is_current(self, kind: str) -> bool:
        """Whether the screen still shows, so a landing may select (any kind)."""
        return bool(
            not self._closed
            and self._parent is not None
            and self.is_attached
            and self.app.screen is self
            and (kind != "character" or self._local_character_actions_allowed())
        )

    async def _land_import(
        self, kind: str, item_id: str, name: str, intent: tuple[int, int]
    ) -> bool:
        """Select an import where it landed, when nothing is lost (spec 1.4.6).

        Auto-select runs only when every Roleplay draft is clean (R24's
        aggregate, broader than ``_run_guarded``'s test: it also counts
        in-flight saves and staged attachments), no newer intent arrived since
        the picker opened, and the screen still shows; a clean import of
        another kind switches to that kind first. It decides again after its
        own awaits (that switch, or the list refresh) and before it selects.
        Otherwise the caller's literal toast names where it went. On dev a
        character import auto-selected whenever Characters showed (a draft
        started during the import was replaced from view, survey PROBE2),
        lore and dictionary imports whenever their kind showed, and a
        character import that landed after a kind switch said nothing
        (PROBE3).

        Args:
            kind: ``character``, ``lore`` or ``dictionary``.
            item_id: The imported item's id.
            name: Its name.
            intent: ``_import_intent_now()`` when the picker opened.

        Returns:
            True when the item was selected.
        """

        def landing(expected: tuple[int, int]) -> str:
            return frame_state.import_landing(
                # A lore Options draft or its save holds the landing too
                # (TASK-33910.48 interim; on dev nothing counted it).
                clean=self._aggregate_roleplay_draft_snapshot().is_clean
                and not self._lore_settings_unsaved_for_landing(),
                intent_current=self._import_intent_now() == expected,
                presentation_current=self._import_presentation_is_current(kind),
            )

        if landing(intent) != "select":
            return False
        mode = frame_state.MODE_FOR_KIND[kind]
        selected = False

        async def select() -> None:
            nonlocal selected
            # _run_guarded bumped the intent once for this transition; only
            # a newer one may stop the select below.
            expected = self._import_intent_now()
            cleared: tuple[tuple[str, str, str], str, int] | None = None
            if self.state.active_mode != mode:
                # Clean, so no draft is asked about; the new kind's list
                # starts unfiltered.
                await self._apply_mode(mode)
                # _apply_mode bumps it once more, at its head.
                expected = (expected[0] + 1, expected[1])
            else:
                # Clear an active search so the imported row is in the list,
                # keeping what it was for a failed decision below.
                cleared = self._clear_search_for_import_landing(kind)
                if kind == "character":
                    await self.character_handler.refresh_character_list()
                elif kind == "persona":
                    await self._render_profile_rows()
                elif kind == "lore":
                    await self._render_lore_rows(query="")
                else:
                    await self._render_dictionary_rows(query="")
            # A draft started, a row picked or the screen left while the
            # switch or the refresh awaited wins: the caller toasts instead.
            # On dev the character landing re-checked only that Characters
            # still showed (a draft started during its refresh was replaced).
            if landing(expected) != "select":
                if cleared is not None:
                    # On dev the clear stayed applied (TASK-33910.51).
                    self._restore_search_after_import_landing(*cleared, mode=mode)
                return
            if kind == "character":
                await self._select_character(item_id, name)
            elif kind == "persona":
                await self._select_profile(item_id, name)
            elif kind == "lore":
                await self._select_lore_entry(item_id, name)
            else:
                await self._select_dictionary(item_id, name)
            selected = True

        await self._run_guarded(select)
        return selected

    def _clear_search_for_import_landing(
        self, kind: str
    ) -> tuple[tuple[str, str, str], str, int]:
        """Clear the search (and a character search's relevance sort) to land.

        Args:
            kind: The imported item's kind.

        Returns:
            The search, sort and box before the clear, the sort the clear
            left, and the count of the user's list changes so far:
            ``_restore_search_after_import_landing``'s arguments.
        """
        try:
            box: Input | None = self.query_one("#personas-library-search", Input)
        except QueryError:
            box = None
        before = (
            self.state.search_query,
            self.state.sort_key,
            box.value if box is not None else "",
        )
        self._cancel_search_debounce()
        self.state.search_query = ""
        if kind == "character" and self.state.sort_key == "relevance":
            self.state.sort_key = "name_asc"
        if box is not None:
            # No Input.Changed: its handler would arm a second, debounced
            # read, and after a restore it would clear the search again (on
            # dev this write posted it; as _apply_mode, TASK-33910.39).
            with box.prevent(Input.Changed):
                box.value = ""
        return before, self.state.sort_key, self._list_state_changes

    def _restore_search_after_import_landing(
        self,
        before: tuple[str, str, str],
        cleared_sort: str,
        changes: int,
        *,
        mode: str,
    ) -> None:
        """Put back the search and sort a landing cleared when it then toasts.

        TASK-33910.51: on dev a same-kind landing whose second decision failed
        left the search cleared and a relevance sort reset to name. A draft
        started or a row picked meanwhile gets the search back; any user
        change to the list since the clear (``_list_state_changes``) is newer
        and stays. The import intent cannot tell those apart, and comparing
        the list's values missed a change that ended on the cleared values (a
        key typed and erased, a switch away and back; fix round 1). The kind
        is checked too: a conversation deep link sets it directly, uncounted
        (fix round 2).

        Args:
            before: The search, sort and box before the clear.
            cleared_sort: The sort the clear left.
            changes: ``_list_state_changes`` right after the clear.
            mode: The landing's mode.
        """
        query, sort_key, box_value = before
        if (query, sort_key, box_value) == ("", cleared_sort, ""):
            return  # nothing was cleared
        if (
            self._closed
            or self._list_state_changes != changes
            or self.state.active_mode != mode
        ):
            return
        try:
            box = self.query_one("#personas-library-search", Input)
        except QueryError:
            return
        self._cancel_search_debounce()
        self.state.search_query = query
        self.state.sort_key = sort_key
        self._count_cache_key = None  # the (search, tag) pair changed
        with box.prevent(Input.Changed):  # a restore is no newer intent
            box.value = box_value
        # One read, in the search worker behind its currency check, so a
        # search typed after this restore supersedes it.
        self._start_debounced_search_render(query=query, mode=mode)

    def _lore_settings_save_in_flight(self) -> bool:
        """Whether a lore Settings save holds admission (queued or draining)."""
        previous = self._lore_settings_save_worker_handle
        return previous is not None and (
            self._lore_settings_save_started
            or not (previous.is_cancelled or previous.is_finished)
        )

    def _lore_settings_unsaved_for_landing(self) -> bool:
        """A lore Options draft, or its save in flight, holds an import landing.

        TASK-33910.48 interim (owner ruling 2026-11-05, "Interim landing
        check"): only ``_land_import``'s clean test reads this, so a landing
        never selects over, or switches kind away from, unsaved lore Settings.
        On dev nothing counted them, and a landing could replace them. They
        stay out of the R24 aggregate, ``_run_guarded`` and the leave-Roleplay
        veto, which would offer a Save that cannot save lore Options; B9a
        (TASK-33910.14) replaces this with its lore-settings domain.
        """
        if self._lore_settings_save_in_flight():
            return True
        if self.state.selected_entity_kind != "lore":
            return False  # a kind switch dropped the selection and its form
        detail = self._ready_center_view("lore-detail")
        return (
            isinstance(detail, PersonasLoreDetailWidget) and detail.has_unsaved_settings
        )

    def _active_character_import_worker(self) -> Worker[None] | None:
        """Return the active app-owned character import, if any."""
        for worker in self.app_instance.workers:
            if (
                worker.node is self.app_instance
                and worker.group == _PERSONAS_CHARACTER_IMPORT_WORKER_GROUP
                and not worker.is_finished
            ):
                return worker
        return None

    def _start_character_import(
        self, path: str, *, intent: tuple[int, int] | None = None
    ) -> Worker[None] | None:
        """Launch one durable character import owned by the application.

        The worker carries the path in its coroutine; no domain payload or
        result is mirrored onto ``TldwCli``. Application ownership only keeps
        the durable operation alive while ``switch_screen`` unmounts the
        initiating Personas screen.
        """
        if not self._local_character_actions_allowed():
            return None
        active_worker = self._active_character_import_worker()
        if active_worker is not None:
            return active_worker
        return self.app_instance.run_worker(
            self._run_durable_character_import(path, intent),
            group=_PERSONAS_CHARACTER_IMPORT_WORKER_GROUP,
        )

    async def _run_durable_character_import(
        self, path: str, intent: tuple[int, int] | None = None
    ) -> None:
        """Complete a character import and release the initiating dialog slot."""
        try:
            if not self._local_character_actions_allowed():
                return
            await self._import_character_from_path(path, intent=intent)
        finally:
            self._io_dialog_active = False

    async def _import_character_from_path(
        self, path: str, *, intent: tuple[int, int] | None = None
    ) -> None:
        """Preflight one immutable card source, persist it, then apply TTS.

        Args:
            path: The card file.
            intent: ``_import_intent_now()`` when its picker opened; None
                means now (a caller with no picker).
        """
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        if intent is None:
            intent = self._import_intent_now()
        if not self._local_character_actions_allowed():
            return
        file_type = Path(path).suffix.lower()
        if file_type not in {".json", ".png", ".webp", ".md", ".markdown"}:
            file_type = "other"
        try:
            source = validate_path_simple(path, require_exists=True)
            if source.stat().st_size > PERSONAS_CHARACTER_IMPORT_MAX_BYTES:
                raise ValueError(
                    "file is larger than "
                    f"{PERSONAS_CHARACTER_IMPORT_MAX_BYTES // (1024 * 1024)} MB"
                )
            source_bytes = await asyncio.to_thread(source.read_bytes)
            inspection = await asyncio.to_thread(
                run_finite_local_worker,
                ccp_character_handler.inspect_character_card_tts_attachment,
                source_bytes,
            )
        except Exception as error:
            logger.error(
                "Character import preflight failed (file_type={}, category={}).",
                file_type,
                type(error).__name__,
            )
            self._notify(
                "Character import failed; verify the file and retry.",
                "error",
            )
            return
        if type(inspection) is not CharacterCardTTSInspection:
            self._notify(
                "Import failed: the file did not contain a valid character card.",
                "error",
            )
            return

        portable = inspection.portable_profile
        profile_service: Any | None = None
        observation: PortableProfileAvailabilityObservation | None = None
        if portable is not None:
            try:
                profile_service = await self._character_tts_profile_service()
                observation = await profile_service.observe_portable_profile(portable)
            except Exception as error:
                logger.error(
                    "Character voice preflight failed (category={}).",
                    type(error).__name__,
                )
                self._notify(
                    "The imported voice profile could not be checked. "
                    "No character data was changed; refresh Speech settings and retry.",
                    "error",
                )
                return
            if type(observation) is not PortableProfileAvailabilityObservation:
                self._notify(
                    "The imported voice profile could not be checked. "
                    "No character data was changed.",
                    "error",
                )
                return

        try:
            outcome = await asyncio.to_thread(
                run_finite_local_worker,
                ccp_character_handler.import_character_card_with_outcome,
                self._character_db(),
                source_bytes,
            )
        except Exception as error:
            logger.error(
                "Character import failed (file_type={}, category={}).",
                file_type,
                type(error).__name__,
            )
            self._notify(
                "Character import failed; verify the file and retry.",
                "error",
            )
            return
        if type(outcome) is not CharacterCardImportOutcome:
            self._notify(
                "Import failed: the file did not contain a valid character card.",
                "error",
            )
            return

        voice_result = "none"
        if portable is not None:
            if outcome.portable_profile != portable:
                voice_result = "failed"
            elif self._character_import_presentation_is_current():
                assert profile_service is not None and observation is not None
                try:
                    voice_result = await self._commit_imported_character_tts(
                        profile_service,
                        observation,
                        outcome,
                    )
                except Exception as error:
                    logger.error(
                        "Imported character voice commit failed (category={}).",
                        type(error).__name__,
                    )
                    voice_result = "failed"
            else:
                voice_result = "cancelled"

        imported_id = str(outcome.character_id)
        # Resolve the display name by id (the page cache may not hold this row).
        loaded = None
        try:
            loaded = await asyncio.to_thread(
                run_finite_local_worker,
                ccp_character_handler.fetch_character_by_id, self._character_db(), imported_id
            )
        except Exception as error:
            logger.debug(
                "Could not resolve imported character name by id (category={}).",
                type(error).__name__,
            )
        name = str((loaded or {}).get("name") or "Imported character")
        # Selected (and its search cleared, so it is in the list; it loads
        # through to its row wherever it sorts, spec 1.5.6) only when nothing
        # is lost; otherwise the toast says where it went (frame slice B2b).
        selected = await self._land_import("character", imported_id, name, intent)
        # task-445: import swaps in the card view and inspector at the same
        # moment this notification appears, so the default 5s toast reads as
        # a flash against a screen that just changed everywhere else. Linger
        # longer, matching the codebase's convention for confirmations that
        # need a deliberate beat to register (e.g. import-conflict warnings
        # elsewhere use timeout=6).
        await self._notify_character_import_outcome(
            outcome,
            imported_id,
            voice_result=voice_result,
            attachment_warning=inspection.warning_code,
            landed=None if selected else name,
        )

    def _character_import_presentation_is_current(self) -> bool:
        return (
            self._local_character_actions_allowed()
            and not self._closed
            and self._parent is not None
            and self.is_attached
            and self.app.screen is self
            and self.state.active_mode == "characters"
        )

    async def _resolve_import_collision_choice(
        self,
        plan: PortableProfileImportPlan,
    ) -> str | None:
        if plan.allowed_choices == ("create",):
            return "create"
        from ...Widgets.Persona_Widgets.character_tts_portability_dialogs import (
            CharacterTTSProfileCollisionDialog,
        )

        result = await self.app.push_screen_wait(
            CharacterTTSProfileCollisionDialog(plan)
        )
        return result if result in {"reuse", "copy"} else None

    async def _confirm_reused_character_tts_apply(self) -> bool:
        from ...Widgets.Persona_Widgets.character_tts_portability_dialogs import (
            CharacterTTSExistingAssignmentDialog,
        )

        result = await self.app.push_screen_wait(CharacterTTSExistingAssignmentDialog())
        return result is True

    async def _local_character_ref_for_import(
        self,
        character_id: int,
    ) -> CharacterRef:
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        db = self._character_db()
        get_authority = getattr(db, "get_local_authority_id", None)
        if not callable(get_authority):
            raise RuntimeError("local_authority_unavailable")
        authority_id = await asyncio.to_thread(run_finite_local_worker, get_authority)
        return CharacterRef(
            source="local",
            authority_id=authority_id,
            character_id=str(character_id),
        )

    async def _commit_imported_character_tts(
        self,
        service: Any,
        observation: PortableProfileAvailabilityObservation,
        outcome: CharacterCardImportOutcome,
    ) -> str:
        if not outcome.created and not await self._confirm_reused_character_tts_apply():
            return "cancelled"
        plan = await service.inspect_portable_profile_import(observation)
        if type(plan) is not PortableProfileImportPlan:
            raise RuntimeError("invalid_profile_plan")
        character_ref = await self._local_character_ref_for_import(outcome.character_id)
        loaded_assignment = await service.get_assigned_profile(character_ref)
        if type(loaded_assignment) is not LoadedCharacterTTSAssignment:
            raise RuntimeError("invalid_assignment_snapshot")
        current = loaded_assignment.snapshot
        choice = await self._resolve_import_collision_choice(plan)
        if choice is None:
            return "cancelled"

        result = await service.commit_portable_profile_import(
            plan,
            choice,
            character_ref,
            expected_current=(None if current is None else current.assignment),
        )
        if type(result) is not PortableProfileImportResult:
            raise RuntimeError("invalid_profile_result")
        if result.assignment is not None:
            return "applied"
        if result.created:
            return "saved_for_repair"
        return "preserved" if current is not None else "unassigned_unavailable"

    async def _notify_character_import_outcome(
        self,
        outcome: CharacterCardImportOutcome,
        imported_id: str,
        *,
        voice_result: str,
        attachment_warning: str | None,
        landed: str | None = None,
    ) -> None:
        """Say how a character import went.

        Args:
            outcome: The importer's outcome.
            imported_id: The character's id.
            voice_result: How its portable voice profile went.
            attachment_warning: Set when the card's voice attachment was skipped.
            landed: The character's name when it was not selected (frame slice
                B2b): the toast then names where it went instead.
        """
        if outcome.created:
            # " Lorebook 'X' attached (N entries)." or "".
            note = await self._imported_lorebook_note(imported_id)
            message = f"Character imported.{note}"
        else:
            note = " Re-importing does not update an existing character."
            message = f"Character already existed; selected it.{note}"
        # Reachable only when the observed profile is genuinely "unavailable"
        # (task-2450 amendment): an "unverified" legacy-provider profile now
        # auto-applies instead of landing here, so this copy never needs to
        # hedge -- it can and must say "unavailable" plainly rather than the
        # vaguer "not currently available", which used to also cover the
        # unverified case and describe it inaccurately.
        voice_copy = {
            "applied": " The imported voice profile applied successfully.",
            "saved_for_repair": (
                " The voice profile was saved for repair but was not assigned "
                "because it is unavailable."
            ),
            "preserved": (
                " The imported voice is unavailable; the existing voice "
                "assignment was preserved."
            ),
            "unassigned_unavailable": (
                " The imported voice matches an existing profile that is "
                "unavailable; the character remains unassigned. Repair the "
                "profile in the voice profile library."
            ),
            "cancelled": " The voice profile was not changed.",
            "failed": (
                " The character was kept, but its voice profile could not be "
                "saved or assigned; retry from the character voice controls."
            ),
        }.get(voice_result, "")
        warning_copy = (
            " The card's voice attachment was skipped."
            if attachment_warning is not None
            else ""
        )
        if landed is not None:
            # Not selected: say where it went (R33), then the same notes.
            tail = f"{note}{voice_copy}{warning_copy}"
            head = frame_state.import_landed_toast(
                landed, "character", existed=not outcome.created
            )
            self._notify(
                f"{head}.{tail}" if tail else head,
                "information" if voice_result != "failed" else "warning",
                timeout=6.0,
            )
            return
        self._notify(
            f"{message}{voice_copy}{warning_copy}",
            "information" if voice_result != "failed" else "warning",
            timeout=6.0,
        )

    async def _imported_lorebook_note(self, character_id: str) -> str:
        """Return a " Lorebook 'X' attached (N entries)." suffix, or "" when
        the just-imported character has no embedded world book (task-429)."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        if not self._local_character_actions_allowed():
            return ""
        try:
            record = await asyncio.to_thread(
                run_finite_local_worker,
                ccp_character_handler.fetch_character_by_id, self._character_db(), character_id
            )
        except Exception:
            return ""
        ext = (record or {}).get("extensions")
        if isinstance(ext, str):
            try:
                ext = json.loads(ext)
            except (ValueError, TypeError):
                ext = {}
        if not isinstance(ext, dict):
            return ""
        return format_imported_lorebook_note(ext.get("character_world_books"))

    async def _import_world_book_from_path(
        self, path: str, *, intent: tuple[int, int] | None = None
    ) -> None:
        """Validate + normalize a world-book file and import it; rename on clash.

        Args:
            path: Filesystem path to the ``.json`` file chosen via the picker.
            intent: ``_import_intent_now()`` when its picker opened; None
                means now (a caller with no picker).
        """
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        if intent is None:
            intent = self._import_intent_now()
        manager = self._lore_manager()
        if manager is None:
            self._notify(
                "Lore is not configured: the database is unavailable.", "error"
            )
            return
        try:
            source = validate_path_simple(path, require_exists=True)
        except (ValueError, OSError) as exc:
            logger.opt(exception=True).warning(
                f"Rejected world-book import path {path}."
            )
            self._notify(f"Import failed: {exc}", "error")
            return
        try:
            if source.stat().st_size > PERSONAS_WORLDBOOK_IMPORT_MAX_BYTES:
                self._notify(
                    f"Import failed: file is larger than "
                    f"{PERSONAS_WORLDBOOK_IMPORT_MAX_BYTES // (1024 * 1024)} MB.",
                    "error",
                )
                return
        except OSError as exc:
            self._notify(f"Import failed: {exc}", "error")
            return
        # Lazy: not on the Roleplay route's pre-import path (spec 5.10).
        from ..Persona_Modules.roleplay_import_parse import (
            ImportNotJSON,
            read_world_book_import,
        )

        try:
            # Read, parse and normalise in one thread (TASK-33910.44); on dev
            # only the read did, and a 9 MB book's parse and normalise held
            # the event loop.
            data = await asyncio.to_thread(read_world_book_import, source)
        except (OSError, UnicodeDecodeError) as exc:
            logger.opt(exception=True).warning(
                f"Could not read world-book file {path}."
            )
            self._notify(f"Import failed: {exc}", "error")
            return
        except ImportNotJSON as exc:
            self._notify(f"Import failed: not valid JSON ({exc})", "error")
            return
        except ValueError as exc:
            self._notify(f"Import failed: {exc}", "error")
            return
        base = str(data.get("name") or "Imported world book")
        name = self._unique_lore_name(base)
        try:
            new_id = await asyncio.to_thread(
                run_finite_local_worker,
                manager.import_world_book, data, name_override=name
            )
        except ConflictError:
            self._notify("A lore book with that name already exists.", "error")
            return
        except Exception as exc:
            logger.opt(exception=True).warning(f"World-book import failed for {path}.")
            self._notify(f"Import failed: {exc}", "error")
            return
        # Selected only when nothing is lost (frame slice B2b, spec 1.4.6); on
        # dev it was selected whenever Lore showed, else "open Lore to see it".
        # Where it went is named only when it was NOT selected (R33), as the
        # character path does; the rename note follows either copy.
        selected = await self._land_import("lore", str(new_id), name, intent)
        note = "Renamed to avoid a name clash." if name != base else ""
        if selected:
            toast = f"{frame_state.imported_toast(name)} {note}".rstrip()
        else:
            landed = frame_state.import_landed_toast(name, "lore")
            toast = f"{landed}. {note}" if note else landed
        self._notify(toast, "information")

    async def _import_dictionary_from_path(
        self, path: str, *, intent: tuple[int, int] | None = None
    ) -> None:
        """Import a dictionary file; on a name conflict, auto-rename and retry.

        Args:
            path: Filesystem path to the ``.json`` or ``.md``/``.markdown``
                file to import, as chosen via the file picker.
            intent: ``_import_intent_now()`` when its picker opened; None
                means now (a caller with no picker).
        """
        if intent is None:
            intent = self._import_intent_now()
        service = self._dictionary_scope_service()
        if service is None:
            self._notify("Dictionaries service is not configured.", "error")
            return
        try:
            source = validate_path_simple(path, require_exists=True)
        except (ValueError, OSError) as exc:
            logger.opt(exception=True).warning(
                f"Rejected dictionary import path {path}."
            )
            self._notify(f"Import failed: {exc}", "error")
            return
        try:
            if source.stat().st_size > PERSONAS_DICTIONARY_IMPORT_MAX_BYTES:
                self._notify(
                    f"Import failed: file is larger than "
                    f"{PERSONAS_DICTIONARY_IMPORT_MAX_BYTES // (1024 * 1024)} MB.",
                    "error",
                )
                return
        except OSError as exc:
            self._notify(f"Import failed: {exc}", "error")
            return
        # Lazy: not on the Roleplay route's pre-import path (spec 5.10).
        from ..Persona_Modules.roleplay_import_parse import (
            ImportNotJSON,
            read_dictionary_import,
        )

        try:
            # Read and (for .json) parse in one thread (TASK-33910.44); on dev
            # only the read did, and the parse held the event loop.
            content = await asyncio.to_thread(read_dictionary_import, source)
        except (OSError, UnicodeDecodeError) as exc:
            logger.opt(exception=True).warning(f"Could not read import file {path}.")
            self._notify(f"Import failed: {exc}", "error")
            return
        except ImportNotJSON as exc:
            self._notify(f"Import failed: not valid JSON ({exc})", "error")
            return
        except ValueError as exc:
            self._notify(f"Import failed: {exc}", "error")
            return
        suffix = source.suffix.lower()
        if isinstance(content, dict):  # a .json file, parsed
            data = content
            request = {"data": data}

            def _rename(new_name: str) -> None:
                data["name"] = new_name  # data.name WINS - mutate it

            base_name = str(data.get("name") or "Imported Dictionary")
            importer = service.import_json
        elif suffix in (".md", ".markdown"):
            request = {"name": source.stem, "content": content}  # name REQUIRED

            def _rename(new_name: str) -> None:
                request["name"] = new_name

            base_name = source.stem
            importer = service.import_markdown
        else:
            self._notify("Import supports .json and .md files.", "warning")
            return
        try:
            result = await importer(request, mode="local")
        except ConflictError:
            try:
                renamed = await self._unique_dictionary_name(f"{base_name} (imported)")
                _rename(renamed)
                result = await importer(request, mode="local")
            except Exception as exc:
                logger.opt(exception=True).warning("Dictionary import retry failed.")
                self._notify(f"Import failed: {exc}", "error")
                return
            self._notify(f"Name in use - imported as '{renamed}'.", "information")
        except Exception as exc:
            logger.opt(exception=True).warning(f"Dictionary import failed for {path}.")
            self._notify(f"Import failed: {exc}", "error")
            return
        record = None
        try:
            record = await service.get_dictionary(
                int(result["dictionary_id"]), mode="local"
            )
        except Exception:
            logger.opt(exception=True).warning(
                "Imported dictionary could not be reloaded."
            )
            self._notify(
                "Import succeeded, but the dictionary could not be reloaded.", "warning"
            )
            return
        # Selected only when nothing is lost (frame slice B2b, spec 1.4.6); on
        # dev it was selected whenever Dictionaries showed, with no toast.
        # Where it went is named only when it was NOT selected (R33), as the
        # character path does; the rename note above stays its own toast.
        name = str(record.get("name") or "")
        selected = await self._land_import(
            "dictionary", str(record.get("id")), name, intent
        )
        self._notify(
            frame_state.imported_toast(name)
            if selected
            else frame_state.import_landed_toast(name, "dictionary"),
            "information",
        )

    @on(Button.Pressed, "#personas-export-json")
    async def _handle_export_json_pressed(self, event: Button.Pressed) -> None:
        """The Inspector's Export JSON exports the open item only (spec 3.6).

        On dev an active mark set silently retargeted this button at the
        marked rows (RP-039); bulk Export now lives in the marks bar.
        """
        event.stop()
        if (
            self.state.selected_entity_kind == "character"
            and not self._local_character_actions_allowed()
        ):
            return
        self._open_export_dialog("json")

    def _begin_export_marked(self) -> None:
        """The marks bar's Export…: each marked character or persona as its own JSON file."""
        marks = tuple(self._marked_rows)
        if not marks or self._io_dialog_active:
            return
        if marks[0][0] == "character" and not self._local_character_actions_allowed():
            self._notify(_SERVER_READ_ONLY_TOOLTIP, "warning")
            return
        self._io_dialog_active = True
        self.run_worker(
            self._export_marked_json_worker(marks),
            group="personas-io",
        )

    async def _export_marked_json_worker(
        self, marks: tuple[tuple[str, str, str], ...]
    ) -> None:
        """Export each marked character/persona as its own JSON file (F-040)."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        from ...Widgets.enhanced_file_picker import EnhancedSelectDirectory

        try:
            kind = marks[0][0]
            if kind == "character" and not self._local_character_actions_allowed():
                return
            picker = EnhancedSelectDirectory(
                title=f"Export {len(marks)} items as JSON",
                context="character_export_dir",
            )
            try:
                target_dir = await self.app.push_screen_wait(picker)
            except Exception:
                logger.opt(exception=True).warning(
                    "Could not show the export directory dialog."
                )
                return
            if not target_dir:
                return
            if kind == "character" and not self._local_character_actions_allowed():
                return
            written = 0
            failed: list[str] = []
            used_names: set[str] = set()
            for _, entity_id, name in marks:
                try:
                    # Filename sanitization mirrors the single-export route.
                    safe = (
                        "".join(c for c in name if c.isalnum() or c in " -_").rstrip()
                        or "export"
                    )
                    candidate = safe
                    suffix = 2
                    while candidate in used_names:
                        candidate = f"{safe}-{suffix}"
                        suffix += 1
                    used_names.add(candidate)
                    target_path = str(Path(str(target_dir)) / f"{candidate}.json")
                    if kind == "character":
                        # The TTS-include checkbox is a per-selection export
                        # decision; bulk export writes plain cards.
                        await asyncio.to_thread(
                            run_finite_local_worker,
                            self._export_character_json_sync,
                            int(str(entity_id)),
                            target_path,
                            None,
                        )
                    else:
                        record = await self._fetch_profile_record(str(entity_id))
                        content = json.dumps(
                            record, indent=2, ensure_ascii=False, default=str
                        )
                        await asyncio.to_thread(
                            self._write_text_file, target_path, content
                        )
                    written += 1
                except Exception:
                    failed.append(name)
                    logger.opt(exception=True).warning(
                        f"Bulk export failed for {kind} {entity_id} ({name})."
                    )
            if failed:
                self._notify(
                    f"Exported {written} of {len(marks)} items; "
                    f"failed: {', '.join(failed[:3])}.",
                    "error",
                )
            else:
                self._notify(
                    f"Exported {written} items to {target_dir}.", "information"
                )
        finally:
            self._io_dialog_active = False

    @on(Button.Pressed, "#personas-export-png")
    async def _handle_export_png_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if not self._local_character_actions_allowed():
            return
        self._open_export_dialog("png")

    def _open_export_dialog(self, fmt: str) -> None:
        """Validate the selection and launch the save-dialog worker."""
        kind = self.state.selected_entity_kind
        if kind == "character" and not self._local_character_actions_allowed():
            return
        if not self.state.selected_entity_id or kind not in (
            "character",
            "persona",
        ):
            # The inspector disables these buttons without a saved selection;
            # this is a defensive re-check.
            self._notify("Select a saved item before exporting.", "warning")
            return
        if fmt == "png" and kind != "character":
            self._notify("PNG export is only available for characters.", "warning")
            return
        if self._io_dialog_active:
            logger.debug(
                "Import/export dialog already active; ignoring export request."
            )
            return
        self._io_dialog_active = True
        self.run_worker(self._export_dialog_worker(fmt), group="personas-io")

    async def _export_dialog_worker(self, fmt: str) -> None:
        # Same dialog family as import (enhanced_file_picker).
        from ...Widgets.enhanced_file_picker import EnhancedFileSave, Filters

        try:
            if (
                self.state.selected_entity_kind == "character"
                and not self._local_character_actions_allowed()
            ):
                return
            name = self.state.selected_entity_name or "export"
            # Filename sanitization mirrors the legacy CCP export route.
            safe_name = "".join(c for c in name if c.isalnum() or c in " -_").rstrip()
            default_filename = f"{safe_name or 'export'}.{fmt}"
            if fmt == "png":
                filters = Filters(
                    ("PNG Files", lambda p: p.suffix.lower() == ".png"),
                    ("All Files", lambda p: True),
                )
            else:
                filters = Filters(
                    ("JSON Files", lambda p: p.suffix.lower() == ".json"),
                    ("All Files", lambda p: True),
                )
            picker = EnhancedFileSave(
                title=f"Export as {fmt.upper()}",
                default_filename=default_filename,
                filters=filters,
                context="character_export",
            )
            try:
                target_path = await self.app.push_screen_wait(picker)
            except Exception:
                logger.opt(exception=True).warning(
                    "Could not show the export file dialog."
                )
                return
            if target_path:
                if (
                    self.state.selected_entity_kind == "character"
                    and not self._local_character_actions_allowed()
                ):
                    return
                await self._export_selected_character(str(target_path), fmt=fmt)
        finally:
            self._io_dialog_active = False

    async def _export_selected_character(self, target_path: str, *, fmt: str) -> None:
        """Export the current selection to ``target_path`` as JSON or PNG."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        kind = self.state.selected_entity_kind
        entity_id = self.state.selected_entity_id
        if kind == "character" and not self._local_character_actions_allowed():
            return
        if not entity_id:
            self._notify("Select a saved item before exporting.", "warning")
            return
        try:
            if kind == "character":
                character_id = int(str(entity_id))
                inspector = self.query_one(PersonasInspectorPane)
                portable_profile = None
                if inspector.include_tts_profile_in_export:
                    portable_profile = self._portable_tts_profile_for_export()
                    if portable_profile is None:
                        self._notify(
                            "The assigned voice profile is not ready to export. "
                            "Refresh the character and retry.",
                            "warning",
                        )
                        return
                if fmt == "png":
                    await asyncio.to_thread(
                        run_finite_local_worker,
                        self._export_character_png_sync,
                        character_id,
                        target_path,
                        portable_profile,
                    )
                else:
                    await asyncio.to_thread(
                        run_finite_local_worker,
                        self._export_character_json_sync,
                        character_id,
                        target_path,
                        portable_profile,
                    )
            elif kind == "persona":
                if fmt != "json":
                    self._notify(
                        "PNG export is only available for characters.", "warning"
                    )
                    return
                record = await self._fetch_profile_record(str(entity_id))
                content = json.dumps(record, indent=2, ensure_ascii=False, default=str)
                await asyncio.to_thread(self._write_text_file, target_path, content)
            else:
                self._notify("Export is not available for this selection.", "warning")
                return
        except Exception as error:
            logger.error(
                "Personas export failed (format={}, category={}).",
                fmt,
                type(error).__name__,
            )
            self._notify("Export failed. The selected item was not written.", "error")
            return
        self._notify("Exported to the selected destination.", "information")

    def _portable_tts_profile_for_export(self) -> PortableTTSProfile | None:
        """Return the exact current local assignment as a sanitized profile."""

        snapshot = self._character_tts_snapshot
        entity_id = self.state.selected_entity_id
        if (
            snapshot is None
            or snapshot.current is None
            or self.state.selected_entity_kind != "character"
            or self.state.runtime_source != "local"
            or entity_id is None
            or snapshot.runtime_source != "local"
            or snapshot.character_id != str(entity_id)
        ):
            return None
        profile = snapshot.current.profile
        return PortableTTSProfile(
            profile_id=profile.profile_id,
            draft=TTSProfileDraft(
                display_name=profile.display_name,
                provider_id=profile.provider_id,
                model_id=profile.model_id,
                voice_id=profile.voice_id,
                response_format=profile.response_format,
                speed=profile.speed,
                options=profile.options,
            ),
        )

    def _export_character_json_sync(
        self,
        character_id: int,
        target_path: str,
        portable_profile: PortableTTSProfile | None = None,
    ) -> None:
        """Sync JSON export; raises on failure (runs off the UI thread)."""
        if not self._local_character_actions_allowed():
            raise RuntimeError("Local character export is unavailable in server mode.")
        db = self._character_db()
        if portable_profile is None:
            content = export_character_card_to_json(
                db,
                character_id,
                include_image=True,
            )
        else:
            content = export_character_card_to_json(
                db,
                character_id,
                include_image=True,
                portable_tts_profile=portable_profile,
            )
        if content is None:
            raise RuntimeError("export returned no data")
        self._write_text_file(target_path, content)

    def _export_character_png_sync(
        self,
        character_id: int,
        target_path: str,
        portable_profile: PortableTTSProfile | None = None,
    ) -> None:
        """Sync PNG export; the library writes the file and validates the path.

        ``export_character_card_to_png`` validates ``output_path`` against a
        base directory (defaulting to its own exports folder), so the chosen
        path's parent is passed to keep user-selected destinations valid.
        """
        if not self._local_character_actions_allowed():
            raise RuntimeError("Local character export is unavailable in server mode.")
        db = self._character_db()
        target = Path(target_path).expanduser()
        if portable_profile is None:
            ok = export_character_card_to_png(
                db,
                character_id,
                str(target),
                base_directory=str(target.parent),
            )
        else:
            ok = export_character_card_to_png(
                db,
                character_id,
                str(target),
                base_directory=str(target.parent),
                portable_tts_profile=portable_profile,
            )
        if not ok:
            # The library returns False for several causes; surface them all.
            raise RuntimeError(
                "PNG export failed - the destination may be invalid (hidden/dot "
                "directories are rejected) or the character lacks image data; "
                "check the log for details."
            )

    _write_text_file = staticmethod(_write_text_to_chosen_path)

    # ===== Duplicate and Delete =====

    @on(Button.Pressed, "#personas-duplicate")
    def _handle_duplicate_pressed(self, event: Button.Pressed) -> None:
        """Copy the open item (frame slice B2b, spec 5.3, interim until B5b-2).

        The Inspector's Duplicate replaces dev's library-toolbar button and
        takes the same route: the ``"duplicate"`` action, guarded per kind.
        """
        event.stop()
        self.post_message(PersonaActionRequested(action="duplicate"))

    @on(Button.Pressed, "#personas-delete")
    async def _handle_delete_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if (
            self.state.selected_entity_kind == "character"
            and not self._local_character_actions_allowed()
        ):
            return
        # The inspector enables Delete whenever a selection exists, even with
        # unsaved edits - deleting discards them by definition. The flow still
        # routes through the unsaved guard so a dirty session shows the
        # discard dialog FIRST, then the delete confirm. Two dialogs in
        # sequence is deliberate: the user explicitly approves both losses.
        # Frame slice B2a (spec 3.6): this button acts on the open item only.
        # On dev an active mark set silently retargeted it at the marked rows
        # (RP-039); bulk Delete now lives in the marks bar.
        if not _delete_still_finishing(self):  # before the guard (TASK-47523)
            await self._run_guarded(self._begin_delete_selection)

    async def _begin_delete_marked(self) -> None:
        """Validate the marked set and launch the bulk delete-confirm worker."""
        marks = tuple(self._marked_rows)
        if not marks:
            return
        if marks[0][0] == "character" and not self._local_character_actions_allowed():
            self._notify(_SERVER_READ_ONLY_TOOLTIP, "warning")
            return
        if _delete_still_finishing(self):  # the entry points ask first
            return
        self._delete_dialog_active = True
        self.run_worker(
            self._delete_marked_worker(marks),
            group="personas-io",
        )

    async def _delete_marked_worker(
        self, marks: tuple[tuple[str, str, str], ...]
    ) -> None:
        """One modal naming the marked items (R32), then each item's backend delete."""
        try:
            kind = marks[0][0]
            nouns = frame_state.ITEM_KINDS.get(kind, ("item", "items", "Items"))[:2]
            copy = frame_state.delete_modal_copy(
                kind, [name for _kind, _id, name in marks], bulk=True
            )
            if not await self._confirm_delete(copy):
                return
            if kind == "character" and not self._local_character_actions_allowed():
                return
            deleted_ids: set[str] = set()
            failed: list[str] = []

            async def delete_marked() -> None:
                for _, entity_id, name in marks:
                    try:
                        await self._delete_marked_backend(kind, entity_id)
                    except Exception as exc:
                        failed.append(name)
                        logger.opt(exception=True).warning(
                            f"Bulk delete failed for {kind} {entity_id} ({name}): {exc}"
                        )
                    else:
                        deleted_ids.add(str(entity_id))

            def report() -> None:  # The app-level result toast (F-040).
                if failed:
                    total = frame_state.plural(len(marks), *nouns)
                    self._notify(
                        f"Deleted {len(deleted_ids)} of {total}; "
                        f"failed: {', '.join(failed[:3])}.",
                        "error",
                    )
                else:
                    done = frame_state.plural(len(deleted_ids), *nouns)
                    self._notify(f"Deleted {done}.", "information")

            # TASK-47109: leaving cancels this worker; the deletes still finish first.
            deleting = asyncio.create_task(delete_marked())
            try:
                try:
                    await asyncio.shield(deleting)
                except asyncio.CancelledError:
                    await deleting
                    raise
                # Selection cleanup when the selection was among the deleted.
                if str(self.state.selected_entity_id or "") in deleted_ids:
                    self._advance_persona_buddy_session()
                    self.state.clear_selection()
                    self.state.has_unsaved_changes = False
                    try:
                        await self.query_one(PersonasInspectorPane).clear_selection()
                    except QueryError:
                        pass
                    self._show_center(None)
                if self._pruning or self._closing:  # Left before or during the cleanup
                    return  # (TASK-47123): nothing on screen to repaint.
                # Deleted ids leave the marks; a failed one stays marked.
                self._forget_deleted_marks(kind, deleted_ids)
                await self._refresh_rows_after_delete(kind)
                self._sync_title_and_console_actions()
            finally:  # Once: after the repaint, or on a leave (even mid-repaint).
                if not deleting.cancelled():  # A quit cancels it: no undercount.
                    report()
        finally:
            self._delete_dialog_active = False

    async def _delete_marked_backend(self, kind: str, entity_id: str) -> None:
        """One marked item's backend delete, no UI churn; raises on failure."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        if kind == "character":
            # Per-item fetch: the handler's loaded record only covers the
            # current selection, and the sparse list rows carry no version.
            record = await asyncio.to_thread(
                run_finite_local_worker,
                ccp_character_handler.fetch_character_by_id, self._character_db(), entity_id
            )
            if not record:
                raise ValueError(f"character {entity_id} not found")
            version = int(record.get("version") or 1)
            ok = await asyncio.to_thread(
                run_finite_local_worker,
                ccp_character_handler.delete_character, self._character_db(), entity_id, version
            )
            if not ok:
                raise ValueError(f"delete conflict for character {entity_id}")
            return
        if kind == "persona":
            service = getattr(
                self.app_instance, "character_persona_scope_service", None
            )
            if service is None:
                raise ValueError("personas service is not configured")
            record = await self._fetch_profile_record(entity_id)
            raw_version = record.get("version")
            mode = self.persona_handler.current_mode()
            await service.delete_persona_profile(
                entity_id,
                expected_version=(
                    int(raw_version) if raw_version is not None else None
                ),
                mode=mode,
            )
            if mode == "local":
                await self._refresh_persona_buddy_lifecycle(entity_id)
            return
        if kind == "dictionary":
            service = self._dictionary_scope_service()
            if service is None:
                raise ValueError("dictionaries service is not configured")
            record = next(
                (
                    r
                    for r in self._dictionaries_cache
                    if str(r.get("id")) == str(entity_id)
                ),
                None,
            )
            raw_version = (record or {}).get("version")
            await service.delete_dictionary(
                int(entity_id),
                mode="local",
                expected_version=(
                    int(raw_version) if raw_version is not None else None
                ),
            )
            return
        # kind == "lore"
        manager = self._lore_manager()
        if manager is None:
            raise ValueError("lore database is not configured")
        record = next(
            (r for r in self._lore_books_cache if str(r.get("id")) == str(entity_id)),
            None,
        )
        raw_version = (record or {}).get("version")
        ok = await asyncio.to_thread(
            run_finite_local_worker,
            manager.delete_world_book,
            int(entity_id),
            expected_version=int(raw_version) if raw_version is not None else None,
        )
        if not ok:
            raise ValueError(f"delete conflict for lore book {entity_id}")

    _refresh_rows_after_delete = _refresh_kind_rows  # F-040 (persona_row_refresh).

    async def _begin_delete_selection(self) -> None:
        """Validate the selection and launch the delete-confirm dialog worker."""
        kind = self.state.selected_entity_kind
        if kind == "character" and not self._local_character_actions_allowed():
            return
        entity_id = str(self.state.selected_entity_id or "")
        if not entity_id or kind not in (
            "character",
            "persona",
            "dictionary",
            "lore",
        ):
            # The inspector disables Delete without a selection; defensive.
            self._notify("Select a saved item before deleting.", "warning")
            return
        name = self.state.selected_entity_name or "Unnamed"
        if kind == "character":
            # The sparse list rows do not carry `version` reliably; the
            # optimistic-lock delete needs the handler's fully loaded card.
            record = self._full_character_record(entity_id)
            if record is None:
                self._notify("Character data is not loaded yet.", "warning")
                return
            version: int | None = int(record.get("version") or 1)
        elif kind == "dictionary":
            record = next(
                (r for r in self._dictionaries_cache if str(r.get("id")) == entity_id),
                None,
            )
            if record is None:
                self._notify("Dictionary data is not loaded yet.", "warning")
                return
            raw_version = record.get("version")
            version = int(raw_version) if raw_version is not None else None
        elif kind == "lore":
            record = next(
                (r for r in self._lore_books_cache if str(r.get("id")) == entity_id),
                None,
            )
            if record is None:
                self._notify("Lore book data is not loaded yet.", "warning")
                return
            raw_version = record.get("version")
            version = int(raw_version) if raw_version is not None else None
        else:
            record = await self._fetch_profile_record(entity_id)
            raw_version = record.get("version")
            version = int(raw_version) if raw_version is not None else None
        if _delete_still_finishing(self):  # the entry points ask first
            return
        self._delete_dialog_active = True
        self.run_worker(
            self._delete_dialog_worker(kind, entity_id, name, version),
            group="personas-io",
        )

    async def _delete_dialog_worker(
        self, kind: str, entity_id: str, name: str, version: int | None
    ) -> None:
        try:
            if kind == "character" and not self._local_character_actions_allowed():
                return
            copy = frame_state.delete_modal_copy(kind, [name], bulk=False)
            if not await self._confirm_delete(copy):
                return
            if kind == "character" and not self._local_character_actions_allowed():
                return
            # TASK-47123: leaving cancels this worker; the delete still finishes.
            deleting = self._delete_entity(kind, entity_id, version)
            await _finish_shielded(deleting, self._notify, "Delete")
        finally:
            self._delete_dialog_active = False

    async def _confirm_delete(self, copy: frame_state.DeleteModalCopy) -> bool:
        """The one delete modal (R32): True when confirmed (requires a worker context).

        ``ConfirmationDialog`` paints its title and message with markup off,
        so every name it lists is literal (R33); Cancel is focused and Escape
        cancels, the safe negative (spec 4.4 rung 0).
        """
        dialog = ConfirmationDialog(
            title=copy.title,
            message=copy.message,
            confirm_label=copy.confirm_label,
            cancel_label=copy.cancel_label,
        )
        try:
            return bool(await self.app.push_screen_wait(dialog))
        except Exception:
            logger.opt(exception=True).warning(
                "Could not show the delete confirmation dialog; keeping the item.",
            )
            return False

    async def _delete_entity(
        self, kind: str, entity_id: str, version: int | None
    ) -> None:
        """Perform the confirmed delete, then clean up selection-coupled state."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        conflict_copy = (
            "Delete failed: the {noun} changed since it was loaded. "
            "Reselect and try again."
        )
        if kind == "character":
            if not self._local_character_actions_allowed():
                return
            try:
                # Sync DB call; same threading choice as import/export.
                ok = await asyncio.to_thread(
                    run_finite_local_worker,
                    ccp_character_handler.delete_character,
                    self._character_db(),
                    entity_id,
                    int(version or 1),
                )
            except ConflictError:
                logger.warning(
                    f"Optimistic-lock conflict deleting character {entity_id}."
                )
                self._notify(conflict_copy.format(noun="character"), "error")
                return
            except Exception as exc:
                logger.opt(exception=True).error(
                    f"Error deleting character {entity_id}: {exc}"
                )
                self._notify(f"Delete failed: {exc}", "error")
                return
            if not ok:
                # The DB API signals conflicts by raising; treat a False/None
                # return (e.g. stubbed/alternate backends) the same way.
                self._notify(conflict_copy.format(noun="character"), "error")
                return
        elif kind == "dictionary":
            # No staleness re-check here (unlike _after_delete's character/
            # persona worker-hop path): the delete-confirm dialog is modal,
            # so mode/selection cannot change beneath this synchronous branch.
            service = self._dictionary_scope_service()
            if service is None:
                self._notify("Dictionaries service is not configured.", "error")
                return
            try:
                await service.delete_dictionary(
                    int(entity_id), mode="local", expected_version=version
                )
            except ConflictError:
                self._notify(conflict_copy.format(noun="dictionary"), "error")
                return
            except Exception as exc:
                logger.opt(exception=True).error(
                    f"Error deleting dictionary {entity_id}: {exc}"
                )
                self._notify(f"Delete failed: {exc}", "error")
                return
            if self._pruning or self._closing:  # TASK-47123: left; no panes to clear.
                return
            self._forget_deleted_marks(kind, {entity_id})
            self._advance_persona_buddy_session()
            self.state.clear_selection()
            self.state.has_unsaved_changes = False
            self._selected_dictionary_version = None
            self.query_one(PersonasDictionaryDetailWidget).clear()
            self._show_center(None)
            self.query_one(PersonasDictionaryTryItWidget).set_ready(
                False, "Select a dictionary to preview substitutions."
            )
            await self.query_one(PersonasInspectorPane).clear_selection()
            await self._render_dictionary_rows(query=self.state.search_query)
            self._update_title()
            self._update_purpose_line()
            return
        elif kind == "lore":
            # No staleness re-check here (unlike _after_delete's character/
            # persona worker-hop path): the delete-confirm dialog is modal,
            # so mode/selection cannot change beneath this synchronous branch.
            manager = self._lore_manager()
            if manager is None:
                self._notify(
                    "Lore is not configured: the database is unavailable.", "error"
                )
                return
            try:
                ok = await asyncio.to_thread(
                    run_finite_local_worker,
                    manager.delete_world_book, int(entity_id), expected_version=version
                )
            except ConflictError:
                self._notify(conflict_copy.format(noun="lore book"), "error")
                return
            except Exception as exc:
                logger.opt(exception=True).error(
                    f"Error deleting lore book {entity_id}: {exc}"
                )
                self._notify(f"Delete failed: {exc}", "error")
                return
            if not ok:
                self._notify(conflict_copy.format(noun="lore book"), "error")
                return
            if self._pruning or self._closing:  # TASK-47123: left; no panes to clear.
                return
            self._forget_deleted_marks(kind, {entity_id})
            self._advance_persona_buddy_session()
            self.state.clear_selection()
            self.state.has_unsaved_changes = False
            self._selected_lore_book_version = None
            self._selected_lore_book = None
            self._selected_lore_entries = []
            self.query_one(PersonasLoreDetailWidget).clear()
            self._show_center(None)
            self.query_one(PersonasLoreTryItWidget).set_ready(
                False, "Select a lore book to preview injections."
            )
            await self.query_one(PersonasInspectorPane).clear_selection()
            await self._render_lore_rows(query=self.state.search_query)
            self._update_title()
            self._update_purpose_line()
            return
        else:
            service = getattr(
                self.app_instance, "character_persona_scope_service", None
            )
            if service is None or not hasattr(service, "delete_persona_profile"):
                self._notify("Delete failed: personas are unavailable.", "error")
                return
            try:
                mode = self.persona_handler.current_mode()
                await service.delete_persona_profile(
                    entity_id,
                    expected_version=version,
                    mode=mode,
                )
            except Exception as exc:
                logger.opt(exception=True).error(
                    f"Error deleting persona profile {entity_id}: {exc}"
                )
                # The local backend signals optimistic-lock loss with a
                # `..._version_conflict:` ValueError marker; map it onto the
                # same recovery copy the character path uses.
                if "version_conflict" in str(exc):
                    self._notify(conflict_copy.format(noun="persona"), "error")
                else:
                    self._notify(f"Delete failed: {exc}", "error")
                return
            if mode == "local":
                await self._refresh_persona_buddy_lifecycle(entity_id)
        if self._pruning or self._closing:  # TASK-47123: left; report, repaint nothing.
            self._notify("Deleted.", "information")
            return
        self._forget_deleted_marks(kind, {entity_id})
        await self._after_delete(kind)

    def _forget_deleted_marks(self, kind: str, entity_ids: set[str]) -> None:
        """Deleted ids leave the marks (spec 4.11, Delete rows); others stay marked."""
        if not entity_ids:
            return
        try:
            library = self.query_one(PersonasLibraryPane)
        except QueryError:
            return
        library.forget_marks([option_id_for(kind, item_id) for item_id in entity_ids])

    async def _refresh_persona_buddy_lifecycle(self, persona_id: str) -> None:
        """Re-resolve the explicitly selected local Persona after a durable change."""

        controller = getattr(self.app, "persona_buddy_controller", None)
        if controller is None:
            return
        snapshot = controller.snapshot()
        if snapshot.selection != PersonaBuddySelection("local", str(persona_id)):
            return
        controller.invalidate_profile()
        self._sync_inspector_buddy_status()
        reconcile = getattr(self.app, "reconcile_persona_buddy_view", None)
        if not callable(reconcile):
            return
        try:
            await reconcile()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning(
                "Persona Buddy lifecycle refresh failed (category=view_refresh_failed)."
            )

    async def _after_delete(self, kind: str) -> None:
        if kind == "character" and not self._local_character_actions_allowed():
            return
        if kind == "character":
            # The handler still holds the deleted card; drop it so
            # _full_character_record cannot serve stale data.
            self.character_handler.current_character_id = None
            self.character_handler.current_character_data = {}
            self._invalidate_character_tts_controls()
        expected_mode = "characters" if kind == "character" else "personas"
        stale = not self.is_mounted or self.state.active_mode != expected_mode
        if not stale:
            self._advance_persona_buddy_session()
            self.state.clear_selection()
            self.state.has_unsaved_changes = False
            self._edit_mode = "view"
            # clear_selection on the inspector also empties the conversations
            # panel; drop the controller caches and the ephemeral preview too.
            self.conversations.reset()
            await self.preview.reset("")
            if self._pruning or self._closing:  # TASK-47123: left mid-repaint.
                self._notify("Deleted.", "information")
                return
            # The selected character is gone; drop its speaker label so a later
            # Test Reply never renders under the deleted character's name (the
            # preview stays live/visible in Characters mode — task-437).
            self.query_one(PersonasPreviewPane).reset_speakers()
            await self.query_one(PersonasInspectorPane).clear_selection()
            self._show_center(None)
            self._sync_title_and_console_actions()
        # Refresh the cached rows even when the user already left the screen
        # or switched modes (the render paths are mode-guarded downstream).
        if kind == "character":
            try:
                await self.character_handler.refresh_character_list()
            except Exception:
                logger.opt(exception=True).warning(
                    "Could not refresh characters after a delete."
                )
        else:  # persona (dictionary and lore return earlier): as the bulk path
            await self._refresh_rows_after_delete(kind)
        if not stale:
            self._notify("Deleted.", "information")

    # ===== Save =====

    def _validate_character(self, data: dict) -> tuple[str, ...]:
        """Field-level validation; failures block Save and render in the inspector."""
        errors: list[str] = []
        if not str(data.get("name", "")).strip():
            errors.append("name: required")
        book = data.get("character_book")
        if book:
            # validate_character_book (task-100, commit 414183488) is lenient
            # by design: it only returns ok=False when book_data itself isn't
            # a dict, and reports every other issue (bad 'entries' type,
            # malformed entries, etc.) as messages in book_errors while still
            # returning ok=True. Gating on `book_errors` truthiness - not the
            # `ok` flag - renders exactly what the (now-lenient) validator
            # still reports, instead of silently dropping those messages.
            _ok, book_errors = validate_character_book(book)
            if book_errors:
                errors.extend(str(error) for error in book_errors)
        return tuple(errors)

    @on(CharacterSaveRequested)
    def _handle_save_requested(self, message: CharacterSaveRequested) -> None:
        message.stop()
        if not self._local_character_actions_allowed():
            return
        session = self._actor_pack_session
        if session is not None and session.actor_kind == "character":
            if self._character_save_inflight:
                return
            data = dict(message.character_data or {})
            errors = self._validate_character(data)
            self.query_one(PersonasCharacterEditorWidget).show_validation(errors)
            if errors:
                self.query_one(PersonasInspectorPane).show_validation_editing()
                return
            editor = self._editor_or_none()
            portrait = editor.current_avatar_bytes() if editor is not None else None
            self._character_save_inflight = True
            self._actor_pack_save_worker_handle = self._create_actor_pack_worker(
                data,
                session,
                portrait=bytes(portrait) if type(portrait) is bytes else None,
                portrait_generation=self._actor_pack_portrait_generation,
            )
            return
        if self._visual_identity_has_unsaved_authoring():
            self._notify(
                "Save or Cancel reaction changes before saving the character.",
                "warning",
            )
            return
        if self._character_save_inflight:
            # A save for this session is already persisting (re-entrant
            # Save click / Ctrl+S); ignore the duplicate rather than firing
            # a second redundant persist (mirrors _profile_save_inflight).
            logger.debug(
                "Character save already in flight; ignoring duplicate request."
            )
            return
        selected = str(self.state.selected_entity_id or "")
        if (
            self._edit_mode != "create"
            and selected in self._console_changed_character_ids
        ):
            # Final review I1: the save path writes the editor's full field
            # set over the current version -- never do that silently.
            self._console_changed_character_ids.discard(selected)
            self._notify(
                "This character was changed from the Console since you started "
                "editing. Save again to overwrite that version with your edits, "
                "or Cancel to load it.",
                "warning",
            )
            return
        data = dict(message.character_data or {})
        errors = self._validate_character(data)
        # The editor footer is the single in-editor validation surface: the
        # screen-side results (name, character_book) render there, in the
        # same format as the editor's own check.
        self.query_one(PersonasCharacterEditorWidget).show_validation(errors)
        if errors:
            # The editor stays open, so the inspector line stays in its
            # editing state instead of duplicating the error detail.
            self.query_one(PersonasInspectorPane).show_validation_editing()
            return
        self._character_save_inflight = True
        # Snapshot UI-thread state here; the background persistence call must
        # not read mutable screen state.
        self._character_save_worker_handle = self._save_character_worker(
            data,
            self.state.selected_entity_id,
            self._edit_mode,
            submitted_snapshot=message.submitted_snapshot,
        )

    @work(exclusive=True, group="personas-save")
    async def _save_character_worker(
        self,
        data: dict,
        selected_id: str | None,
        edit_mode: str,
        *,
        submitted_snapshot: tuple | None = None,
    ) -> None:
        """Persist via the legacy module-level helpers off the UI thread."""
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        if not self._local_character_actions_allowed():
            self._character_save_inflight = False
            return
        editor = self._editor_or_none()
        authority = (
            _CharacterSaveAuthority(
                editor_ref=weakref.ref(editor),
                selected_id=selected_id,
                edit_mode=edit_mode,
                screen_generation=self._character_editor_generation,
                editor_session_token=editor.visual_identity_session_token,
            )
            if editor is not None
            else None
        )

        db = self._character_db()

        def persist_character() -> str:
            if edit_mode == "create" or not selected_id:
                created_id = ccp_character_handler.create_character(db, data)
                if not created_id:
                    raise RuntimeError("Character creation returned no id.")
                return str(created_id)
            if not ccp_character_handler.update_character(db, selected_id, data):
                raise RuntimeError(f"Character update failed for id {selected_id}.")
            return str(selected_id)

        outcome = await _drain_to_thread(
            run_finite_local_worker,
            persist_character, task_name="personas-character-save-persist"
        )
        try:
            current = (
                authority is not None
                and self._character_save_authority_is_current(authority)
            )
            if outcome.error is not None:
                if isinstance(outcome.error, ConflictError):
                    logger.warning("Character save failed (category=conflict).")
                    if current:
                        self._notify(
                            "Save conflict: this character changed elsewhere. Reload and try again.",
                            "error",
                        )
                else:
                    logger.error(
                        "Character save failed (category=persistence_failed)."
                    )
                    if current:
                        self._notify("Character save failed.", "error")
            elif not outcome.completed:
                pass
            elif not isinstance(outcome.value, str) or not outcome.value:
                logger.error("Character save failed (category=persistence_failed).")
                if current:
                    self._notify("Character save failed.", "error")
            elif current:
                reconciliation = await _drain_async(
                    self._after_character_save(
                        str(outcome.value),
                        str(data.get("name") or ""),
                        authority=authority,
                        submitted_snapshot=submitted_snapshot,
                        submitted_attachment_snapshot=(
                            data.get("image"),
                            data.get("avatar"),
                        ),
                    ),
                    task_name="personas-character-save-reconcile",
                )
                if outcome.cancellation is None:
                    outcome = dataclasses.replace(
                        outcome, cancellation=reconciliation.cancellation
                    )
                if reconciliation.error is not None:
                    logger.warning(
                        "Character persistence committed but presentation failed "
                        "(category=refresh_failed)."
                    )
                    self._notify(
                        "Character saved, but the editor could not refresh.",
                        "warning",
                    )
        finally:
            self._character_save_inflight = False
        if outcome.cancellation is not None:
            raise outcome.cancellation

    def _character_save_authority_is_current(
        self, authority: _CharacterSaveAuthority
    ) -> bool:
        """Fence post-persist presentation to the editor that initiated it."""

        editor = authority.editor_ref()
        if (
            editor is None
            or not self.is_mounted
            or not self._character_editor_is_active()
            or self._editor_or_none() is not editor
            or self._edit_mode != authority.edit_mode
            or self._character_editor_generation != authority.screen_generation
            or editor.visual_identity_session_token != authority.editor_session_token
        ):
            return False
        character_id = editor.expression_character_id()
        if authority.edit_mode == "create" or authority.selected_id is None:
            return character_id is None
        return character_id is not None and str(character_id) == str(
            authority.selected_id
        )

    async def _after_character_save(
        self,
        saved_id: str,
        submitted_name: str = "",
        *,
        authority: _CharacterSaveAuthority | None = None,
        submitted_snapshot: tuple | None = None,
        submitted_attachment_snapshot: tuple | None = None,
    ) -> None:
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        reconciliation_authority = authority

        def is_current() -> bool:
            return reconciliation_authority is None or (
                self._character_save_authority_is_current(reconciliation_authority)
            )

        if not is_current() or not self._local_character_actions_allowed():
            self._character_save_inflight = False
            return
        if not self.is_mounted or self.state.active_mode != "characters":
            # The save completed after the user left the screen or switched
            # modes; refresh the cached list but leave the selection,
            # inspector, and center pane alone. The persist itself finished,
            # so release the guard here too - a later new session
            # (_begin_create_character / _handle_edit_requested) would also
            # re-arm it, but there is no reason to leave it latched.
            self._character_save_inflight = False
            try:
                await self.character_handler.refresh_character_list()
            except Exception:
                logger.opt(exception=True).warning(
                    "Could not refresh characters after a late save."
                )
            return
        await self.character_handler.refresh_character_list()
        if not is_current():
            self._character_save_inflight = False
            return
        # Re-read the just-persisted record (authoritative version - carries
        # the incremented optimistic-lock version) directly off the UI
        # thread. CharacterHandler.load_character() only schedules another
        # thread worker, so it cannot safely participate in this fenced
        # reconciliation.
        try:
            saved_record = await asyncio.to_thread(
                run_finite_local_worker,
                ccp_character_handler.fetch_character_by_id, self._character_db(), saved_id
            )
        except Exception:
            logger.opt(exception=True).warning(
                f"Could not re-read saved character {saved_id!r}; falling back "
                "to the card view."
            )
            saved_record = None
        if not is_current():
            self._character_save_inflight = False
            return

        # Apply state only after detached reads complete, with no await that
        # could let a newer editor session interleave halfway through.
        portrait = getattr(self, "_portrait_performance_controller", None)
        previous_session = self._character_editor_session_token() if portrait else None
        self._character_editor_generation += 1
        if portrait is not None:
            portrait.rebind_character_save(
                self._editor_or_none(),
                previous_session,
                self._character_editor_session_token(),
            )
        if reconciliation_authority is not None:
            reconciliation_authority = dataclasses.replace(
                reconciliation_authority,
                screen_generation=self._character_editor_generation,
            )
        card = self.query_one(PersonasCharacterCardWidget)
        if saved_record:
            # Keep the handler's cache in sync so other _full_character_record
            # readers (Edit-again, world-book/dictionary refreshes) see the
            # fresh record too.
            self.character_handler.current_character_id = saved_id
            self.character_handler.current_character_data = dict(saved_record)
            card.load_character(saved_record)
        else:
            saved_record = None
            self.character_handler.current_character_id = None
            self.character_handler.current_character_data = {}
            card.load_character({})
        # ``saved_id`` was just persisted, so it is authoritative; resolve the
        # name by the re-read record or the submitted name rather than
        # scanning the now-page-only cache.
        name = str(
            (saved_record or {}).get("name") or submitted_name or "Saved character"
        )
        self.state.select_entity(
            entity_kind="character", entity_id=saved_id, entity_name=name
        )
        # A save can rename the selected character; this path bypasses
        # _select_character, so update the preview speaker label here (it
        # relabels any already-rendered lines, task-437).
        self.query_one(PersonasPreviewPane).set_speakers(character=name)
        self.state.has_unsaved_changes = False
        inspector = self.query_one(PersonasInspectorPane)
        inspector.show_selection(name=name, kind="character")
        inspector.set_unsaved(False)
        inspector.show_validation(())
        self._sync_inspector_console_actions()
        self.query_one(PersonasLibraryPane).mark_active_row("character", saved_id)
        self._queue_character_tts_refresh()
        editor = self.query_one(PersonasCharacterEditorWidget)
        if saved_record is None:
            # Could not re-read -> fall back to today's flip-to-card so we
            # never leave the editor holding a stale version.
            # (task-563 AC5: this path does NOT call
            # _reset_expression_generate_style(), unlike _begin_create_
            # character/_handle_edit_requested/_finish_cancel_edit - but the
            # invariant those calls protect ("a picked style never bleeds
            # into a DIFFERENT editor session") still holds here: the editor
            # is now closed to view mode, so no Generate button is reachable
            # against the stale style, and the next genuine session-open
            # resets it before any button in that new session is reachable.)
            self._edit_mode = "view"
            self._show_center("#ccp-character-card-view")
            self.call_after_refresh(self._focus_library_list)
        else:
            self._edit_mode = "edit"  # create -> edit stays in the editor
            self.state.has_unsaved_changes = editor.mark_saved(
                saved_record,
                submitted_snapshot=submitted_snapshot,
                submitted_attachment_snapshot=submitted_attachment_snapshot,
            )
            inspector.set_unsaved(self.state.has_unsaved_changes)
            self._show_center("#ccp-character-editor-view")
            if reconciliation_authority is not None:
                reconciliation_authority = dataclasses.replace(
                    reconciliation_authority,
                    selected_id=saved_id,
                    edit_mode="edit",
                    editor_session_token=editor.visual_identity_session_token,
                )
            # Redraw with the new token; mark_saved enabled first-Save expressions.
            await self._render_all_character_editor_thumbnails(
                editor.expression_character_id()
            )
            if not is_current():
                self._character_save_inflight = False
                return
        self._character_save_inflight = False
        if portrait is not None:
            await portrait.check_saved_source()
            if not is_current():
                return
        self._sync_title_and_console_actions()
        if saved_record is None:
            self._notify(
                "Character saved, but the editor could not refresh.", "warning"
            )
        else:
            self._notify("Character saved.", severity="information")

    @on(PersonaPolicyRulesChanged)
    async def _handle_policy_rules_changed(
        self, message: PersonaPolicyRulesChanged
    ) -> None:
        """Persist a policy-rules edit through the persona service (Task 11).

        The editor owns validation and posts the full rule list; this
        handler persists it as an immediate local-record update (rules are
        narrowing-only and local personas only), re-baselines the editor's
        optimistic-lock version, and refreshes the inspector summary.
        """
        message.stop()
        rules = [dict(rule) for rule in (message.rules or [])]
        if self.persona_handler.current_mode() != "local":
            self._notify("Tool policy rules apply to local personas only.", "warning")
            return
        editor = self.query_one(PersonaProfileEditorWidget)
        persona_id = editor.persona_id
        if not persona_id:
            self._notify("Save the persona before editing policy rules.", "warning")
            return
        service = getattr(self.app_instance, "character_persona_scope_service", None)
        if service is None:
            self._notify("Save failed: personas are unavailable.", "error")
            return
        try:
            record = await service.get_persona_profile(persona_id, mode="local")
            version = record.get("version") if isinstance(record, dict) else None
            from ...tldw_api.character_persona_schemas import PersonaPolicyRule

            request = LocalPersonaProfileUpdate(
                policy_rules=[PersonaPolicyRule(**rule) for rule in rules]
            )
            updated = await service.update_persona_profile(
                persona_id,
                request,
                expected_version=version,
                mode="local",
            )
        except Exception as exc:
            # TASK-39060: constant message; the forwarder appends the class.
            logger.bind(exception_type=type(exc).__name__).error(
                "Error saving persona policy rules; mode=local"
            )
            self._notify(f"Policy rules save failed: {exc}", "error")
            return
        if isinstance(updated, dict):
            editor.rebaseline_version(updated.get("version"))
        self.query_one(PersonasInspectorPane).show_policy_rules(rules)
        self._notify("Tool policy rules saved.", "information")

    @on(PersonaProfileSaveRequested)
    async def _handle_profile_save_requested(
        self, message: PersonaProfileSaveRequested
    ) -> None:
        """Persist a persona profile through the async scope service.

        The editor validates before posting (its inline
        ``#personas-editor-validation`` panel is the personas-mode source of
        truth), so the screen only clears the inspector summary here.
        """
        message.stop()
        session = self._actor_pack_session
        if session is not None and session.actor_kind == "persona":
            if self._profile_save_inflight or self._profile_save_operation_inflight:
                return
            self._profile_save_inflight = True
            self._profile_save_operation_inflight = True
            self._actor_pack_save_worker_handle = self._create_actor_pack_worker(
                dict(message.data or {}), session
            )
            return
        if self._persona_visual_has_unsaved_authoring():
            self._notify(
                "Save or Cancel Persona Visual changes before saving the Persona.",
                "warning",
            )
            return
        if self._profile_save_inflight or self._profile_save_operation_inflight:
            # Serialize the complete persistence and reconciliation interval;
            # a later visual operation is admitted only after this releases.
            logger.debug(
                "Persona save already in flight or already fulfilled for this "
                "baseline; ignoring duplicate request."
            )
            return
        if self._edit_mode not in ("create", "edit"):
            # A save without an open edit session (e.g. arriving after the
            # user cancelled or left the screen) is stale.
            logger.debug("Persona save without an open edit session; ignoring.")
            return
        data = dict(message.data or {})
        # The editor is still open until the save lands; keep the inspector
        # line in its editing state (a failed save leaves the editor open).
        self.query_one(PersonasInspectorPane).show_validation_editing()
        service = getattr(self.app_instance, "character_persona_scope_service", None)
        if service is None:
            self._notify("Save failed: personas are unavailable.", "error")
            return
        self._profile_save_inflight = True
        self._profile_save_operation_inflight = True
        profile_save_completion = asyncio.get_running_loop().create_future()
        self._profile_save_completion = profile_save_completion
        self._advance_persona_buddy_session()
        # mode/persona_id are read INSIDE the try (rather than before it) so
        # a raise from either (e.g. current_mode()) is caught below, which
        # resets the inflight flag; reading them ahead of the try would let
        # such a raise propagate uncaught, latching the flag True forever
        # and silently no-opping every future save via the guard above.
        # Placeholder defaults keep both names bound for the except block's
        # log line even if the raise happens before either assignment runs.
        mode: str | None = None
        persona_id: str = ""
        try:
            mode = self.persona_handler.current_mode()
            persona_id = str(data.get("id") or "")
            if self._edit_mode == "create" or not persona_id:
                if mode == "local":
                    request = LocalPersonaProfileCreate(
                        id=data.get("id") or None,
                        name=str(data.get("name") or ""),
                        description=data.get("description"),
                        mode=data.get("mode") or "session_scoped",
                        system_prompt=data.get("system_prompt"),
                        is_active=bool(data.get("is_active", True)),
                        personality_traits=str(data.get("personality_traits") or ""),
                    )
                else:
                    request = PersonaProfileCreate(
                        id=data.get("id") or None,
                        name=str(data.get("name") or ""),
                        mode=data.get("mode") or "session_scoped",
                        system_prompt=data.get("system_prompt"),
                        is_active=bool(data.get("is_active", True)),
                    )
                result = await service.create_persona_profile(request, mode=mode)
            else:
                update_payload: dict[str, Any] = {"name": str(data.get("name") or "")}
                for field_name in ("mode", "system_prompt", "is_active"):
                    if field_name in data:
                        update_payload[field_name] = data[field_name]
                if mode == "local":
                    for field_name in ("description", "personality_traits"):
                        if field_name in data:
                            update_payload[field_name] = data[field_name]
                    request = LocalPersonaProfileUpdate(**update_payload)
                else:
                    request = PersonaProfileUpdate(**update_payload)
                result = await service.update_persona_profile(
                    persona_id,
                    request,
                    expected_version=data.get("version"),
                    mode=mode,
                )
        except Exception as exc:
            logger.opt(exception=True).error(
                f"Error saving persona profile: persona_id={persona_id!r}, "
                f"mode={mode!r}, expected_version={data.get('version')!r}: {exc}"
            )
            self._notify(f"Save failed: {exc}", "error")
            # Allow an immediate retry - only a real DB round trip (or a
            # fresh edit) may claim this flag again.
            self._profile_save_inflight = False
            self._profile_save_operation_inflight = False
            if not profile_save_completion.done():
                profile_save_completion.set_result(None)
            return
        if hasattr(result, "model_dump"):
            result = result.model_dump(mode="json")
        if not isinstance(result, dict):
            # Tolerate backends that return ids/None: keep the submitted data.
            result = dict(data)
        saved = dict(result)
        saved.setdefault("id", persona_id)
        try:
            await self._after_profile_save(
                saved, source=mode, submitted_snapshot=message.submitted_snapshot
            )
        finally:
            self._profile_save_operation_inflight = False
            if not profile_save_completion.done():
                profile_save_completion.set_result(None)
            self._update_title()

    async def _after_profile_save(
        self,
        saved: dict,
        *,
        source: str | None = None,
        submitted_snapshot: tuple | None = None,
    ) -> None:
        from ..Persona_Modules.persona_save_completion import finish_profile_save

        await finish_profile_save(
            self, saved, source=source, submitted_snapshot=submitted_snapshot
        )

    # ===== Cancel =====

    @on(CharacterEditorCancelled)
    async def _handle_editor_cancelled(self, message: CharacterEditorCancelled) -> None:
        message.stop()

        async def _finish() -> None:
            self._finish_cancel_edit()
            selected = str(self.state.selected_entity_id or "")
            if selected in self._console_changed_character_ids:
                # Final review I1: Cancel loads the Console's newer version.
                self._console_changed_character_ids.discard(selected)
                await self._select_character(selected, self.state.selected_entity_name)

        await self._run_guarded(_finish)

    def _finish_cancel_edit(self) -> None:
        self._discard_visual_identity_authoring()
        self._discard_persona_shared_visual_identity_authoring()
        self._persona_shared_visual_identity_authority = None
        self._character_editor_generation += 1
        # A picked image-gen style is scoped to the editor session that
        # picked it (fix round 1) - the session just ended.
        self._reset_expression_generate_style()
        self._edit_mode = "view"
        self.state.has_unsaved_changes = False
        inspector = self.query_one(PersonasInspectorPane)
        inspector.set_unsaved(False)
        # The editor closed: the inspector validation line returns to normal.
        inspector.show_validation(())
        if self.state.selected_entity_id:
            self._show_center("#ccp-character-card-view")
        else:
            self._show_center(None)
        self.call_after_refresh(self._focus_library_list)

    @on(PersonaProfileEditCancelled)
    async def _handle_profile_edit_cancelled(
        self, message: PersonaProfileEditCancelled
    ) -> None:
        message.stop()

        async def _finish() -> None:
            self._finish_cancel_profile_edit()

        await self._run_guarded(_finish)

    def _finish_cancel_profile_edit(self) -> None:
        self._advance_persona_buddy_session()
        self._discard_persona_visual_authoring()
        self._persona_visual_generation += 1
        self._edit_mode = "view"
        self.state.has_unsaved_changes = False
        inspector = self.query_one(PersonasInspectorPane)
        inspector.set_unsaved(False)
        # The editor closed: the inspector validation line returns to normal.
        inspector.show_validation(())
        if self.state.selected_entity_id:
            self._show_center("#ccp-persona-card-view")
        else:
            self._show_center(None)
        self.call_after_refresh(self._focus_library_list)

    # ===== Helpers =====

    def _should_show_characters_empty_guidance(self) -> bool:
        """True when the center should show mode-specific empty guidance.

        Returns:
            True in any live Roleplay mode with no selection (empty center), else False.
        """
        return (
            self.state.active_mode
            in ("characters", "personas", "dictionaries", "lore")
            and not self.state.selected_entity_id
        )

    def _characters_empty_guidance_text(self) -> str:
        """Return the no-selection guidance for the active mode's center pane.

        F-035 adaptive: the New/Import onboarding copy only makes sense when
        the library is truly empty; with rows present (post-delete, mode
        round-trip) the next action is picking one.

        Returns:
            Guidance copy for the current library state.
        """
        mode = self.state.active_mode
        if mode != "characters":
            return _MODE_EMPTY_SELECTION_GUIDANCE.get(
                mode, frame_state.mode_descriptor(mode)
            )
        if self._character_list_failed:
            return _CHARACTERS_LOAD_FAILED_GUIDANCE
        if (self.state.search_query or self.state.tag_filter) and not (
            self._character_total
        ):
            # A search that shows nothing (spec 1.5.4, TASK-33788 AC#4): the
            # kind's line without "pick one on the left", unless the kind
            # holds nothing at all. Dev read the filtered total here.
            if self._character_unfiltered_total == 0:
                return _CHARACTERS_EMPTY_GUIDANCE
            return frame_state.mode_descriptor("characters")
        if self._character_total > 0:
            return _CHARACTERS_EMPTY_PICKER_GUIDANCE
        return _CHARACTERS_EMPTY_GUIDANCE

    def _refresh_characters_empty_guidance(self) -> None:
        """Re-word the no-selection centre once the character list changed."""
        if not self._should_show_characters_empty_guidance():
            return
        try:
            empty = self.query_one("#personas-characters-empty", Static)
        except QueryError:
            return
        if empty.display:
            empty.update(self._characters_empty_guidance_text())

    def _show_center(self, visible_id: str | None) -> None:
        """Show one center-area view (or none); tolerate missing nodes."""
        # Live modes with nothing selected show mode-specific guidance, not a
        # blank pane (task-436 / RP-14). Every no-selection path funnels through
        # here, so mode-enter, first mount, delete, cancel-New and restore stay
        # consistent.
        if visible_id is None and self._should_show_characters_empty_guidance():
            try:
                self.query_one("#personas-characters-empty", Static).update(
                    self._characters_empty_guidance_text()
                )
            except QueryError:
                pass
            else:
                visible_id = "#personas-characters-empty"
        for selector in _CENTER_VIEW_IDS:
            try:
                widget = self.query_one(selector)
            except Exception:
                continue
            # All center views are ds-native widgets without `.hidden`-class
            # styling; plain display toggling is the whole mechanism.
            widget.display = selector == visible_id
        # Keep demand-mounted slots hidden whenever their root view is not the
        # active center view so their `height: 1fr; min-height: 12` never steals
        # viewport space from sibling views (RP-01).
        for view_key, root_selector in _DEMAND_CENTER_VIEW_ROOTS.items():
            try:
                slot = self.query_one(_DEMAND_CENTER_VIEW_SLOTS[view_key])
            except Exception:
                continue
            slot.display = (
                root_selector == visible_id
                and self._ready_center_view(view_key) is not None
            )
        try:
            self.query_one(PersonasInspectorPane).set_card_actions_visible(
                visible_id != _CONVERSATION_VIEW_ID
            )
        except QueryError:
            pass
        # The wrapper that holds BOTH character-attachment sections
        # (Roleplay P2f Task 6 added the world-books panel alongside the
        # P1f dictionaries panel inside #personas-character-attachments)
        # is the single source of truth for character-attachment
        # visibility; neither child carries its own gate (TASK-411
        # removed the P1f-era dict_panel.display line that duplicated
        # this condition verbatim). This has to be re-derived here (not
        # left to a mode-level toggle alone) because _show_center also
        # runs *within* Characters mode when swapping to the conversation
        # transcript view (see personas_conversations_controller.
        # open_conversation), which must hide the wrapper too so it
        # doesn't stay visible with stale data over the transcript, or
        # empty at initial mount before any character is selected.
        try:
            attachments_wrapper = self.query_one("#personas-character-attachments")
        except QueryError:
            attachments_wrapper = None
        if attachments_wrapper is not None:
            attachments_wrapper.display = (
                visible_id
                in (
                    "#ccp-character-card-view",
                    "#ccp-character-editor-view",
                )
                and self.state.runtime_source == "local"
            )
        # The conversation actions row is chrome shown alongside (not instead
        # of) the read-only conversation view; when a Console return target is
        # active, keep "Back to Console" visible even outside transcript preview.
        try:
            actions = self.query_one("#personas-conversation-actions")
        except Exception:
            return
        transcript_active = visible_id == _CONVERSATION_VIEW_ID
        has_return_target = self._character_conversation_return_target is not None
        for selector in (
            "#personas-conversation-resume",
            "#personas-conversation-continue-console",
            "#personas-conversation-back",
            "#personas-conversation-open-library",
        ):
            try:
                self.query_one(selector).display = transcript_active
            except QueryError:
                pass
        for button in self.query("#personas-conversation-back-source"):
            button.display = has_return_target
        actions.display = transcript_active or (
            has_return_target
            and bool(list(self.query("#personas-conversation-back-source")))
        )
        self.query_one("#personas-workbench").set_class(
            transcript_active, "personas-transcript-active"
        )
        if actions.display:
            self._sync_conversation_actions_layout(
                self.size.width <= PERSONAS_NARROW_WORKBENCH_MAX_WIDTH
            )
        # Preview display changes after row navigation revealed the work pane;
        # re-evaluate its rails using the newly committed center view.
        self._sync_personas_rails()

    def _aggregate_roleplay_draft_snapshot(self) -> RoleplayDraftSnapshot:
        """Capture every Roleplay draft and save owner in one stable snapshot."""

        from ..Navigation.character_conversation_navigation import (
            RoleplayDraftSnapshot,
        )

        inflight: list[str] = []
        if self._character_save_inflight:
            inflight.append("character form")
        # ``_profile_save_inflight`` also remains true after a successful
        # save to deduplicate that editor baseline. Only the operation flag
        # denotes work that navigation must await.
        if self._profile_save_operation_inflight:
            inflight.append("Persona form")
        if self._lore_settings_save_in_flight():
            inflight.append("lore settings")
        if self._dictionary_settings_save_inflight:
            inflight.append("dictionary settings")
        if self._visual_identity_publication_inflight or (
            self._visual_identity_operation_task is not None
            and not self._visual_identity_operation_task.done()
        ):
            inflight.append("character visuals")
        if self._persona_shared_visual_identity_publication_inflight or (
            self._persona_shared_visual_identity_operation_task is not None
            and not self._persona_shared_visual_identity_operation_task.done()
        ):
            inflight.append("Persona visuals")
        if self._persona_visual_publication_inflight or (
            self._persona_visual_operation_task is not None
            and not self._persona_visual_operation_task.done()
        ):
            inflight.append("Persona visuals")
        form_dirty = bool(self.state.has_unsaved_changes)
        attachments_dirty = False
        entry_edits_dirty = False
        policy_rules_dirty = False
        portrait_performance_dirty = False
        # The cached demand-mounted views, never broad DOM queries on idle ticks:
        # the 0.25 s readiness poll gathers this aggregate on every tick (Roleplay B1).
        try:
            editor = self._ready_center_view("character-editor")
            attachments_dirty = editor is not None and editor.has_unsaved_attachment()
        except (AttributeError, QueryError):
            pass
        try:
            dict_detail = self._ready_center_view("dictionary-detail")
            if isinstance(dict_detail, PersonasDictionaryDetailWidget) and dict_detail.display:
                if dict_detail.has_unsaved_settings:
                    form_dirty = True
                if dict_detail.has_unsaved_entry_edits():
                    entry_edits_dirty = True
        except (AttributeError, QueryError):
            pass
        try:
            lore_detail = self._ready_center_view("lore-detail")
            if isinstance(lore_detail, PersonasLoreDetailWidget) and lore_detail.display:
                if lore_detail.has_unsaved_settings:
                    form_dirty = True
                if lore_detail.has_unsaved_entry_edits():
                    entry_edits_dirty = True
        except (AttributeError, QueryError):
            pass
        try:
            persona_editor = self._ready_center_view("persona-editor")
            if isinstance(persona_editor, PersonaProfileEditorWidget) and persona_editor.display:
                for policy_editor in persona_editor.query(PersonasPolicyRulesEditor):
                    if policy_editor.has_unsaved_inputs():
                        policy_rules_dirty = True
                        break
        except (AttributeError, QueryError):
            pass
        portrait_controller = getattr(self, "_portrait_performance_controller", None)
        if portrait_controller is not None:
            try:
                portrait_performance_dirty = bool(
                    portrait_controller.has_unsaved_draft()
                )
            except Exception:
                pass
        return RoleplayDraftSnapshot(
            form_dirty=form_dirty,
            character_visual_dirty=self._visual_identity_authoring is not None,
            persona_visual_dirty=bool(
                self._persona_shared_visual_identity_authoring is not None
                or (
                    self._persona_visual_authoring is not None
                    and self._persona_visual_authoring.dirty
                )
            ),
            attachments_dirty=attachments_dirty,
            inflight_save_domains=tuple(dict.fromkeys(inflight)),
            entry_edits_dirty=entry_edits_dirty,
            policy_rules_dirty=policy_rules_dirty,
            portrait_performance_dirty=portrait_performance_dirty,
        )

    async def confirm_navigation(self) -> bool:
        """App-invoked aggregate Save/Discard/Stay veto for leaving Roleplay."""

        from ..Persona_Modules.roleplay_draft_guard import confirm_roleplay_drafts

        return await confirm_roleplay_drafts(self, self.app.push_screen_wait)

    async def confirm_quit(self) -> bool:
        """Ctrl+Q asks the same veto through the quit flow's prompt (TASK-33622.14)."""

        from ..Persona_Modules.roleplay_draft_guard import confirm_roleplay_quit

        return await confirm_roleplay_quit(self)

    def _has_in_screen_unsaved_work(self) -> bool:
        """Return True when any in-screen draft requires confirmation before discarding."""
        return frame_state.roleplay_has_unsaved_work(
            self._aggregate_roleplay_draft_snapshot()
        )

    async def _run_guarded(self, continuation: Callable[[], Awaitable[None]]) -> None:
        """Run ``continuation``, confirming first when an edit would be discarded.

        The clean fast path runs the continuation inline (the calling message
        handler awaits it), matching the pre-helper behavior tests rely on.
        The dirty path needs a worker context for ``push_screen_wait`` and is
        protected by ``_guard_active`` so a queued second trigger cannot
        double-fire the confirm dialog or its continuation.
        """
        if not self._has_in_screen_unsaved_work():
            await self._drain_actor_pack_creation()
            if self._pruning or self._closing:  # TASK-47123: left during the drain.
                return
            # Every create, load, kind switch and delete runs here: a newer
            # intent than an import in flight (frame slice B2b).
            self._bump_import_intent()
            await continuation()
            # Guarded continuations are exactly the transitions that change
            # edit mode / selection, so the footer hints refresh here.
            self._sync_title_and_console_actions()
            return
        if self._guard_active:
            return
        self._guard_active = True
        self.run_worker(self._confirm_then_run(continuation), group="personas-guard")

    def _discard_subform_drafts(self) -> None:
        """Reset Character/Dictionary/Lore subforms, Policy Rules, and Portrait drafts."""
        char_editor = self._ready_center_view("character-editor")
        if isinstance(char_editor, PersonasCharacterEditorWidget):
            char_editor.discard_unsaved_form()
            char_editor.discard_unsaved_attachment()
        dict_detail = self._ready_center_view("dictionary-detail")
        if isinstance(dict_detail, PersonasDictionaryDetailWidget):
            dict_detail.discard_unsaved_settings()
            dict_detail.clear_entry_form()
        lore_detail = self._ready_center_view("lore-detail")
        if isinstance(lore_detail, PersonasLoreDetailWidget):
            lore_detail.discard_unsaved_settings()
            lore_detail.clear_entry_form()
        persona_editor = self._ready_center_view("persona-editor")
        if isinstance(persona_editor, PersonaProfileEditorWidget):
            for policy_editor in persona_editor.query(PersonasPolicyRulesEditor):
                policy_editor._clear_form()
        portrait_controller = getattr(self, "_portrait_performance_controller", None)
        if portrait_controller is not None and portrait_controller.has_unsaved_draft():
            portrait_controller.discard()
        try:
            self.query_one(PersonasDictionaryTryItWidget).set_unsaved_warning(False)
        except QueryError:
            pass
        try:
            self.query_one(PersonasLoreTryItWidget).set_unsaved_warning(False)
        except QueryError:
            pass

    async def _confirm_then_run(
        self, continuation: Callable[[], Awaitable[None]]
    ) -> None:
        try:
            if not await self._confirm_discard_unsaved():
                return
            self.state.has_unsaved_changes = False
            self._discard_subform_drafts()
            await self._drain_visual_identity_authoring()
            await self._drain_persona_shared_visual_identity_authoring()
            await self._drain_persona_visual_authoring()
            await self._drain_actor_pack_creation()
            if self._pruning or self._closing:  # TASK-47109: left during a drain.
                return
            self._bump_import_intent()
            await continuation()
            self._sync_title_and_console_actions()
        finally:
            self._guard_active = False

    def _unsaved_item_label(self) -> str:
        """Return a mode-aware display label for the current unsaved Roleplay item."""
        if self.state.selected_entity_name:
            return self.state.selected_entity_name
        return {
            "personas": "New persona",
            "dictionaries": "Chat dictionary",
            "lore": "Lore book",
        }.get(self.state.active_mode, "New character")

    async def _confirm_discard_unsaved(self) -> bool:
        """True when it is safe to discard the in-progress edit.

        The dialog path requires a worker context (``push_screen_wait``);
        message handlers route through ``self.run_worker`` before calling this
        when ``has_unsaved_changes`` is set.
        """
        if not self._has_in_screen_unsaved_work():
            return True
        item_label = self._unsaved_item_label()
        dialog = UnsavedChangesDialog(
            tab_title=item_label,
            message=(
                f'"{item_label}" has unsaved changes.\n\n'
                "Discard them and continue?"
            ),
            confirm_label="Discard changes",
            cancel_label="Keep editing",
        )
        try:
            return bool(await self.app.push_screen_wait(dialog))
        except Exception:
            logger.opt(exception=True).warning(
                "Could not show unsaved-changes dialog; keeping edits."
            )
            return False

    def _notify(
        self,
        message: str,
        severity: str = "warning",
        *,
        timeout: float | None = None,
    ) -> None:
        """Post an app notification.

        Args:
            message: Text to show, always literally (TASK-34400: names and
                exception text are untrusted).
            severity: Textual severity level.
            timeout: Seconds to linger before dismissing; ``None`` uses the
                app's default (Textual's ``NOTIFICATION_TIMEOUT``, 5s). Most
                callers leave this at the default; a few confirmations that
                land alongside a big simultaneous UI change (e.g. import
                swapping in the card view) pass a longer value so they don't
                read as a flash (task-445).
        """
        notify = getattr(self.app_instance, "notify", None)
        if callable(notify):
            notify(message, severity=severity, timeout=timeout, markup=False)

    # ===== Key bindings =====

    def action_personas_new(self) -> None:
        """Ctrl+N: same code path as the library New button (the New chooser)."""
        self.post_message(PersonaActionRequested(action="new"))

    def action_personas_search(self) -> None:
        """Ctrl+F: focus the library search input."""
        try:
            self.query_one("#personas-library-search", Input).focus()
        except QueryError:
            pass

    async def action_personas_attach(self) -> None:
        """Ctrl+Enter: same path as the inspector Send-to-Console-draft button.

        No-ops silently when the attach buttons would be disabled (no saved
        selection, or unsaved edits) so the shortcut cannot bypass the guard.
        """
        if not self._console_action_allowed():
            return
        await self._attach_selection_to_console(intent="attach")

    def action_personas_save(self) -> None:
        """Ctrl+S: trigger the visible editor or settings Save path; no-op otherwise.

        Pressing the widget's own Save button reuses its validation flow
        (name-required check, message posting) without a second code path.
        """
        if self._edit_mode in ("create", "edit"):
            for view_id, button_id in (
                ("#ccp-character-editor-view", "#personas-char-editor-save"),
                ("#ccp-persona-editor-view", "#personas-editor-save"),
            ):
                try:
                    view = self.query_one(view_id)
                except QueryError:
                    continue
                if view.display:
                    try:
                        view.query_one(button_id, Button).press()
                    except QueryError:
                        logger.warning(f"Save button {button_id} is not mounted.")
                    return
            return
        if self.state.active_mode == "dictionaries":
            detail = self._ready_center_view("dictionary-detail")
            if (
                isinstance(detail, PersonasDictionaryDetailWidget)
                and detail.display
                and detail.has_unsaved_settings
            ):
                try:
                    detail.query_one("#personas-dict-settings-save", Button).press()
                except QueryError:
                    logger.warning("Save button #personas-dict-settings-save is not mounted.")
            return
        if self.state.active_mode == "lore":
            detail = self._ready_center_view("lore-detail")
            if (
                isinstance(detail, PersonasLoreDetailWidget)
                and detail.display
                and detail.has_unsaved_settings
            ):
                try:
                    detail.query_one("#personas-lore-settings-save", Button).press()
                except QueryError:
                    logger.warning("Save button #personas-lore-settings-save is not mounted.")
            return

    def action_personas_escape(self) -> None:
        """Escape, context-sensitive; a strict no-op outside its contexts.

        Editor open -> the SAME cancel path as the Cancel button (the posted
        cancel message routes through the unsaved guard; never bypassed).
        Transcript open -> back to the card, focus the conversations list.
        Search focused -> clear the search while nothing matches (D9), else
        move focus to the library list.
        Items list or its marks bar focused -> clear this kind's marks (spec
        1.5.5, Q-2); from any other focus Escape leaves the marks alone.
        """
        if self.conversations.cancel_resume():
            return
        if self._edit_mode in ("create", "edit"):
            for view_id, message in (
                ("#ccp-character-editor-view", CharacterEditorCancelled),
                ("#ccp-persona-editor-view", PersonaProfileEditCancelled),
            ):
                try:
                    view = self.query_one(view_id)
                except QueryError:
                    continue
                if view.display:
                    self.post_message(message())
                    return
            return
        try:
            transcript = self.query_one(_CONVERSATION_VIEW_ID)
        except QueryError:
            transcript = None
        if transcript is not None and transcript.display:
            # Same path as the "Back to card" button.
            self._return_to_conversations()
            return
        focused = self.app.focused
        if focused is not None and focused.id == "personas-library-search":
            if (self.state.search_query or self.state.tag_filter) and self.query_one(
                PersonasLibraryPane
            ).no_match_showing():
                # Owner decision D9 (2026-10-29): while nothing matches, rung 8
                # runs before the focus move, as the hint "esc clears the
                # search" says. Otherwise focus moves to the list, as on dev.
                # The state check: the message stays up until the cleared
                # read lands, and a second Escape then ran the rung again
                # (new with B2b's rung, closed in its final fix wave).
                self._clear_search_and_tag()
                return
            self._focus_library_list(force=True)
            return
        # Frame slice B2a: the marks bar's "Clear esc" (spec 1.5.5). It sits
        # below every context above, where B3's Escape ladder puts it, and
        # acts only with focus on the list, in its marks bar or its no-match
        # block, or on the recovery row's Retry (B2b: a failed search's way
        # out is the same "esc clears the search"; dev had no Retry).
        try:
            library = self.query_one(PersonasLibraryPane)
        except QueryError:
            return
        if focused is None or not (
            focused is library.item_list
            or focused.id == "personas-library-retry"
            or any(
                node.id in ("personas-library-marks", "personas-library-nomatch")
                for node in focused.ancestors
            )
        ):
            return
        if self.state.search_query or self.state.tag_filter:
            # Spec 4.5 rung 8 (owner decision D4, ahead of frame slice B3):
            # the search and its tag go together, before the marks; the
            # selection and the marks stay. Dev cleared only the marks here.
            self._clear_search_and_tag()
            return
        library.clear_marks()

    def _clear_search_and_tag(self) -> None:
        """Escape's rung 8: the search box and the tag cleared, the list read again.

        The read starts at once in its worker (``_start_debounced_search_render``
        is the step the 0.2 s debounce timer would reach; no timer is armed).
        """
        # The user's own clear is a newer intent than an import in flight,
        # like a typed search (B2b Task 5); the prevented Input.Changed below
        # would otherwise skip _handle_search_changed's bump.
        self._bump_import_intent()
        self._list_state_changes += 1
        self._stop_also_in()
        self._cancel_search_debounce()
        self.state.search_query = ""
        self.state.tag_filter = None
        if self.state.sort_key == "relevance":
            self.state.sort_key = "name_asc"
        self._count_cache_key = None
        try:
            search = self.query_one("#personas-library-search", Input)
        except QueryError:
            return
        # No Input.Changed: its handler would arm a second, debounced read.
        with search.prevent(Input.Changed):
            search.value = ""
        self._start_debounced_search_render(query="", mode=self.state.active_mode)

    def _is_mode_key_blocked(self) -> bool:
        """True when a text input or Select control owns keyboard focus (RP-11)."""
        focused = self.app.focused
        if focused is None:
            return False
        if isinstance(focused, (Input, TextArea, Select, SelectCurrent, SelectOverlay)):
            return True
        return any(
            isinstance(node, (Select, SelectCurrent, SelectOverlay))
            for node in focused.ancestors
        )

    async def action_personas_mode(self, mode: str) -> None:
        """Single-letter mode keys (c/p/d/l): same guarded path as the mode chips."""
        if self._is_mode_key_blocked():
            return
        await self._switch_mode(mode)

    async def action_personas_mode_cycle(self, delta: int) -> None:
        """[ / ]: cycle the mode strip relative to the active mode."""
        if self._is_mode_key_blocked():
            return
        try:
            index = MODE_CHIP_ORDER.index(self.state.active_mode)
        except ValueError:
            index = 0
        await self.action_personas_mode(
            MODE_CHIP_ORDER[(index + delta) % len(MODE_CHIP_ORDER)]
        )

    # ===== Focus management =====

    def _focus_steal_blocked(self) -> bool:
        """True when focus sits in an active text input outside the editors.

        Mirrors the chat screen's "don't steal focus from an active input"
        rule. Editor fields are exempt: focus moves are requested exactly when
        the editor is being dismissed (save/cancel), so they are not active.
        """
        focused = self.app.focused
        if not isinstance(focused, (Input, TextArea)):
            return False
        return not any(
            getattr(node, "id", None)
            in ("ccp-character-editor-view", "ccp-persona-editor-view")
            for node in focused.ancestors
        )

    def _focus_editor_name(self) -> None:
        """Focus the visible editor's Name input (after the center switch)."""
        for view_id, input_id in (
            ("#ccp-character-editor-view", "#personas-char-editor-name"),
            ("#ccp-persona-editor-view", "#personas-editor-name"),
        ):
            try:
                view = self.query_one(view_id)
            except QueryError:
                continue
            if view.display:
                try:
                    view.query_one(input_id, Input).focus()
                except QueryError:
                    pass
                return

    def _focus_library_list(self, *, force: bool = False) -> None:
        """Focus the library rows unless the user is typing elsewhere.

        ``force`` is for explicit user intent (Esc in the search input), where
        leaving the text input IS the request.
        """
        if not force and self._focus_steal_blocked():
            return
        try:
            self.query_one("#personas-library-rows", RoleplayItemList).focus()
        except QueryError:
            pass

    def action_focus_next_workbench_pane(self) -> None:
        """F6: move focus to the next Personas workbench pane."""
        focus_relative_workbench_pane(
            self,
            self._WORKBENCH_FOCUS_TARGETS,
            direction=1,
        )

    def action_focus_previous_workbench_pane(self) -> None:
        """Shift+F6: move focus to the previous Personas workbench pane."""
        focus_relative_workbench_pane(
            self,
            self._WORKBENCH_FOCUS_TARGETS,
            direction=-1,
        )

    def _focus_conversations_list(self, *, force: bool = False) -> None:
        """Focus the inspector's conversations list (transcript Back path)."""
        if not force and self._focus_steal_blocked():
            return
        try:
            self.query_one("#personas-conversations-list", ListView).focus()
        except QueryError:
            pass

    def _focus_conversation_transcript(self) -> None:
        """Focus the transcript scroll so arrow keys scroll it."""
        if self._focus_steal_blocked():
            return
        try:
            self.query_one("#personas-transcript-scroll").focus()
        except QueryError:
            pass

    # ===== Header/console-action sync and footer shortcut context =====

    def _is_library_list_focused(self) -> bool:
        """Return True when the Roleplay library list owns keyboard focus."""
        focused = self.focused
        return focused is not None and (
            isinstance(focused, RoleplayItemList)
            or focused.id == "personas-library-rows"
        )

    def _settings_save_available(self) -> bool:
        """Return True when Ctrl+S can save dirty Dictionary or Lore settings."""
        if self.state.active_mode == "dictionaries":
            detail = self._ready_center_view("dictionary-detail")
            return bool(
                isinstance(detail, PersonasDictionaryDetailWidget)
                and detail.display
                and detail.has_unsaved_settings
            )
        if self.state.active_mode == "lore":
            detail = self._ready_center_view("lore-detail")
            return bool(
                isinstance(detail, PersonasLoreDetailWidget)
                and detail.display
                and detail.has_unsaved_settings
            )
        return False

    def _shortcut_context(self) -> ShortcutContext:
        """Truthful footer hints built from the live workbench state.

        Re-registered (replace-on-change) on every transition that changes an
        availability: entering/leaving an editor, selection changes, saves,
        deletes, focus transitions, and mode switches.
        """
        editing = self._edit_mode in ("create", "edit")
        save_available = editing or self._settings_save_available()
        list_focused = self._is_library_list_focused()
        try:
            transcript_open = bool(self.query_one(_CONVERSATION_VIEW_ID).display)
        except QueryError:
            transcript_open = False
        new_action = ShortcutAction("ctrl+n", "new", available=True)
        search_action = ShortcutAction("ctrl+f", "search")
        save_action = ShortcutAction("ctrl+s", "save", available=save_available)
        back_action = ShortcutAction("esc", "back", available=editing or transcript_open)
        leading = (
            (save_action, back_action, new_action, search_action)
            if editing
            else (new_action, search_action, save_action, back_action)
        )
        return ShortcutContext(
            source="personas",
            actions=(
                *leading,
                ShortcutAction(
                    "ctrl+enter",
                    "to Console",
                    available=self._console_action_allowed(),
                ),
                ShortcutAction("m", "mark", available=list_focused),
                # F-038: disclose the always-on accelerators that used to be
                # invisible (show=False bindings with no footer/chip mention).
                ShortcutAction("f6", "pane"),
                ShortcutAction("c/p/d/l", "mode"),
                ShortcutAction("[ ]", "mode"),
                # F-040 / RP-22: list-scoped sort and toggle hints.
                ShortcutAction(
                    "s",
                    "sort",
                    available=list_focused
                    and self.state.active_mode
                    in ("characters", "personas", "dictionaries", "lore"),
                ),
                ShortcutAction(
                    "space",
                    "toggle",
                    available=list_focused
                    and self.state.active_mode in ("dictionaries", "lore"),
                ),
            ),
        )

    def _sync_title_and_console_actions(self) -> None:
        """Refresh the header title, inspector console actions, and footer hints.

        Called on exactly the transitions that change the editing/selection
        state, which are also the transitions the live header reflects. The
        contextual shortcut hints render through the per-screen
        ``AppFooterStatus`` (upstream task-264 channel, restored on rebase).
        """
        self._console_handoff_readiness_gate = None  # Poll rechecks (TASK-40322)
        self._update_title()
        self._sync_inspector_console_actions()
        self._sync_local_character_actions()
        try:
            footer = self.query_one("AppFooterStatus")
        except QueryError:
            return
        set_ctx = getattr(footer, "set_shortcut_context", None)
        if callable(set_ctx):
            set_ctx(self._shortcut_context())

    def _clear_footer_shortcuts(self) -> None:
        try:
            footer = self.query_one("AppFooterStatus")
        except QueryError:
            return
        clear_ctx = getattr(footer, "clear_shortcut_context", None)
        if callable(clear_ctx):
            clear_ctx(source="personas")
