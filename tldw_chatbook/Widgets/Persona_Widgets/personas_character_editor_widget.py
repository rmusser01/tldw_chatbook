"""ds-native character editor form for the Personas workbench.

Replaces ``CCPCharacterEditorWidget`` on the Personas screen only. It keeps
the legacy widget's external contract — the ``ccp-character-editor-view``
default id, the ``load_character``/``new_character``/``get_character_data``
API, and the legacy ``CharacterSaveRequested``/``CharacterEditorCancelled``
messages — while rendering with the workbench's flat ds vocabulary (primary
fields up top, an Advanced section for the long tail, an avatar upload/status
line, no image box).
"""

from __future__ import annotations

from typing import Any, Dict, List

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Container, Horizontal, Vertical, VerticalScroll

from ...Character_Chat.character_generation import GENERATABLE_FIELDS
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import (
    Button,
    Collapsible,
    DataTable,
    Input,
    Label,
    Static,
    TextArea,
)

from ...Character_Chat.world_book_manager import CHARACTER_WORLD_BOOKS_KEY
from ...Chat.console_expression_state import EXPRESSION_IMAGE_STATES
from .portrait_performance_editor import PortraitPerformanceEditor
from .personas_character_tts_widget import PersonasCharacterTTSWidget
from .personas_visual_identity_pack_widget import PersonasVisualIdentityPackWidget
from .personas_pane_messages import (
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
    EditorContentChanged,
    VisualIdentityPackMetadata,
)


#: Contract field key -> this editor's TextArea id suffix. Keeping the map
#: here (rather than assuming the ids match) lets the generation contract name
#: fields in card vocabulary while the widget keeps its existing ids.
GENERATION_FIELD_SUFFIXES: dict[str, str] = {
    "description": "description",
    "personality": "personality",
    "scenario": "scenario",
    "first_message": "first-message",
    "system_prompt": "system-prompt",
    "post_history_instructions": "post-history",
    "creator_notes": "creator-notes",
}

#: Label shown on the context-mode toggle for each mode. The active mode stays
#: on screen rather than hiding in a per-field menu: the author is choosing how
#: much of the character the model sees, which is worth seeing at a glance.
GENERATE_BUTTON_LABEL = "Generate"

_CONTEXT_MODE_LABELS = {
    "whole_character": "Context: whole character",
    "field_and_description": "Context: field + description",
}


# Avatar/expression thumb box in character cells. Must stay in sync with
# #personas-char-editor-avatar-thumb / .personas-char-editor-expr-thumb CSS
# max-width/max-height below and with AVATAR_THUMB_COLS/AVATAR_THUMB_LINES in
# personas_screen.py - change one, change all three.
_THUMB_BOX_COLS = 24
_THUMB_BOX_LINES = 10


class PersonasCharacterEditorWidget(Container):
    """ds-field-row character form with an Advanced section and avatar status."""

    # Structure only: colors come from the app stylesheet ($ds-* tokens do not
    # resolve in bare-App harnesses, so BUNDLED_CSS must not reference them).
    BUNDLED_CSS = """
    PersonasCharacterEditorWidget {
        width: 100%;
        height: 100%;
    }

    PersonasCharacterEditorWidget #personas-char-editor-body {
        height: 1fr;
    }

    PersonasCharacterEditorWidget .ds-field-row {
        height: auto;
    }

    PersonasCharacterEditorWidget #personas-char-editor-first-message {
        height: 3;
    }

    PersonasCharacterEditorWidget #personas-char-editor-description {
        height: 4;
    }

    PersonasCharacterEditorWidget #personas-char-editor-personality {
        height: 3;
    }

    PersonasCharacterEditorWidget #personas-char-editor-system-prompt {
        height: 3;
    }

    PersonasCharacterEditorWidget #personas-char-editor-advanced {
        height: auto;
        display: none;
    }

    PersonasCharacterEditorWidget #personas-char-editor-scenario,
    PersonasCharacterEditorWidget #personas-char-editor-post-history,
    PersonasCharacterEditorWidget #personas-char-editor-creator-notes {
        height: 2;
    }

    PersonasCharacterEditorWidget #personas-char-editor-example-dialogue {
        height: 2;
    }

    PersonasCharacterEditorWidget .personas-char-editor-field-hint {
        height: auto;
        color: $ds-text-muted;
    }

    PersonasCharacterEditorWidget #personas-char-editor-macro-warning {
        height: auto;
        color: $ds-status-warning-readable;
        display: none;
    }

    PersonasCharacterEditorWidget #personas-char-editor-prompt-preview-body {
        height: auto;
        width: 100%;
        text-wrap: wrap;
    }

    PersonasCharacterEditorWidget #personas-char-editor-greeting-status {
        height: auto;
        color: $ds-status-warning-readable;
        display: none;
    }

    PersonasCharacterEditorWidget #personas-char-editor-greetings-table {
        min-height: 4;
        max-height: 8;
    }

    PersonasCharacterEditorWidget #personas-char-editor-greeting-edit {
        height: 3;
    }

    PersonasCharacterEditorWidget #personas-char-editor-advanced-toggle {
        width: auto;
        min-width: 0;
        height: 1;
        min-height: 1;
        padding: 0 1;
        border: none;
    }

    /* The generation toolbar and preview are `height: auto` so their children
       are inside the parent's clip region. A fixed-height container leaves the
       buttons laid out below the clip: they compute a region, render, and are
       simply not hittable by the mouse. */
    PersonasCharacterEditorWidget #personas-char-editor-generate-toolbar {
        height: auto;
        width: 100%;
    }

    PersonasCharacterEditorWidget #personas-char-editor-concept-row {
        height: auto;
        width: 100%;
    }

    PersonasCharacterEditorWidget #personas-char-editor-concept {
        width: 1fr;
        min-width: 0;
    }

    PersonasCharacterEditorWidget #personas-char-editor-generate-preview {
        height: auto;
        width: 100%;
        padding: 0 1;
    }

    PersonasCharacterEditorWidget #personas-char-editor-generate-preview-text {
        height: auto;
        width: 100%;
        text-wrap: wrap;
    }

    PersonasCharacterEditorWidget .ds-field-label-row {
        height: auto;
        width: 100%;
    }

    PersonasCharacterEditorWidget .personas-generate-button {
        width: auto;
        min-width: 10;
        height: 1;
        min-height: 1;
        padding: 0 1;
        border: none;
    }

    PersonasCharacterEditorWidget #personas-char-editor-avatar-row {
        height: auto;
        min-height: 1;
        padding: 0 1;
    }

    PersonasCharacterEditorWidget #personas-char-editor-avatar-status {
        width: auto;
        margin-right: 2;
    }

    PersonasCharacterEditorWidget #personas-char-editor-avatar-upload,
    PersonasCharacterEditorWidget #personas-char-editor-avatar-remove,
    PersonasCharacterEditorWidget #personas-char-editor-avatar-generate {
        width: auto;
        min-width: 0;
        height: 1;
        min-height: 1;
        padding: 0 1;
        border: none;
    }

    /* A compact editor thumbnail box - smaller than the 80x40 chat
       transcript image box, since this is a single always-visible avatar
       preview rather than a scrolling message history. No horizontal
       padding: the mosaic renderable is baked at exactly AVATAR_THUMB_COLS
       columns, and padding used to shrink the content box below that,
       folding every line into a black continuation stripe (task-3793). */
    PersonasCharacterEditorWidget #personas-char-editor-avatar-thumb {
        height: auto;
        max-width: 24;
        max-height: 10;
        display: none;
    }

    /* Import/export set buttons (Roleplay P3d-2 Task 4) - the "Expressions"
       section header plus its two whole-set actions on one line. Task-563
       AC1: at narrow terminal widths (120 cols: Import/Export overflow;
       80 cols: Generate all overflows too) a plain Horizontal hard-clips
       past its right edge with no way to reach the clipped buttons -
       Textual has no flex-wrap for a horizontal layout. overflow-x: auto
       makes the row horizontally scrollable instead (mouse wheel/shift-
       wheel, or Tab, which auto-scrolls the focused button into view) -
       the same idiom MainNavigationBar's .main-nav uses for its own
       button row (UI/Navigation/main_navigation.py). The hidden scrollbar
       keeps the row's height at 1 line rather than reserving a visible
       scrollbar track. */
    PersonasCharacterEditorWidget .personas-char-editor-expr-set-row {
        height: auto;
        min-height: 1;
        overflow-x: auto;
        scrollbar-size-horizontal: 0;
    }

    /* Static defaults to 1fr with no width set, which would otherwise let
       this header claim the whole row and push every action button in it
       (Style readout/pick, Generate all, Import/Export set) past the row's
       right edge - permanently unreachable since Horizontal doesn't wrap. */
    PersonasCharacterEditorWidget #personas-char-editor-expr-header {
        width: auto;
        min-width: 0;
    }

    PersonasCharacterEditorWidget #personas-char-editor-expr-import,
    PersonasCharacterEditorWidget #personas-char-editor-expr-export,
    PersonasCharacterEditorWidget #personas-char-editor-expr-generate-all,
    PersonasCharacterEditorWidget #personas-char-editor-style-pick {
        width: auto;
        min-width: 0;
        height: 1;
        min-height: 1;
        padding: 0 1;
        margin-left: 1;
        border: none;
    }

    /* Image-gen P3 Task 4: the current style-template readout, between the
       "Expressions" header and its action buttons. */
    PersonasCharacterEditorWidget #personas-char-editor-style-readout {
        width: auto;
        min-width: 0;
        margin-left: 2;
    }

    /* Expression authoring slots (Roleplay P3d-1 Task 4) - one row per
       state, structurally mirroring the avatar-row + avatar-thumb pair
       above (label/hint/buttons on one line, the thumbnail box below). */
    PersonasCharacterEditorWidget .personas-char-editor-expression-slot {
        height: auto;
        min-height: 1;
    }

    PersonasCharacterEditorWidget .personas-char-editor-expr-row {
        height: auto;
        min-height: 1;
        padding: 0 1;
    }

    PersonasCharacterEditorWidget .personas-char-editor-expr-label {
        width: auto;
        margin-right: 1;
    }

    PersonasCharacterEditorWidget .personas-char-editor-expr-hint {
        width: auto;
        margin-right: 2;
    }

    PersonasCharacterEditorWidget .personas-char-editor-expr-upload,
    PersonasCharacterEditorWidget .personas-char-editor-expr-clear,
    PersonasCharacterEditorWidget .personas-char-editor-expr-generate {
        width: auto;
        min-width: 0;
        height: 1;
        min-height: 1;
        padding: 0 1;
        border: none;
    }

    /* Same box as #personas-char-editor-avatar-thumb above - Task 4 reuses
       PersonasScreen._fit_avatar_cell_size/_build_avatar_pixels unchanged
       for the expression thumbnails, so the box must match (padding-free
       for the same fold-into-stripes reason, task-3793). */
    PersonasCharacterEditorWidget .personas-char-editor-expr-thumb {
        height: auto;
        max-width: 24;
        max-height: 10;
        display: none;
    }

    PersonasCharacterEditorWidget #personas-char-editor-legacy-expressions,
    PersonasCharacterEditorWidget #personas-char-editor-visual-identity-host {
        width: 100%;
        height: auto;
    }

    PersonasCharacterEditorWidget #personas-char-editor-visual-identity-host {
        min-height: 16;
    }

    PersonasCharacterEditorWidget .ds-toolbar {
        height: 1;
        min-height: 1;
    }

    PersonasCharacterEditorWidget .ds-toolbar Button {
        width: auto;
        min-width: 0;
        height: 1;
        min-height: 1;
        padding: 0 1;
        border: none;
        margin-right: 1;
    }

    PersonasCharacterEditorWidget #personas-char-editor-validation {
        height: auto;
        color: $ds-status-error-readable;
    }

    PersonasCharacterEditorWidget #personas-char-editor-validation.ds-text-warning {
        color: $ds-status-warning-readable;
    }

    /* Live per-field validation (Roleplay P3b Task 4; RP-33): token-backed
       error border resolved into widget_defaults_self.tcss by build_css.py. */
    PersonasCharacterEditorWidget .is-invalid {
        border: round $ds-status-error;
    }
    """

    #: CSS class toggled on an offending error-level field's enclosing row
    #: by ``_run_validation``.
    _FIELD_ERROR_CLASS = "is-invalid"
    #: Human-readable labels for validated field IDs (RP-09).
    _VALIDATION_FIELD_LABELS: dict[str, str] = {
        "personas-char-editor-name": "Name",
        "personas-char-editor-avatar-status": "Avatar",
        "personas-char-editor-pack-status": "Portrait",
        "personas-char-editor-greetings-table": "Alternate greetings",
    }
    #: Delay before a field-change-triggered validation pass runs, matching
    #: the library search debounce (``PERSONAS_SEARCH_DEBOUNCE_SECONDS`` in
    #: personas_screen.py).
    _VALIDATION_DEBOUNCE_SECONDS = 0.2

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("id", "ccp-character-editor-view")
        super().__init__(**kwargs)
        # Base copy of the loaded record: get_character_data starts from it so
        # id/version (and any keys the form does not edit, e.g.
        # character_book) survive a load -> save round trip.
        self._character_data: Dict[str, Any] = {}
        # Alternate greetings: a real list editor (DataTable + scratch edit
        # TextArea), not a newline-joined blob. Each greeting is a discrete
        # str mutated in place via _greetings_add/_update/_delete/_move, so a
        # greeting containing embedded newlines round-trips byte-identical —
        # there is no join/split step to corrupt it.
        self._greetings: List[str] = []
        self._selected_greeting_index: int | None = None
        self._greeting_scratch_dirty: bool = False
        # Dirty tracking (UX-E3): ``_loading`` suppresses Changed events that
        # are dispatched while a programmatic population is in progress;
        # ``_loaded_snapshot`` is the authoritative suppressor for the ones
        # Textual delivers AFTER ``load_character`` returns (programmatic
        # ``value``/``text`` sets post Changed asynchronously). ``None`` means
        # no editing session has started yet. ``_dirty_posted`` makes the
        # EditorContentChanged announcement once-per-session.
        self._loading: bool = False
        self._loaded_snapshot: tuple | None = None
        self._dirty_posted: bool = False
        self._loaded_attachment_snapshot: tuple[object | None, object | None] = (
            None,
            None,
        )
        # Live validation (Roleplay P3b Task 4): the pending debounce timer
        # scheduled by _field_changed, cancelled and re-armed on every real
        # field change so only the last edit in a typing burst validates.
        self._validation_timer: Timer | None = None
        # Fix-wave gate: a freshly-opened form (load_character/new_character)
        # must not display validation errors before the user has actually
        # interacted with it. Set True on a genuine field edit, an avatar
        # action, a greeting mutation, or a Save click; reset on every load.
        self._user_touched: bool = False
        #: Which field the visible preview belongs to, or None when idle.
        self._pending_generation_field: str | None = None
        self._generation_context_mode: str = "whole_character"
        self._visual_identity_session_token: int = 0
        self._actor_pack_mode: bool = False

    def compose(self) -> ComposeResult:
        yield Static(
            "Character Editor",
            id="personas-char-editor-title",
            classes="destination-section",
        )
        with VerticalScroll(id="personas-char-editor-body"):
            with Horizontal(id="personas-char-editor-generate-toolbar"):
                context_toggle = Button(
                    _CONTEXT_MODE_LABELS["whole_character"],
                    id="personas-char-editor-generate-context",
                    classes="console-action-subdued",
                )
                context_toggle.tooltip = (
                    "How much of the character the model sees when generating "
                    "a single field"
                )
                yield context_toggle
                whole = Button(
                    "Generate whole character\u2026",
                    id="personas-char-editor-generate-whole",
                    classes="console-action-secondary",
                )
                whole.tooltip = "Draft every empty field from a short concept"
                yield whole
            with Horizontal(id="personas-char-editor-concept-row"):
                yield Input(
                    id="personas-char-editor-concept",
                    placeholder="One-line concept, e.g. a drowned-library archivist",
                )
                yield Button(
                    "Draft",
                    id="personas-char-editor-concept-run",
                    classes="console-action-secondary",
                )
                yield Button(
                    "Cancel",
                    id="personas-char-editor-concept-cancel",
                    classes="console-action-subdued",
                )
            # Preview lives ABOVE the fields and is always in view: generated
            # text is proposed, never written over the author's own words until
            # they accept it.
            with Vertical(id="personas-char-editor-generate-preview"):
                yield Static("", id="personas-char-editor-generate-preview-title")
                yield Static(
                    "",
                    id="personas-char-editor-generate-preview-text",
                    markup=False,
                )
                with Horizontal(classes="ds-toolbar"):
                    yield Button(
                        "Accept",
                        id="personas-char-editor-generate-accept",
                        classes="console-action-secondary",
                    )
                    yield Button(
                        "Regenerate",
                        id="personas-char-editor-generate-regenerate",
                        classes="console-action-subdued",
                    )
                    yield Button(
                        "Discard",
                        id="personas-char-editor-generate-discard",
                        classes="console-action-subdued",
                    )
            with Vertical(classes="ds-field-row"):
                yield Label("Name")
                yield Input(
                    id="personas-char-editor-name", placeholder="Character name"
                )
            with Vertical(classes="ds-field-row"):
                with Horizontal(classes="ds-field-label-row"):
                    yield Label(
                        "First message — opening assistant reply",
                        classes="ds-text-muted personas-char-editor-field-hint",
                    )
                    gen = Button(
                        GENERATE_BUTTON_LABEL,
                        id="personas-char-editor-generate-first-message",
                        classes="console-action-subdued personas-generate-button",
                    )
                    gen.tooltip = "Generate this field with the Console's model"
                    yield gen
                yield TextArea(id="personas-char-editor-first-message")
            with Vertical(classes="ds-field-row"):
                with Horizontal(classes="ds-field-label-row"):
                    yield Label("Description")
                    gen = Button(
                        GENERATE_BUTTON_LABEL,
                        id="personas-char-editor-generate-description",
                        classes="console-action-subdued personas-generate-button",
                    )
                    gen.tooltip = "Generate this field with the Console's model"
                    yield gen
                yield TextArea(id="personas-char-editor-description")
            with Vertical(classes="ds-field-row"):
                with Horizontal(classes="ds-field-label-row"):
                    yield Label("Personality")
                    gen = Button(
                        GENERATE_BUTTON_LABEL,
                        id="personas-char-editor-generate-personality",
                        classes="console-action-subdued personas-generate-button",
                    )
                    gen.tooltip = "Generate this field with the Console's model"
                    yield gen
                yield TextArea(id="personas-char-editor-personality")
            with Vertical(classes="ds-field-row"):
                with Horizontal(classes="ds-field-label-row"):
                    yield Label(
                        "System prompt — sent first verbatim",
                        classes="ds-text-muted personas-char-editor-field-hint",
                    )
                    gen = Button(
                        GENERATE_BUTTON_LABEL,
                        id="personas-char-editor-generate-system-prompt",
                        classes="console-action-subdued personas-generate-button",
                    )
                    gen.tooltip = "Generate this field with the Console's model"
                    yield gen
                yield TextArea(id="personas-char-editor-system-prompt")
            yield PersonasCharacterTTSWidget(context="editor")
            yield Button(
                "Advanced ▸",
                id="personas-char-editor-advanced-toggle",
                classes="console-action-subdued",
            )
            with Vertical(id="personas-char-editor-advanced"):
                # Long-form content fields first (grouped with the alternate-
                # greetings list editor, itself content), then the short
                # single-line bookkeeping inputs (Creator/Version/Tags) as a
                # trailing cluster - keeps similar-weight widgets together
                # rather than sandwiching the DataTable+toolbar list editor
                # between unrelated one-line Inputs (Roleplay P3b Task 5).
                with Vertical(classes="ds-field-row"):
                    with Horizontal(classes="ds-field-label-row"):
                        yield Label("Scenario")
                        gen = Button(
                            GENERATE_BUTTON_LABEL,
                            id="personas-char-editor-generate-scenario",
                            classes="console-action-subdued personas-generate-button",
                        )
                        gen.tooltip = "Generate this field with the Console's model"
                        yield gen
                    yield TextArea(id="personas-char-editor-scenario")
                with Vertical(classes="ds-field-row"):
                    with Horizontal(classes="ds-field-label-row"):
                        yield Label("Post-history instructions")
                        gen = Button(
                            GENERATE_BUTTON_LABEL,
                            id="personas-char-editor-generate-post-history",
                            classes="console-action-subdued personas-generate-button",
                        )
                        gen.tooltip = "Generate this field with the Console's model"
                        yield gen
                    yield TextArea(id="personas-char-editor-post-history")
                with Vertical(classes="ds-field-row"):
                    with Horizontal(classes="ds-field-label-row"):
                        yield Label(
                            "Creator notes — private, not sent to model",
                            classes="ds-text-muted personas-char-editor-field-hint",
                        )
                        gen = Button(
                            GENERATE_BUTTON_LABEL,
                            id="personas-char-editor-generate-creator-notes",
                            classes="console-action-subdued personas-generate-button",
                        )
                        gen.tooltip = "Generate this field with the Console's model"
                        yield gen
                    yield TextArea(id="personas-char-editor-creator-notes")
                with Vertical(classes="ds-field-row"):
                    yield Label("Alternate greetings")
                    yield DataTable(
                        id="personas-char-editor-greetings-table", cursor_type="row"
                    )
                    greeting_status = Static(
                        "",
                        id="personas-char-editor-greeting-status",
                        classes="ds-text-warning",
                        markup=False,
                    )
                    greeting_status.display = False
                    yield greeting_status
                    yield TextArea(id="personas-char-editor-greeting-edit")
                    with Horizontal(classes="ds-toolbar"):
                        yield Button(
                            "Add",
                            id="personas-char-editor-greeting-add",
                            classes="console-action-subdued",
                        )
                        yield Button(
                            "Update",
                            id="personas-char-editor-greeting-update",
                            classes="console-action-subdued",
                            disabled=True,
                            tooltip="Select a greeting to update.",
                        )
                        yield Button(
                            "Delete",
                            id="personas-char-editor-greeting-delete",
                            classes="console-action-subdued",
                            disabled=True,
                            tooltip="Select a greeting to delete.",
                        )
                        yield Button(
                            "Move up",
                            id="personas-char-editor-greeting-move-up",
                            classes="console-action-subdued",
                            disabled=True,
                            tooltip="Select a greeting to move.",
                        )
                        yield Button(
                            "Move down",
                            id="personas-char-editor-greeting-move-down",
                            classes="console-action-subdued",
                            disabled=True,
                            tooltip="Select a greeting to move.",
                        )
                with Vertical(classes="ds-field-row"):
                    yield Label("Example dialogue")
                    yield TextArea(id="personas-char-editor-example-dialogue")
                with Vertical(classes="ds-field-row"):
                    yield Label("Creator")
                    yield Input(
                        id="personas-char-editor-creator", placeholder="Creator name"
                    )
                with Vertical(classes="ds-field-row"):
                    yield Label("Version")
                    yield Input(id="personas-char-editor-version", value="1.0")
                with Vertical(classes="ds-field-row"):
                    yield Label("Tags (comma-separated)")
                    yield Input(
                        id="personas-char-editor-tags", placeholder="tag, another tag"
                    )
            macro_warning = Static(
                "Note: {{persona}} expands to this character's name "
                "(same as {{char}}), not the user.",
                id="personas-char-editor-macro-warning",
                classes="ds-text-warning",
                markup=False,
            )
            macro_warning.display = False
            yield macro_warning
            with Collapsible(
                title="Composed prompt & macro preview",
                collapsed=True,
                id="personas-char-editor-prompt-preview-collapsible",
            ):
                yield Static(
                    "",
                    id="personas-char-editor-prompt-preview-order",
                    classes="ds-text-muted personas-char-editor-field-hint",
                    markup=False,
                )
                yield Static(
                    "",
                    id="personas-char-editor-prompt-preview-body",
                    markup=False,
                )
            with Horizontal(id="personas-char-editor-avatar-row"):
                yield Static("Avatar: none", id="personas-char-editor-avatar-status")
                yield Button(
                    "Upload",
                    id="personas-char-editor-avatar-upload",
                    classes="console-action-subdued",
                )
                yield Button(
                    "Generate",
                    id="personas-char-editor-avatar-generate",
                    classes="console-action-subdued",
                )
                yield Button(
                    "Remove",
                    id="personas-char-editor-avatar-remove",
                    classes="console-action-subdued",
                    disabled=True,
                    tooltip="No avatar to remove.",
                )
            pack_status = Static(
                "Portrait required: none",
                id="personas-char-editor-pack-status",
                classes="destination-purpose",
                markup=False,
            )
            pack_status.display = False
            yield pack_status
            avatar_thumb = Container(id="personas-char-editor-avatar-thumb")
            avatar_thumb.display = False
            yield avatar_thumb
            with Vertical(id="personas-char-editor-legacy-expressions"):
                with Horizontal(classes="personas-char-editor-expr-set-row"):
                    yield Static(
                        "Expressions",
                        id="personas-char-editor-expr-header",
                        classes="destination-section",
                    )
                    # TASK-34400: style names are user-authored templates.
                    yield Static(
                        "Style: Custom",
                        id="personas-char-editor-style-readout",
                        markup=False,
                    )
                    yield Button(
                        "Style…",
                        id="personas-char-editor-style-pick",
                        classes="console-action-subdued",
                    )
                    yield Button(
                        "Generate all",
                        id="personas-char-editor-expr-generate-all",
                        classes="console-action-subdued",
                        disabled=True,
                    )
                    yield Button(
                        "Import set…",
                        id="personas-char-editor-expr-import",
                        classes="console-action-subdued",
                    )
                    yield Button(
                        "Export set…",
                        id="personas-char-editor-expr-export",
                        classes="console-action-subdued",
                    )
                for state in EXPRESSION_IMAGE_STATES:
                    with Vertical(
                        id=f"char-expression-slot-{state}",
                        classes="personas-char-editor-expression-slot",
                    ):
                        with Horizontal(classes="personas-char-editor-expr-row"):
                            yield Static(
                                f"{state.capitalize()}:",
                                classes="personas-char-editor-expr-label",
                            )
                            yield Static(
                                "Save the character to add expressions.",
                                id=f"personas-char-editor-expr-{state}-hint",
                                classes="personas-char-editor-expr-hint",
                            )
                            yield Button(
                                "Upload",
                                id=f"personas-char-editor-expr-{state}-upload",
                                classes="console-action-subdued personas-char-editor-expr-upload",
                                disabled=True,
                            )
                            yield Button(
                                "Generate",
                                id=f"personas-char-editor-expr-{state}-generate",
                                classes="console-action-subdued personas-char-editor-expr-generate",
                                disabled=True,
                            )
                            yield Button(
                                "Clear",
                                id=f"personas-char-editor-expr-{state}-clear",
                                classes="console-action-subdued personas-char-editor-expr-clear",
                                disabled=True,
                            )
                        expr_thumb = Container(
                            id=f"personas-char-editor-expr-{state}-thumb",
                            classes="personas-char-editor-expr-thumb",
                        )
                        expr_thumb.display = False
                        yield expr_thumb
            yield Container(id="personas-char-editor-visual-identity-host")
            yield PortraitPerformanceEditor()
        # TASK-34400: validation errors echo card text (names, book entries).
        yield Static("", id="personas-char-editor-validation", markup=False)
        with Horizontal(classes="ds-toolbar"):
            yield Button(
                "Save", id="personas-char-editor-save", classes="console-action-primary"
            )
            yield Button(
                "Cancel",
                id="personas-char-editor-cancel",
                classes="console-action-secondary",
            )

    def on_mount(self) -> None:
        """Register the greetings column and hide the generation affordances.

        Both live here rather than in a second ``on_mount``: a duplicate
        definition silently replaces the first, which is how adding the
        generation hide-step once wiped out the greetings column registration
        and left every alternate-greeting row failing to insert.
        """
        self.query_one("#personas-char-editor-greetings-table", DataTable).add_column(
            "Greeting", key="g"
        )
        for node_id in (
            "#personas-char-editor-generate-preview",
            "#personas-char-editor-concept-row",
        ):
            try:
                self.query_one(node_id).display = False
            except Exception:
                continue

    # ===== Field accessors =====

    def _input(self, suffix: str) -> Input:
        return self.query_one(f"#personas-char-editor-{suffix}", Input)

    def _area(self, suffix: str) -> TextArea:
        return self.query_one(f"#personas-char-editor-{suffix}", TextArea)

    # ===== Public API =====

    def load_character(
        self, data: Dict[str, Any], *, visual_identity_pending: bool = False
    ) -> None:
        """Fill the form from ``data`` (tolerant of legacy key aliases)."""
        if self.is_mounted:
            self.query_one(PortraitPerformanceEditor).reset()
        self._visual_identity_session_token += 1
        self._actor_pack_mode = False
        self._loading = True
        try:
            self._populate_form(data)
        finally:
            self._loading = False
        # The concept row belongs to one session; From a concept re-opens it.
        self.set_concept_row_visible(False)
        self.query_one("#personas-char-editor-concept", Input).value = ""
        if visual_identity_pending:
            self._reset_visual_identity_browser()
        else:
            self._show_legacy_visual_identity()
        # Re-arm dirty tracking for the new session. The Changed events fired
        # by the programmatic sets above are delivered after this method
        # returns, so the handler compares against this snapshot (taken from
        # the just-populated form) and ignores events that match it.
        self._loaded_snapshot = self._form_snapshot()
        self._loaded_attachment_snapshot = self._attachment_snapshot()
        self._dirty_posted = False
        self._user_touched = False
        if self.is_mounted:
            self._sync_actor_pack_mode()

    def mark_saved(
        self,
        record: Dict[str, Any],
        *,
        submitted_snapshot: tuple | None = None,
        submitted_attachment_snapshot: tuple | None = None,
    ) -> bool:
        """Adopt the saved record and acknowledge only the submitted drafts.

        Args:
            record: Persisted character, including its actual id and version.
            submitted_snapshot: Raw form at submission. Omit for synchronous
                callers acknowledging the current form.
            submitted_attachment_snapshot: Avatar values captured for this Save.
                Omit for synchronous callers acknowledging the current attachment.

        Returns:
            Whether newer form edits or attachments remain unsaved.
        """
        live_attachment = self._attachment_snapshot()
        self._character_data = dict(record or {})
        self._loaded_attachment_snapshot = self._attachment_snapshot()
        if (
            submitted_attachment_snapshot is not None
            and live_attachment != submitted_attachment_snapshot
        ):
            # Adopt persisted identity/version without replacing a later upload.
            for key, value in zip(("image", "avatar"), live_attachment, strict=True):
                if value is None:
                    self._character_data.pop(key, None)
                else:
                    self._character_data[key] = value
        if submitted_snapshot is None:
            self._greetings = [
                str(g) for g in (self._character_data.get("alternate_greetings") or [])
            ]
            submitted_snapshot = self._form_snapshot()
        self._loaded_snapshot = submitted_snapshot
        self._dirty_posted = (
            self._form_snapshot() != self._loaded_snapshot
            or self.has_unsaved_attachment()
        )
        self.query_one("#personas-char-editor-validation", Static).update("")
        self._set_avatar_status_from_record()
        # A create-session's first Save assigns the brand-new character its
        # id here - the expression slots must flip from disabled to enabled
        # in that same moment (see _sync_expression_slots_enabled).
        self._sync_expression_slots_enabled()
        return self._dirty_posted

    def _populate_form(self, data: Dict[str, Any]) -> None:
        self._character_data = dict(data or {})
        record = self._character_data
        self._input("name").value = str(record.get("name") or "")
        self._area("first-message").text = str(
            record.get("first_mes", record.get("first_message", "")) or ""
        )
        self._area("description").text = str(record.get("description") or "")
        self._area("personality").text = str(record.get("personality") or "")
        self._area("system-prompt").text = str(
            record.get("system_prompt", record.get("system", "")) or ""
        )
        self._area("scenario").text = str(record.get("scenario") or "")
        self._area("example-dialogue").text = str(
            record.get("message_example", record.get("mes_example", "")) or ""
        )
        self._area("post-history").text = str(
            record.get("post_history_instructions") or ""
        )
        self._area("creator-notes").text = str(record.get("creator_notes") or "")
        self._input("creator").value = str(record.get("creator") or "")
        self._input("version").value = str(
            record.get("character_version", record.get("version", "1.0")) or "1.0"
        )
        self._input("tags").value = ", ".join(
            str(tag) for tag in (record.get("tags") or [])
        )
        self._greetings = [
            str(greeting) for greeting in (record.get("alternate_greetings") or [])
        ]
        self._selected_greeting_index = None
        self._greeting_scratch_dirty = False
        self.query_one("#personas-char-editor-greeting-edit", TextArea).text = ""
        self._set_greeting_status("")
        self._render_greetings_table()
        self._sync_greeting_buttons()
        self._loaded_attachment_snapshot = self._attachment_snapshot()
        self._set_avatar_status_from_record()
        self._sync_expression_slots_enabled()
        self._refresh_prompt_preview()
        self.query_one("#personas-char-editor-validation", Static).update("")
        # Clear any stale per-field invalid marks left by a prior session: if
        # the reopened record's values are byte-identical to what's already
        # displayed, no Changed event fires and _run_validation never runs to
        # self-heal a previously-marked row (Roleplay P3b review fix).
        for fid in self._validated_field_ids():
            self.query_one(f"#{fid}").parent.remove_class(self._FIELD_ERROR_CLASS)
        self._set_advanced_open(False)

    def new_character(self, *, actor_pack: bool = False) -> None:
        """Clear the form for a new (unsaved) character; version defaults 1.0."""
        self.load_character({})
        self._actor_pack_mode = actor_pack
        self._sync_actor_pack_mode()

    def mark_actor_pack_created(self, portable_uuid: str) -> None:
        """Show the durable portable identity without exposing local paths."""

        self._actor_pack_mode = False
        self.query_one("#personas-char-editor-title", Static).update(
            "Character Actor Pack created"
        )
        status = self.query_one("#personas-char-editor-pack-status", Static)
        status.update(f"Portable UUID: {portable_uuid}")
        status.display = True

    def _sync_actor_pack_mode(self) -> None:
        if not self.is_mounted:
            return
        self.query_one("#personas-char-editor-title", Static).update(
            "New Character Actor Pack" if self._actor_pack_mode else "Character Editor"
        )
        status = self.query_one("#personas-char-editor-pack-status", Static)
        status.display = self._actor_pack_mode
        if self._actor_pack_mode:
            status.update(
                "Portrait required: ready"
                if self.has_avatar_image()
                else "Portrait required: none"
            )

    @property
    def visual_identity_session_token(self) -> int:
        """Return the editor-load generation used to fence lazy previews."""

        return self._visual_identity_session_token

    def _reset_visual_identity_browser(self) -> None:
        """Gate all expression authoring while a new binding loads."""

        if not self.is_mounted:
            return
        self.query_one("#personas-char-editor-legacy-expressions").display = False
        self._set_legacy_expression_authoring_enabled(False)
        host = self.query_one("#personas-char-editor-visual-identity-host")
        host.display = True
        host.remove_children()
        host.mount(Static("Loading visual identity…"))

    def _show_legacy_visual_identity(self) -> None:
        """Clear pack content and restore authoritative legacy controls."""

        if not self.is_mounted:
            return
        self.query_one("#personas-char-editor-legacy-expressions").display = True
        host = self.query_one("#personas-char-editor-visual-identity-host")
        host.display = False
        host.remove_children()
        self._sync_expression_slots_enabled()

    def _set_legacy_expression_authoring_enabled(self, enabled: bool) -> None:
        """Enable or disable every legacy expression mutation control."""

        for action in ("import", "export", "generate-all"):
            self.query_one(
                f"#personas-char-editor-expr-{action}", Button
            ).disabled = not enabled
        for state in EXPRESSION_IMAGE_STATES:
            for action in ("upload", "generate", "clear"):
                self.query_one(
                    f"#personas-char-editor-expr-{state}-{action}", Button
                ).disabled = not enabled

    async def show_visual_identity_pack(
        self, pack: VisualIdentityPackMetadata | None
    ) -> PersonasVisualIdentityPackWidget | None:
        """Mount a bound metadata browser, or preserve the legacy controls."""

        legacy = self.query_one("#personas-char-editor-legacy-expressions")
        host = self.query_one("#personas-char-editor-visual-identity-host", Container)
        await host.remove_children()
        legacy.display = pack is None
        host.display = pack is not None
        if pack is None:
            self._sync_expression_slots_enabled()
            return None
        browser = PersonasVisualIdentityPackWidget(pack)
        await host.mount(browser)
        return browser

    async def show_visual_identity_unavailable(self) -> Static:
        """Show a non-authoring state when binding metadata cannot be read."""

        self.query_one("#personas-char-editor-legacy-expressions").display = False
        self._set_legacy_expression_authoring_enabled(False)
        host = self.query_one("#personas-char-editor-visual-identity-host", Container)
        host.display = True
        await host.remove_children()
        status = Static("Unavailable")
        await host.mount(status)
        return status

    async def discard_visual_identity_pack(self, content: Widget | None) -> None:
        """Remove one stale mount without disturbing a newer editor session."""

        if content is None:
            return
        host = self.query_one("#personas-char-editor-visual-identity-host", Container)
        if content.parent is not host:
            return
        await content.remove()
        if not host.children:
            self._reset_visual_identity_browser()

    def set_avatar_image(self, image_data: bytes) -> None:
        """Stage avatar image bytes for persistence on the next Save.

        Args:
            image_data: Non-empty avatar image bytes selected by the upload flow.

        Raises:
            ValueError: If ``image_data`` is not non-empty bytes.
        """
        if not isinstance(image_data, bytes) or not image_data:
            raise ValueError("Avatar image data must be non-empty bytes.")
        self._character_data["image"] = image_data
        self._set_avatar_status_from_record()
        self._mark_dirty()
        # A discrete user action (upload flow) - validate immediately, no
        # debounce needed, so an oversized avatar's error appears at once.
        self._user_touched = True
        self._run_validation()

    def current_avatar_bytes(self) -> bytes | None:
        """Return the loaded record's embedded avatar bytes, if any.

        Returns:
            The ``image`` key's bytes, or ``None`` when absent or not a
            bytes-like value (e.g. the legacy ``avatar`` URL/path string,
            which this editor does not decode as an image).
        """
        data = self._character_data.get("image")
        return data if isinstance(data, (bytes, bytearray)) else None

    def has_unsaved_attachment(self) -> bool:
        """Return whether the real staged avatar differs from its saved baseline."""

        return self._attachment_snapshot() != self._loaded_attachment_snapshot

    def _attachment_snapshot(self) -> tuple[object | None, object | None]:
        return (self._character_data.get("image"), self._character_data.get("avatar"))

    def discard_unsaved_attachment(self) -> None:
        """Restore only the avatar bytes owned by this editor session."""

        image, avatar = self._loaded_attachment_snapshot
        for key, value in (("image", image), ("avatar", avatar)):
            if value is None:
                self._character_data.pop(key, None)
            else:
                self._character_data[key] = value
        self._set_avatar_status_from_record()

    def discard_unsaved_form(self) -> None:
        """Restore the raw baseline without restarting the visual identity session."""

        if self._loaded_snapshot is None:
            return
        fields = (
            ("name", Input, "value"),
            ("first-message", TextArea, "text"),
            ("description", TextArea, "text"),
            ("personality", TextArea, "text"),
            ("system-prompt", TextArea, "text"),
            ("scenario", TextArea, "text"),
            ("example-dialogue", TextArea, "text"),
            ("post-history", TextArea, "text"),
            ("creator-notes", TextArea, "text"),
            ("creator", Input, "value"),
            ("version", Input, "value"),
            ("tags", Input, "value"),
        )
        self._loading = True
        try:
            for (name, widget_type, attribute), value in zip(
                fields, self._loaded_snapshot[:-1], strict=True
            ):
                setattr(
                    self.query_one(f"#personas-char-editor-{name}", widget_type),
                    attribute,
                    value,
                )
            self._greetings = list(self._loaded_snapshot[-1])
            self._selected_greeting_index = None
            self._greeting_scratch_dirty = False
            self._area("greeting-edit").text = ""
            self._set_greeting_status("")
            self._render_greetings_table()
            self._sync_greeting_buttons()
            self.discard_unsaved_attachment()
        finally:
            self._loading = False
        self._dirty_posted = False
        self._user_touched = False
        self._refresh_prompt_preview()
        self.query_one("#personas-char-editor-validation", Static).update("")
        for fid in self._validated_field_ids():
            self.query_one(f"#{fid}").parent.remove_class(self._FIELD_ERROR_CLASS)

    # --- LLM-assisted generation -------------------------------------------------

    @staticmethod
    def generate_button_id(field: str) -> str | None:
        """Return the Generate button id for a contract field key.

        Args:
            field: Contract field key (e.g. ``"first_message"``).

        Returns:
            The button's DOM id, or ``None`` when the field is not generatable.
        """
        suffix = GENERATION_FIELD_SUFFIXES.get(field)
        return f"personas-char-editor-generate-{suffix}" if suffix else None

    @staticmethod
    def field_for_generate_button(button_id: str) -> str | None:
        """Return the contract field key a Generate button belongs to.

        Args:
            button_id: DOM id of the pressed button.

        Returns:
            The field key, or ``None`` when the id is not a field-generate
            button (the toolbar and preview buttons share the id prefix).
        """
        prefix = "personas-char-editor-generate-"
        if not button_id.startswith(prefix):
            return None
        suffix = button_id[len(prefix) :]
        for field, field_suffix in GENERATION_FIELD_SUFFIXES.items():
            if field_suffix == suffix:
                return field
        return None

    def set_generation_busy(self, field: str, busy: bool) -> None:
        """Disable a field's Generate button while its request is in flight.

        Args:
            field: Contract field key being generated.
            busy: Whether a request is running.
        """
        button_id = self.generate_button_id(field)
        if not button_id:
            return
        try:
            button = self.query_one(f"#{button_id}", Button)
        except Exception:
            return
        button.disabled = busy
        button.label = "Generating…" if busy else GENERATE_BUTTON_LABEL

    @property
    def generation_context_mode(self) -> str:
        """Active context mode for single-field generation."""
        return self._generation_context_mode

    @property
    def pending_generation_field(self) -> str | None:
        """Field key the visible preview belongs to, or None when idle."""
        return self._pending_generation_field

    @property
    def generation_preview_text(self) -> str:
        """Text currently shown in the generation preview."""
        try:
            return str(
                self.query_one(
                    "#personas-char-editor-generate-preview-text", Static
                ).renderable
            )
        except Exception:
            return ""

    def show_generation_preview(self, field: str, text: str) -> None:
        """Show generated text as a proposal for ``field``.

        The field itself is deliberately NOT written: a roleplay author may
        have spent real time on the existing text, so a generation is offered
        and only applied on Accept.

        Args:
            field: Contract field key the text was generated for.
            text: Generated field text.
        """
        if field not in GENERATION_FIELD_SUFFIXES:
            return
        self._pending_generation_field = field
        label = GENERATABLE_FIELDS.get(field, field)
        self.query_one("#personas-char-editor-generate-preview-title", Static).update(
            f"Generated {label} - review before applying"
        )
        self.query_one("#personas-char-editor-generate-preview-text", Static).update(
            text
        )
        self.query_one("#personas-char-editor-generate-preview").display = True

    def update_generation_preview(self, field: str, text: str) -> None:
        """Replace the preview text for an in-flight generation.

        Unlike ``show_generation_preview`` this is safe to call many times per
        second while streaming: it only rewrites the text, leaving the pending
        field and the panel's visibility alone, and ignores chunks that arrive
        for a field the author has already moved on from.

        Args:
            field: Field the streaming text belongs to.
            text: Accumulated text so far.
        """
        if self._pending_generation_field != field:
            return
        try:
            self.query_one(
                "#personas-char-editor-generate-preview-text", Static
            ).update(text)
        except Exception:
            return

    def clear_generation_preview(self) -> None:
        """Hide the preview and forget the pending field."""
        self._pending_generation_field = None
        try:
            self.query_one(
                "#personas-char-editor-generate-preview-text", Static
            ).update("")
            self.query_one("#personas-char-editor-generate-preview").display = False
        except Exception:
            return

    @property
    def concept_text(self) -> str:
        """Current text in the whole-character concept input."""
        try:
            return self.query_one("#personas-char-editor-concept", Input).value.strip()
        except Exception:
            return ""

    def set_concept_row_visible(self, visible: bool) -> None:
        """Show or hide the whole-character concept input."""
        try:
            self.query_one("#personas-char-editor-concept-row").display = visible
        except Exception:
            return
        if visible:
            try:
                self.query_one("#personas-char-editor-concept", Input).focus()
            except Exception:
                pass

    def apply_generated_character(self, fields: dict) -> list[str]:
        """Fill EMPTY fields from a generated character, leaving written ones.

        Filling a blank card must never overwrite work the author has already
        done, so a field with any content is skipped.

        Args:
            fields: Parsed field -> text mapping from the model.

        Returns:
            The field keys that were actually filled.
        """
        filled: list[str] = []
        name_value = str(fields.get("name") or "").strip()
        if name_value:
            try:
                name_input = self.query_one("#personas-char-editor-name", Input)
                if not name_input.value.strip():
                    name_input.value = name_value
                    filled.append("name")
            except Exception:
                pass
        for field, suffix in GENERATION_FIELD_SUFFIXES.items():
            text = str(fields.get(field) or "").strip()
            if not text:
                continue
            try:
                area = self._area(suffix)
            except Exception:
                continue
            if area.text.strip():
                continue
            area.text = text
            filled.append(field)
        if filled:
            self._user_touched = True
            self._refresh_prompt_preview()
        return filled

    @on(Button.Pressed, "#personas-char-editor-generate-whole")
    def _open_concept_row(self, event: Button.Pressed) -> None:
        event.stop()
        self.set_concept_row_visible(True)

    @on(Button.Pressed, "#personas-char-editor-concept-cancel")
    def _close_concept_row(self, event: Button.Pressed) -> None:
        event.stop()
        self.set_concept_row_visible(False)

    @on(Button.Pressed, "#personas-char-editor-generate-context")
    def _cycle_generation_context(self, event: Button.Pressed) -> None:
        event.stop()
        self._generation_context_mode = (
            "field_and_description"
            if self._generation_context_mode == "whole_character"
            else "whole_character"
        )
        event.button.label = _CONTEXT_MODE_LABELS[self._generation_context_mode]

    @on(Button.Pressed, "#personas-char-editor-generate-accept")
    def _accept_generation(self, event: Button.Pressed) -> None:
        event.stop()
        field = self._pending_generation_field
        if field is None:
            return
        suffix = GENERATION_FIELD_SUFFIXES[field]
        self._area(suffix).text = self.generation_preview_text
        # An accepted generation is an edit like any other, so Save must not be
        # skippable afterwards.
        self._user_touched = True
        self._refresh_prompt_preview()
        self.clear_generation_preview()

    @on(Button.Pressed, "#personas-char-editor-generate-discard")
    def _discard_generation(self, event: Button.Pressed) -> None:
        event.stop()
        self.clear_generation_preview()

    def set_avatar_thumbnail(self, renderable: object | None) -> None:
        """Mount a prepared avatar renderable, or clear to the text status.

        The screen owns decoding (off-thread, via ``ConsoleImageRenderCache``)
        and passes the finished renderable here; this method only mounts it -
        a rich renderable (e.g. ``rich_pixels.Pixels``) mounts inside a
        ``Static``, while a Textual widget (e.g. a ``textual_image`` graphics
        ``Image``) mounts directly.

        Args:
            renderable: The prepared renderable to display, or ``None`` to
                clear the thumbnail (leaving the text status as the sole
                avatar indicator).
        """
        holder = self.query_one("#personas-char-editor-avatar-thumb", Container)
        holder.remove_children()
        if renderable is None:
            holder.display = False
            status_widget = self.query_one("#personas-char-editor-avatar-status", Static)
            if str(status_widget.renderable) != "Avatar: generating…":
                self._set_avatar_status_from_record()
            else:
                self._sync_avatar_remove_button()
            return

        holder.display = True
        if isinstance(renderable, Widget):
            holder.mount(renderable)
            return
        from ...Utils.mosaic_render import explicit_cell_size

        # Explicit cell size from the baked renderable's grid: the Static
        # default width: 100% folds a full-width mosaic inside any narrower
        # (or padded) box, painting black continuation stripes (task-3793);
        # an explicit size degrades a future width mismatch to a crop.
        thumb = Static(renderable)
        grid_size = explicit_cell_size(renderable)
        if grid_size is not None:
            # ds-runtime: match the rendered image cell grid.
            thumb.set_styles(width=grid_size[0], height=grid_size[1])
        else:
            # Per explicit_cell_size's documented contract, fall back to the
            # box dimensions when the grid can't be read (e.g. rich_pixels
            # Pixels, which is baked for the box anyway) - same fallback as
            # ChatScreen._build_character_avatar_widget.
            thumb.add_class("w-24")
            thumb.add_class("h-10")
        holder.mount(thumb)

    def expression_character_id(self) -> int | None:
        """Return the loaded record's integer id, or ``None`` when unsaved.

        The expression-state images (``character_expression_images``, Task 1)
        are keyed on the character's row id, independent of the card's own
        optimistic-lock ``version`` - a brand-new, not-yet-saved character has
        no id to attach them to, which is what gates the upload/clear slots.
        """
        character_id = self._character_data.get("id")
        return character_id if isinstance(character_id, int) else None

    def _sync_expression_slots_enabled(self) -> None:
        """Enable the expression slots only for a saved character (has an id).

        Called from both ``_populate_form`` (a fresh load/new session) and
        ``mark_saved`` (a create-session's first Save, which is the moment an
        until-then-unsaved character gains its id).
        """
        enabled = self.expression_character_id() is not None
        self.query_one(PortraitPerformanceEditor).set_allowed(enabled)
        hint_text = "" if enabled else "Save the character to add expressions."
        self.query_one(
            "#personas-char-editor-expr-import", Button
        ).disabled = not enabled
        self.query_one(
            "#personas-char-editor-expr-export", Button
        ).disabled = not enabled
        self.query_one(
            "#personas-char-editor-expr-generate-all", Button
        ).disabled = not enabled
        for state in EXPRESSION_IMAGE_STATES:
            self.query_one(
                f"#personas-char-editor-expr-{state}-upload", Button
            ).disabled = not enabled
            self.query_one(
                f"#personas-char-editor-expr-{state}-generate", Button
            ).disabled = not enabled
            self.query_one(
                f"#personas-char-editor-expr-{state}-clear", Button
            ).disabled = not enabled
            self.query_one(f"#personas-char-editor-expr-{state}-hint", Static).update(
                hint_text
            )

    def set_expression_thumbnail(self, state: str, renderable: object | None) -> None:
        """Mount a prepared expression-slot renderable, or clear it.

        Mirrors ``set_avatar_thumbnail`` exactly, scoped to one state's thumb
        container; the screen owns decoding and passes the finished
        renderable here.

        Args:
            state: One of ``EXPRESSION_IMAGE_STATES``.
            renderable: The prepared renderable to display, or ``None`` to
                clear the thumbnail.
        """
        holder = self.query_one(f"#personas-char-editor-expr-{state}-thumb", Container)
        holder.remove_children()
        if renderable is None:
            holder.display = False
            return

        holder.display = True
        if isinstance(renderable, Widget):
            holder.mount(renderable)
            return
        from ...Utils.mosaic_render import explicit_cell_size

        # Explicit cell size from the baked renderable's grid - same
        # fold-into-stripes guard as set_avatar_thumbnail (task-3793).
        thumb = Static(renderable)
        grid_size = explicit_cell_size(renderable)
        if grid_size is not None:
            # ds-runtime: match the rendered image cell grid.
            thumb.set_styles(width=grid_size[0], height=grid_size[1])
        else:
            # Per explicit_cell_size's documented contract, fall back to the
            # box dimensions when the grid can't be read (e.g. rich_pixels
            # Pixels, which is baked for the box anyway) - same fallback as
            # ChatScreen._build_character_avatar_widget.
            thumb.add_class("w-24")
            thumb.add_class("h-10")
        holder.mount(thumb)

    def set_style_readout(self, text: str) -> None:
        """Update the "Style: {name}" / "Style: Custom" readout Static.

        Image-gen P3 Task 4: the screen owns resolving the picked style
        template (or falling back to "Custom" on cancel/none-picked); this
        method only mounts the finished text, mirroring
        ``set_avatar_thumbnail``/``set_expression_thumbnail``'s
        screen-decides/widget-mounts split.
        """
        self.query_one("#personas-char-editor-style-readout", Static).update(text)

    def validate(self) -> list[tuple[str, str, str]]:
        """Live per-field checks: name required, oversized avatar, blank greetings.

        Returns:
            ``(field_id, message, level)`` tuples, ``level`` in
            ``{"error", "warning"}``. Errors block Save (see
            ``_save_pressed``); warnings are informational only and never
            mark a row invalid.
        """
        findings: list[tuple[str, str, str]] = []
        if not self._input("name").value.strip():
            findings.append(("personas-char-editor-name", "required", "error"))
        avatar_bytes = self.current_avatar_bytes()
        if self._actor_pack_mode and avatar_bytes is None:
            findings.append(
                ("personas-char-editor-pack-status", "portrait required", "error")
            )
        if avatar_bytes is not None:
            from ...Character_Chat.character_avatar import (
                AVATAR_MAX_BYTES as PERSONAS_AVATAR_MAX_BYTES,
                AVATAR_MAX_SIZE_COPY as PERSONAS_AVATAR_MAX_SIZE_COPY,
            )

            if len(avatar_bytes) > PERSONAS_AVATAR_MAX_BYTES:
                findings.append(
                    (
                        "personas-char-editor-avatar-status",
                        f"image exceeds {PERSONAS_AVATAR_MAX_SIZE_COPY}",
                        "error",
                    )
                )
        for index, greeting in enumerate(self._greetings, start=1):
            if not greeting.strip():
                findings.append(
                    (
                        "personas-char-editor-greetings-table",
                        f"greeting {index} is blank",
                        "warning",
                    )
                )
        return findings

    _VALIDATION_FIELD_LABELS: dict[str, str] = {
        "personas-char-editor-name": "Name",
        "personas-char-editor-avatar-status": "Avatar",
        "personas-char-editor-pack-status": "Portrait",
        "personas-char-editor-greetings-table": "Greetings",
    }

    def _validated_field_ids(self) -> set[str]:
        """Field ids ``validate()`` can flag at ``error`` level.

        Only these are reconciled (marked/un-marked) by ``_run_validation``;
        greetings are warning-only and never toggle ``.is-invalid``.
        """
        return {
            "personas-char-editor-name",
            "personas-char-editor-avatar-status",
            "personas-char-editor-pack-status",
        }

    def _run_validation(self) -> list[tuple[str, str, str]]:
        """Compute findings, mark/un-mark offending rows, render the footer.

        Runs debounced on field change (``_schedule_validation``, wired into
        ``_field_changed``) and directly off discrete actions (avatar
        upload/remove, greeting mutations) and authoritatively at Save
        (``_save_pressed``), which blocks when any finding is
        ``level == "error"``.

        Display is gated on ``_user_touched``: a freshly-opened form
        (``load_character``/``new_character``) must not show errors before the
        user has actually interacted with it, so while untouched no row is
        marked invalid. The gated path deliberately leaves the footer text
        alone -- it is shared with the screen's blocked-save findings, and
        clearing it here erased them; ``load_character`` owns clearing it.

        Returns:
            The findings actually rendered - empty when gated by
            ``_user_touched`` (not the raw ``validate()`` output, since
            nothing was displayed in that case).
        """
        if not self._user_touched:
            for fid in self._validated_field_ids():
                self.query_one(f"#{fid}").parent.remove_class(self._FIELD_ERROR_CLASS)
            # Un-mark rows, but do NOT clear the footer. This runs debounced,
            # so clearing here wiped messages the footer's other writer owns --
            # notably the blocked-save findings the screen pushes via
            # `show_validation` -- and the blocker silently vanished while the
            # save stayed blocked. The freshly-opened case that motivated this
            # gate is already covered: `load_character` clears the footer
            # explicitly on every load.
            return []
        findings = self.validate()
        invalid_ids = {fid for fid, _msg, level in findings if level == "error"}
        for fid in self._validated_field_ids():
            row = self.query_one(f"#{fid}").parent
            row.set_class(fid in invalid_ids, self._FIELD_ERROR_CLASS)
        self._sync_avatar_remove_button()
        errors = tuple(
            f"{self._VALIDATION_FIELD_LABELS.get(fid, fid)}: {msg}"
            for fid, msg, level in findings
            if level == "error"
        )
        warnings = tuple(
            f"{self._VALIDATION_FIELD_LABELS.get(fid, fid)}: {msg}"
            for fid, msg, level in findings
            if level != "error"
        )
        self.show_validation(errors, warnings=warnings)
        return findings

    def _schedule_validation(self) -> None:
        """Debounce ``_run_validation`` so a burst of typing validates once."""
        if self._validation_timer is not None:
            self._validation_timer.stop()
        self._validation_timer = self.set_timer(
            self._VALIDATION_DEBOUNCE_SECONDS, self._run_validation
        )

    def show_validation(
        self,
        errors: tuple[str, ...],
        *,
        warnings: tuple[str, ...] = (),
    ) -> None:
        """Render screen-side and live validation errors/warnings in the footer.

        The footer Static is the single in-editor validation surface: the
        editor's own checks and the screen's ``_validate_character`` results
        (e.g. character_book errors) both land here. Empty tuples clear it.
        """
        validation = self.query_one("#personas-char-editor-validation", Static)
        sections: list[str] = []
        if errors:
            sections.append("Validation errors:\n" + "\n".join(errors))
        if warnings:
            sections.append("Warnings:\n" + "\n".join(warnings))
        validation.update("\n".join(sections))
        validation.set_class(bool(errors), "ds-text-error")
        validation.set_class(bool(warnings) and not errors, "ds-text-warning")

    def get_character_data(self) -> Dict[str, Any]:
        """Current form values, in the legacy editor's key structure.

        Starts from the loaded record copy (preserving ``id``/``version`` and
        unedited keys) and overrides the editor-owned keys. ``first_mes`` is
        the legacy alias the save path normalizes; when the loaded record also
        carried ``first_message`` it is kept in sync so the stale loaded value
        cannot win in the DB save.
        """
        data = dict(self._character_data)
        data["name"] = self._input("name").value
        data["description"] = self._area("description").text
        data["personality"] = self._area("personality").text
        data["scenario"] = self._area("scenario").text
        message_example = self._area("example-dialogue").text
        data["message_example"] = message_example
        if "mes_example" in data:
            data["mes_example"] = message_example
        first_message = self._area("first-message").text
        data["first_mes"] = first_message
        if "first_message" in data:
            data["first_message"] = first_message
        data["creator_notes"] = self._area("creator-notes").text
        data["system_prompt"] = self._area("system-prompt").text
        data["post_history_instructions"] = self._area("post-history").text
        data["creator"] = self._input("creator").value
        # Empty/whitespace Version falls back to the new_character default.
        version = self._input("version").value
        data["character_version"] = version if version.strip() else "1.0"
        # Each greeting is a discrete list entry (never blob-joined/split), so
        # this is always the exact, byte-identical list - including any
        # embedded newlines within a single greeting.
        data["alternate_greetings"] = list(self._greetings)
        data["tags"] = [
            tag.strip() for tag in self._input("tags").value.split(",") if tag.strip()
        ]
        return data

    def sync_attached_dictionaries(
        self, chat_dictionaries: list, new_version: int
    ) -> None:
        """Patch the loaded base after an out-of-band dictionary attach/detach.

        Updates only ``extensions['chat_dictionaries']`` and ``version`` on the
        base copy the Save path starts from, so an instant attach is neither
        clobbered by a later Save nor forces a version conflict — and the user's
        in-progress form edits are left untouched. No-op when no character is
        loaded (empty base).
        """
        if not self._character_data:
            return
        ext = self._character_data.get("extensions")
        if not isinstance(ext, dict):
            ext = {}
        ext["chat_dictionaries"] = list(chat_dictionaries)
        self._character_data["extensions"] = ext
        self._character_data["version"] = new_version

    def sync_attached_world_books(
        self, character_world_books: list, new_version: int
    ) -> None:
        """Patch the loaded base after an out-of-band world-book attach/detach.

        Updates only ``extensions['character_world_books']`` and ``version`` on
        the base copy the Save path starts from, so an instant attach is neither
        clobbered by a later Save nor forces a version conflict. No-op when no
        character is loaded (empty base).
        """
        if not self._character_data:
            return
        ext = self._character_data.get("extensions")
        if not isinstance(ext, dict):
            ext = {}
        ext[CHARACTER_WORLD_BOOKS_KEY] = list(character_world_books)
        self._character_data["extensions"] = ext
        self._character_data["version"] = new_version

    # ===== Internals =====

    def _form_snapshot(self) -> tuple:
        """Raw field values, for change detection (cheap, no parsing)."""
        return (
            self._input("name").value,
            self._area("first-message").text,
            self._area("description").text,
            self._area("personality").text,
            self._area("system-prompt").text,
            self._area("scenario").text,
            self._area("example-dialogue").text,
            self._area("post-history").text,
            self._area("creator-notes").text,
            self._input("creator").value,
            self._input("version").value,
            self._input("tags").value,
            tuple(self._greetings),
        )

    def _set_advanced_open(self, open_: bool) -> None:
        """Show/hide the Advanced section and keep the toggle label in sync."""
        self.query_one("#personas-char-editor-advanced").display = open_
        self.query_one("#personas-char-editor-advanced-toggle", Button).label = (
            "Advanced ▾" if open_ else "Advanced ▸"
        )

    def has_avatar_image(self) -> bool:
        """True when the editor holds any avatar image data (embedded bytes
        or a legacy URL/path string).

        Factored out of ``_set_avatar_status_from_record`` (task-563 AC3):
        the screen reuses this same truthiness check to decide whether a
        Generate-all sweep would overwrite an existing avatar and needs to
        confirm first.
        """
        return bool(
            self._character_data.get("image") or self._character_data.get("avatar")
        )

    def _sync_avatar_remove_button(self) -> None:
        """Disable Remove with a reason tooltip whenever no avatar is present."""
        has_avatar = self.has_avatar_image()
        remove_btn = self.query_one("#personas-char-editor-avatar-remove", Button)
        remove_btn.disabled = not has_avatar
        remove_btn.tooltip = None if has_avatar else "No avatar to remove."

    def _set_avatar_status_from_record(self) -> None:
        has_avatar = self.has_avatar_image()
        if not has_avatar:
            status_text = "Avatar: none"
        elif self.has_unsaved_attachment():
            status_text = "Avatar: staged (save to persist)"
        else:
            status_text = "Avatar: embedded"
        self.query_one("#personas-char-editor-avatar-status", Static).update(
            status_text
        )
        self._sync_avatar_remove_button()
        if self.is_mounted:
            self._sync_actor_pack_mode()

    def _refresh_prompt_preview(self) -> None:
        """Update the composed prompt & macro preview and {{persona}} warning."""
        if not self.is_mounted:
            return
        from ...Character_Chat.Character_Chat_Lib import (
            compose_character_card_template,
            replace_placeholders,
        )

        char_name = self._input("name").value.strip() or "Character"
        system_prompt = self._area("system-prompt").text
        personality = self._area("personality").text
        description = self._area("description").text
        scenario = self._area("scenario").text
        example_dialogue = self._area("example-dialogue").text
        post_history = self._area("post-history").text
        first_message = self._area("first-message").text
        creator_notes = self._area("creator-notes").text

        all_fields = (
            system_prompt,
            personality,
            description,
            scenario,
            example_dialogue,
            post_history,
            first_message,
            creator_notes,
            *self._greetings,
        )
        has_persona_macro = any("{{persona}}" in field for field in all_fields)
        self.query_one("#personas-char-editor-macro-warning", Static).display = (
            has_persona_macro
        )

        template = compose_character_card_template(
            name=char_name,
            system_prompt=system_prompt,
            personality=personality,
            description=description,
            scenario=scenario,
            message_example=example_dialogue,
            post_history_instructions=post_history,
        )
        resolved_system = replace_placeholders(template, char_name, "User")
        resolved_first = (
            replace_placeholders(first_message, char_name, "User")
            if first_message.strip()
            else ""
        )

        order_line = (
            "Order: System prompt -> Personality -> Description -> Scenario -> "
            "Example dialogue -> Post-history instructions | "
            f"{{{{char}}}} = {char_name}, {{{{user}}}} = User"
        )
        self.query_one("#personas-char-editor-prompt-preview-order", Static).update(
            order_line
        )
        body_parts = [
            resolved_system
            if resolved_system
            else "(Empty — Console falls back to 'Stay in character.')"
        ]
        if resolved_first:
            body_parts.append(f"First message (opening reply):\n{resolved_first}")
        self.query_one("#personas-char-editor-prompt-preview-body", Static).update(
            "\n\n".join(body_parts)
        )

    def set_expression_generating(self, state: str, busy: bool) -> None:
        """Show/clear the in-slot "Generating…" affordance for one
        expression state (task-563 AC2; spec §1 promised this).

        Overwrites the same Static ``_sync_expression_slots_enabled`` uses
        for the "Save the character…" hint. Clearing recomputes that same
        enabled/disabled default from scratch rather than restoring a
        remembered value, so it self-heals regardless of call order (and a
        stale clear that lands after a genuine character switch just
        re-asserts whatever the CURRENTLY loaded character's real hint
        already is, touching only this one state's Static - never a
        sibling's).

        Args:
            state: One of ``EXPRESSION_IMAGE_STATES``.
            busy: ``True`` to show "Generating…", ``False`` to restore the
                normal hint text.
        """
        hint = self.query_one(f"#personas-char-editor-expr-{state}-hint", Static)
        if busy:
            hint.update("Generating…")
            return
        enabled = self.expression_character_id() is not None
        hint.update("" if enabled else "Save the character to add expressions.")

    def set_avatar_generating(self, busy: bool) -> None:
        """Show/clear the avatar row's "Generating…" affordance (task-563
        AC2). Mirrors ``set_expression_generating``: clearing recomputes the
        real status from ``_set_avatar_status_from_record`` rather than
        restoring a remembered value.
        """
        if busy:
            self.query_one("#personas-char-editor-avatar-status", Static).update(
                "Avatar: generating…"
            )
            return
        self._set_avatar_status_from_record()

    def _mark_dirty(self) -> None:
        if self._loading or self._dirty_posted or self._loaded_snapshot is None:
            return
        self._dirty_posted = True
        self.post_message(EditorContentChanged())

    # ===== Alternate greetings (widget-local list editor) =====

    @staticmethod
    def _greeting_preview(text: str) -> str:
        """First-line, truncated preview for the greetings table row."""
        first = (text or "").splitlines()[0] if text else ""
        return (first[:60] + "…") if len(first) > 60 or "\n" in (text or "") else first

    def _render_greetings_table(self) -> None:
        table = self.query_one("#personas-char-editor-greetings-table", DataTable)
        table.clear()
        for i, greeting in enumerate(self._greetings):
            # TASK-34400: a str cell parses as markup; greetings are card text.
            table.add_row(Text(self._greeting_preview(greeting)), key=str(i))

    def _set_greeting_status(self, message: str) -> None:
        status = self.query_one("#personas-char-editor-greeting-status", Static)
        status.update(message)
        status.display = bool(message)

    def _sync_greeting_buttons(self) -> None:
        """Disable greeting actions that cannot apply and explain why."""
        idx = self._selected_greeting_index
        count = len(self._greetings)
        has_selection = idx is not None and 0 <= idx < count

        update_btn = self.query_one("#personas-char-editor-greeting-update", Button)
        update_btn.disabled = not has_selection
        update_btn.tooltip = None if has_selection else "Select a greeting to update."

        delete_btn = self.query_one("#personas-char-editor-greeting-delete", Button)
        delete_btn.disabled = not has_selection
        delete_btn.tooltip = None if has_selection else "Select a greeting to delete."

        can_up = has_selection and idx is not None and idx > 0
        up_btn = self.query_one("#personas-char-editor-greeting-move-up", Button)
        up_btn.disabled = not can_up
        if can_up:
            up_btn.tooltip = None
        elif not has_selection:
            up_btn.tooltip = "Select a greeting to move."
        else:
            up_btn.tooltip = "Already at the top."

        can_down = has_selection and idx is not None and idx < count - 1
        down_btn = self.query_one("#personas-char-editor-greeting-move-down", Button)
        down_btn.disabled = not can_down
        if can_down:
            down_btn.tooltip = None
        elif not has_selection:
            down_btn.tooltip = "Select a greeting to move."
        else:
            down_btn.tooltip = "Already at the bottom."

    def _load_greeting_into_edit(self, index: int) -> None:
        if 0 <= index < len(self._greetings):
            self.query_one(
                "#personas-char-editor-greeting-edit", TextArea
            ).text = self._greetings[index]
            self._greeting_scratch_dirty = False
            self._set_greeting_status("")

    def _select_greeting_row(self, index: int) -> None:
        """Move the table cursor to ``index`` after a mutation's re-render.

        ``_render_greetings_table`` clears and rebuilds the table, which
        resets DataTable's own cursor to row 0 and posts an async
        ``RowHighlighted(row=0)`` that would otherwise clobber the intended
        selection once the message queue drains. Explicitly re-issuing
        ``move_cursor`` here posts a second, later message that wins.
        """
        if 0 <= index < len(self._greetings):
            self._selected_greeting_index = index
            self._sync_greeting_buttons()
            self.query_one(
                "#personas-char-editor-greetings-table", DataTable
            ).move_cursor(row=index)

    def _greetings_add(self, text: str = "") -> None:
        self._greetings.append(text)
        self._greeting_scratch_dirty = False
        self._set_greeting_status("")
        self._render_greetings_table()
        self._sync_greeting_buttons()
        self._refresh_prompt_preview()
        self._mark_dirty()
        # A discrete user action (Add button) - validate immediately, no
        # debounce, so a blank-greeting warning appears at once.
        self._user_touched = True
        self._run_validation()

    def _greetings_update(self, index: int, text: str) -> None:
        if 0 <= index < len(self._greetings):
            self._greetings[index] = text
            self._greeting_scratch_dirty = False
            self._set_greeting_status("")
            self._render_greetings_table()
            # Same race as Add/Move: re-render resets the DataTable cursor and
            # queues an async RowHighlighted(row=0). Re-select the row that was
            # actually updated so the edit box keeps showing it (not row 0's
            # text), and so a follow-up Update commits to the right entry.
            self._select_greeting_row(index)
            self._refresh_prompt_preview()
            self._mark_dirty()
            self._user_touched = True
            self._run_validation()

    def _greetings_delete(self, index: int) -> None:
        if 0 <= index < len(self._greetings):
            del self._greetings[index]
            self._greeting_scratch_dirty = False
            self._set_greeting_status("")
            self._render_greetings_table()
            if self._greetings:
                # Select the surviving neighbor at the same position (or the
                # new last row if we deleted the tail) so the async
                # RowHighlighted(row=0) queued by the re-render above doesn't
                # silently revert the selection/edit box to row 0.
                new_index = min(index, len(self._greetings) - 1)
                self._select_greeting_row(new_index)
            else:
                # No rows left means no async RowHighlighted will ever fire to
                # clobber this, so it's safe to set the empty state directly.
                self._selected_greeting_index = None
                self.query_one(
                    "#personas-char-editor-greeting-edit", TextArea
                ).text = ""
                self._sync_greeting_buttons()
            self._refresh_prompt_preview()
            self._mark_dirty()
            self._user_touched = True
            self._run_validation()

    def _greetings_move(self, index: int, offset: int) -> None:
        j = index + offset
        if 0 <= index < len(self._greetings) and 0 <= j < len(self._greetings):
            self._greetings[index], self._greetings[j] = (
                self._greetings[j],
                self._greetings[index],
            )
            self._greeting_scratch_dirty = False
            self._set_greeting_status("")
            self._render_greetings_table()
            self._sync_greeting_buttons()
            self._mark_dirty()
            self._user_touched = True
            self._run_validation()

    # ===== Events =====

    @on(Input.Changed)
    @on(TextArea.Changed)
    def _field_changed(self, event: Input.Changed | TextArea.Changed) -> None:
        """Announce the first real user modification of the session.

        All Inputs/TextAreas that bubble here are this editor's own fields,
        EXCEPT the alternate-greetings edit TextArea: that one is a scratch
        field for staging a single greeting's text (populated on row
        selection, committed via the Add/Update buttons which call
        ``_mark_dirty`` directly) and must not itself feed dirty detection -
        merely selecting a row would otherwise spuriously dirty the editor.

        Programmatic population also fires Changed; those events either land
        while ``_loading`` is set or (the usual case, since Textual posts them
        asynchronously) after ``load_character`` returned, where the snapshot
        comparison filters them out because the form still matches what was
        loaded. Paste and undo also fire Changed, so the comparison covers
        them too.
        """
        if (
            isinstance(event, TextArea.Changed)
            and event.text_area.id == "personas-char-editor-greeting-edit"
        ):
            idx = self._selected_greeting_index
            expected = (
                self._greetings[idx]
                if (idx is not None and 0 <= idx < len(self._greetings))
                else ""
            )
            self._greeting_scratch_dirty = event.text_area.text != expected
            if not self._greeting_scratch_dirty:
                self._set_greeting_status("")
            return
        if (
            isinstance(event, Input.Changed)
            and event.input.id == "personas-char-editor-concept"
        ):
            # The whole-character concept box is scratch, exactly like the
            # greetings edit area above: it stages a prompt, not card content.
            # Beyond dirty detection it must not reach `_schedule_validation`
            # either -- a debounced re-validation on a freshly-opened form
            # renders nothing (the `_user_touched` gate) and so CLEARS the
            # validation footer a blocked save had just written into it.
            return
        # Same condition _mark_dirty ultimately gates on (minus _dirty_posted,
        # which only suppresses the once-per-session announcement, not the
        # touched flag): a genuine edit, not the programmatic-population
        # Changed events load_character/new_character trigger.
        if (
            not self._loading
            and self._loaded_snapshot is not None
            and self._form_snapshot() != self._loaded_snapshot
        ):
            self._user_touched = True
        self._refresh_prompt_preview()
        self._schedule_validation()
        if self._loading or self._dirty_posted or self._loaded_snapshot is None:
            return
        if self._form_snapshot() == self._loaded_snapshot:
            return
        self._mark_dirty()

    @on(DataTable.RowSelected, "#personas-char-editor-greetings-table")
    def _greeting_row_selected(self, event: DataTable.RowSelected) -> None:
        event.stop()
        if event.row_key is not None and event.row_key.value is not None:
            self._selected_greeting_index = int(event.row_key.value)
            self._load_greeting_into_edit(self._selected_greeting_index)
            self._sync_greeting_buttons()

    @on(DataTable.RowHighlighted, "#personas-char-editor-greetings-table")
    def _greeting_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        # Arrow-key navigation only fires RowHighlighted (not RowSelected), so
        # without this the edit TextArea would silently keep stale content
        # from a prior row while _selected_greeting_index tracks the cursor.
        # Protect uncommitted scratch edits: warn and keep the edit intact
        # until the user clicks Update/Add or explicitly presses Enter.
        event.stop()
        if event.row_key is not None and event.row_key.value is not None:
            new_index = int(event.row_key.value)
            prev_index = self._selected_greeting_index
            if (
                self._greeting_scratch_dirty
                and prev_index is not None
                and prev_index != new_index
                and 0 <= prev_index < len(self._greetings)
            ):
                self._set_greeting_status(
                    f"Uncommitted edit for greeting {prev_index + 1} — click "
                    "Update or Add to save, or press Enter on another row to discard."
                )
                return
            self._selected_greeting_index = new_index
            self._load_greeting_into_edit(new_index)
            self._sync_greeting_buttons()

    @on(Button.Pressed, "#personas-char-editor-greeting-add")
    def _greeting_add_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        text = self.query_one("#personas-char-editor-greeting-edit", TextArea).text
        self._greetings_add(text)
        self._select_greeting_row(len(self._greetings) - 1)

    @on(Button.Pressed, "#personas-char-editor-greeting-update")
    def _greeting_update_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self._selected_greeting_index is None:
            return
        text = self.query_one("#personas-char-editor-greeting-edit", TextArea).text
        self._greetings_update(self._selected_greeting_index, text)

    @on(Button.Pressed, "#personas-char-editor-greeting-delete")
    def _greeting_delete_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self._selected_greeting_index is None:
            return
        # _greetings_delete now selects the surviving neighbor (or clears the
        # edit box if the list is empty) itself, so it must not be
        # unconditionally overwritten here afterward.
        self._greetings_delete(self._selected_greeting_index)

    @on(Button.Pressed, "#personas-char-editor-greeting-move-up")
    def _greeting_move_up_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self._selected_greeting_index is None:
            return
        target = self._selected_greeting_index - 1
        if 0 <= target < len(self._greetings):
            self._greetings_move(self._selected_greeting_index, -1)
            self._select_greeting_row(target)

    @on(Button.Pressed, "#personas-char-editor-greeting-move-down")
    def _greeting_move_down_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self._selected_greeting_index is None:
            return
        target = self._selected_greeting_index + 1
        if 0 <= target < len(self._greetings):
            self._greetings_move(self._selected_greeting_index, 1)
            self._select_greeting_row(target)

    @on(Button.Pressed, "#personas-char-editor-advanced-toggle")
    def _toggle_advanced(self, event: Button.Pressed) -> None:
        event.stop()
        self._set_advanced_open(
            not self.query_one("#personas-char-editor-advanced").display
        )

    @on(Button.Pressed, "#personas-char-editor-avatar-upload")
    def _upload_avatar_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(CharacterImageUploadRequested())

    @on(Button.Pressed, "#personas-char-editor-avatar-remove")
    def _remove_avatar_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(CharacterImageRemoveRequested())

    @on(Button.Pressed, "#personas-char-editor-avatar-generate")
    def _generate_avatar_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(CharacterAvatarGenerateRequested())

    @staticmethod
    def _expression_state_from_button_id(
        button_id: str | None, *, suffix: str
    ) -> str | None:
        """Recover the ``state`` a per-slot upload/clear button id encodes.

        Ids follow ``personas-char-editor-expr-{state}-{suffix}``; used by
        the two class-selector handlers below instead of six near-duplicate
        per-state handlers.
        """
        prefix = "personas-char-editor-expr-"
        if (
            not button_id
            or not button_id.startswith(prefix)
            or not button_id.endswith(suffix)
        ):
            return None
        state = button_id[len(prefix) : -len(suffix)]
        return state if state in EXPRESSION_IMAGE_STATES else None

    @on(Button.Pressed, ".personas-char-editor-expr-upload")
    def _expression_upload_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        state = self._expression_state_from_button_id(event.button.id, suffix="-upload")
        if state is not None:
            self.post_message(CharacterExpressionUploadRequested(state))

    @on(Button.Pressed, ".personas-char-editor-expr-generate")
    def _expression_generate_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        state = self._expression_state_from_button_id(
            event.button.id, suffix="-generate"
        )
        if state is not None:
            self.post_message(CharacterExpressionGenerateRequested(state))

    @on(Button.Pressed, ".personas-char-editor-expr-clear")
    def _expression_clear_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        state = self._expression_state_from_button_id(event.button.id, suffix="-clear")
        if state is not None:
            self.post_message(CharacterExpressionClearRequested(state))

    @on(Button.Pressed, "#personas-char-editor-expr-generate-all")
    def _expression_generate_all_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(CharacterExpressionGenerateAllRequested())

    @on(Button.Pressed, "#personas-char-editor-style-pick")
    def _style_pick_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(CharacterExpressionStylePickRequested())

    @on(Button.Pressed, "#personas-char-editor-expr-import")
    def _expression_set_import_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(CharacterExpressionSetImportRequested())

    @on(Button.Pressed, "#personas-char-editor-expr-export")
    def _expression_set_export_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(CharacterExpressionSetExportRequested())

    @on(Button.Pressed, "#personas-char-editor-save")
    def _save_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        # Save is itself a user action: authoritatively validate even an
        # untouched blank form (clicking Save with nothing else edited must
        # still block + mark the offending field).
        self._user_touched = True
        if any(level == "error" for _fid, _msg, level in self._run_validation()):
            return
        self.post_message(
            CharacterSaveRequested(
                self.get_character_data(), submitted_snapshot=self._form_snapshot()
            )
        )

    @on(Button.Pressed, "#personas-char-editor-cancel")
    def _cancel_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(CharacterEditorCancelled())


__all__ = ["PersonasCharacterEditorWidget"]
