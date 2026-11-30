"""Whether the live Settings screen holds work no save has kept (TASK-41049).

``SettingsScreen.has_unsaved_editor_state`` asks here for the backup probe
(``Backup_Recovery/unsaved_editors.py``): a wrong "nothing unsaved" loses the
user's work, a wrong "unsaved" or "unknown" blocks their backup. Everything
here only reads, on the screen's own thread, from memory: no await, no disk,
no database, no message posted.

``PANES`` names every category. One that is missing, or a control in a pane
that no row below accounts for, is unknown (``TypeError``), never clean.

Filters and pickers are view state, as the probe's retained check already
treats ``category_search_query`` and ``mcp_hub_view_state``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING, Any

from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widget import Widget
from textual.widgets import (
    Checkbox,
    Input,
    OptionList,
    RadioButton,
    Select,
    SelectionList,
    Switch,
    TextArea,
)

from ...Backup_Recovery.unsaved_editors import (
    is_settings_panel_state,
    settings_drafts_dirty,
    speech_snapshot_dirty,
)
from ...state.settings_config_models import SettingsCategoryId

if TYPE_CHECKING:
    from ..Screens.settings_screen import SettingsScreen

#: The controls a user edits a value in. A list's highlight is no edit.
EDITABLE = (Input, TextArea, Select, SelectionList, Switch, Checkbox, RadioButton)

#: Worker groups that write what the user already committed. Until one ends,
#: its outcome is unknown. A test sorts every group of every module a Settings
#: pane is built from into this set or its own list of the others.
SAVE_WORKER_GROUPS = frozenset(
    {
        "mcp-adv-open",
        "mcp-adv-reveal",
        "mcp-adv-run",
        "mcp-builtin-flag",
        "mcp-profile-delete",
        "mcp-profile-import",
        "mcp-profile-save",
        "mcp-recovery-confirm",
        "mcp-server-mutation",
        "mcp-tool-gate",
        "mcp-tool-test-execute",
        "mcp-tools-local-enabled",
        "mcp-tools-workspace-root",
        "personal-context-export-write",
        "personal-context-mutation",
        "personal-context-proposal-review",
        "personal-context-review-coordinator",
        "project-index-action",
        "raw-config-action",
        "raw-config-replace",
        "settings-audio-cpp-model-library-result",
        "settings-audio-cpp-package-save-validation",
        "settings-briefing-schedules-gate",
        "settings-console-capture",
        "settings-console-instant-toggles",
        "settings-custom-endpoints",
        "settings-disable-canvas",
        "settings-dreams",
        "settings-dreams-toggle",
        "settings-dreams-topic-write",
        "settings-encryption-action",
        "settings-guardian",
        "settings-hooks-save",
        "settings-internal-prompt-save",
        "settings-local-model-confirm",
        "settings-model-discovery-save",
        "settings-notes-adoption",
        "settings-openai-reconnect-confirm",
        "settings-permission-summary",
        "settings-rag-profile-crud",
        "settings-rag-set-active",
        "settings-runtime-source-switch",
        "settings-save-appearance",
        "settings-save-console-behavior",
        "settings-save-image-gen",
        "settings-save-library-rag",
        "settings-save-raw-cli",
        "settings-save-storage",
        "settings-save-video-gen",
        "settings-session-summary-save",
        "settings-snapshot-revert",
        "settings-snapshot-save",
        "settings-splash-save",
        "settings-ssh-add",
        "settings-theme-file-action",
        "settings-theme-use",
        "settings-tool-pack-export",
        "settings-tool-pack-import",
        "settings-tool-pack-remove",
        "settings-workspace-archive",
        "settings-workspace-assistant-apply",
        "settings-workspace-restore",
        "settings-workspace-undo",
        "web-search-revert",
        "web-search-save",
    }
)


def value_of(control: Widget) -> Any:
    """What an editable control shows now."""
    if isinstance(control, TextArea):
        return control.text
    if isinstance(control, SelectionList):
        return tuple(control.selected)
    value = control.value
    return value.strip() if isinstance(value, str) else value


def form_values(region: Widget) -> dict[str, Any]:
    """Every identified control below ``region`` and what it shows.

    ``SettingsRegion`` keeps this from each build, so a form that nothing
    stages (it is read when its button or Enter is pressed) has a baseline.
    """
    return {
        control.id: value_of(control)
        for control in region.query("*").results(EDITABLE)
        if control.id
    }


@dataclass(frozen=True)
class Pane:
    """How a category's pane holds its edits; patterns match control ids."""

    #: The Changed handler stages it (or applies it at once): the screen's
    #: drafts, the save in flight or ``check`` answer for it once that message
    #: arrived.
    staged: tuple[str, ...] = ()
    #: Read only when a button or Enter is pressed: compared with its build.
    form: tuple[str, ...] = ()
    #: Filters and pickers: no unsaved value.
    view: tuple[str, ...] = ()
    #: Widgets that own their edits and answer for them; their controls need
    #: no row. An id must be there; a type may be there any number of times.
    owners: tuple[str, ...] = ()
    #: A check of its own, run with the screen; True is unsaved.
    check: Callable[[SettingsScreen], bool] | None = None


#: The category search, on every pane.
_SCREEN_VIEW = ("settings-category-search",)


def _overview_card(screen: SettingsScreen) -> bool:
    if type(screen.query_one("#settings-overview-card", Vertical)) is not Vertical:
        raise TypeError("unknown overview control")
    return False


def _storage_form(screen: SettingsScreen) -> bool:
    from ..Screens.settings_storage_defaults import STORAGE_FIELD_LABELS

    values = type(screen)._storage_loaded_values(screen)
    if set(values) != set(STORAGE_FIELD_LABELS):
        raise TypeError("unknown storage form")
    for key, value in values.items():
        selector = type(screen)._storage_field_selector(screen, key)
        control = screen.query_one(selector, Input)
        if type(control) is not Input:
            raise TypeError("unknown storage control")
        if control.value != str(value):
            return True
    return False


def _speech_panel(screen: SettingsScreen) -> bool:
    from ...Widgets.Settings_Widgets.speech_tts_settings_panel import (
        SpeechTTSSettingsPanel,
    )

    panel = screen.query_one("#settings-speech-tts-panel", SpeechTTSSettingsPanel)
    if panel.audio_cpp_result_cleanup_pending():
        raise TypeError("speech model cleanup unresolved")
    return panel.has_unsaved_changes()


def _profile_panel(screen: SettingsScreen) -> bool:
    return screen.query_one(
        "#personal-context-settings-panel"
    ).has_unsaved_editor_state()


def _provider_rows(screen: SettingsScreen) -> bool:
    """Snapshot preferences as shown, and a Custom ID being typed."""
    snapshot = (
        screen.query_one("#settings-snapshot-enabled", Checkbox).value,
        screen.query_one("#settings-snapshot-keep", Input).value,
    )
    if snapshot != screen._snapshot_preferences_raw:
        return True
    picker = screen.query_one("#settings-model-picker")
    if not picker.custom_mode:
        return False  # its field only searches
    # The field is ahead of the adapter by what it has not delivered, and by
    # an id the picker refuses, which reaches neither the adapter nor a draft.
    field = picker.query_one("#model-search-picker-input", Input)
    if value_of(field) != value_of(screen.query_one("#settings-model-value", Input)):
        return True
    if not _delivered(field, screen):
        raise TypeError("a settings edit is not delivered yet")
    return False


def _models_to_add(screen: SettingsScreen) -> bool:
    """Discovered models ticked and not in the saved list yet."""
    ticked = screen._model_discovery_selected_model_ids
    if not ticked:
        return False
    saved = screen._provider_saved_model_ids(screen._provider_widget_value())
    return not ticked <= {
        model.model_id.strip()
        for model in screen._model_discovery_models
        if screen._discovered_model_is_saved(model, saved)
    }


def _capture_controls(screen: SettingsScreen) -> bool:
    """Exchange capture waits for its own Apply button."""
    policy = screen._console_capture_policy
    if screen._console_capture_applying:
        raise TypeError("exchange capture settings are being applied")
    return (
        screen.query_one("#settings-console-exchange-capture-enabled", Checkbox).value,
        screen.query_one("#settings-console-exchange-capture-detail", Select).value,
        screen.query_one("#settings-console-trace-pii-redaction", Checkbox).value,
        screen.query_one("#settings-console-trace-viewer-profile", Select).value,
    ) != (
        policy.enabled,
        policy.detail.value,
        getattr(policy, "pii_redaction_enabled", False),
        getattr(policy, "viewer_profile", "safe"),
    )


def _advanced_payload(screen: SettingsScreen) -> bool:
    return screen.query_one("#mcp-hub-inspector").has_unsaved_payload()


_C = SettingsCategoryId
#: No category has an answer by default: one added without a row is unknown.
PANES: dict[SettingsCategoryId, Pane] = {
    # No editable control in the pane: buttons that act at once, and read-only
    # rows. A control added to one of these is unknown until it gets a row.
    **dict.fromkeys(
        (
            _C.TOOL_PROFILES,
            _C.ARTIFACTS,
            _C.PERSONAS,
            _C.SKILLS,
            _C.SCHEDULES,
            _C.WATCHLISTS,
            _C.GUARDIAN,
            _C.WORKFLOWS,
            _C.ACP_DEFAULTS,
            _C.DIAGNOSTICS,
            _C.ABOUT,
        ),
        Pane(),
    ),
    _C.OVERVIEW: Pane(form=("settings-notes-adoption-new-name",), check=_overview_card),
    _C.PROVIDERS_MODELS: Pane(
        staged=(
            "settings-provider-*",
            "settings-model-*",
            "settings-mc-*",
            "settings-snapshot-*",
            "settings-session-summary-enabled",
            "settings-discovered-models-list",
        ),
        # A manual id no provider answers to stages nothing.
        form=(
            "settings-provider-manual-value",
            "settings-session-summary-duration",
            "settings-cep-*",
        ),
        view=("settings-provider-search", "model-search-picker-input"),
        check=_provider_rows,
    ),
    _C.WEB_SEARCH: Pane(
        view=("web-search-backend",), owners=("#settings-web-search-panel",)
    ),
    _C.SPEECH_TTS: Pane(
        staged=("settings-speech-*",),
        view=("settings-speech-configure-provider",),
        check=_speech_panel,
    ),
    _C.APPEARANCE: Pane(staged=("settings-appearance-*",)),
    _C.THEME: Pane(
        view=("settings-theme-filter", "settings-theme-preset-target"),
        owners=("#settings-theme-editor",),
    ),
    _C.SPLASH_SCREEN: Pane(owners=("#settings-splash-screen-viewer",)),
    _C.STORAGE: Pane(staged=("settings-storage-*",), check=_storage_form),
    _C.WORKSPACES: Pane(
        view=("settings-workspaces-show-archived",),
        form=("settings-workspace-*",),
        owners=("ProjectIndexBindingCard",),
    ),
    _C.TOOLS: Pane(
        staged=("mcp-builtin-*", "mcp-adv-payload"),
        view=(
            "mcp-rail-*",
            "mcp-tools-filter-*",
            "mcp-perm-tool-profile",
            "mcp-perm-filter-text",
            "mcp-audit-filter-*",
            "mcp-adv-section-select",
            "mcp-adv-action-select",
        ),
        owners=("#mcp-mode-canvas-tools",),
        check=_advanced_payload,
    ),
    _C.PRIVACY_SECURITY: Pane(staged=("settings-canvas-*", "settings-raw-cli-permitted")),
    _C.NETWORK: Pane(staged=("settings-network-*",)),
    _C.PERSONAL_CONTEXT: Pane(
        staged=("personal-context-authority-*",),
        view=("personal-context-scope-filter", "personal-context-interview-mode"),
        check=_profile_panel,
    ),
    _C.CONSOLE_BEHAVIOR: Pane(
        staged=(
            "settings-console-*",
            "settings-permission-summary-*",
            "settings-goal-runs-enabled",
            "settings-workflow-runs-enabled",
            "settings-max-goal-*",
            "settings-max-workflow-*",
        ),
        check=_capture_controls,
    ),
    _C.HOOKS: Pane(owners=("#settings-hooks-panel",)),
    _C.LIBRARY_RAG: Pane(
        staged=("settings-library-rag-*",),
        view=("settings-library-rag-profile-select",),
    ),
    _C.DREAMS: Pane(
        form=(
            "settings-dreams-provider",
            "settings-dreams-model",
            "settings-dreams-region",
            "settings-dreams-topic-text",
            "settings-dreams-topic-weight",
        ),
    ),
    _C.ADVANCED_CONFIG: Pane(owners=("#settings-advanced-config-card",)),
    _C.INTERNAL_PROMPTS: Pane(view=("internal-prompts-search",)),
    _C.IMAGE_GENERATION: Pane(staged=("settings-imagegen-*",)),
    _C.VIDEO_GENERATION: Pane(staged=("settings-videogen-*",)),
    _C.AGENTS: Pane(owners=("#settings-agents-panel",)),
}


def has_unsaved_editor_state(screen: SettingsScreen) -> bool:
    """Whether Settings holds unsaved work, in any category.

    Args:
        screen: The live Settings screen.

    Returns:
        True for unsaved work, False when every category is proved clean.

    Raises:
        TypeError: The state cannot be proved either way; the message says why.
    """
    dirty = settings_drafts_dirty(screen._settings_drafts)
    dirty = speech_snapshot_dirty(screen._speech_tts_draft_snapshot) or dirty
    dirty = _panel_states_dirty(screen) or dirty
    if dirty:
        return True
    if screen._category_pane_swap_pending is not False:
        raise TypeError("settings pane transition unresolved")
    if screen._speech_tts_draft_snapshot is None and (
        screen._speech_tts_draft_state is not None
        or screen._speech_tts_original_state is not None
    ):
        raise TypeError("unqualified cached speech draft")
    try:
        category = SettingsCategoryId(screen.active_category)
    except ValueError:
        raise TypeError("unqualified settings form") from None
    pane = PANES.get(category)
    if pane is None:
        raise TypeError("unqualified settings form")
    if not screen.is_running:
        # No panes or workers to ask: only the two forms that prove
        # themselves from their own controls.
        if category not in (_C.OVERVIEW, _C.STORAGE):
            raise TypeError("settings screen is not running")
        return pane.check(screen)
    if _kept_edits(screen):
        return True
    _refuse_unsettled(screen)
    return _pane_dirty(screen, pane)


def _panel_states_dirty(screen: SettingsScreen) -> bool:
    """A registered panel's staged edit, answered as the screen answers it."""
    states = screen._category_panel_states
    if type(states) is not dict or any(
        not is_settings_panel_state(category, values)
        for category, values in states.items()
    ):
        raise TypeError("unknown settings panel state")
    return any(
        type(screen)._category_has_unsaved_changes(screen, category)
        for category in states
    )


def _kept_edits(screen: SettingsScreen) -> bool:
    """Unsaved work in any category, showing or not."""
    summary = screen._permission_summary_write
    return (
        # Not Network: the panel states above hold all its edits, and comparing
        # its values looks for the CA file on disk.
        any(
            screen._category_has_unsaved_changes(category)
            for category in _C
            if category is not _C.NETWORK
        )
        # Instant-apply forms keep what a save refused or failed to write.
        or (
            screen._model_catalog_form_values is not None
            and not screen._model_catalog_save_running
        )
        or (summary.failed and not summary.running)
        or _models_to_add(screen)
        # A persona or profile picked for a workspace and not applied yet.
        or screen._settings_workspace_assistant_pending is not None
    )


def _refuse_unsettled(screen: SettingsScreen) -> None:
    """Refuse while something whose outcome is unknown is still running."""
    web_search, raw_config = screen._web_search_settings, screen._advanced_config_settings
    saving = (
        screen._hooks_saving
        or screen._raw_cli_save_pending
        or screen._snapshot_preferences_saving
        or screen._model_catalog_save_running
        or screen._session_summary_pending_save is not None
        or screen._permission_summary_write.running
        or any(write.running for write in screen._console_toggle_writes.values())
        or screen._rag_reindex_confirm_in_flight
        or screen._rag_profile_pending_activate is not None
        or (web_search is not None and web_search.saving)
        or (raw_config is not None and raw_config.busy)
    )
    if saving or any(
        worker.group in SAVE_WORKER_GROUPS and not worker.is_finished
        for worker in screen.app.workers
    ):
        raise TypeError("a settings save is in flight")
    stack = list(screen.app.screen_stack)
    for dialog in stack[stack.index(screen) + 1 :]:
        if not isinstance(dialog, ModalScreen):
            break  # a screen of its own, e.g. Backup & Restore
        # Its text is its own: a name, a rule or a prompt not saved yet.
        if any(dialog.query("*").results(EDITABLE)):
            raise TypeError("a dialog with fields is open over settings")


def _matches(control: Widget, patterns: tuple[str, ...]) -> bool:
    return any(fnmatchcase(control.id or "", pattern) for pattern in patterns)


def _delivered(control: Widget, screen: SettingsScreen) -> bool:
    """Whether every message this control posted has reached its handler.

    A control posts Changed on its own queue, and the message bubbles through
    each ancestor's to the screen. A Select's list is an OptionList of its own,
    asked like any control. ``_pending_message`` is Textual's one-message
    look-ahead, which ``message_queue_size`` does not count.
    """
    for node in control.ancestors_with_self:
        if node.message_queue_size or node._pending_message is not None:
            return False
        if node is screen:
            return True
    return False


def _form_changed(control: Widget) -> bool:
    from ..Screens.settings_screen import SettingsRegion

    [region, *_outer] = [n for n in control.ancestors if isinstance(n, SettingsRegion)]
    return value_of(control) != region.saved_values[control.id]


def _pane_dirty(screen: SettingsScreen, pane: Pane) -> bool:
    """The showing pane's own values: what no draft or save has heard of yet."""
    owned: set[Widget] = set()
    dirty = False
    for selector in pane.owners:
        if selector.startswith("#"):
            screen.query_one(selector)  # gone or doubled: no answer
        for owner in screen.query(selector):
            owned.update(owner.query("*").results(EDITABLE))
            answer = owner.has_unsaved_editor_state()
            if type(answer) is not bool:
                raise TypeError("unknown settings panel answer")
            dirty = answer or dirty
    if pane.check is not None:
        dirty = pane.check(screen) or dirty
    if dirty:
        return True
    for control in screen.query("*").results((*EDITABLE, OptionList)):
        if not isinstance(control, EDITABLE):
            pass  # no value of its own, but a pick on it is an edit on its way
        elif _matches(control, _SCREEN_VIEW + pane.view):
            continue
        elif _matches(control, pane.form):
            if _form_changed(control):
                return True
        elif not (control in owned or _matches(control, pane.staged)):
            raise TypeError("a settings control has no unsaved answer")
        if not _delivered(control, screen):
            raise TypeError("a settings edit is not delivered yet")
    return False


def note_saved(screen: SettingsScreen, control_id: str, value: str) -> None:
    """Make ``value``, just saved, the form control's new baseline.

    Args:
        screen: The Settings screen that saved it.
        control_id: The control's id; nothing to note once it is gone.
        value: What was saved, as the control shows it.
    """
    from ..Screens.settings_screen import SettingsRegion

    for control in screen.query(f"#{control_id}"):
        for node in control.ancestors:
            if isinstance(node, SettingsRegion):
                node.saved_values[control_id] = value.strip()
