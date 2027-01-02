"""Whether the live Settings screen holds work no save has kept (TASK-41049).

``SettingsScreen.has_unsaved_editor_state`` asks here for the backup probe
(``Backup_Recovery/unsaved_editors.py``): a wrong "nothing unsaved" loses the
user's work, a wrong "unsaved" or "unknown" blocks their backup. Everything
here only reads, on the screen's own thread: no await, no database, no message
posted, and no disk but one look for the CA file of a staged Network edit.

``PANES`` names every category. One that is missing, or a control in a pane
that no row below accounts for, is unknown (``TypeError``), never clean.

Search and filter boxes are view state, as the probe's retained check already
treats ``category_search_query`` and ``mcp_hub_view_state``; a box that becomes
an editor (the model picker's Custom ID) is not.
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
        "settings-dreams-model",
        "settings-dreams-provider",
        "settings-dreams-region",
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
        "settings-reading-bookmark-run",  # applies enrollment and review decisions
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
        "settings-sync-recovery",  # applies the chosen conflict resolution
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
    """What an editable control shows now, without the outer spaces a save drops."""
    if isinstance(control, SelectionList):
        return tuple(control.selected)
    value = control.text if isinstance(control, TextArea) else control.value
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
    """How a category's pane holds its edits: rows of control ids, or of a
    class (``.name``) for a control without an id."""

    #: The Changed handler stages it (or applies it at once): the screen's
    #: drafts, the save in flight, ``check`` or the owner answer for it once
    #: that message arrived.
    staged: tuple[str, ...] = ()
    #: Read only when a button or Enter is pressed: compared with its build.
    form: tuple[str, ...] = ()
    #: Search and filter boxes, and pickers of what to show: no unsaved value.
    view: tuple[str, ...] = ()
    #: Widgets that own their edits and answer for them. An id must be there;
    #: a type may be there any number of times.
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
    """Discovered models ticked and not in the saved list yet, but for the
    shipped sample ids, which Add never puts there."""
    from ...config import SHIPPED_SAMPLE_MODEL_IDS

    ticked = screen._model_discovery_selected_model_ids - SHIPPED_SAMPLE_MODEL_IDS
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


def _ids(prefix: str, names: str) -> tuple[str, ...]:
    return tuple(prefix + name for name in names.split())


#: The model settings' fields, under either of their prefixes.
_MODEL_FIELDS = (
    "temperature max-tokens streaming reasoning-effort reasoning-summary verbosity "
    "thinking-effort thinking-budget-tokens top-p min-p top-k seed "
    "presence-penalty frequency-penalty"
)

#: No category has an answer by default: one added without a row is unknown.
#: A row names its controls; a pattern stands only where their ids are made
#: from data, named beside it.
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
            *_ids(
                "settings-provider-",
                "value auth-source api-key credential-env-var endpoint-value api-mode",
            ),
            *_ids(
                "settings-model-",
                "value context-window catalog-auto-refresh catalog-stale-hours",
            ),
            *_ids("settings-model-profile-", _MODEL_FIELDS),
            # AUTO_REFRESH_PROVIDER_LIST_KEYS: a pair of boxes per provider.
            "settings-mc-auto-*",
            "settings-mc-write-*",
            *_ids("settings-", "snapshot-enabled snapshot-keep session-summary-enabled"),
            "settings-discovered-models-list",
        ),
        form=(
            "settings-provider-manual-value",  # an id no provider has stages nothing
            "settings-session-summary-duration",
            *_ids("settings-cep-", "rename-value edit-url edit-key-env edit-models"),
        ),
        view=("settings-provider-search", "model-search-picker-input"),
        check=_provider_rows,
    ),
    _C.WEB_SEARCH: Pane(
        # BACKENDS' field keys, e.g. web-search-brave_search_api_key.
        staged=("web-search-default", "web-search-*_*"),
        view=("web-search-backend",),
        owners=("#settings-web-search-panel",),
    ),
    _C.SPEECH_TTS: Pane(
        staged=(
            *_ids(
                "settings-speech-",
                "default-profile default-provider model-policy model-value "
                "voice-policy voice-value output-format speed "
                "pipeline-response-eagerness-ms pipeline-aec-enabled "
                "handsfree-send-delay handsfree-acoustic-barge-in",
            ),
            *_ids(
                "settings-speech-realtime-",
                "enabled provider model voice idle-timeout-minutes turn-detection "
                "vad-threshold vad-silence-ms handsfree-engine",
            ),
            # GLOBAL_TTS_PROVIDER_FIELD_IDS: each provider's fields.
            *_ids(
                "settings-speech-",
                "audio_cpp-* openai-* elevenlabs-* kokoro-* chatterbox-* higgs-* "
                "alltalk-* omnivoice-*",
            ),
        ),
        view=("settings-speech-configure-provider",),
        check=_speech_panel,
    ),
    _C.APPEARANCE: Pane(
        staged=(
            *_ids(
                "settings-appearance-",
                "palette-theme-limit font-size density transcript-style "
                "character-expression-mode animations-enabled",
            ),
            *_ids(
                "settings-appearance-library-",
                "media-library-width media-items-width collections-items-width "
                "conversations-items-width notes-items-width notes-files-tree-width "
                "prompts-items-width skills-items-width",
            ),
        )
    ),
    _C.THEME: Pane(
        staged=(
            *_ids("settings-theme-", "name dark-mode"),
            *_ids(
                "settings-theme-color-",
                "primary secondary accent background surface panel foreground "
                "success warning error",
            ),
        ),
        view=("settings-theme-filter", "settings-theme-preset-target"),
        owners=("#settings-theme-editor",),
    ),
    _C.SPLASH_SCREEN: Pane(
        staged=_ids(
            "settings-splash-",
            "default-select enabled show-progress skip-on-keypress duration "
            "animation-speed",
        ),
        owners=("#settings-splash-screen-viewer",),
    ),
    _C.STORAGE: Pane(
        staged=_ids(
            "settings-storage-",
            "user-db-base-dir chachanotes-db-path prompts-db-path media-db-path "
            "research-db-path writing-db-path library-collections-db-path "
            "workspaces-db-path",
        ),
        check=_storage_form,
    ),
    _C.WORKSPACES: Pane(
        # The index card's fields have classes and no ids.
        staged=(
            ".project-index-prefixes",
            ".project-index-suffixes",
            ".project-semantic-model",
        ),
        view=("settings-workspaces-show-archived",),
        form=(
            *_ids(
                "settings-workspace-",
                "restore-name rename-input description folder-path ssh-target "
                "ssh-path ssh-python",
            ),
            "settings-workspace-excl-path-*",  # one per folder binding
        ),
        owners=("ProjectIndexBindingCard",),
    ),
    _C.TOOLS: Pane(
        staged=(
            *_ids(
                "mcp-builtin-",
                "enabled expose-tools expose-resources expose-prompts",
            ),
            "mcp-adv-payload",
            "mcp-tools-workspace-root",
        ),
        view=_ids(
            "mcp-",
            "rail-source rail-scope-select rail-scope-ref tools-filter-text "
            "tools-filter-server perm-tool-profile perm-filter-text "
            "audit-filter-text audit-filter-decision audit-filter-initiator "
            "adv-section-select adv-action-select",
        ),
        owners=("#mcp-mode-canvas-tools",),
        check=_advanced_payload,
    ),
    _C.PRIVACY_SECURITY: Pane(
        staged=_ids("settings-", "canvas-enabled canvas-auto-open raw-cli-permitted")
    ),
    _C.NETWORK: Pane(staged=_ids("settings-network-", "ssl-mode ca-path")),
    _C.PERSONAL_CONTEXT: Pane(
        staged=("personal-context-authority-[0-9]*",),  # one per scope, by index
        view=_ids("personal-context-", "scope-filter interview-mode"),
        check=_profile_panel,
    ),
    _C.CONSOLE_BEHAVIOR: Pane(
        staged=(
            *_ids("settings-", "goal-runs-enabled workflow-runs-enabled"),
            *_ids(
                "settings-max-goal-",
                "generations model-calls budget-tokens output-tokens wall-seconds",
            ),
            *_ids(
                "settings-max-workflow-",
                "generations child-launches model-calls budget-tokens output-tokens "
                "wall-seconds",
            ),
            *_ids("settings-permission-summary-", "mode provider model"),
            *_ids(
                "settings-console-",
                "show-model-thinking reasoning-history reasoning-override "
                "reasoning-native-tools exchange-capture-enabled "
                "exchange-capture-detail trace-pii-redaction trace-viewer-profile "
                "rail-layout-scope stack-collapsed-rail-labels "
                "status-row-position-toggle collapse-large-pastes-toggle "
                "paste-collapse-threshold remote-images-toggle max-parallel-runs "
                "tool-result-display-chars sidechat-model sidechat-prompt-template "
                "default-user-display-name",
            ),
            *_ids("settings-console-default-", _MODEL_FIELDS),
            *_ids(
                "settings-console-agent-",
                "max-total-tokens max-wall-seconds max-tool-call-seconds "
                "max-model-turns max-steps max-subagents max-subagent-result-chars",
            ),
            *_ids(
                "settings-console-context-",
                "budget-mode budget-tokens compaction-mode compaction-representation "
                "trigger-percent target-percent summary-max-tokens failure-behavior "
                "carry-forward-mode",
            ),
            *_ids(
                "settings-console-background-effect-",
                "enabled type scope intensity fps",
            ),
            *_ids(
                "settings-console-os-notifications-",
                "enabled run-finished run-failed needs-approval",
            ),
            *_ids(
                "settings-console-audio-notifications-",
                "enabled mode focus-policy volume cooldown suppress-speech "
                "run-finished run-failed ask-user needs-approval custom-path "
                "custom-run-finished custom-run-failed custom-ask-user "
                "custom-needs-approval",
            ),
        ),
        view=(
            "settings-console-budget-scope",
            "settings-console-audio-notifications-test-kind",
        ),
        check=_capture_controls,
    ),
    _C.HOOKS: Pane(
        staged=_ids(
            "settings-hooks-", "enabled name row-enabled event command matcher timeout"
        ),
        owners=("#settings-hooks-panel",),
    ),
    _C.LIBRARY_RAG: Pane(
        staged=_ids(
            "settings-library-rag-",
            "auto-retrieve-default assistant-access-default direct-library-tools "
            "search-mode default-top-k fts-top-k vector-top-k hybrid-alpha "
            "score-threshold include-citations citation-style snippet-max-chars "
            "max-context-size embedding-model embedding-device embedding-batch-size "
            "embedding-max-length chunk-size chunk-overlap chunking-method "
            "distance-metric enable-reranking reranker-provider reranker-model "
            "reranker-top-k",
        ),
        view=("settings-library-rag-profile-select",),
    ),
    _C.DREAMS: Pane(
        form=_ids("settings-dreams-", "provider model region topic-text topic-weight")
    ),
    _C.ADVANCED_CONFIG: Pane(
        staged=("settings-advanced-config-editor",),
        owners=("#settings-advanced-config-card",),
    ),
    _C.INTERNAL_PROMPTS: Pane(view=("internal-prompts-search",)),
    _C.IMAGE_GENERATION: Pane(
        staged=(
            *_ids(
                "settings-imagegen-",
                "default_backend context_llm_enabled default_batch "
                "max_variants_per_message context_llm_turns "
                "context_llm_timeout_seconds",
            ),
            # The image backends, and each one's fields.
            "settings-imagegen-enabled-*",
            "settings-imagegen-field-*",
        )
    ),
    _C.VIDEO_GENERATION: Pane(
        staged=(
            *_ids(
                "settings-videogen-",
                "default_backend retention confirm_cost_estimate retention_ttl_hours "
                "max_store_mb",
            ),
            # The video backends, and each one's fields.
            "settings-videogen-enabled-*",
            "settings-videogen-field-*",
        )
    ),
    _C.AGENTS: Pane(
        staged=_ids(
            "agents-",
            "full-tools-checkbox max-live-input child-wall-seconds-input "
            "quick-local-provider quick-local-model "
            "quick-create-implementer quick-allow-override "
            "name-input description-input instructions-area model-input "
            "provider-select params-area fallback-models-area wall-seconds-input "
            "tools-input enabled-switch preset-select default-provider-select "
            "default-model-input override-enabled-checkbox override-allowlist-area "
            "review-preset review-focus review-verifier",
        ),
        owners=("#settings-agents-panel",),
    ),
}


def has_unsaved_editor_state(screen: SettingsScreen) -> bool:
    """Whether Settings holds unsaved work, in any category.

    Args:
        screen: The live Settings screen.

    Returns:
        True for unsaved work, False when every category is proved clean.

    Raises:
        TypeError: The state cannot be proved either way; the message says why.
        Exception: Any other error (a control that is gone, a baseline that was
            never taken) means the same to the probe.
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
    return pane_dirty(screen, pane)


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
    return any(
        control.has_class(pattern[1:])
        if pattern.startswith(".")
        else fnmatchcase(control.id or "", pattern)
        for pattern in patterns
    )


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


def pane_dirty(screen: SettingsScreen, pane: Pane, *, delivered: bool = True) -> bool:
    """The showing pane's own values: what no draft or save has heard of yet.

    Args:
        screen: The live Settings screen.
        pane: The showing category's row in ``PANES``.
        delivered: False skips the delivery check: a rebuild drops a field's
            text whether its edit landed or not.

    Returns:
        True when an owner, the pane's check or a form field holds such work.

    Raises:
        TypeError: The state cannot be proved either way.
    """
    dirty = False
    for selector in pane.owners:
        if selector.startswith("#"):
            screen.query_one(selector)  # gone: no answer
        for owner in screen.query(selector):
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
        elif not _matches(control, pane.staged):
            raise TypeError("a settings control has no unsaved answer")
        if delivered and not _delivered(control, screen):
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
