"""Per-category panels for the Settings screen (TASK-1378.1).

``SettingsScreen`` used to render, label and save every category through
if/elif chains keyed on ``SettingsCategoryId``. A category registered in
``CATEGORY_PANELS`` is served by its panel instead: for it, the screen asks
the panel to render, save, report unsaved state (the rail's ``*``, the
banner count and the quit guard), revert, and give its scope copy, and it
reads what ``s`` and ``r`` may do from the panel's ADR-303 commit model. The
screen's own chains still serve every other category until it moves.

Panels are stateless strategies, so each method takes the screen. Per-visit
edits live in the screen's ``_category_panel_states`` slot, keyed by
category and shaped by the panel that owns them; leaving Settings keeps
them like any other draft. A panel saves through ``screen.
_settings_config_adapter()``, which resolves the adapter in the screen's
module at call time, so tests that patch ``settings_screen.
SettingsConfigAdapter`` reach panel saves too.

Network and Providers & Models are served wholly by their panels: the
screen compares neither category. Providers & Models' detail pane, card
handlers and helpers still live on the screen, and its panel calls them.
Speech & TTS owns its rendering, scope, navigation and leave routing through
``SpeechTTSCategoryPanel``. Its widget retains validation, persistence and
runtime cleanup. Ordinary shell queries use the detached safe snapshot;
consequential actions capture pending mounted edits before deciding.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from loguru import logger
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.css.query import QueryError
from textual.widget import Widget
from textual.widgets import Button, Input, Select, Static

from ...state.settings_config_models import SettingsCategoryId, SettingsDraft
from ..Speech.speech_settings_contracts import SpeechTTSNavigationTarget
from ...Widgets.Settings_Widgets.speech_tts_panel_types import (
    SpeechTTSPanelDraftSnapshot,
)
from ...Widgets.Settings_Widgets.speech_tts_settings_panel import (
    SpeechTTSSettingsPanel,
)
from .settings_image_gen_defaults import unsaved_field_count
from ..Screens.settings_network_defaults import (
    SettingsNetworkTLS,
    build_network_save_sections,
    load_network_tls,
    validate_network_tls,
)

if TYPE_CHECKING:
    from ..Screens.settings_screen import SettingsScreen

NO_CHANGES_TO_REVERT_COPY = "No Settings changes to revert."
#: Providers & Models' Revert while snapshot preferences cannot be read (``r``
#: then reloads them); set when the pair is composed and on every refresh.
RELOAD_PREFERENCES_REVERT_LABEL = "Revert (r) — reload preferences"


@dataclass(frozen=True)
class CommitModel:
    """Which ADR-303 commit model a category follows, and its badge copy."""

    kind: Literal["staged", "instant", "raw_toml"]
    badge: str

    @property
    def saves(self) -> bool:
        """Staged drafts and guarded raw TOML commit on ``s`` (ADR-303)."""
        return self.kind != "instant"

    @property
    def reverts(self) -> bool:
        """Staged drafts and guarded raw TOML revert on ``r`` (ADR-303)."""
        return self.kind != "instant"


@dataclass(frozen=True)
class ScopeText:
    """A category's scope copy for the screen's two surfaces."""

    #: After the badge on the State banner (one row at 211x44).
    banner: str
    #: The guided-action row, and the guidance ``s`` gives when it cannot save.
    guided: str
    #: Whether the dirty banner adds "· revert with r" (False where the scope
    #: needs the room on the 120-cell row).
    banner_revert_hint: bool = True


class SettingsCategoryPanel(Protocol):
    """What a category provides so the screen need not special-case it.

    Every registered panel subclasses this class. Required: ``category``,
    ``commit_model``, ``render``, ``has_unsaved_changes``, ``request_save``,
    ``revert`` and ``scope_text``. Everything below "optional members" has a
    default that gives the answer the screen gives an unregistered category,
    so a panel overrides only the surfaces it owns (TASK-1378.2). Those were
    drawn from Providers & Models alone, so the next category to move may
    need to reshape them.
    """

    category: SettingsCategoryId
    commit_model: CommitModel

    def render(self, screen: SettingsScreen) -> ComposeResult:
        """Compose the category's detail pane."""
        ...

    def has_unsaved_changes(self, screen: SettingsScreen) -> bool:
        """True while the category holds edits that are not saved."""
        ...

    def request_save(self, screen: SettingsScreen) -> None:
        """Validate and commit the category's edits (the screen's ``s``)."""
        ...

    def revert(self, screen: SettingsScreen) -> None:
        """Discard unsaved edits (the screen's ``r``), confirming as needed."""
        ...

    def scope_text(self, screen: SettingsScreen) -> ScopeText:
        """The category's scope copy for the banner and the guided row."""
        ...

    # -- optional members -------------------------------------------------

    #: A switch to this category keeps the screen's focused field (the one
    #: the Inspector names); a switch anywhere else drops it. The same switch
    #: also drops the provider form's pending echo suppressions, which are
    #: Providers & Models' state still kept on the screen.
    keeps_field_focus: bool = False
    #: Whether F1 may promise a retained draft after a category switch.
    keeps_draft_on_category_switch: bool = True

    def search(self, screen: SettingsScreen, query: str) -> bool:
        """Open this category for a search; False lets the screen select it."""
        return False

    def leave_category(
        self, screen: SettingsScreen, category_value: str, restore_focus: bool
    ) -> bool:
        """True when this panel handles/defer its category switch."""
        return False

    async def confirm_leave(self, screen: SettingsScreen) -> bool:
        """Resolve pending work before destination dismissal."""
        return True

    def unsaved_count(self, screen: SettingsScreen) -> int:
        """How many fields are unsaved (the banner's "N unsaved")."""
        draft = screen._settings_drafts.get(self.category)
        return unsaved_field_count(draft.dirty_keys) if draft is not None else 0

    def after_change(self, screen: SettingsScreen, has_unsaved: bool) -> None:
        """Repaint the panel's own widgets after its draft status changed."""

    def help_notes(self, screen: SettingsScreen) -> tuple[str, ...]:
        """Extra lines for the category's F1 help."""
        return ()

    def inspector(self, screen: SettingsScreen) -> ComposeResult | None:
        """The Inspector body above its shared ownership rows.

        ``None`` keeps the screen's "Impact and boundaries" body. A panel
        that composes its own body names its fields' config keys there, so
        the shared "Owns" list is left out.
        """
        return None

    def inspector_actions(
        self, screen: SettingsScreen, save: Button, revert: Button
    ) -> tuple[Widget, ...]:
        """Adjust the Inspector's Save/Revert pair as it is composed, and
        return any widgets that follow it."""
        return ()

    def refresh_inspector_actions(self, screen: SettingsScreen) -> None:
        """Re-apply the panel's adjustments after the screen refreshes the
        Inspector's Save/Revert pair (every caller of that refresh)."""

    def test(self, screen: SettingsScreen) -> bool:
        """Run the category's ``t``; False lets the screen answer it.

        The screen offers ``t`` (footer, F1, the key itself) only for a
        category in ``SettingsScreen.TESTABLE_SETTINGS_CATEGORIES``, with its
        verb in ``TEST_ACTION_LABELS``: list it there too.
        """
        return False

    def navigate(self, screen: SettingsScreen, context: Mapping[str, object]) -> bool:
        """Apply cross-screen navigation context; False lets the screen
        select the category plainly."""
        return False

    def focus(self, screen: SettingsScreen, widget_id: str) -> bool:
        """Name a newly focused field in the Inspector; False clears it.

        Which fields count as guided, and where the guide starts, still come
        from settings_screen's ``_FOCUSED_FIELD_GUIDANCE_METHODS`` and
        ``_FIELD_GUIDE_FIRST_ROW_ID``: list the category there too.
        """
        return False

    def poll(self, screen: SettingsScreen) -> bool:
        """The Settings poll (every 0.25 s) while this category shows.

        False makes the screen forget its subscription-readiness memo, as it
        does for every category that does not show subscription readiness.
        """
        return False


# Network ([network] ssl_verify) TLS trust mode options for the Select.
# Textual Select options are (label, value) pairs, so the mode strings --
# load_network_tls's contract: "verify" | "off" | "custom-ca" ("invalid" is
# a load state, never offered) -- are the VALUES.
NETWORK_TLS_MODE_OPTIONS: list[tuple[str, str]] = [
    ("Verify certificates (default)", "verify"),
    ("Disable verification", "off"),
    ("Custom CA bundle", "custom-ca"),
]
_NETWORK_TLS_MODE_VALUES = frozenset(value for _, value in NETWORK_TLS_MODE_OPTIONS)


class _NetworkCard(Vertical):
    """Network's card; its Select and Input stage edits through the panel."""

    def __init__(
        self, settings_screen: SettingsScreen, seeded: dict[str, str], **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self._settings_screen = settings_screen
        self._seeded = dict(seeded)

    def _stage(self, key: str, value: str) -> None:
        # Textual posts Changed when a control mounts with its seeded value.
        # That echo is no edit: staging one that differs from the loaded value
        # raised a `*` that `r` could never clear (review N1).
        # Only a control's FIRST Changed can be that echo, so the seed goes
        # with it; every later Changed is the user's, even one back to the
        # seed after a save (review N6).
        if self._seeded.pop(key, None) == value:
            return
        NETWORK_PANEL.stage(self._settings_screen, **{key: value})

    @on(Select.Changed, "#settings-network-ssl-mode")
    def _mode_changed(self, event: Select.Changed) -> None:
        event.stop()
        if event.value is Select.NULL:
            # The prompt row an invalid ssl_verify adds is no mode: once a mode
            # is picked, choosing that row puts it back.
            mode = NETWORK_PANEL.effective_values(self._settings_screen).mode
            if mode in _NETWORK_TLS_MODE_VALUES:
                event.select.value = mode
            return
        self._stage("mode", str(event.value))
        try:
            warning = self.query_one("#settings-network-warning", Static)
        except QueryError:
            return
        warning.update(
            NETWORK_PANEL.warning_text(
                NETWORK_PANEL.effective_values(self._settings_screen).mode
            )
        )

    @on(Input.Changed, "#settings-network-ca-path")
    def _ca_path_changed(self, event: Input.Changed) -> None:
        self._stage("ca_bundle_path", event.value)


class NetworkPanel(SettingsCategoryPanel):
    """Network: TLS trust for outbound API traffic.

    Staged commit with no ``SettingsDraft``: edits wait in the screen's
    panel-state slot until ``s`` validates and saves them, or ``r`` discards
    them after asking.
    """

    category = SettingsCategoryId.NETWORK
    commit_model = CommitModel("staged", "Pending — save with s")

    def render(self, screen: SettingsScreen) -> ComposeResult:
        values = load_network_tls(screen._app_config_mapping())
        # Seed the Select and CA Input from the EFFECTIVE (pending-aware)
        # state, not the loaded config: the pending edit survives a category
        # hop, so seeding from the loaded values let a hop-away-and-back
        # repaint the Select with the LOADED mode while `s` still saved the
        # PENDING one. The invalid-row banner below stays keyed on the LOADED
        # mode -- a hand-edited invalid config is a config-file fact, not a
        # pending edit.
        effective = self.effective_values(screen)
        # An invalid ssl_verify is no mode: the Select shows its prompt, so the
        # first pick of any mode, Verify included, is a change (TASK-41050).
        has_mode = effective.mode in _NETWORK_TLS_MODE_VALUES
        seeded = {
            "mode": effective.mode,
            # The staged path whatever the mode: picking Custom CA saves it.
            "ca_bundle_path": str(
                self.pending(screen).get(
                    "ca_bundle_path",
                    effective.ca_bundle_path if effective.mode == "custom-ca" else "",
                )
            ),
        }
        yield Static("Network", classes="destination-section settings-column-title")
        with _NetworkCard(
            screen, seeded, id="settings-network-card", classes="settings-focus-card"
        ):
            yield Static(
                "TLS trust for outbound API traffic", classes="destination-section"
            )
            if values.mode == "invalid":
                yield Static(
                    f"Config has an invalid [network] ssl_verify value"
                    f" ({values.raw!r}); default verification is in use until"
                    " it is fixed.",
                    id="settings-network-invalid-row",
                    classes="settings-network-error",
                    markup=False,
                )
            with Horizontal(classes="settings-input-row settings-select-row"):
                yield Static("Certificate verification", classes="settings-input-label")
                yield Select(
                    NETWORK_TLS_MODE_OPTIONS,
                    prompt="Choose a mode",
                    value=effective.mode if has_mode else Select.NULL,
                    id="settings-network-ssl-mode",
                    classes="settings-compact-select",
                    allow_blank=not has_mode,
                    compact=True,
                )
            with Horizontal(classes="settings-input-row"):
                yield Static("CA bundle path", classes="settings-input-label")
                yield Input(
                    value=seeded["ca_bundle_path"],
                    id="settings-network-ca-path",
                    classes="settings-compact-input",
                    placeholder="/path/to/corp-ca.pem (used by 'Custom CA bundle')",
                )
            yield Static(
                self.warning_text(effective.mode),
                id="settings-network-warning",
                classes="settings-network-warning",
            )

    def has_unsaved_changes(self, screen: SettingsScreen) -> bool:
        # Compared by value, not by "anything staged": a choice set back to
        # the saved value is no edit either.
        return self.effective_values(screen) != self.effective_values(screen, {})

    def request_save(self, screen: SettingsScreen) -> None:
        values = self.effective_values(screen)
        if not self.has_unsaved_changes(screen):
            # A CA path typed over an invalid saved value waits for a mode;
            # validation below asks for one.
            typed_path = str(self.pending(screen).get("ca_bundle_path", "")).strip()
            if values.mode != "invalid" or not typed_path:
                screen.app.notify(
                    "No Settings changes to save.", severity="information"
                )
                return
        validation = validate_network_tls(values)
        if not validation.valid:
            screen.app.notify(validation.message, severity="error", markup=False)
            return
        section_values = build_network_save_sections(values)
        saved = screen._settings_config_adapter().save_sections(section_values)
        screen.app.notify(
            "Network TLS setting saved."
            if saved
            else "Failed to save Network TLS setting.",
            severity="information" if saved else "error",
        )
        if saved:
            # Sync the app's in-memory config mapping so the next detail
            # render (which seeds from _app_config_mapping, not the runtime
            # config cache) shows the saved value -- same shape as
            # _apply_appearance_save_result (qodo PR #2223, bug 5).
            screen._app_config_update_target().update(
                copy.deepcopy(dict(section_values))
            )
            self._clear(screen)

    def revert(self, screen: SettingsScreen) -> None:
        if not self.has_unsaved_changes(screen):
            screen.app.notify(NO_CHANGES_TO_REVERT_COPY, severity="information")
            return
        screen._confirm_category_revert(self.category, lambda: self._discard(screen))

    def scope_text(self, screen: SettingsScreen) -> ScopeText:
        return ScopeText(
            banner="Trust applies to new connections; open ones keep theirs.",
            guided=(
                "Save with s: the TLS trust setting applies to newly created "
                "clients; already-open connections keep their trust policy "
                "until restart."
            ),
        )

    # -- state helpers ----------------------------------------------------

    def pending(self, screen: SettingsScreen) -> dict[str, object]:
        """The staged edits (read-only view; ``stage`` writes them)."""
        return screen._category_panel_states.get(self.category, {})

    def stage(self, screen: SettingsScreen, **values: object) -> None:
        """Stage an edit from the card, then repaint the dirty markers."""
        screen._category_panel_states.setdefault(self.category, {}).update(values)
        screen._update_draft_status_widgets(self.category)

    def effective_values(
        self, screen: SettingsScreen, pending: dict[str, object] | None = None
    ) -> SettingsNetworkTLS:
        """The loaded config with the staged edits (or ``pending``) applied."""
        pending = self.pending(screen) if pending is None else pending
        loaded = load_network_tls(screen._app_config_mapping())
        mode = pending.get("mode")
        mode = mode if isinstance(mode, str) else loaded.mode
        if mode in ("verify", "off", "invalid"):
            return SettingsNetworkTLS(mode, raw=loaded.raw)
        path = str(pending.get("ca_bundle_path", loaded.ca_bundle_path))
        return SettingsNetworkTLS(mode, ca_bundle_path=path, raw=loaded.raw)

    @staticmethod
    def warning_text(mode: str) -> str:
        if mode == "off":
            return (
                "Verification is DISABLED: API keys and conversation content"
                " can be intercepted by anyone on the network path."
            )
        if mode == "custom-ca":
            return (
                "Verification additionally trusts your custom CA bundle"
                " (corporate root CA)."
            )
        return ""

    def _clear(self, screen: SettingsScreen) -> None:
        screen._category_panel_states.pop(self.category, None)
        screen._update_draft_status_widgets(self.category)

    def _discard(self, screen: SettingsScreen) -> None:
        self._clear(screen)
        # Rebuild the pane so the Select and Input show the loaded values.
        screen.mutate_reactive(type(screen).active_category)
        screen.app.notify("Settings category changes reverted.", severity="information")


class SpeechTTSCategoryPanel(SettingsCategoryPanel):
    """Global Speech category routing; widget persistence/runtime ownership stays put."""

    category = SettingsCategoryId.SPEECH_TTS
    commit_model = CommitModel("staged", "Draft — save with s")
    keeps_draft_on_category_switch = False

    def render(self, screen: SettingsScreen) -> ComposeResult:
        from ..Screens import settings_screen as symbols

        (
            audio_cpp_observation,
            provider_configuration_revisions,
            provider_runtime_revisions,
            provider_applied_configuration_revisions,
        ) = screen._speech_tts_cached_runtime_state()
        try:
            app_config = symbols.get_runtime_config_snapshot().values
            speech_tts_config = app_config if isinstance(app_config, Mapping) else {}
            speech_tts_state = symbols.load_global_speech_tts_state(speech_tts_config)
        except (OSError, TypeError, ValueError):
            speech_tts_config = {}
            speech_tts_state = symbols.load_global_speech_tts_state({})
        if not screen._speech_tts_profile_choices_requested:
            screen._speech_tts_profile_choices_requested = True
            screen._load_speech_tts_default_profile_choices()
        # The complete snapshot restores edits and their saved baseline. Its
        # privacy projection strips source/credential metadata, so let the
        # existing widget constructor rehydrate that metadata from fresh config.
        restoring_snapshot = screen._speech_tts_draft_snapshot is not None
        widget = symbols.SpeechTTSSettingsPanel(
            state=(
                speech_tts_state
                if restoring_snapshot
                else screen._speech_tts_draft_state or speech_tts_state
            ),
            original_state=(
                speech_tts_state
                if restoring_snapshot
                else screen._speech_tts_original_state
            ),
            configure_provider=screen._speech_tts_configure_provider,
            draft_snapshot=screen._speech_tts_draft_snapshot,
            draft_snapshot_published=lambda owner, snapshot: self.publish(
                screen, owner, snapshot
            ),
            profiles=screen._speech_tts_profile_choices,
            profiles_unavailable=screen._speech_tts_profile_choices_unavailable,
            # `[realtime]` and `[dictation]` are only in the raw config.
            config_snapshot=(
                raw_config
                if isinstance(
                    raw_config := speech_tts_config.get("COMPREHENSIVE_CONFIG_RAW"),
                    Mapping,
                )
                else speech_tts_config
            ),
            audio_cpp_observation=audio_cpp_observation,
            audio_cpp_configuration_revision=provider_runtime_revisions.get(
                "audio_cpp"
            ),
            provider_configuration_revisions=provider_configuration_revisions,
            provider_runtime_revisions=provider_runtime_revisions,
            provider_applied_configuration_revisions=(
                provider_applied_configuration_revisions
            ),
            runtime_status_store=symbols.speech_tts_runtime_status_store(
                screen.app_instance
            ),
            provider_test_evidence=symbols.process_provider_test_evidence_store(
                screen.app_instance
            ),
            audio_cpp_result_cleanup_pending=(screen.audio_cpp_result_cleanup_pending),
            audio_cpp_result_cleanup_mounted=(
                screen._mark_audio_cpp_result_panel_mounted
            ),
            id="settings-speech-tts-panel",
        )
        screen._speech_tts_draft_owner = widget
        yield widget

    def has_unsaved_changes(self, screen: SettingsScreen) -> bool:
        snapshot = screen._speech_tts_draft_snapshot
        return snapshot is not None and snapshot.has_unsaved_changes()

    def unsaved_count(self, screen: SettingsScreen) -> int:
        snapshot = screen._speech_tts_draft_snapshot
        return snapshot.unsaved_field_count() if snapshot is not None else 0

    def capture(self, screen: SettingsScreen, widget: SpeechTTSSettingsPanel) -> None:
        """Publish one live capture before a consequential action."""
        widget.capture_draft_snapshot()

    def publish(
        self,
        screen: SettingsScreen,
        owner: SpeechTTSSettingsPanel,
        snapshot: SpeechTTSPanelDraftSnapshot,
    ) -> None:
        """Reject obsolete projections and messages from resolved/replaced owners."""
        if (
            screen.active_category != self.category.value
            or owner is screen._speech_tts_closed_owner
            or owner is not screen._speech_tts_draft_owner
        ):
            return
        previous = screen._speech_tts_draft_snapshot
        if previous is not None and snapshot.draft_revision < previous.draft_revision:
            return
        screen._speech_tts_configure_provider = snapshot.configure_provider
        screen._speech_tts_draft_snapshot = snapshot
        if snapshot.has_unsaved_changes():
            screen._speech_tts_draft_state = copy.deepcopy(snapshot.state)
            screen._speech_tts_original_state = copy.deepcopy(snapshot.original_state)
            draft = screen._settings_drafts.setdefault(
                self.category, SettingsDraft(category=self.category)
            )
            draft.set_value("speech_tts_panel", False, True)
        else:
            screen._speech_tts_draft_state = None
            screen._speech_tts_original_state = None
            screen._settings_drafts.pop(self.category, None)
        screen._update_draft_status_widgets(self.category)

    def request_save(self, screen: SettingsScreen) -> None:
        widget = self._mounted(screen)
        if widget is not None:
            widget.request_save()

    def revert(self, screen: SettingsScreen) -> None:
        widget = self._mounted(screen)
        if widget is None:
            return
        self.capture(screen, widget)
        if not self.has_unsaved_changes(screen):
            screen.app.notify(NO_CHANGES_TO_REVERT_COPY, severity="information")
            return
        screen.run_worker(widget.revert_to_saved(), exclusive=False)

    def scope_text(self, screen: SettingsScreen) -> ScopeText:
        return ScopeText(
            banner=(
                "Leaving Speech & TTS resolves this draft: save or discard first."
                if self.has_unsaved_changes(screen)
                else "Application-wide defaults; Studio preferences remain separate."
            ),
            guided=(
                "Guided edits: Save or Revert changes."
                if self.has_unsaved_changes(screen)
                else "Guided edits: change a field first."
            ),
            banner_revert_hint=False,
        )

    def search(self, screen: SettingsScreen, query: str) -> bool:
        """Open on a named provider; unlike ``navigate``, keep the provider context."""
        if (provider := self.provider_from_search(query)) is None:
            return False
        self.stage_navigation_target(screen, SpeechTTSNavigationTarget(provider))
        screen._select_category(self.category.value, restore_focus=True)
        screen._after_category_panes(lambda: self.apply_navigation_target(screen))
        return True

    def navigate(self, screen: SettingsScreen, context: Mapping[str, object]) -> bool:
        from ..Screens import settings_screen as symbols

        allowed_keys = {"category", "provider", "intent"}
        if not set(context).issubset(allowed_keys):
            logger.debug("Ignoring unsafe Speech Settings navigation context")
            return True
        navigation_target: SpeechTTSNavigationTarget | None = None
        if "provider" in context or "intent" in context:
            navigation_target = symbols.speech_tts_navigation_target_from_context(
                {key: value for key, value in context.items() if key != "category"}
            )
            if navigation_target is None:
                logger.debug("Ignoring invalid Speech Settings navigation target")
                return True
            self.stage_navigation_target(screen, navigation_target)
        else:
            screen._speech_tts_navigation_target = None
        screen._clear_navigation_provider_context()
        screen._select_category(self.category.value, restore_focus=True)
        screen._after_category_panes(lambda: self.apply_navigation_target(screen))
        return True

    def leave_category(
        self, screen: SettingsScreen, category_value: str, restore_focus: bool
    ) -> bool:
        if (
            category_value == self.category.value
            or not screen.is_mounted
            or screen._speech_tts_leave_bypass
        ):
            return False
        try:
            widget = screen.query_one(
                "#settings-speech-tts-panel", SpeechTTSSettingsPanel
            )
        except QueryError:
            return False
        self.capture(screen, widget)
        if not (
            self.has_unsaved_changes(screen)
            or widget.audio_cpp_result_cleanup_pending()
        ):
            screen._clear_speech_tts_draft_cache()
            return False
        if not screen._speech_tts_leave_in_progress:
            screen._speech_tts_leave_in_progress = True
            screen.run_worker(
                self._confirm_category_leave(screen, category_value, restore_focus),
                group="settings-speech-category-leave",
                exclusive=True,
                exit_on_error=False,
            )
        return True

    async def confirm_leave(self, screen: SettingsScreen) -> bool:
        try:
            widget = screen.query_one(
                "#settings-speech-tts-panel", SpeechTTSSettingsPanel
            )
        except QueryError:
            return True
        allowed = await widget.confirm_leave()
        if allowed:
            screen._clear_speech_tts_draft_cache()
        return allowed

    async def _confirm_category_leave(
        self, screen: SettingsScreen, category_value: str, restore_focus: bool
    ) -> None:
        try:
            if not await self.confirm_leave(screen):
                return
            screen._speech_tts_leave_bypass = True
            screen._select_category(category_value, restore_focus=restore_focus)
        finally:
            screen._speech_tts_leave_bypass = False
            screen._speech_tts_leave_in_progress = False

    def stage_navigation_target(
        self,
        screen: SettingsScreen,
        target: SpeechTTSNavigationTarget,
    ) -> None:
        """Cache a target only when no mounted panel can guard the switch."""

        screen._speech_tts_navigation_target = target
        try:
            screen.query_one(
                "#settings-speech-tts-panel",
                SpeechTTSSettingsPanel,
            )
        except QueryError:
            screen._speech_tts_configure_provider = target.provider_id

    def apply_navigation_target(self, screen: SettingsScreen) -> None:
        """Restore a bounded Speech provider/intent without invoking work."""
        from ...Widgets.select_values import assign_select_value
        from ..Screens import settings_screen as symbols

        target = screen._speech_tts_navigation_target
        if (
            target is None
            or screen.active_category != SettingsCategoryId.SPEECH_TTS.value
        ):
            return
        try:
            provider_select = screen.query_one(
                "#settings-speech-configure-provider",
                Select,
            )
            if provider_select.value != target.provider_id:
                # TASK-32533: the target's provider id is validated against
                # BUILT_IN_TTS_PROVIDER_IDS, but this select is built from the
                # separate BUILT_IN_TTS_PROVIDER_ORDER display tuple -- the two
                # are hand-maintained, and a value only one of them lists would
                # raise InvalidSelectValueError here.
                assign_select_value(provider_select, target.provider_id)
            focus_selector = (
                "#settings-speech-audio_cpp-base-url"
                if target.provider_id == "audio_cpp"
                and target.intent is symbols.SpeechTTSNavigationIntent.CONFIGURE
                else "#settings-speech-configure-provider"
            )
            screen.query_one(focus_selector).focus()
        except QueryError:
            return
        screen._speech_tts_navigation_target = None

    @staticmethod
    def provider_from_search(query_text: str) -> str | None:
        """Return a canonical built-in TTS provider named by a search query."""
        query = query_text.strip().lower()
        aliases = {
            "audio.cpp": "audio_cpp",
            "audio_cpp": "audio_cpp",
            "openai": "openai",
            "elevenlabs": "elevenlabs",
            "kokoro": "kokoro",
            "chatterbox": "chatterbox",
            "higgs": "higgs",
            "alltalk": "alltalk",
            "omnivoice": "omnivoice",
        }
        for alias, provider_id in aliases.items():
            if alias in query:
                return provider_id
        return None

    @staticmethod
    def _mounted(screen: SettingsScreen) -> SpeechTTSSettingsPanel | None:
        try:
            return screen.query_one(
                "#settings-speech-tts-panel", SpeechTTSSettingsPanel
            )
        except QueryError:
            screen.app.notify(
                "Speech & TTS Settings are not available.", severity="warning"
            )
            return None


class ProvidersModelsPanel(SettingsCategoryPanel):
    """Providers & Models: the default provider, model and credentials.

    Staged commit through the category's ``SettingsDraft`` (plus the snapshot
    preferences, which keep their own pair outside it). Its detail pane, the
    card's handlers and its helpers still live on the screen; this panel
    owns the category's save, revert, unsaved state and copy.
    """

    category = SettingsCategoryId.PROVIDERS_MODELS
    commit_model = CommitModel("staged", "Draft — save with s")
    keeps_field_focus = True

    def showing(self, screen: SettingsScreen) -> bool:
        """True while this category is the active one (its handlers' guard)."""
        return screen.active_category == self.category.value

    def render(self, screen: SettingsScreen) -> ComposeResult:
        yield from screen._render_provider_detail()

    def has_unsaved_changes(self, screen: SettingsScreen) -> bool:
        draft = screen._settings_drafts.get(self.category)
        return bool(draft and draft.is_dirty) or screen._snapshot_preferences_dirty()

    def request_save(self, screen: SettingsScreen) -> None:
        from dataclasses import replace

        from ...Chat.provider_setup_persistence import (
            MAX_MODEL_ID_CHARS,
            build_provider_setup_mutation,
            is_writable_model_id,
        )
        from ...model_capabilities import reload_capabilities
        from ..Screens.settings_context_memory import (
            model_context_window_reset_entry,
            model_context_window_save_entry,
        )

        # Resolved in settings_screen's namespace at call time, as
        # _settings_config_adapter() is, so tests that patch these names on
        # that module (the writer above all) reach this save.
        from ..Screens.settings_screen import (
            PROVIDER_MODEL_PROFILE_FIELD_KEYS,
            PROVIDER_NO_CHANGES_COPY,
            PROVIDER_SAVE_SCOPE_COPY,
            PROVIDER_SAVED_COPY,
            QWENCLOUD_API_MODE_INVALID_COPY,
            QWENCLOUD_PROVIDER_TABLE_INVALID_COPY,
            ChatConfigurationError,
            ConfigMutationResult,
            ConversationSettingsReturnOutcome,
            ProviderSetupDraft,
            _anthropic_auth_sources,
            _apply_sparse_config_mutation_in_memory,
            normalize_qwencloud_api_mode,
            persist_provider_settings_atomic,
            provider_config_key,
        )

        if screen._snapshot_preferences_saving:
            return
        if screen._snapshot_preferences_dirty():
            screen._snapshot_preferences_saving = True
            draft = screen._settings_drafts.get(self.category)
            screen.run_worker(
                screen._save_snapshot_preferences_draft(
                    screen._snapshot_preferences_raw,
                    screen._snapshot_preferences_loaded,
                    bool(draft and draft.is_dirty),
                ),
                group="settings-snapshot-save",
                exclusive=True,
                exit_on_error=False,
            )
            return
        current_provider = str(
            screen._provider_setting_values_mapping().get("provider") or ""
        ).strip()
        screen._snapshot_provider_api_mode_widget(current_provider)
        screen._snapshot_provider_auth_source_widget(current_provider)
        try:
            values = screen._provider_form_values_from_widgets()
        except ValueError as exc:
            screen._provider_save_result = (
                str(exc) or "Model profile values are invalid."
            )
            screen._set_static_text(
                "#settings-provider-save-result", screen._provider_save_result
            )
            screen.app.notify(screen._provider_save_result, severity="error")
            return
        loaded_values = screen._provider_loaded_setting_values()
        chat_defaults_keys = {"provider", "model"}
        provider = str(values.get("provider") or "").strip()
        model = str(values.get("model") or "").strip()
        endpoint = str(values.get("endpoint") or "").strip()
        api_key = str(values.get("api_key") or "").strip()
        credential_env_var = str(values.get("credential_env_var") or "").strip()
        draft = screen._settings_drafts.get(self.category)
        provider_key = provider_config_key(provider)
        if not provider_key:
            screen._provider_save_result = "Provider is required."
            screen._set_static_text(
                "#settings-provider-save-result", screen._provider_save_result
            )
            screen.app.notify(screen._provider_save_result, severity="error")
            return
        normalized_api_mode: str | None = None
        if provider_key == "qwencloud":
            if screen._qwencloud_provider_table_is_malformed(provider):
                screen._provider_save_result = QWENCLOUD_PROVIDER_TABLE_INVALID_COPY
                screen._set_static_text(
                    "#settings-provider-save-result", screen._provider_save_result
                )
                try:
                    screen.query_one("#settings-provider-api-mode", Select).add_class(
                        "settings-invalid-input"
                    )
                except QueryError:
                    pass
                screen.app.notify(screen._provider_save_result, severity="error")
                return
            try:
                normalized_api_mode = normalize_qwencloud_api_mode(
                    values.get("api_mode")
                )
            except ChatConfigurationError:
                screen._provider_save_result = QWENCLOUD_API_MODE_INVALID_COPY
                screen._set_static_text(
                    "#settings-provider-save-result", screen._provider_save_result
                )
                try:
                    screen.query_one("#settings-provider-api-mode", Select).add_class(
                        "settings-invalid-input"
                    )
                except QueryError:
                    pass
                screen.app.notify(screen._provider_save_result, severity="error")
                return
            values["api_mode"] = normalized_api_mode
        endpoint_touched = draft is not None and "endpoint" in draft.dirty_keys
        loaded_endpoint = str(loaded_values.get("endpoint") or "").strip()
        if (
            loaded_values.get("provider") != provider
            and not endpoint_touched
            and endpoint == loaded_endpoint
        ):
            endpoint = screen._provider_endpoint_value(provider)
            values["endpoint"] = endpoint
            try:
                screen.query_one(
                    "#settings-provider-endpoint-value", Input
                ).value = endpoint
            except QueryError:
                pass
        endpoint_validation_error = screen._validate_provider_endpoint(endpoint)
        if endpoint_validation_error:
            screen._provider_save_result = endpoint_validation_error
            screen._set_static_text(
                "#settings-provider-save-result", screen._provider_save_result
            )
            screen.app.notify(endpoint_validation_error, severity="error")
            return
        credential_validation_error = screen._validate_credential_env_var(
            credential_env_var
        )
        if credential_validation_error:
            screen._provider_save_result = credential_validation_error
            screen._set_static_text(
                "#settings-provider-save-result", screen._provider_save_result
            )
            screen.app.notify(credential_validation_error, severity="error")
            return
        api_key_validation_error = screen._validate_provider_api_key(api_key)
        if api_key_validation_error:
            screen._provider_save_result = api_key_validation_error
            screen._set_static_text(
                "#settings-provider-save-result", screen._provider_save_result
            )
            screen.app.notify(api_key_validation_error, severity="error")
            return
        dirty_values = {
            key: value
            for key, value in values.items()
            if key in chat_defaults_keys
            and draft is not None
            and key in draft.dirty_keys
            and loaded_values.get(key) != value
        }
        dirty_keys = draft.dirty_keys if draft is not None else set()
        api_mode_draft_key = screen._provider_api_mode_draft_key(provider)
        api_mode_dirty = bool(
            provider_key == "qwencloud"
            and draft is not None
            and api_mode_draft_key in dirty_keys
            and normalized_api_mode != screen._provider_saved_api_mode_value(provider)
        )
        auth_source = str(values.get("auth_source") or _anthropic_auth_sources()[0])
        auth_source_dirty = bool(
            provider_key == "anthropic"
            and draft is not None
            and screen._provider_auth_source_draft_key(provider) in dirty_keys
            and auth_source in _anthropic_auth_sources()
            and auth_source != screen._provider_saved_auth_source(provider)
        )
        selected_profile = screen._provider_model_profile(provider, model)
        model_profile_dirty = any(
            key in dirty_keys
            and screen._model_profile_field_supported(provider, key, model)
            and values.get(key, "") != selected_profile.get(profile_key, "")
            for key, profile_key in PROVIDER_MODEL_PROFILE_FIELD_KEYS.items()
        )
        context_window_dirty = (
            draft is not None
            and "model_context_window" in dirty_keys
            and values.get("model_context_window", "")
            != loaded_values.get("model_context_window", "")
        )
        context_window_reset = bool(
            draft is not None and draft.values.get("model_context_window_reset")
        )
        context_window_dirty = context_window_dirty or context_window_reset
        provider_section_key, _provider_config = screen._provider_config_entry(
            provider
        )
        current_provider_endpoint = screen._provider_endpoint_value(provider)
        current_credential_env_var = screen._provider_credential_env_var(provider)
        api_key_dirty = draft is not None and "api_key" in draft.dirty_keys
        endpoint_dirty = bool(
            draft is not None
            and "endpoint" in draft.dirty_keys
            and endpoint != current_provider_endpoint
        )
        credential_dirty = bool(
            draft is not None
            and "credential_env_var" in draft.dirty_keys
            and credential_env_var != current_credential_env_var
        )
        connection_dirty = bool(
            dirty_values or endpoint_dirty or credential_dirty or api_key_dirty
        )
        credential_only_save = bool(
            (credential_dirty or api_key_dirty)
            and not dirty_values
            and not endpoint_dirty
            and not api_mode_dirty
            and not auth_source_dirty
            and not model_profile_dirty
            and not context_window_dirty
        )
        provider_return_outcome = (
            ConversationSettingsReturnOutcome.CREDENTIAL_SAVED
            if credential_only_save
            else ConversationSettingsReturnOutcome.PROVIDER_SETTINGS_SAVED
        )
        if endpoint_dirty and not provider_key:
            screen._provider_save_result = (
                "Provider is required before saving an endpoint."
            )
            screen._set_static_text(
                "#settings-provider-save-result", screen._provider_save_result
            )
            screen.app.notify(screen._provider_save_result, severity="error")
            return
        if credential_dirty and not provider_key:
            screen._provider_save_result = (
                "Provider is required before saving a credential source."
            )
            screen._set_static_text(
                "#settings-provider-save-result", screen._provider_save_result
            )
            screen.app.notify(screen._provider_save_result, severity="error")
            return
        if api_key_dirty and not provider_key:
            screen._provider_save_result = (
                "Provider is required before saving an API key."
            )
            screen._set_static_text(
                "#settings-provider-save-result", screen._provider_save_result
            )
            screen.app.notify(screen._provider_save_result, severity="error")
            return
        if model_profile_dirty and not model:
            screen._provider_save_result = (
                "Model is required before saving a model default profile."
            )
            screen._set_static_text(
                "#settings-provider-save-result", screen._provider_save_result
            )
            screen.app.notify(screen._provider_save_result, severity="error")
            return
        if context_window_dirty and not model:
            screen._provider_save_result = (
                "Model is required before saving its context window."
            )
            screen._set_static_text(
                "#settings-provider-save-result", screen._provider_save_result
            )
            screen.app.notify(screen._provider_save_result, severity="error")
            return
        if (
            context_window_dirty
            and not context_window_reset
            and not values.get("model_context_window")
        ):
            screen._provider_save_result = (
                "Model context window must be a positive whole number."
            )
            screen._set_static_text(
                "#settings-provider-save-result", screen._provider_save_result
            )
            screen.app.notify(screen._provider_save_result, severity="error")
            return
        if model_profile_dirty and not provider_key:
            screen._provider_save_result = (
                "Provider is required before saving a model default profile."
            )
            screen._set_static_text(
                "#settings-provider-save-result", screen._provider_save_result
            )
            screen.app.notify(screen._provider_save_result, severity="error")
            return
        retained_api_mode_draft = screen._provider_api_mode_draft_snapshot(
            excluding_provider=provider
        )
        if (
            not dirty_values
            and not endpoint_dirty
            and not credential_dirty
            and not api_key_dirty
            and not api_mode_dirty
            and not auth_source_dirty
            and not model_profile_dirty
            and not context_window_dirty
        ):
            screen._settings_drafts.pop(self.category, None)
            screen._restore_provider_api_mode_draft_snapshot(retained_api_mode_draft)
            screen._update_provider_dynamic_widgets()
            screen._update_draft_status_widgets(self.category)
            screen._provider_save_result = PROVIDER_NO_CHANGES_COPY
            screen._set_static_text(
                "#settings-provider-save-result", screen._provider_save_result
            )
            screen.app.notify("No Settings changes to save.", severity="information")
            return
        if model and not is_writable_model_id(model):  # TASK-35712
            # The save refuses it before touching the file; say why.
            screen._provider_save_result = (
                "Provider settings not saved: the model ID is invalid. Use a "
                f"single-line value of at most {MAX_MODEL_ID_CHARS} characters, "
                "with no invisible or control characters. Draft retained."
            )
            screen._set_static_text(
                "#settings-provider-save-result", screen._provider_save_result
            )
            screen.app.notify(screen._provider_save_result, severity="error")
            return
        alias_mode_sections = screen._qwencloud_alias_mode_sections()
        qwencloud_mode_requires_canonical_save = bool(
            api_mode_dirty
            and normalized_api_mode is not None
            and (provider_section_key != "qwencloud" or alias_mode_sections)
        )
        next_model_defaults = None
        if model_profile_dirty and provider_key and model:
            next_model_defaults = screen._updated_model_defaults_for_values(
                provider,
                model,
                values,
                dirty_keys=dirty_keys,
            )
        next_model_capabilities = None
        delete_model_capabilities_entry = False
        if context_window_dirty and model:
            if context_window_reset:
                next_model_capabilities = model_context_window_reset_entry(
                    screen._app_config_mapping(), model
                )
                if next_model_capabilities is None:
                    delete_model_capabilities_entry = True
            else:
                try:
                    next_model_capabilities = model_context_window_save_entry(
                        screen._app_config_mapping(),
                        provider,
                        model,
                        values["model_context_window"],
                    )
                except ValueError as exc:
                    screen._provider_save_result = str(exc)
                    screen._set_static_text(
                        "#settings-provider-save-result",
                        screen._provider_save_result,
                    )
                    screen.app.notify(screen._provider_save_result, severity="error")
                    return

        tested_identity = (
            screen._provider_current_draft_identity() if connection_dirty else None
        )
        setup_mutation = None
        section_values: dict[str, dict[str, object]] = {}
        delete_keys: dict[str, list[str]] = {}
        if connection_dirty:
            # Only a save that writes the endpoint refuses (review r8e-rev1).
            from tldw_chatbook.Chat.console_provider_endpoints import (
                endpoint_to_save_unedited,
            )
            from tldw_chatbook.Chat.provider_setup_persistence import (
                typed_endpoint_refusal,
            )

            if not endpoint_dirty:
                endpoint = endpoint_to_save_unedited(provider_key, endpoint)

            if refusal := typed_endpoint_refusal(provider_key, endpoint):
                screen._provider_save_result = refusal
                screen._set_static_text(
                    "#settings-provider-save-result", screen._provider_save_result
                )
                screen.app.notify(refusal, severity="error", markup=False)
                return
            credential_source = screen._provider_current_credential_source(provider)
            try:
                setup_mutation = build_provider_setup_mutation(
                    ProviderSetupDraft(
                        provider=provider,
                        model=model,
                        endpoint=endpoint,
                        credential_source=credential_source,
                        credential_revision=screen._provider_draft_credential_revision(
                            provider,
                            credential_source,
                            {
                                "api_key": api_key,
                                "credential_env_var": credential_env_var,
                            },
                        ),
                        draft_generation=getattr(
                            screen, "_provider_draft_generation", 0
                        ),
                        credential_value=(
                            api_key if credential_source == "draft" else None
                        ),
                        credential_env_var=(
                            credential_env_var
                            if credential_source == "environment"
                            else None
                        ),
                    ),
                    screen._app_config_mapping(),
                    # Settings' "stored" is always the key already saved.
                    keep_stored_credential=True,
                )
            except ValueError:
                screen._provider_save_result = (
                    "Provider settings are invalid; review the endpoint and model."
                )
                screen._set_static_text(
                    "#settings-provider-save-result", screen._provider_save_result
                )
                screen.app.notify(screen._provider_save_result, severity="error")
                return
            section_values = {
                section: dict(section_data)
                for section, section_data in setup_mutation.section_values.items()
            }
            delete_keys = {
                section: list(keys)
                for section, keys in setup_mutation.delete_keys.items()
            }
            provider_section = next(
                section
                for section in section_values
                if section.startswith("api_settings.")
            )
        else:
            provider_section = (
                f"api_settings.{provider_section_key or provider_key}"
            )
        if api_mode_dirty and normalized_api_mode is not None:
            mode_section = (
                "api_settings.qwencloud"
                if qwencloud_mode_requires_canonical_save
                else provider_section
            )
            section_values.setdefault(mode_section, {})["api_mode"] = (
                normalized_api_mode
            )
            if qwencloud_mode_requires_canonical_save:
                for alias_section in alias_mode_sections:
                    delete_keys.setdefault(
                        f"api_settings.{alias_section}", []
                    ).append("api_mode")
        if auth_source_dirty:
            # TASK-34201: Anthropic's sign-in choice; the setup mutation
            # admits it as a routing key of [api_settings.anthropic].
            section_values.setdefault(provider_section, {})["auth_source"] = (
                auth_source
            )
        if next_model_defaults is not None:
            section_values.setdefault(provider_section, {})["model_defaults"] = (
                next_model_defaults
            )
        if next_model_capabilities is not None:
            section_values.setdefault("model_capabilities.models", {})[model] = (
                next_model_capabilities
            )
        elif delete_model_capabilities_entry:
            delete_keys.setdefault("model_capabilities.models", []).append(model)

        normalized_delete_keys = {
            section: tuple(dict.fromkeys(keys))
            for section, keys in delete_keys.items()
            if keys
        }
        from .saved_model_list import LIST_CHANGED_COPY, join_pick

        join = join_pick(screen, provider, model, section_values)
        evidence_store = screen._provider_evidence_store()
        save_lease = (
            evidence_store.begin_save(tested_identity)
            if setup_mutation is not None and tested_identity is not None
            else None
        )
        try:
            mutation_result = persist_provider_settings_atomic(
                setup_mutation,
                provider=provider,
                model=model,
                section_values=section_values,
                delete_keys=normalized_delete_keys,
                locked_snapshot_precondition=join.precondition,
            )
        except ValueError:
            mutation_result = ConfigMutationResult(
                False,
                False,
                "before_replace",
            )
        evidence_preserved = setup_mutation is None
        if (
            setup_mutation is not None
            and save_lease is not None
            and tested_identity is not None
        ):
            saved_identity = setup_mutation.semantic_identity
            if saved_identity is None and not endpoint:
                # TASK-33005.4 (AC#12): no endpoint is saved, so the send
                # uses the built-in one the tested identity already keys
                # (TASK-33005.1); a typed key is now the stored key.
                saved_identity = replace(
                    tested_identity,
                    credential_source=(
                        "stored"
                        if tested_identity.credential_source == "draft"
                        else tested_identity.credential_source
                    ),
                )
            evidence_preserved = evidence_store.rebase_after_save(
                tested_identity,
                saved_identity,
                mutation_result,
                lease=save_lease,
            )

        if mutation_result.fully_applied:
            _apply_sparse_config_mutation_in_memory(
                screen._app_config_update_target(),
                section_values,
                normalized_delete_keys,
            )
            from tldw_chatbook.Chat.console_provider_endpoints import (
                reapply_legacy_custom_2_bridge,
            )

            # TASK-41145 (review r15ep-rev3 I-1): the live view reads as a
            # fresh load of the saved file would.
            reapply_legacy_custom_2_bridge(screen._app_config_update_target())
            join.applied(screen, provider)
            if (
                next_model_capabilities is not None
                or delete_model_capabilities_entry
            ):
                reload_capabilities()
            screen._settings_drafts.pop(self.category, None)
            screen._provider_api_key_cleared = None
            screen._restore_provider_api_mode_draft_snapshot(retained_api_mode_draft)
            screen._provider_save_result = PROVIDER_SAVED_COPY
            screen._set_static_text(
                "#settings-provider-save-result", screen._provider_save_result
            )
            if not evidence_preserved:
                screen._mark_provider_test_result_stale()
            elif setup_mutation is not None and (  # TASK-33005.8: drop "(draft)"
                screen._provider_test_result not in screen._PROVIDER_TEST_SENTINELS
            ):
                screen._provider_test_result = screen._run_provider_readiness_test()
                screen._update_provider_test_result()
            if screen._navigation_provider:
                # A deep link's form now holds the model that was saved.
                screen._navigation_model = model
                screen._navigation_model_is_explicit = True
            screen._sync_provider_credential_widget(provider)
            screen._sync_provider_context_window_widget(provider, model)
            screen._update_provider_dynamic_widgets()
            from .providers_models_card import (
                refresh_next_new_chat,
                refresh_openai_reconnect_pending,
            )

            refresh_next_new_chat(screen)
            if provider_key == "openai" and connection_dirty:
                # A changed key, env var or endpoint can need a new review.
                refresh_openai_reconnect_pending(screen)
            # TASK-33007.2: a saved key or endpoint can change who leads
            # the provider list and its "configured: ..." help.
            screen._provider_configured_keys = None
            screen._refresh_provider_picker()
            screen._update_draft_status_widgets(self.category)
            conflict_target = screen._provider_navigation_conflict_target
            if conflict_target is not None:
                screen._provider_navigation_conflict_target = None
                screen._provider_return_outcome = None
                screen._navigation_provider = conflict_target.provider
                screen._navigation_model = conflict_target.model
                screen._navigation_model_is_explicit = conflict_target.pins_model
                screen._navigation_field = conflict_target.field
                screen._apply_navigation_provider_context(
                    conflict_target.provider,
                    conflict_target.model,
                    conflict_target.field,
                )
            elif screen._provider_return_target is not None:
                screen._provider_return_outcome = provider_return_outcome
            screen._update_provider_return_widgets()
            if screen._provider_return_outcome is not None:
                screen.call_after_refresh(screen._focus_provider_return_continuation)
            screen.app.notify(
                f"Provider and model settings saved: {PROVIDER_SAVE_SCOPE_COPY}"
                f"{join.receipt}",
                severity="information",
                markup=False,  # the receipt names a model id
            )
        else:
            if mutation_result.file_replaced:
                screen._provider_save_result = (
                    "Provider settings not fully applied: the file was written, "
                    "but the app could not reload it. Draft retained; restart "
                    "before retrying."
                )
            elif mutation_result.conflict:  # only join's check refuses here
                screen._provider_save_result = LIST_CHANGED_COPY
            else:
                screen._provider_save_result = (
                    "Provider settings not fully applied: the file was not "
                    "written. Draft retained; check config access and retry."
                )
            screen._set_static_text(
                "#settings-provider-save-result", screen._provider_save_result
            )
            screen.app.notify(screen._provider_save_result, severity="error")

    def revert(self, screen: SettingsScreen) -> None:
        dirty = self.has_unsaved_changes(screen)
        if screen._snapshot_preferences_unavailable and not dirty:
            screen.run_worker(
                screen._revert_snapshot_preferences(),
                group="settings-snapshot-revert",
                exclusive=True,
                exit_on_error=False,
            )
            return
        if not dirty:
            screen.app.notify(NO_CHANGES_TO_REVERT_COPY, severity="information")
            return
        screen._confirm_category_revert(self.category, lambda: self.discard(screen))

    def discard(self, screen: SettingsScreen) -> None:
        """Drop the draft and repaint the card from saved values (after ``r``)."""
        from ...Widgets.select_values import assign_select_value

        discarded = screen._settings_drafts.pop(self.category, None)
        screen.run_worker(
            screen._revert_snapshot_preferences(),
            group="settings-snapshot-revert",
            exclusive=True,
            exit_on_error=False,
        )
        screen._provider_api_key_cleared = None
        # A deep link's form goes back to the linked provider, not the default.
        values = screen._provider_display_setting_values()
        try:
            provider = str(values["provider"])
            screen._syncing_provider_selection = True
            try:
                revert_select = screen.query_one("#settings-provider-value", Select)
                # task-15740: prevent the posted echo the flag misses.
                with revert_select.prevent(Select.Changed):
                    # TASK-32533: same catalog-vs-composed-options
                    # disagreement as `_sync_provider_manual_widget`; a
                    # refusal needs no handling here because the
                    # `_sync_provider_manual_widget` call below falls the
                    # select back to the manual spelling.
                    assign_select_value(
                        revert_select,
                        screen._provider_select_value_for_provider(provider),
                    )
            finally:
                screen._syncing_provider_selection = False
            screen._sync_provider_manual_widget(provider)
            screen._set_model_field_value(
                str(values["model"]), provider=provider, quiet=False
            )
            endpoint_input = screen.query_one(
                "#settings-provider-endpoint-value", Input
            )
            endpoint_input.value = str(values["endpoint"])
            endpoint_input.placeholder = screen._provider_endpoint_placeholder(
                provider
            )
            api_key_input = screen.query_one("#settings-provider-api-key", Input)
            screen._set_provider_api_key_input_value(
                api_key_input,
                str(values.get("api_key") or ""),
            )
            api_key_input.placeholder = screen._provider_api_key_placeholder(provider)
            credential_input = screen.query_one(
                "#settings-provider-credential-env-var",
                Input,
            )
            credential_input.value = str(values["credential_env_var"])
            credential_input.placeholder = screen._provider_credential_placeholder(
                provider
            )
            # Values, and which rows this provider shows (and the window).
            screen._sync_provider_model_profile_widgets(
                provider, str(values["model"])
            )
        except QueryError:
            pass
        # Capture finding 5: the toast below is the revert's one report;
        # a line left from before went with the draft it described.
        screen._provider_save_result = ""
        screen._set_static_text("#settings-provider-save-result", "")
        # Only a discarded tested field voids the Test rows, and its
        # in-flight probe must not settle onto the saved identity.
        tested = {"provider", "model", "endpoint", "api_key", "credential_env_var"}
        if discarded is not None and discarded.dirty_keys & tested:
            screen._provider_evidence_store().invalidate()
            screen._mark_provider_test_result_stale()
            # A listing discovered from the discarded draft goes with it.
            screen._reset_provider_model_discovery_state(forget_pick=True)
        screen._update_provider_dynamic_widgets()
        screen._update_draft_status_widgets(self.category)
        if screen._active_category_id() is self.category:
            screen._scroll_impact_pane_to_field_guide(self.category)  # rows above it went
        screen.app.notify("Settings category changes reverted.", severity="information")

    def scope_text(self, screen: SettingsScreen) -> ScopeText:
        return ScopeText(
            # One-row form of PROVIDER_SAVE_SCOPE_COPY: change both together.
            banner=(
                "Applies to new and unused open chats · used chats keep theirs "
                "(Console: Alt+M)"
            ),
            guided=(
                "Guided edits: Save or Revert changes."
                if self.has_unsaved_changes(screen)
                else "Guided edits: change a field first."
            ),
            banner_revert_hint=False,  # the scope fills the 120-cell row
        )

    # -- optional members -------------------------------------------------

    def unsaved_count(self, screen: SettingsScreen) -> int:
        # Fields, not draft keys (the context window and its reset are one),
        # plus the snapshot preferences outside the draft.
        return len(screen._provider_unsaved_field_names())

    def after_change(self, screen: SettingsScreen, has_unsaved: bool) -> None:
        from ..Screens.settings_screen import (
            PROVIDER_NO_CHANGES_COPY,
            PROVIDER_SAVED_COPY,
        )
        from .providers_models_card import unsaved_edits_note

        screen._update_provider_return_widgets()
        # TASK-33007.4 (AC#3): the next new chat reads saved config, so a
        # dirty form says its edits wait for s, and (#3057) which ones.
        for note in screen.query("#settings-provider-next-chat-note").results(Static):
            note.display = has_unsaved
            note.update(unsaved_edits_note(screen))
        if has_unsaved and screen._provider_save_result in (
            PROVIDER_SAVED_COPY,
            PROVIDER_NO_CHANGES_COPY,
        ):
            screen._provider_save_result = ""
            screen._set_static_text("#settings-provider-save-result", "")
        # TASK-33007.6: the context window and snapshot drafts re-say
        # their Advanced titles here.
        screen._refresh_advanced()
        if screen.focused is not None and str(screen.focused.id or "").startswith(
            "settings-model-profile-"
        ):
            # Dirty/readiness copy above the disclosure can grow while
            # typing and push the active field past the compact fold.
            screen._reveal_settings_focus_after_refresh()

    def refresh_inspector_actions(self, screen: SettingsScreen) -> None:
        # While snapshot preferences cannot be read, ``r`` reloads them.
        if not (self.showing(screen) and screen._snapshot_preferences_unavailable):
            return
        try:
            button = screen.query_one("#settings-revert-category", Button)
        except QueryError:
            return
        button.disabled = False
        button.label = RELOAD_PREFERENCES_REVERT_LABEL

    def help_notes(self, screen: SettingsScreen) -> tuple[str, ...]:
        from ..Screens.settings_screen import PROVIDER_TEST_GUIDANCE

        return (f"Test provider (t): {PROVIDER_TEST_GUIDANCE}",)

    def inspector(self, screen: SettingsScreen) -> ComposeResult:
        # TASK-33007.4: Applies to, Next new chat, the focused field and
        # Key, composed beside the card (spec mock (c)).
        from .providers_models_card import compose_providers_models_inspector

        return compose_providers_models_inspector(screen)

    def inspector_actions(
        self, screen: SettingsScreen, save: Button, revert: Button
    ) -> tuple[Widget, ...]:
        recovery = screen._vllm_default_recovery()
        if recovery is not None:  # cleanup still owns the provider settings
            save.disabled = revert.disabled = True
        elif screen._snapshot_preferences_unavailable:
            revert.disabled = False
            revert.label = RELOAD_PREFERENCES_REVERT_LABEL
        recovery_status = Static(
            screen._vllm_default_recovery_copy(recovery),
            id="settings-vllm-handoff-recovery-status",
            classes="settings-status-row",
        )
        recovery_status.display = recovery is not None
        recovery_button = Button(
            "Retry provider handoff cleanup",
            id="settings-vllm-handoff-recovery",
            variant="warning",
            tooltip=(
                "Retry the application-owned release without saving any "
                "provider settings."
            ),
        )
        recovery_button.display = recovery is not None
        return (recovery_status, recovery_button)

    def test(self, screen: SettingsScreen) -> bool:
        screen._test_provider_settings()
        return True

    def navigate(self, screen: SettingsScreen, context: Mapping[str, object]) -> bool:
        screen._route_to_provider_settings(context)
        return True

    def focus(self, screen: SettingsScreen, widget_id: str) -> bool:
        screen._active_settings_field_id = screen._guided_field_id(
            self.category, widget_id
        )
        screen._refresh_provider_field_guidance()
        screen._scroll_impact_pane_to_field_guide(self.category)
        return True

    def poll(self, screen: SettingsScreen) -> bool:
        from .providers_models_card import refresh_key_rows

        provider = screen._provider_widget_value()
        if not screen._subscription_readiness_changed(
            self.category,
            provider,
            screen._provider_auth_source_value(provider),
            lambda: screen._provider_auth_readiness_config(provider),
        ):
            return True
        refresh_key_rows(screen, provider)
        tested_draft = screen._provider_subscription_test
        if tested_draft is None:
            return True
        if tested_draft != (provider, screen._provider_draft_generation):
            screen._provider_subscription_test = None
            return True
        screen._provider_test_result = screen._run_provider_readiness_test()
        screen._update_provider_test_result()
        return True


NETWORK_PANEL = NetworkPanel()
PROVIDERS_MODELS_PANEL = ProvidersModelsPanel()

#: Categories served through a registered panel. For these the screen asks
#: the panel instead of keeping an arm; add a category here when it moves.
CATEGORY_PANELS: dict[SettingsCategoryId, SettingsCategoryPanel] = {
    SettingsCategoryId.NETWORK: NETWORK_PANEL,
    SettingsCategoryId.PROVIDERS_MODELS: PROVIDERS_MODELS_PANEL,
    SettingsCategoryId.SPEECH_TTS: SpeechTTSCategoryPanel(),
}


def provider_endpoint_value(screen: SettingsScreen, provider: str) -> str:
    """The endpoint the Providers card's Endpoint field shows for ``provider``.

    MLX-LM's is its ``host`` and ``port`` as ``http://<host>:<port>/v1``
    (TASK-41145, owner decision 2026-11-16); a saved ``api_url`` is ignored,
    as its adapter ignores it.

    Args:
        screen: The Settings screen.
        provider: The provider the card is on.

    Returns:
        The endpoint, or "" when none is configured.
    """
    from ..Screens.settings_screen import PROVIDER_ENDPOINT_KEYS, provider_config_key
    from ...Chat.provider_setup_persistence import (
        MLX_HOST_PORT_PROVIDER_KEYS,
        mlx_saved_endpoint,
    )

    provider_config = screen._provider_config(provider)
    if provider_config_key(provider) in MLX_HOST_PORT_PROVIDER_KEYS:
        return mlx_saved_endpoint(provider_config)
    endpoint_key = screen._provider_endpoint_setting_key(provider)
    value = provider_config.get(endpoint_key)
    if value is None:
        for key in PROVIDER_ENDPOINT_KEYS:
            value = provider_config.get(key)
            if value is not None:
                break
    return str(value or "").strip()


def provider_endpoint_row(screen: SettingsScreen, provider: str) -> str:
    """The "Endpoint key: ..." line naming where ``provider``'s endpoint is saved.

    Args:
        screen: The Settings screen.
        provider: The provider the card is on.

    Returns:
        The line; MLX-LM's names its ``host`` and ``port`` (TASK-41145).
    """
    from ..Screens.settings_screen import provider_config_key
    from ...Chat.provider_setup_persistence import MLX_HOST_PORT_PROVIDER_KEYS

    registry = screen._provider_registry_endpoint(provider)
    if registry is not None:
        return f"Endpoint key: {registry[0]}"
    provider_key = provider_config_key(provider)
    if not provider_key:
        return "Endpoint key: provider required"
    if provider_key in MLX_HOST_PORT_PROVIDER_KEYS:
        return f"Endpoint key: api_settings.{provider_key}.host and .port"
    endpoint_key = screen._provider_endpoint_setting_key(provider)
    return f"Endpoint key: api_settings.{provider_key}.{endpoint_key}"


@dataclass(frozen=True)
class DomainCategoryOpenAction:
    """Optional handoff button rendered by a domain-owned Settings overview."""

    label: str
    button_id: str
    destination: str
    context: Mapping[str, object] | None = None


_DOMAIN_CATEGORY_OPEN_ACTIONS: Mapping[
    SettingsCategoryId, DomainCategoryOpenAction
] = {
    SettingsCategoryId.SKILLS: DomainCategoryOpenAction(
        label="Open Library ▸ Skills",
        button_id="settings-open-library-skills",
        destination="library",
        context={"mode": "skills"},
    ),
}


def domain_category_open_action(
    category: SettingsCategoryId,
) -> DomainCategoryOpenAction | None:
    """Return any handoff button configured for a domain-owned Settings category."""
    return _DOMAIN_CATEGORY_OPEN_ACTIONS.get(category)
