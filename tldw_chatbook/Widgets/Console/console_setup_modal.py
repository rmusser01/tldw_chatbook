"""Blocking first-run setup modal for the native Console workbench.

While provider setup is incomplete (``ConsoleSetupCardState.mode == "card"``),
this widget overlays the Console workbench (rail + transcript + composer) with a
dim backdrop and a centered "Get started" card. The card shows the three live
setup steps and up to three actions: provider recovery, a note in Library, and
the detected local server. It is Console-scoped: it lives inside the ChatScreen
(never an app-level modal), so the top navigation tab bar stays reachable. The
modal dismisses automatically the moment readiness + model are satisfied (the
guidance sync drives it).

The dim is the modal's own flat fill (``$background 60%``) and nothing is
drawn on it but the card (TASK-33008.4 retired the snow field that used to
sit there). Textual's alpha-background compositing only blends a widget's
background with its *ancestor* style chain (see ``DOMNode.background_colors``
/ ``Widget.opacity``); it does not re-composite the rendered pixels of
sibling widgets on a lower layer. So the fill hides the workbench beneath
rather than tinting it, and it needs a token distinctly darker than the
Console shell's ``$ds-surface-panel``: a same-color alpha fill over an
identically-colored ancestor is a no-op.

Tab and Shift+Tab cycle the actions the card shows, and wrap (TASK-32572).
"""

from __future__ import annotations

from typing import Any, ClassVar

from tldw_chatbook.Utils.input_validation import escape_markup
from textual.actions import SkipAction
from textual.app import ComposeResult, ScreenStackError
from textual.binding import Binding
from textual.containers import Vertical
from textual.css.query import NoMatches, QueryError
from textual.dom import NoScreen
from textual.events import Key, Resize
from textual.message_pump import NoActiveAppError
from textual.widgets import Button, Static

from tldw_chatbook.Chat.console_onboarding_state import (
    CONSOLE_SETUP_CARD_SUBTITLE,
    CONSOLE_SETUP_CARD_TITLE,
    CONSOLE_SETUP_ENV_KEY_ACTION_LIMIT,
    CONSOLE_SETUP_NOTES_ACTION_LABEL,
    CONSOLE_SETUP_NOTES_ACTION_TOOLTIP,
    CONSOLE_SETUP_STEP_DETAIL_INDENT,
    ConsoleDetectedServerAction,
    ConsoleEnvKeyAction,
    ConsoleReadyProviderAction,
    ConsoleReadyProviderChoice,
    ConsoleSetupCardState,
    ConsoleSetupStep,
    build_console_ready_provider_action,
    configured_ready_other_providers,
)
from tldw_chatbook.UI.Workbench.workbench_widgets import WorkbenchActionRequested


CONSOLE_SETUP_MODAL_STEP_COUNT = 3
CONSOLE_SETUP_MODAL_ACTION_ID = "console-setup-modal-action"
CONSOLE_SETUP_MODAL_SWITCH_READY_ACTION_ID = (
    "console-setup-modal-switch-ready-action"
)
CONSOLE_SETUP_MODAL_SWITCH_READY_WORKBENCH_ACTION = "switch-ready-provider"
CONSOLE_SETUP_MODAL_DETECTED_ACTION_ID = "console-setup-modal-detected-action"
CONSOLE_SETUP_MODAL_DETECTED_WORKBENCH_ACTION = "use-detected-local-server"
# TASK-34100.6 (review entry-exit-handoff-21): look for a local server again
# on request -- a quiet card never polls.
CONSOLE_SETUP_MODAL_LOOK_AGAIN_ID = "console-setup-modal-look-again"
CONSOLE_SETUP_MODAL_LOOK_AGAIN_WORKBENCH_ACTION = "look-again-local-server"
# task-32140: a needs-no-provider secondary action alongside the detected-
# server one -- same "extra affordance while blocking" shape.
CONSOLE_SETUP_MODAL_NOTES_ACTION_ID = "console-setup-modal-notes-action"
CONSOLE_SETUP_MODAL_NOTES_WORKBENCH_ACTION = "write-note-library"
#: TASK-34100.2 AC#12: one button per env-found provider key (index suffix).
CONSOLE_SETUP_MODAL_ENV_KEY_ACTION_ID = "console-setup-modal-env-key-action"
_DEFAULT_ACTION_LABEL = "Choose model"
_DEFAULT_ACTION_TOOLTIP = "Choose the provider and model for this Console session."
LOCAL_DISCOVERY_PORTS_LABEL = (
    "Ollama (:11434), LM Studio (:1234), llama.cpp (:8080/:9099), vLLM (:8000)"
)
_LOOK_AGAIN_NONE_TOOLTIP = (
    f"Checked localhost {LOCAL_DISCOVERY_PORTS_LABEL}. "
    "Start a server and try again, or choose Set up provider."
)

#: TASK-2154.8 (FR-09): one informational toast per blocking episode when the
#: user types while the composer is locked. Not per keystroke -- a toast on
#: every letter would be spam; one per episode makes the lock perceivable.
_TYPING_LOCKED_HINT = (
    "Typing is locked until setup finishes — press Enter to use the highlighted action."
)


def _coerce_card_state(value: object) -> ConsoleSetupCardState:
    """Guard against a transiently non-``ConsoleSetupCardState`` value."""
    if isinstance(value, ConsoleSetupCardState):
        return value
    return ConsoleSetupCardState(mode="quiet")


class ConsoleSetupModal(Vertical):
    """Console-scoped blocking overlay carrying the first-run setup card."""

    # TASK-32572: the modal is the focused action's ancestor, so these run
    # before ChatScreen's own Tab, which traps focus on the card but cannot
    # move it between the card's actions.
    BINDINGS: ClassVar[list[Binding]] = [
        Binding("tab", "cycle_action(1)", show=False),
        Binding("shift+tab", "cycle_action(-1)", show=False),
        Binding("alt+m", "switch_ready_provider", show=False),
    ]

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("id", "console-setup-modal")
        classes = kwargs.pop("classes", "")
        kwargs["classes"] = f"console-setup-modal-backdrop {classes}".strip()
        super().__init__(**kwargs)
        self._card_state = ConsoleSetupCardState(mode="quiet")
        self._action_label = _DEFAULT_ACTION_LABEL
        self._action_tooltip = _DEFAULT_ACTION_TOOLTIP
        self._detected_action: ConsoleDetectedServerAction | None = None
        self._env_key_actions: tuple[ConsoleEnvKeyAction, ...] = ()
        #: TASK-33008.4: a newly offered detected action takes focus once.
        self._detected_focus_pending = False
        self._ready_provider_action: ConsoleReadyProviderAction | None = None
        self._ready_provider_focus_pending = False
        self._local_discovery_scanning = False
        self._local_discovery_checked_none = False
        # Task-2852: a receipt line for a pending "Use in Console" handoff
        # (e.g. Library Search/RAG evidence) staged while setup is still
        # incomplete -- see `sync_card_state`'s `staged_evidence_notice`.
        self._staged_evidence_notice = ""
        #: FR-09 (TASK-2154.8): whether the typing-locked toast already fired
        #: for the current blocking episode; re-arms when the block lifts.
        self._typing_hint_shown = False
        self._short_layout: bool | None = None
        # Hidden until a card-mode state is synced in.
        self.display = False

    @property
    def detected_server_action(self) -> ConsoleDetectedServerAction | None:
        """Return the currently offered detected-local-server action."""
        return self._detected_action

    @property
    def env_key_actions(self) -> tuple[ConsoleEnvKeyAction, ...]:
        """The env-found provider offers currently on the card (AC#12)."""
        return self._env_key_actions

    @property
    def ready_provider_action(self) -> ConsoleReadyProviderAction | None:
        """Return the currently offered switch-to-ready-provider action."""
        return self._ready_provider_action

    @property
    def is_blocking(self) -> bool:
        """Return whether the modal is currently overlaying the workbench."""
        return self._card_state.mode == "card"

    def compose(self) -> ComposeResult:
        """Build the setup card, including its action buttons.

        Returns:
            The setup card with its title, steps, and action buttons
            (provider recovery, notes, and any detected-server action).
        """
        # Children mirror the container's blocking state so hidden-modal copy
        # never leaks into visible-text scrapes before the first guidance sync.
        blocking = self.is_blocking
        card = Vertical(
            id="console-setup-modal-card",
            classes="console-setup-modal-card",
        )
        card.display = blocking
        with card:
            title = Static(
                CONSOLE_SETUP_CARD_TITLE,
                id="console-setup-modal-title",
                classes="console-setup-modal-title",
            )
            title.display = blocking
            yield title
            # FR-10 (TASK-2154.8): plain-language explainer so the steps below
            # ("Connect a provider…") land for a first-time user.
            subtitle = Static(
                CONSOLE_SETUP_CARD_SUBTITLE,
                id="console-setup-modal-subtitle",
                classes="console-setup-modal-subtitle",
                markup=False,
            )
            subtitle.display = blocking
            yield subtitle
            staged_notice = Static(
                self._staged_evidence_notice,
                id="console-setup-modal-staged-notice",
                classes="console-setup-modal-staged-notice",
                markup=False,
            )
            staged_notice.display = blocking and bool(self._staged_evidence_notice)
            yield staged_notice
            for index in range(1, CONSOLE_SETUP_MODAL_STEP_COUNT + 1):
                step = self._step_at(index)
                step_row = Static(
                    self._step_text(index, step),
                    id=f"console-setup-step-{index}",
                    classes=self._step_classes(step),
                    markup=False,
                )
                step_row.display = blocking
                yield step_row
            # task-32555 AC#1: real button chrome. ``compact=True`` used to
            # render these as bare text lines (Textual's compact class forces
            # ``border: none !important``, so no sheet could give them an
            # edge); the border and the focus outline live in the Console
            # sheet's ``.console-setup-modal-action`` rules.
            # Keep primary as the first Button in DOM order (TASK-33008.3 AC#1).
            action = Button(
                self._action_label,
                id=CONSOLE_SETUP_MODAL_ACTION_ID,
                classes="console-setup-modal-action",
            )
            action.tooltip = self._action_tooltip
            action.display = blocking
            yield action
            switch_ready = Button(
                self._ready_provider_action_label(),
                id=CONSOLE_SETUP_MODAL_SWITCH_READY_ACTION_ID,
                classes="console-setup-modal-action console-setup-modal-detected-action",
            )
            switch_ready.tooltip = self._ready_provider_action_tooltip()
            switch_ready.display = blocking and self._ready_provider_action is not None
            yield switch_ready
            # task-32140: needs no provider -- shown whenever the card is
            # blocking, unlike the detected-server action which depends on
            # discovery finding something.
            notes_action = Button(
                CONSOLE_SETUP_NOTES_ACTION_LABEL,
                id=CONSOLE_SETUP_MODAL_NOTES_ACTION_ID,
                classes="console-setup-modal-action",
            )
            notes_action.tooltip = CONSOLE_SETUP_NOTES_ACTION_TOOLTIP
            notes_action.display = blocking
            yield notes_action
            detected = Button(
                self._detected_action_label(),
                id=CONSOLE_SETUP_MODAL_DETECTED_ACTION_ID,
                classes="console-setup-modal-action console-setup-modal-detected-action",
            )
            detected.tooltip = self._detected_action_tooltip()
            detected.display = blocking and self._detected_action is not None
            yield detected
            look_again = Button(
                "Look again for a local server",
                id=CONSOLE_SETUP_MODAL_LOOK_AGAIN_ID,
                classes="console-setup-modal-action",
            )
            look_again.tooltip = "Checks this computer for a running model server."
            look_again.display = blocking and self._detected_action is None
            yield look_again
            # TASK-34100.2 AC#12: "Found ANTHROPIC_API_KEY · Use Anthropic".
            for index in range(CONSOLE_SETUP_ENV_KEY_ACTION_LIMIT):
                env_key = Button(
                    "",
                    id=f"{CONSOLE_SETUP_MODAL_ENV_KEY_ACTION_ID}-{index}",
                    classes="console-setup-modal-action console-setup-modal-detected-action",
                )
                env_key.display = False
                yield env_key

    def sync_card_state(
        self,
        card_state: ConsoleSetupCardState,
        *,
        action_label: str = "",
        action_tooltip: str = "",
        staged_evidence_notice: str = "",
    ) -> None:
        """Refresh steps + primary action and toggle overlay visibility in place.

        Args:
            card_state: The current first-run setup card state.
            action_label: Primary action button label.
            action_tooltip: Primary action button tooltip.
            staged_evidence_notice: Task-2852 receipt line for a "Use in
                Console" handoff staged while setup is incomplete (e.g.
                ``"Library Search/RAG evidence staged — finish provider
                setup to use it."``), or ``""`` when nothing is staged.
                Only ever shown while the card is actually blocking.
        """
        self._card_state = _coerce_card_state(card_state)
        self._action_label = action_label.strip() or _DEFAULT_ACTION_LABEL
        self._action_tooltip = action_tooltip.strip() or _DEFAULT_ACTION_TOOLTIP
        self._staged_evidence_notice = staged_evidence_notice.strip()
        blocking = self.is_blocking
        if not blocking:
            # FR-09 (TASK-2154.8): block lifted -- re-arm the typing toast for
            # the next blocking episode.
            self._typing_hint_shown = False
            self._local_discovery_scanning = False
            self._local_discovery_checked_none = False
        self.display = blocking
        if not self.is_mounted:
            return
        for index in range(1, CONSOLE_SETUP_MODAL_STEP_COUNT + 1):
            step = self._step_at(index)
            try:
                widget = self.query_one(f"#console-setup-step-{index}", Static)
            except Exception:
                continue
            # TASK-33620.15.7: this sync runs on every 0.2 s run tick; an
            # unchanged step (the hidden card, most of all) must not request
            # a whole-screen reflow.
            text = self._step_text(index, step)
            if widget.content != text:
                widget.update(text)
            widget.set_classes(self._step_classes(step))
            # Own display must track blocking so hidden-modal content does not
            # leak into visible-text scrapes while the overlay is dismissed.
            widget.display = blocking
        for selector in (
            "#console-setup-modal-title",
            "#console-setup-modal-subtitle",
            "#console-setup-modal-card",
        ):
            try:
                self.query_one(selector).display = blocking
            except Exception:
                continue
        try:
            staged_widget = self.query_one("#console-setup-modal-staged-notice", Static)
        except Exception:
            pass
        else:
            if staged_widget.content != self._staged_evidence_notice:
                staged_widget.update(self._staged_evidence_notice)
            staged_widget.display = blocking and bool(self._staged_evidence_notice)
        self._sync_detected_action_button()
        self._sync_env_key_buttons()
        self._refresh_ready_provider_action()
        self._sync_ready_provider_action_button()
        try:
            notes_action = self.query_one(
                f"#{CONSOLE_SETUP_MODAL_NOTES_ACTION_ID}", Button
            )
        except Exception:
            pass
        else:
            notes_action.display = blocking
        try:
            action = self.query_one(f"#{CONSOLE_SETUP_MODAL_ACTION_ID}", Button)
        except Exception:
            return
        action.label = self._action_label
        action.tooltip = self._action_tooltip
        action.display = blocking
        if blocking:
            self._sync_compact_layout()

    def on_mount(self) -> None:
        self._sync_compact_layout()
        if self.is_blocking:
            self.call_after_refresh(self._reveal_focused_action)

    def on_resize(self, _event: Resize) -> None:
        self._sync_compact_layout()
        if self.is_blocking:
            self.call_after_refresh(self._reveal_focused_action)

    def _sync_compact_layout(self) -> None:
        """Compact vertical padding and action buttons on short viewports (80x24)."""
        if not self.is_mounted:
            return
        short = self.app.size.height < 28 or (
            self.size.height > 0 and self.size.height < 26
        )
        if short == self._short_layout:
            return
        self._short_layout = short
        self.set_class(short, "-short")
        for button in self.query(".console-setup-modal-action"):
            if isinstance(button, Button):
                button.compact = short

    def _reveal_focused_action(self) -> None:
        if not (self.is_mounted and self.is_blocking):
            return
        focused = self.screen.focused
        if isinstance(focused, Button) and focused in self._displayed_actions():
            focused.scroll_visible(animate=False)

    def sync_detected_server_action(
        self,
        action: ConsoleDetectedServerAction | None,
    ) -> None:
        """Offer (or withdraw) the detected-local-server secondary action.

        Args:
            action: Affordance built by ``build_console_detected_server_action``
                or ``None`` when no detected server should be offered.
        """
        action = action if isinstance(action, ConsoleDetectedServerAction) else None
        if action != self._detected_action:
            self._detected_focus_pending = action is not None
        self._detected_action = action
        if action is not None:
            self._local_discovery_scanning = False
            self._local_discovery_checked_none = False
        if self.is_mounted:
            self._sync_detected_action_button()

    def set_local_discovery_status(
        self, *, scanning: bool, checked_none: bool = False
    ) -> None:
        """Surface live progress and empty-result feedback for explicit 'Look again' clicks."""
        self._local_discovery_scanning = bool(scanning)
        self._local_discovery_checked_none = bool(checked_none) and not scanning
        if self.is_mounted:
            self._sync_detected_action_button()

    def sync_env_key_actions(self, actions: tuple[ConsoleEnvKeyAction, ...]) -> None:
        """Offer (or withdraw) the env-found provider actions (AC#12).

        Args:
            actions: Offers built by ``build_console_env_key_actions``.
        """
        self._env_key_actions = tuple(
            action for action in actions if isinstance(action, ConsoleEnvKeyAction)
        )[:CONSOLE_SETUP_ENV_KEY_ACTION_LIMIT]
        if self.is_mounted:
            self._sync_env_key_buttons()

    def _sync_env_key_buttons(self) -> None:
        """Refresh the env-key offer buttons in place."""
        for index in range(CONSOLE_SETUP_ENV_KEY_ACTION_LIMIT):
            try:
                button = self.query_one(
                    f"#{CONSOLE_SETUP_MODAL_ENV_KEY_ACTION_ID}-{index}", Button
                )
            except Exception:
                continue
            action = (
                self._env_key_actions[index]
                if index < len(self._env_key_actions)
                else None
            )
            # Env var and provider names are literal text, never markup.
            button.label = escape_markup(
                f"{action.detail} · {action.label}" if action else ""
            )
            button.tooltip = escape_markup(action.tooltip) if action else None
            button.display = self.is_blocking and action is not None

    def _sync_detected_action_button(self) -> None:
        """Refresh the secondary detected-server button in place."""
        try:
            detected = self.query_one(
                f"#{CONSOLE_SETUP_MODAL_DETECTED_ACTION_ID}", Button
            )
        except Exception:
            return
        detected.label = self._detected_action_label()
        detected.tooltip = self._detected_action_tooltip()
        detected.display = self.is_blocking and self._detected_action is not None
        try:
            look_again = self.query_one(f"#{CONSOLE_SETUP_MODAL_LOOK_AGAIN_ID}", Button)
        except (NoMatches, QueryError):
            return
        look_again.display = self.is_blocking and self._detected_action is None
        if self._local_discovery_scanning:
            look_again.label = "Looking for a local server…"
            look_again.disabled = True
            look_again.tooltip = "Scanning localhost for running model servers."
        elif self._local_discovery_checked_none:
            look_again.label = "Look again — none found"
            look_again.disabled = False
            look_again.tooltip = _LOOK_AGAIN_NONE_TOOLTIP
        else:
            look_again.label = "Look again for a local server"
            look_again.disabled = False
            look_again.tooltip = "Checks this computer for a running model server."

    def _detected_action_label(self) -> str:
        """Return the escaped label for the detected-server button."""
        if self._detected_action is None:
            return ""
        # Server-derived text (provider display + endpoint) must never be
        # interpreted as console markup inside a Button label.
        return escape_markup(self._detected_action.label)

    def _detected_action_tooltip(self) -> str:
        """Return the escaped tooltip for the detected-server button."""
        if self._detected_action is None:
            return ""
        # Tooltips render markup too; model ids/urls must stay literal.
        return escape_markup(self._detected_action.tooltip)

    def sync_ready_provider_action(
        self,
        action: ConsoleReadyProviderAction | None,
    ) -> None:
        """Offer (or withdraw) the switch-to-ready-provider card action.

        Args:
            action: Affordance built by ``build_console_ready_provider_action``
                or ``None`` when no ready provider should be offered.
        """
        action = action if isinstance(action, ConsoleReadyProviderAction) else None
        if action != self._ready_provider_action:
            self._ready_provider_focus_pending = (
                action is not None and self._detected_action is None
            )
        self._ready_provider_action = action
        if self.is_mounted:
            self._sync_ready_provider_action_button()

    def _refresh_ready_provider_action(self) -> None:
        """Inspect owning Console screen config for other ready configured providers."""
        step_one_active = (
            self.is_blocking
            and bool(self._card_state.steps)
            and self._card_state.steps[0].state == "active"
        )
        if not step_one_active:
            self._set_ready_provider_action(None)
            return
        try:
            screen = self.screen
        except (NoScreen, NoActiveAppError, ScreenStackError):
            return
        config_getter = getattr(screen, "_provider_readiness_app_config", None)
        display_getter = getattr(screen, "_active_console_provider_model_display", None)
        if not (callable(config_getter) and callable(display_getter)):
            return
        try:
            app_config = config_getter()
            provider, _model, settings = display_getter()
            settings_provider = settings.provider if settings is not None else None
            current = str(settings_provider or provider or "").strip()
            ready = configured_ready_other_providers(app_config, current)
            action = build_console_ready_provider_action(
                ready, card_mode=self._card_state.mode
            )
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
            action = None
        self._set_ready_provider_action(action)

    def _set_ready_provider_action(
        self, action: ConsoleReadyProviderAction | None
    ) -> None:
        if action != self._ready_provider_action:
            self._ready_provider_focus_pending = (
                action is not None and self._detected_action is None
            )
        self._ready_provider_action = action

    def _sync_ready_provider_action_button(self) -> None:
        """Refresh the switch-to-ready-provider button in place."""
        try:
            button = self.query_one(
                f"#{CONSOLE_SETUP_MODAL_SWITCH_READY_ACTION_ID}", Button
            )
        except (NoMatches, QueryError):
            return
        new_label = self._ready_provider_action_label()
        if str(button.label) != new_label:
            button.label = new_label
        new_tooltip = self._ready_provider_action_tooltip()
        if button.tooltip != new_tooltip:
            button.tooltip = new_tooltip
        new_display = self.is_blocking and self._ready_provider_action is not None
        if button.display != new_display:
            button.display = new_display
        self._sync_ready_provider_copy()

    def _ready_provider_names_brief(self) -> str:
        """Return a concise comma-separated list of ready provider display names."""
        if self._ready_provider_action is None:
            return ""
        providers: tuple[ConsoleReadyProviderChoice, ...] = (
            self._ready_provider_action.providers
        )
        if not providers:
            return ""
        shown = ", ".join(choice.display_name for choice in providers[:3])
        extra = len(providers) - 3
        return f"{shown} (+{extra} more)" if extra > 0 else shown

    def _sync_ready_provider_copy(self) -> None:
        """Keep Step 1 detail and subtitle honest when another provider is already ready."""
        if not self.is_mounted:
            return
        names = self._ready_provider_names_brief() if self.is_blocking else ""
        try:
            subtitle = self.query_one("#console-setup-modal-subtitle", Static)
        except (NoMatches, QueryError):
            subtitle = None
        if subtitle is not None:
            desired_subtitle = (
                f"Ready now: {names}. Press Enter or Alt+M to switch, "
                "or choose Set up provider to add another."
                if names
                else CONSOLE_SETUP_CARD_SUBTITLE
            )
            if subtitle.content != desired_subtitle:
                subtitle.update(desired_subtitle)
        try:
            step_one = self.query_one("#console-setup-step-1", Static)
        except (NoMatches, QueryError):
            return
        step = self._step_at(1)
        base_text = self._step_text(1, step)
        desired_step = (
            f"{base_text} · Ready now: {names}"
            if names and step.state == "active" and base_text
            else base_text
        )
        if step_one.content != desired_step:
            step_one.update(desired_step)

    def _ready_provider_action_label(self) -> str:
        """Return the escaped label for the switch-to-ready-provider button."""
        if self._ready_provider_action is None:
            return ""
        return escape_markup(self._ready_provider_action.label)

    def _ready_provider_action_tooltip(self) -> str:
        """Return the escaped tooltip for the switch-to-ready-provider button."""
        if self._ready_provider_action is None:
            return ""
        return escape_markup(self._ready_provider_action.tooltip)

    def _open_ready_provider_switcher(self) -> None:
        """Open Switch model from the blocking setup card."""
        from tldw_chatbook.UI.Console_Modules.model_switcher import (
            open_setup_card_switcher,
        )

        try:
            screen = self.screen
        except (NoScreen, NoActiveAppError, ScreenStackError):
            return
        if callable(getattr(screen, "_owns_console_screen_stack", None)):
            providers: tuple[ConsoleReadyProviderChoice, ...] = (
                self._ready_provider_action.providers
                if self._ready_provider_action is not None
                else ()
            )
            query = f"{providers[0].display_name} " if len(providers) == 1 else ""
            open_setup_card_switcher(screen, query=query)
        else:
            self.post_message(
                WorkbenchActionRequested(
                    CONSOLE_SETUP_MODAL_SWITCH_READY_WORKBENCH_ACTION
                )
            )

    def action_switch_ready_provider(self) -> None:
        """Handle Alt+M on the blocking card when another provider is ready."""
        if not self.is_blocking or self._ready_provider_action is None:
            raise SkipAction()
        self._open_ready_provider_switcher()

    def focus_primary_action(self) -> None:
        """Focus the card's first action while blocking.

        That is "Use detected <server>" while one is offered (TASK-33008.3:
        Enter, Enter is the local first run), "Switch to <provider>" when
        another configured provider is already ready, and the primary action
        otherwise. The button order on the card does not change.

        Every guidance sync calls this, so focus already on a shown action
        stays where Tab put it (TASK-33008.4). The one exception: a newly
        offered detected or ready-provider action takes focus once. The card's
        own screen is read, not the app's: under a dialog ``app.focused`` is
        the dialog's, and the sync moved the Console's remembered Tab stop.
        """
        actions = self._displayed_actions()
        if not actions:
            return
        if (
            self.screen.focused in actions
            and not self._detected_focus_pending
            and not self._ready_provider_focus_pending
        ):
            return
        self._detected_focus_pending = False
        self._ready_provider_focus_pending = False
        if self._detected_action is not None:
            action_id = CONSOLE_SETUP_MODAL_DETECTED_ACTION_ID
        elif self._ready_provider_action is not None:
            action_id = CONSOLE_SETUP_MODAL_SWITCH_READY_ACTION_ID
        else:
            action_id = CONSOLE_SETUP_MODAL_ACTION_ID
        try:
            target = self.query_one(f"#{action_id}", Button)
        except Exception:
            return
        target.focus()
        target.scroll_visible(animate=False)
        self.call_after_refresh(self._reveal_focused_action)

    def _displayed_actions(self) -> list[Button]:
        """The card's shown action buttons, in card order; none unless blocking."""
        if not (self.is_mounted and self.is_blocking):
            return []
        return [button for button in self.query(Button) if button.display]

    def action_cycle_action(self, step: int) -> None:
        """Move focus ``step`` actions along the card's shown actions, wrapping.

        Args:
            step: 1 for Tab, -1 for Shift+Tab.

        Raises:
            SkipAction: The card shows no action, so the screen's Tab runs.
        """
        actions = self._displayed_actions()
        if not actions:
            raise SkipAction()
        focused = self.app.focused
        index = (
            actions.index(focused) if focused in actions else (-1 if step > 0 else 0)
        )
        target = actions[(index + step) % len(actions)]
        target.focus()
        target.scroll_visible(animate=False)

    def on_key(self, event: Key) -> None:
        """Surface visible feedback when the user types while setup locks the composer.

        FR-09 (TASK-2154.8): with the workbench covered, printable keystrokes
        used to vanish silently (focus sits on the card's action button, which
        ignores them). While blocking, consume printable character keys -- this
        also keeps the screen's transcript j/k/c/e/r bindings inert under the
        overlay -- and raise one informational toast per blocking episode.
        Enter/Tab/Escape and other non-printables pass through untouched.
        """
        if not self.is_blocking:
            return
        if event.key == "alt+m":
            return
        character = event.character
        if not character or not character.isprintable():
            return
        event.stop()
        event.prevent_default()
        if self._typing_hint_shown:
            return
        self._typing_hint_shown = True
        try:
            self.app.notify(_TYPING_LOCKED_HINT, severity="information")
        except Exception:  # pragma: no cover - notify must never break key handling
            pass

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Route card actions through the owning Workbench screen.

        Args:
            event: The button-press event; ``event.button.id`` selects
                which ``WorkbenchActionRequested`` action id gets posted
                (detected-server, notes, or provider recovery).
        """
        if event.button.id == CONSOLE_SETUP_MODAL_SWITCH_READY_ACTION_ID:
            event.stop()
            self._open_ready_provider_switcher()
            return
        if event.button.id == CONSOLE_SETUP_MODAL_DETECTED_ACTION_ID:
            event.stop()
            self.post_message(
                WorkbenchActionRequested(CONSOLE_SETUP_MODAL_DETECTED_WORKBENCH_ACTION)
            )
            return
        if event.button.id == CONSOLE_SETUP_MODAL_LOOK_AGAIN_ID:
            event.stop()
            self.post_message(
                WorkbenchActionRequested(CONSOLE_SETUP_MODAL_LOOK_AGAIN_WORKBENCH_ACTION)
            )
            return
        button_id = event.button.id or ""
        if button_id.startswith(f"{CONSOLE_SETUP_MODAL_ENV_KEY_ACTION_ID}-"):
            event.stop()
            index = int(button_id.rsplit("-", 1)[1])
            if index < len(self._env_key_actions):
                self.post_message(
                    WorkbenchActionRequested(
                        self._env_key_actions[index].workbench_action
                    )
                )
            return
        if event.button.id == CONSOLE_SETUP_MODAL_NOTES_ACTION_ID:
            event.stop()
            self.post_message(
                WorkbenchActionRequested(CONSOLE_SETUP_MODAL_NOTES_WORKBENCH_ACTION)
            )
            return
        if event.button.id != CONSOLE_SETUP_MODAL_ACTION_ID:
            return
        event.stop()
        self.post_message(WorkbenchActionRequested("provider-recovery"))

    def _step_at(self, index: int) -> ConsoleSetupStep:
        steps = self._card_state.steps
        if 1 <= index <= len(steps):
            return steps[index - 1]
        return ConsoleSetupStep(state="pending", label="")

    @staticmethod
    def _step_text(index: int, step: ConsoleSetupStep) -> str:
        if not step.label:
            return ""
        text = f"{index}. {step.glyph} {step.label}"
        if step.detail:
            # TASK-33005.3: the active step's detail is the readiness word; it
            # gets its own line under the label so a wrap never splits it.
            joiner = (
                f"\n{CONSOLE_SETUP_STEP_DETAIL_INDENT}"
                if step.state == "active"
                else "  "
            )
            text = f"{text}{joiner}{step.detail}"
        return text

    @staticmethod
    def _step_classes(step: ConsoleSetupStep) -> str:
        return f"console-setup-step console-setup-step-{step.state}"
