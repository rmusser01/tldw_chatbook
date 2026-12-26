"""
Password Dialog for Config Encryption
------------------------------------

Provides modal dialogs for entering master password for config file encryption.
Supports both initial password setup and password entry for decryption.
"""

from dataclasses import dataclass, field as dataclass_field
from typing import Optional, Callable, Literal
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Container, Vertical, VerticalScroll, Horizontal
from textual.screen import ModalScreen
from textual.widgets import Button, Label, Input, Static
from textual.validation import Length
from loguru import logger

from .state_checkbox import StateCheckbox


@dataclass(frozen=True)
class PasswordChange:
    """What a ``mode="change"`` dialog dismisses with (TASK-34100.4).

    ``change_encryption_password(old, new)`` needs both passwords; the old
    change mode had one field plus a confirm. ``repr`` hides both values.
    """

    current: str = dataclass_field(repr=False)
    new: str = dataclass_field(repr=False)


#: Shown wherever a user is about to enable config encryption for the first
#: time. Encrypting rewrites config.toml through a TOML parse/serialize
#: round-trip (tomllib.load + toml.dumps), which preserves every value and
#: type losslessly but drops comments and reorders tables -- there is no
#: comment-preserving TOML writer in use here, and the fix for this review
#: is to warn, not to silently rewrite an annotated config (see task-851
#: review finding 3).
COMMENT_LOSS_WARNING = (
    "• Saving will rewrite config.toml: any comments or custom formatting "
    "in it will be lost (all values are preserved)"
)


class PasswordDialog(ModalScreen):
    """Dialog for entering master password for config encryption."""

    # TASK-21141 (UAT K-2): keyboard users need a way out. Escape follows
    # the same path as the Cancel button.
    # TASK-34100.4 review round 2 (F-R2-5): Tab and Shift+Tab are PRIORITY
    # bindings here. Textual's own Tab is a non-priority Screen binding: the
    # App forwards each key to the focused field first, so in a burst
    # ('current<Tab>new<Tab>new' from a password manager's auto-type) the
    # keys after a Tab reached the OLD field before the Tab moved focus, and
    # submit reported "Passwords do not match". A priority binding moves
    # focus before the next key is forwarded.
    BINDINGS = [
        Binding("escape", "cancel_dialog", "Cancel", show=False),
        Binding("tab", "app.focus_next", "Next field", show=False, priority=True),
        Binding(
            "shift+tab",
            "app.focus_previous",
            "Previous field",
            show=False,
            priority=True,
        ),
    ]

    # TASK-34100.4 (protect-summary-05): the first password field takes focus
    # on open, so typing without Tab fills it. Without this, App.AUTO_FOCUS
    # ('*') picked the VerticalScroll wrapper: keystrokes vanished and its
    # focus border drew a stray inner frame. Change mode overrides this per
    # instance to its current-password field.
    AUTO_FOCUS = "#password-input"

    DEFAULT_CSS = """
    PasswordDialog {
        align: center middle;
    }
    
    PasswordDialog > Container {
        background: $surface;
        border: thick $primary;
        padding: 1 2;
        width: 90%;
        max-width: 60;
        height: auto;
        max-height: 92%;
    }

    PasswordDialog .dialog-title {
        dock: top;
        width: 100%;
        height: auto;
        text-align: center;
        text-style: bold;
        margin-bottom: 1;
        color: $primary;
    }

    PasswordDialog .dialog-body {
        height: auto;
        max-height: 1fr;
    }

    PasswordDialog .dialog-footer {
        dock: bottom;
        height: auto;
    }

    PasswordDialog .dialog-hint {
        text-align: center;
        color: $text-muted;
        height: 1;
    }
    
    PasswordDialog .dialog-message {
        margin-bottom: 1;
        color: $text;
    }
    
    PasswordDialog .password-input {
        margin-bottom: 1;
        width: 100%;
    }
    
    /* TASK-21141 (UAT K-3): a dialog-scoped class. The app-wide
       .error-message rule (border: round + padding + margin in
       _wizards.tcss) inflated the one-line error to ~7 rows and pushed
       the Cancel/Submit row past this container's max-height clip — the
       buttons stayed functional but invisible after a failed submit. */
    PasswordDialog .password-dialog-error {
        color: $error;
        margin-bottom: 1;
        display: none;
    }

    PasswordDialog .password-dialog-error.visible {
        display: block;
    }

    PasswordDialog .show-password-toggle {
        margin-bottom: 1;
    }
    
    PasswordDialog .button-container {
        align: center middle;
        height: auto;
        margin-top: 1;
    }
    
    PasswordDialog Button {
        margin: 0 1;
        min-width: 12;
    }
    
    PasswordDialog .strength-indicator {
        height: 1;
        margin-bottom: 1;
    }
    
    PasswordDialog .strength-weak {
        color: $error;
    }
    
    PasswordDialog .strength-medium {
        color: $warning;
    }
    
    PasswordDialog .strength-strong {
        color: $success;
    }
    """

    def __init__(
        self,
        mode: Literal["setup", "unlock", "change"] = "unlock",
        title: Optional[str] = None,
        message: Optional[str] = None,
        on_submit: Optional[Callable[[str], None]] = None,
        on_cancel: Optional[Callable[[], None]] = None,
        name: Optional[str] = None,
    ):
        """
        Initialize the password dialog.

        Args:
            mode: The dialog mode - "setup" for initial setup, "unlock" for decryption, "change" for changing password
            title: Custom title for the dialog
            message: Custom message to display
            on_submit: Callback when password is submitted
            on_cancel: Callback when dialog is cancelled
            name: Name for the screen
        """
        super().__init__(name=name)
        self.mode = mode
        if mode == "change":
            self.AUTO_FOCUS = "#current-password-input"
        self.custom_title = title
        self.custom_message = message
        self.on_submit_callback = on_submit
        self.on_cancel_callback = on_cancel

        # Set default titles and messages based on mode.
        # TASK-21141 (UAT K-5): sentence case, "set up" as the verb.
        if not self.custom_title:
            if mode == "setup":
                self.custom_title = "Set up master password"
            elif mode == "unlock":
                self.custom_title = "Enter master password"
            elif mode == "change":
                self.custom_title = "Change master password"

        if not self.custom_message:
            if mode == "setup":
                # TASK-21141 (UAT K-1/K-4): requirements and the
                # forgotten-password consequence stated BEFORE first submit,
                # not discovered through a failed attempt.
                # TASK-34100.4: a forgotten password no longer locks the
                # whole app -- startup offers a reset of the saved keys.
                self.custom_message = (
                    "Create a master password to encrypt your API keys and "
                    "sensitive configuration data. At least 8 characters. "
                    "If you forget it, the encrypted keys cannot be "
                    "recovered — you can reset them when chatbook starts and "
                    "re-enter them; nothing else is lost."
                )
            elif mode == "unlock":
                self.custom_message = (
                    "Enter your master password to decrypt the configuration file."
                )
            elif mode == "change":
                self.custom_message = (
                    "Enter your current master password, then choose a new "
                    "one (at least 8 characters). Your saved API keys are "
                    "re-encrypted with the new password."
                )

    def compose(self) -> ComposeResult:
        """Create the dialog layout."""
        with Container():
            yield Label(self.custom_title, classes="dialog-title")
            # TASK-21141 (UAT K-3): scrollable form body with pinned footer
            # buttons so Cancel/Submit stay inside the viewport even at 80x24.
            # TASK-34100.4: never focusable itself (see AUTO_FOCUS).
            with VerticalScroll(can_focus=False, classes="dialog-body"):
                yield Static(self.custom_message, classes="dialog-message")

                if self.mode == "change":
                    yield Input(
                        placeholder="Current master password",
                        password=True,
                        id="current-password-input",
                        classes="password-input",
                    )

                # Password input (length validator only for new passwords, not unlock)
                password_validators = (
                    [
                        Length(
                            minimum=8,
                            failure_description="Password must be at least 8 characters",
                        )
                    ]
                    if self.mode in ("setup", "change")
                    else []
                )
                yield Input(
                    placeholder=(
                        "New password" if self.mode == "change" else "Enter password"
                    ),
                    password=True,
                    id="password-input",
                    classes="password-input",
                    validators=password_validators,
                )

                # Confirm password for setup/change modes
                if self.mode in ["setup", "change"]:
                    yield Input(
                        placeholder=(
                            "Confirm new password"
                            if self.mode == "change"
                            else "Confirm password"
                        ),
                        password=True,
                        id="confirm-input",
                        classes="password-input",
                    )

                    # Password strength indicator
                    yield Static(
                        "", id="strength-indicator", classes="strength-indicator"
                    )

                # TASK-21141 (UAT K-6): let the user see what they typed.
                # TASK-34100.4: the shared glyph checkbox, so its state is a
                # ✓ / blank cell rather than a colour-only X.
                yield StateCheckbox(
                    "Show password",
                    id="show-password-toggle",
                    classes="show-password-toggle",
                )

                # Error message container (dialog-scoped class; see the
                # DEFAULT_CSS comment for why not .error-message).
                yield Static(
                    "",
                    id="error-message",
                    classes="password-dialog-error",
                    markup=False,
                )

            # Pinned footer outside the scroll container so buttons never clip.
            with Vertical(classes="dialog-footer"):
                with Horizontal(classes="button-container"):
                    yield Button("Cancel", variant="default", id="cancel-button")
                    yield Button("Submit", variant="primary", id="submit-button")
                yield Static("Esc to cancel", classes="dialog-hint")

    def check_password_strength(self, password: str) -> tuple[str, str]:
        """
        Check password strength and return strength level and message.

        Returns:
            Tuple of (strength_class, strength_message)
        """
        if len(password) < 8:
            return "strength-weak", "Too short"

        has_upper = any(c.isupper() for c in password)
        has_lower = any(c.islower() for c in password)
        has_digit = any(c.isdigit() for c in password)
        has_special = any(c in "!@#$%^&*()_+-=[]{}|;:,.<>?" for c in password)

        strength_score = sum([has_upper, has_lower, has_digit, has_special])

        if strength_score <= 1:
            return "strength-weak", "Weak password"
        elif strength_score == 2:
            return "strength-medium", "Medium strength"
        else:
            return "strength-strong", "Strong password"

    @on(StateCheckbox.Changed, "#show-password-toggle")
    def on_show_password_toggled(self, event: StateCheckbox.Changed) -> None:
        """Reveal or mask every password field (UAT K-6)."""
        for field in self.query(".password-input").results(Input):
            field.password = not event.value

    @on(Input.Changed)
    def on_any_input_changed(self, event: Input.Changed) -> None:
        """A stale error must not outlive the input it described (UAT K-3)."""
        self.hide_error()

    @on(Input.Changed, "#password-input")
    def on_password_changed(self, event: Input.Changed) -> None:
        """Update password strength indicator when password changes."""
        if self.mode in ["setup", "change"]:
            strength_indicator = self.query_one("#strength-indicator", Static)
            if event.value:
                strength_class, strength_msg = self.check_password_strength(event.value)
                strength_indicator.update(f"Password strength: {strength_msg}")
                strength_indicator.remove_class(
                    "strength-weak", "strength-medium", "strength-strong"
                )
                strength_indicator.add_class(strength_class)
            else:
                strength_indicator.update("")

    def show_error(self, message: str) -> None:
        """Display an error message."""
        error_widget = self.query_one("#error-message", Static)
        error_widget.update(message)
        error_widget.add_class("visible")
        error_widget.scroll_visible(animate=False)

    def hide_error(self) -> None:
        """Hide the error message."""
        error_widget = self.query_one("#error-message", Static)
        error_widget.remove_class("visible")

    @on(Button.Pressed, "#submit-button")
    def on_submit(self) -> None:
        """Handle submit button press."""
        self.hide_error()

        password_input = self.query_one("#password-input", Input)
        password = password_input.value

        # Validate password
        if not password:
            self.show_error("Password cannot be empty")
            return

        if self.mode in ("setup", "change") and len(password) < 8:
            self.show_error("Password must be at least 8 characters")
            return

        # For setup/change modes, check password confirmation
        if self.mode in ["setup", "change"]:
            confirm_input = self.query_one("#confirm-input", Input)
            confirm_password = confirm_input.value

            if password != confirm_password:
                self.show_error("Passwords do not match")
                return

        result: str | PasswordChange = password
        if self.mode == "change":
            current = self.query_one("#current-password-input", Input).value
            if not current:
                self.show_error("Enter your current master password")
                return
            if current == password:
                self.show_error("Choose a new password that is different")
                return
            result = PasswordChange(current=current, new=password)

        # Call the callback if provided
        if self.on_submit_callback:
            try:
                self.on_submit_callback(result)
                self.dismiss(result)
            except Exception as e:
                logger.error(
                    "Error in password submit callback (error_type={}).",
                    type(e).__name__,
                )
                self.show_error(str(e))
        else:
            self.dismiss(result)

    @on(Button.Pressed, "#cancel-button")
    def on_cancel(self) -> None:
        """Handle cancel button press."""
        if self.on_cancel_callback:
            self.on_cancel_callback()
        self.dismiss(None)

    def action_cancel_dialog(self) -> None:
        """Escape follows the exact Cancel-button path (UAT K-2)."""
        self.on_cancel()

    @on(Input.Submitted)
    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Handle Enter key in input fields."""
        if event.input.id == "current-password-input":
            self.query_one("#password-input", Input).focus()
        elif event.input.id == "password-input" and self.mode in ["setup", "change"]:
            # Move focus to confirm input
            self.query_one("#confirm-input", Input).focus()
        else:
            # Submit the form
            self.on_submit()


class EncryptionSetupDialog(ModalScreen):
    """Dialog for setting up config encryption with API key detection."""

    BINDINGS = [
        Binding("escape", "cancel_dialog", "Cancel", show=False),
    ]

    DEFAULT_CSS = """
    EncryptionSetupDialog {
        align: center middle;
    }

    EncryptionSetupDialog > Container {
        background: $surface;
        border: thick $primary;
        padding: 1 2;
        width: 90%;
        max-width: 70;
        height: auto;
        max-height: 90%;
    }

    EncryptionSetupDialog .dialog-title {
        dock: top;
        width: 100%;
        height: auto;
        text-align: center;
        text-style: bold;
        margin-bottom: 1;
        color: $primary;
    }

    EncryptionSetupDialog .dialog-body {
        height: auto;
        max-height: 1fr;
    }

    EncryptionSetupDialog .info-section {
        height: auto;
        margin-bottom: 1;
        padding: 1;
        background: $boost;
        border: solid $primary;
    }

    EncryptionSetupDialog .warning-section {
        height: auto;
        margin-bottom: 1;
        padding: 1;
        background: $warning 20%;
        border: solid $warning;
    }

    EncryptionSetupDialog .api-key-list {
        height: auto;
        margin: 1 0 0 0;
        padding-left: 2;
    }

    EncryptionSetupDialog .dialog-footer {
        dock: bottom;
        height: auto;
    }

    EncryptionSetupDialog .button-container {
        align: center middle;
        height: auto;
        margin-top: 1;
    }

    EncryptionSetupDialog .dialog-hint {
        text-align: center;
        color: $text-muted;
        height: 1;
    }

    EncryptionSetupDialog Button {
        margin: 0 1;
        min-width: 12;
    }
    """

    def __init__(
        self,
        detected_providers: list[str],
        on_proceed: Optional[Callable[[], None]] = None,
        on_cancel: Optional[Callable[[], None]] = None,
        name: Optional[str] = None,
    ):
        """
        Initialize the encryption setup dialog.

        Args:
            detected_providers: List of providers with detected API keys
            on_proceed: Callback when user proceeds with encryption
            on_cancel: Callback when user cancels
            name: Name for the screen
        """
        super().__init__(name=name)
        self.detected_providers = detected_providers
        self.on_proceed_callback = on_proceed
        self.on_cancel_callback = on_cancel

    def compose(self) -> ComposeResult:
        """Create the dialog layout."""
        with Container():
            yield Label("Config Encryption Setup", classes="dialog-title")

            with VerticalScroll(can_focus=False, classes="dialog-body"):
                # Info section
                with Vertical(classes="info-section"):
                    yield Static("🔐 API Keys Detected!")
                    yield Static(
                        f"\nFound API keys for {len(self.detected_providers)} provider(s):"
                    )

                    # List detected providers
                    api_key_list = "\n".join(
                        f"• {provider}" for provider in self.detected_providers
                    )
                    yield Static(api_key_list, classes="api-key-list", markup=False)

                # Warning section
                with Vertical(classes="warning-section"):
                    yield Static("⚠️  Important:")
                    yield Static(
                        "• You'll need to enter this password every time you start the app"
                    )
                    yield Static(
                        "• If you forget the password, you'll need to re-enter your API keys"
                    )
                    yield Static("• Make sure to use a strong, memorable password")
                    yield Static(COMMENT_LOSS_WARNING)

            # Pinned footer outside the scroll container so buttons never clip.
            with Vertical(classes="dialog-footer"):
                with Horizontal(classes="button-container"):
                    yield Button("Not Now", variant="default", id="cancel-button")
                    yield Button(
                        "Setup Encryption", variant="primary", id="proceed-button"
                    )
                yield Static("Esc to cancel", classes="dialog-hint")

    @on(Button.Pressed, "#proceed-button")
    def on_proceed(self) -> None:
        """Handle proceed button press."""
        if self.on_proceed_callback:
            self.on_proceed_callback()
        self.dismiss(True)

    @on(Button.Pressed, "#cancel-button")
    def on_cancel(self) -> None:
        """Handle cancel button press."""
        if self.on_cancel_callback:
            self.on_cancel_callback()
        self.dismiss(False)

    def action_cancel_dialog(self) -> None:
        """Escape follows the exact Cancel-button path."""
        self.on_cancel()
