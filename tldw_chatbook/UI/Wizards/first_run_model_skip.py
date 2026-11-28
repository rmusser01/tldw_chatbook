"""Skipping first-run setup's Model step keeps the key (TASK-34100.7 AC#1).

Review finding model-01 (2026-10-02, P0), also TASK-26837. Provider only
stages the connection; the old skip-safe Model commit wrote nothing, so Next
or Enter with no model chosen threw away the key just typed (or the server
address just tested), while the Summary blamed the user: '✗ Provider — no
credentials or saved endpoint'. A skip now asks first, then saves the staged
credential and endpoint under ``[api_settings.<provider>]`` and leaves
``[chat_defaults]`` and the provider's remembered model alone.

These helpers hold the pieces the pinned step and container modules call:
the confirm before the skip, the save, and the Summary rows after it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable

from tldw_chatbook.UI.Wizards import first_run_setup_state as wizard_state

#: The confirm's buttons. 'Choose a model' is the focused (cancel) one.
CHOOSE_LABEL = "Choose a model"
SKIP_KEEP_KEY_LABEL = "Skip — keep the key, no default model"
#: A provider set up with no key (a local server) keeps its address instead.
SKIP_KEEP_ADDRESS_LABEL = "Skip — keep the address, no default model"
SKIP_TITLE = "No model chosen"


@dataclass(frozen=True, slots=True)
class SkipConfirmation:
    """The question Next asks on Model when no model is chosen."""

    title: str
    message: str
    confirm_label: str
    cancel_label: str
    on_cancel: Callable[[], None] | None = None
    #: Widens the dialog so the Skip label fits at 80x24 (_wizards.tcss).
    classes: str = "setup-skip-model-confirm"


def _staged_draft(wizard: Any) -> wizard_state.FirstRunProviderDraft | None:
    draft = getattr(wizard, "staged_provider_draft", None)
    return draft if type(draft) is wizard_state.FirstRunProviderDraft else None


def _display(provider_key: str) -> str:
    from tldw_chatbook.Chat.provider_catalog import provider_display_name

    return provider_display_name(provider_key)


def skip_confirmation(step: Any) -> SkipConfirmation | None:
    """The confirm for Next on Model with a staged provider and no model.

    Args:
        step: The ``ModelStep``.

    Returns:
        The two-button question, or None when a model is chosen or nothing
        is staged (then there is nothing a skip could keep or lose).
    """
    draft = _staged_draft(getattr(step, "wizard", None))
    if draft is None or step._effective_model_id():
        return None
    display = _display(draft.provider)
    message = (
        f"Skip saves the {display} connection you entered and leaves the "
        "default chat model as it is. You can choose a model later in "
        "Settings ▸ Providers & Models."
    )
    if step.current_probe_failure():
        message += " Its last check failed, so it may not work yet."
    return SkipConfirmation(
        title=SKIP_TITLE,
        message=message,
        confirm_label=(
            SKIP_KEEP_KEY_LABEL
            if wizard_state.discovery_sends_a_key(draft)
            else SKIP_KEEP_ADDRESS_LABEL
        ),
        cancel_label=CHOOSE_LABEL,
        on_cancel=lambda: focus_model_choice(step),
    )


def focus_model_choice(step: Any) -> None:
    """'Choose a model': back to the list, or the model ID field without one."""
    from textual.widgets import Input, RadioSet

    try:
        radio_set = step.query_one("#setup-model-choice", RadioSet)
        target = (
            radio_set
            if radio_set.can_focus and radio_set.display
            else step.query_one("#setup-model-custom", Input)
        )
    except Exception:
        return
    target.focus()


async def commit_without_model(wizard: Any) -> tuple[bool, str]:
    """Model's commit with no model: save the staged connection on its own.

    Args:
        wizard: The ``SetupWizardContainer`` (a bare test double without the
            save is treated as having nothing staged).

    Returns:
        ``(True, "")`` once saved, or when nothing is staged; otherwise
        ``(False, why)``.
    """
    save = getattr(wizard, "commit_staged_provider_credentials", None)
    draft = _staged_draft(wizard)
    if draft is None or not callable(save):
        return True, ""
    if await save():
        return True, ""
    from tldw_chatbook.UI.Wizards import first_run_provider_skip as provider_skip

    result = getattr(wizard, "_provider_last_config_result", None)
    if getattr(result, "conflict", False) or getattr(result, "failure_phase", None):
        return False, provider_skip.model_save_failure_message(wizard)
    return False, (
        f"Couldn't save the {_display(draft.provider)} connection. Go Back to "
        "Provider to check it, then press Next again."
    )


def model_skipped(wizard: Any) -> bool:
    """Whether this run saved the staged connection with no default model."""
    return bool(
        getattr(wizard, "provider_credentials_saved", False) is True
        and getattr(wizard, "provider_setup_committed", False) is not True
    )


def rows_after_skip(
    rows: tuple[Any, ...], provider_key: str, row_states: dict[str, str]
) -> tuple[Any, ...]:
    """The Summary after a Model skip names the missing model, not Provider.

    The rows are read from the saved config, whose ``[chat_defaults]`` the
    skip left alone, so the Provider row used to report that default's
    provider ('✗ Provider — no credentials or saved endpoint'). When that
    saved default can already chat (both rows ✓), the rows stay: it is what
    Console will use. Otherwise Provider names the connection just saved and
    Default model says what is missing.

    Args:
        rows: The Summary rows built from config.
        provider_key: The staged provider.
        row_states: Each row's state, before any overlay.

    Returns:
        The rows to paint.
    """
    if (
        row_states.get("Provider") == wizard_state.ROW_CONFIGURED
        and row_states.get("Default model") == wizard_state.ROW_CONFIGURED
    ):
        return rows
    display = _display(provider_key)

    def overlay(row: Any) -> Any:
        if row.label == "Provider":
            return replace(
                row, state=wizard_state.ROW_CONFIGURED, detail=f"{display} (connection saved)"
            )
        if row.label == "Default model":
            return replace(
                row,
                state=wizard_state.ROW_ATTENTION,
                detail=f"not chosen — choose a {display} model to start chatting",
            )
        return row

    return tuple(overlay(row) for row in rows)


def review_lands_on_model(
    wizard: Any, rows: tuple[Any, ...], probe_failure: str
) -> bool:
    """Whether 'Review provider setup' should open Model, not Provider.

    Only the model is missing: a provider is staged, the Provider row is ✓,
    the Default model row is not, and no check failed.
    """
    states = {row.label: row.state for row in rows}
    return bool(
        not probe_failure
        and _staged_draft(wizard) is not None
        and states.get("Provider") == wizard_state.ROW_CONFIGURED
        and states.get("Default model") != wizard_state.ROW_CONFIGURED
    )


__all__ = [
    "CHOOSE_LABEL",
    "SKIP_KEEP_ADDRESS_LABEL",
    "SKIP_KEEP_KEY_LABEL",
    "SKIP_TITLE",
    "SkipConfirmation",
    "commit_without_model",
    "focus_model_choice",
    "model_skipped",
    "review_lands_on_model",
    "rows_after_skip",
    "skip_confirmation",
]
