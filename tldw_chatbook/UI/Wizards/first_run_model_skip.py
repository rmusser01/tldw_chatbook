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

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Callable

from tldw_chatbook.UI.Wizards import first_run_setup_state as wizard_state

#: The confirm's buttons. 'Choose a model' is the focused (cancel) one.
CHOOSE_LABEL = "Choose a model"
SKIP_KEEP_KEY_LABEL = "Skip — keep the key, no default model"
#: A provider set up with no key (a local server) keeps its address instead.
SKIP_KEEP_ADDRESS_LABEL = "Skip — keep the address, no default model"
#: Anthropic signed in with a Claude subscription keeps that sign-in (r1-01).
SKIP_KEEP_SIGN_IN_LABEL = "Skip — keep the sign-in, no default model"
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


def _saved_config(wizard: Any) -> Mapping[str, Any]:
    """The persisted config a skip is decided against (the live copy as a
    fallback), so the confirm names what the Summary will read."""
    try:
        from tldw_chatbook.config import get_atomic_config_snapshot

        return get_atomic_config_snapshot().values
    except Exception:
        config = getattr(getattr(wizard, "app_instance", None), "app_config", None)
        return config if isinstance(config, Mapping) else {}


def _current_default(config: Mapping[str, Any]) -> tuple[str, str]:
    """``[chat_defaults]``' provider and model, stripped ("" when unset)."""
    defaults = config.get("chat_defaults")
    if not isinstance(defaults, Mapping):
        return "", ""
    return (
        str(defaults.get("provider") or "").strip(),
        str(defaults.get("model") or "").strip(),
    )


def _skip_label(draft: wizard_state.FirstRunProviderDraft, config: Mapping[str, Any]) -> str:
    if wizard_state.discovery_sends_a_key(draft):
        return SKIP_KEEP_KEY_LABEL
    from tldw_chatbook.Chat.provider_readiness import uses_claude_subscription

    if uses_claude_subscription(draft.provider, config):
        return SKIP_KEEP_SIGN_IN_LABEL
    return SKIP_KEEP_ADDRESS_LABEL


def _what_skip_saves(
    draft: wizard_state.FirstRunProviderDraft, display: str, label: str
) -> str:
    """What Skip keeps, true to where the key came from (code review, item 4):
    typed on Provider, already saved (a re-run), read from an environment
    variable, or none at all (an address, typed, found or saved before)."""
    credential = draft.credential
    if label == SKIP_KEEP_SIGN_IN_LABEL:
        return f"keeps your {display} sign-in"
    if label == SKIP_KEEP_ADDRESS_LABEL:
        return f"saves the {display} address without a key"
    if credential.source == "stored":
        return f"saves the {display} connection with the key already saved"
    if credential.source == "environment":
        # An environment source's value is the variable's name, never a key.
        variable = wizard_state._credential_value_for_boundary(credential)
        return f"saves the {display} connection that reads its key from {variable}"
    return f"saves the {display} connection you entered"


def _failed_check_sentence(step: Any, display: str, failure: str) -> str:
    """What the last check found, from its classified failure (review r2-04).

    The skip confirm comes before the probe-failure gate, and Skip passes
    it, so this body is the only place the user hears that the provider
    rejected the key (key_check's rejected-key reason, in the provider's
    words when it gave one) or what else failed (the Summary's wording).
    """
    from tldw_chatbook.UI.Wizards import first_run_key_check as key_check

    if failure == wizard_state.PROVIDER_PROBE_AUTH:
        reason = key_check.rejected_key_message(
            display,
            key_check.recorded_outcome(
                step.wizard, getattr(step, "_rendered_discovery_key", None)
            ),
        )
        if reason:
            return f"{reason} Skip saves it anyway."
        return f"{display} rejected this key when models were listed; Skip saves it anyway."
    found = wizard_state.probe_failure_summary_detail(failure).removeprefix("saved, but ")
    if not found:
        return "Its last check failed, so it may not work yet."
    return f"Its last check failed: {found}. Skip saves it anyway."


def skip_confirmation(step: Any) -> SkipConfirmation | None:
    """The confirm for Next on Model with a staged provider and no model.

    Args:
        step: The ``ModelStep``.

    Returns:
        The two-button question, or None when a model is chosen or nothing
        is staged (then there is nothing a skip could keep or lose).
    """
    wizard = getattr(step, "wizard", None)
    draft = _staged_draft(wizard)
    if draft is None or step._effective_model_id():
        return None
    display = _display(draft.provider)
    config = _saved_config(wizard)
    label = _skip_label(draft, config)
    kept = _what_skip_saves(draft, display, label)
    default_provider, default_model = _current_default(config)
    # Review r1-05: name the default the skip leaves in place.
    current = (
        f" ({_display(default_provider)} · {default_model})"
        if default_provider and default_model
        else ""
    )
    message = (
        f"Skip {kept} and leaves the default chat model as it is{current}. "
        "You can choose a model later in Settings ▸ Providers & Models."
    )
    failure = step.current_probe_failure()
    if failure:
        message += " " + _failed_check_sentence(step, display, failure)
    return SkipConfirmation(
        title=SKIP_TITLE,
        message=message,
        confirm_label=label,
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
        wizard: The ``SetupWizardContainer``.

    Returns:
        ``(True, "")`` once saved, or when nothing is staged; otherwise
        ``(False, why)``. A staged connection with no way to save it is
        refused, never passed as saved (review r1-04).
    """
    draft = _staged_draft(wizard)
    if draft is None:
        return True, ""
    save = getattr(wizard, "commit_staged_provider_credentials", None)
    if not callable(save):
        return False, "Return to Provider and review the connection."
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


def skipped_provider(wizard: Any) -> str:
    """The provider whose Model step was skipped once its connection was saved.

    In the run that skipped, the staged draft says so. A resumed wizard has
    no staged draft (secrets never reach the checkpoint), but its checkpoint
    can only be past Provider with a provider chosen and Model left empty
    after that skip saved the connection: a skipped Provider records no
    provider, and a connection still only staged checkpoints at Provider
    (review r1-02).

    Returns:
        The provider key, or "" when Model was not skipped that way.
    """
    if _staged_draft(wizard) is not None:
        return _staged_draft(wizard).provider if model_skipped(wizard) else ""
    if getattr(wizard, "provider_setup_committed", False) is True:
        return ""
    data = getattr(wizard, "wizard_data", None)
    if not isinstance(data, Mapping):
        return ""
    provider = data.get(wizard_state.STEP_PROVIDER)
    model = data.get(wizard_state.STEP_MODEL)
    if not (isinstance(provider, Mapping) and isinstance(model, Mapping)):
        return ""
    key = str(provider.get("provider_key") or "").strip()
    return key if key and model.get("model_id") == "" else ""


def _same_provider(left: str, right: str) -> bool:
    """Whether two provider spellings name one config owner (an unknown one,
    such as a hand-edited default, matches nothing)."""
    from tldw_chatbook.Chat.provider_setup_persistence import canonical_provider_key

    try:
        return canonical_provider_key(left) == canonical_provider_key(right)
    except ValueError:
        return False


def _can_chat(provider: str, config: Mapping[str, Any]) -> bool:
    """Whether Console could send with ``provider`` as the saved config
    stands: the readiness check Console's own send gate reads, without
    blocking on a subscription lookup (the Summary paints on the event loop)."""
    if not provider:
        return False
    from tldw_chatbook.Chat.provider_readiness import get_provider_readiness

    try:
        readiness = get_provider_readiness(
            provider, config, background_credentials=True
        )
    except Exception:
        return False
    return readiness.ready is True


def _connection_saved(provider: str, config: Mapping[str, Any]) -> bool:
    """Whether the saved config holds ``provider``'s connection (re-review
    item 2): a key it resolves (``provider_credential_source``, Settings'
    'saved'), a Claude sign-in it is set to use, or none needed (a
    self-hosted server). Not readiness: that reads a sign-in's status from a
    background snapshot, "pending" in a freshly started app until its first
    read, and the Summary does not repaint when it lands."""
    if not provider:
        return False
    from tldw_chatbook.Chat.provider_readiness import (
        is_self_hosted_provider,
        provider_credential_source,
        uses_claude_subscription,
    )

    try:
        return bool(
            provider_credential_source(provider, config) is not None
            or uses_claude_subscription(provider, config)
            or is_self_hosted_provider(provider)
        )
    except Exception:
        return False


def rows_after_skip(
    rows: tuple[Any, ...],
    provider_key: str,
    row_states: dict[str, str],
    config: object,
    probe_failure: str = "",
) -> tuple[tuple[Any, ...], str | None]:
    """The Summary after a Model skip names the missing model, not Provider.

    The rows are read from the saved config, whose ``[chat_defaults]`` the
    skip left alone. The Provider row is labelled with that default's
    provider; it was ✓ when any provider had a key, so after an Anthropic
    skip on the shipped, keyless OpenAI default it read '✓ Provider — OpenAI'
    (review r1 F1). It now asks about that default's provider only
    (TASK-34100.20 review r2), so the raw row reads ✗ there. What decides
    is whether that default can chat, not which
    provider it is (review r2-01: r1's provider match painted '✗ Default
    model — not chosen' over a keyed OpenAI default Console would chat on).
    When both rows are ✓ and the default's provider is ready, the rows stay
    and Default model says the default is unchanged: '(already the default;
    you skipped choosing one)' when it is the provider just saved (r1-05),
    otherwise '<default> (unchanged; <provider> saved with no model)'.
    Otherwise Provider names the connection just saved and Default model
    says what is missing. After a failed check Provider says that too, as a
    saved provider's failed check does (live, the row read '✗ Provider — no
    credentials or saved endpoint' over a saved address). "Saved" is read
    from config (``_connection_saved``), never from the wizard's memory:
    with the key removed since the skip (another window, or between quit and
    resume), the config's own Provider row stands (code review, item 2), and
    a kept default reads '(unchanged)' without naming it (re-review item 1).

    Args:
        rows: The Summary rows built from config.
        provider_key: The staged provider.
        row_states: Each row's state, before any overlay.
        config: The saved config the rows were built from.
        probe_failure: The wizard's classified check failure, or "".

    Returns:
        The rows to paint, and the provider their Provider row names when
        the overlay rewrote it (None when the config's row stands, whose
        detail is the default's provider key). The Summary's key-check mark
        reads it, so a skipped NVIDIA NIM or unverified OpenRouter key is
        never ✓ (code review, item 1).
    """
    saved = config if isinstance(config, Mapping) else {}
    default_provider, default_model = _current_default(saved)
    default_chats = (
        row_states.get("Provider") == wizard_state.ROW_CONFIGURED
        and row_states.get("Default model") == wizard_state.ROW_CONFIGURED
        and _can_chat(default_provider, saved)
    )
    if default_chats and _same_provider(default_provider, provider_key):
        return tuple(
            replace(
                row,
                detail=f"{row.detail} (already the default; you skipped choosing one)",
            )
            if row.label == "Default model"
            else row
            for row in rows
        ), None
    display = _display(provider_key)
    failed = wizard_state.probe_failure_summary_detail(probe_failure)
    connection_saved = _connection_saved(provider_key, saved)
    named = provider_key if connection_saved and not default_chats else None

    def overlay(row: Any) -> Any:
        if row.label == "Provider" and not connection_saved:
            return row
        if row.label == "Provider" and failed:
            return replace(
                row, state=wizard_state.ROW_ATTENTION, detail=f"{display} — {failed}"
            )
        if row.label == "Provider":
            return row if default_chats else replace(
                row, state=wizard_state.ROW_CONFIGURED, detail=f"{display} (connection saved)"
            )
        if row.label == "Default model" and default_chats:
            # Re-review item 1: "saved" only when config still holds it.
            kept = f"; {display} saved with no model" if connection_saved else ""
            return replace(
                row,
                detail=f"{_display(default_provider)} · {default_model} (unchanged{kept})",
            )
        if row.label == "Default model":
            return replace(
                row,
                state=wizard_state.ROW_ATTENTION,
                detail=f"not chosen — pick a model from {display} to start chatting",
            )
        return row

    return tuple(overlay(row) for row in rows), named


def review_lands_on_model(
    wizard: Any, rows: tuple[Any, ...], probe_failure: str
) -> bool:
    """Whether 'Review provider setup' should open Model, not Provider.

    Only the model is missing: a provider is staged, the Provider row is ✓,
    the Default model row is not, and no check failed. A resumed run reviews
    from Provider (review r2-02, AC#1 amendment): the staged connection is
    not kept across restarts, so Model would have nothing a pick could save;
    Provider re-reads the saved key, and its Next reaches Model.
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
    "SKIP_KEEP_SIGN_IN_LABEL",
    "SKIP_TITLE",
    "SkipConfirmation",
    "commit_without_model",
    "focus_model_choice",
    "model_skipped",
    "review_lands_on_model",
    "rows_after_skip",
    "skip_confirmation",
    "skipped_provider",
]
