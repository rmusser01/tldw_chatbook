"""Bounded, display-text-only parent history for an ephemeral Console side chat."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import islice
from typing import TYPE_CHECKING

from tldw_chatbook.DB.assistant_generation_state import (
    assistant_state_allows_provider_history,
)
from tldw_chatbook.Provider_Contract.thinking_blocks import (
    ThinkingEnvelopeValidationError,
)

from .console_chat_models import (
    ConsoleChatMessage,
    ConsoleMessageRole,
    ConsoleProviderSelection,
)
from .console_library_destination import fingerprint_console_provider_endpoint
from .console_provider_endpoints import (
    console_own_table_endpoint,
    effective_provider_endpoint,
)
from .llamacpp_think_filter import split_start_anchored_thinking

if TYPE_CHECKING:
    from .console_dispatch_checkpoint import ConsoleResolvedDestination
    from .console_provider_gateway import ConsoleProviderResolution


# Bound both the synchronous display scan and the text later given to the tokenizer.
_MAX_SCANNED_ROWS = 64
_MAX_MESSAGES = 16
_MAX_CHARACTERS = 16_000
# A long reply leaves this much room, so the question it answers is kept too.
_QUESTION_RESERVE = 1_000


@dataclass(frozen=True, slots=True)
class SideChatSnapshot:
    """Immutable plain text and destination facts captured when the modal opens."""

    workspace_id: str
    messages: tuple[tuple[str, str], ...] = field(repr=False)
    omitted: bool
    parent_provider: str = ""
    endpoint_fingerprint: str = field(default="", repr=False)
    observed_fingerprint: str | None = field(default=None, repr=False)

    @property
    def summary(self) -> str:
        """Summarize the available context without displaying its contents."""
        count = len(self.messages)
        summary = f"Captured {count} parent message{'s' if count != 1 else ''}."
        if self.omitted:
            summary += " Some history was omitted or shortened."
        return summary

    def allows(self, resolution: ConsoleProviderResolution) -> bool:
        """Require the selected adapter and its effective endpoint, including its path."""
        destination = getattr(resolution, "resolved_destination", None)
        verified = getattr(destination, "history_disclosure_fingerprint", "")
        provider = getattr(resolution, "selected_provider", "") or resolution.provider
        if not verified or provider != self.parent_provider:
            return False
        if self.observed_fingerprint is not None:
            return self.observed_fingerprint == verified
        if not self.endpoint_fingerprint:
            return False
        return self.endpoint_fingerprint == fingerprint_console_provider_endpoint(
            provider, getattr(resolution, "base_url", None)
        )


def side_chat_endpoint(
    selection: ConsoleProviderSelection, config: Mapping[str, object]
) -> str | None:
    """Resolve a parent or advisor endpoint from settings without provider I/O."""
    from .console_provider_support import resolve_console_provider_identity
    from .console_session_settings import console_provider_settings
    from .custom_endpoint_registry import entry_for, family_execution_key

    entry = entry_for(config, selection.provider)
    identity = resolve_console_provider_identity(
        family_execution_key(entry.family) if entry else selection.provider,
        handler_keys=(),
    )
    settings = console_provider_settings(config, identity.readiness_key)
    selected = (
        entry.base_url
        if entry and not selection.base_url_is_pinned
        else selection.base_url
    )
    effective = effective_provider_endpoint(
        identity.readiness_key, selected, settings, custom_endpoint=entry is not None
    )
    if identity.execution_key == "qwencloud":
        from ..LLM_Calls.qwencloud_url import (
            QwenCloudBaseURLValidationError,
            normalize_qwencloud_base_url,
        )

        try:
            return normalize_qwencloud_base_url(effective)
        except QwenCloudBaseURLValidationError:
            return None
    return console_own_table_endpoint(
        identity.execution_key, config, effective, settings, selected
    )


def capture_side_chat_snapshot(
    messages_newest_first: Iterable[ConsoleChatMessage],
    *,
    workspace_id: str,
    parent_destination: ConsoleResolvedDestination | None = None,
    history_omitted: bool = False,
    parent_selection: ConsoleProviderSelection | None = None,
    app_config: Mapping[str, object] | None = None,
) -> SideChatSnapshot:
    """Capture a recent suffix of the originating transcript's visible active branch.

    Args:
        messages_newest_first: Only rows belonging to the displayed branch, newest first.
        workspace_id: Originating chat's workspace.
        parent_destination: Last observed provider destination for this chat.
        history_omitted: Whether the display window has already excluded rows.
        parent_selection: Parent provider settings frozen when this view was opened.
        app_config: Current config used only to resolve the parent's endpoint.

    Returns:
        A bounded copy in chronological order, retaining just text and destination identity.
    """
    messages: list[tuple[str, str]] = []
    remaining = _MAX_CHARACTERS
    for index, row in enumerate(islice(messages_newest_first, _MAX_SCANNED_ROWS + 1)):
        if (
            index == _MAX_SCANNED_ROWS
            or len(messages) == _MAX_MESSAGES
            or not remaining
        ):
            history_omitted = True
            break
        if (
            row.role not in (ConsoleMessageRole.USER, ConsoleMessageRole.ASSISTANT)
            # Unsent and failed rows never reach the main model (``skip_failed``).
            or row.status == "failed"
            or row.generation_projection_quarantined
            or row.raw_cli_presentation is not None
            or row.attachments
            or row.image_data is not None
            or row.video_metadata is not None
            or (
                row.metadata
                and (
                    row.metadata.origin
                    or row.metadata.transcript_status == "empty"
                    or row.metadata.template_kind
                    or row.metadata.canvas_cards
                )
            )
        ):
            history_omitted = True
            continue
        content = row.variants.current.content if row.variants else row.content
        if not isinstance(content, str) or not content:
            continue
        # Reloaded rows normally have status "complete"; the generation state
        # still says that a reply failed. A live partial reply stays visible.
        if (
            row.role is ConsoleMessageRole.ASSISTANT
            and row.status not in ("pending", "streaming")
            and not assistant_state_allows_provider_history(
                state=row.assistant_generation_state,
                has_valid_continuation=False,
                content=content,
            )
        ):
            history_omitted = True
            continue
        # Before the limit, so hidden reasoning cannot crowd out the answer.
        if row.role is ConsoleMessageRole.ASSISTANT and content.lstrip().startswith(
            ("<think>", "<thinking>")
        ):
            history_omitted = True
            try:
                content = split_start_anchored_thinking(content).content
            except ThinkingEnvelopeValidationError:
                continue
        limit = remaining
        if row.role is ConsoleMessageRole.ASSISTANT:
            limit -= _QUESTION_RESERVE
            if limit <= 0:
                history_omitted = True
                break
        if len(content) > limit:
            content = content[:limit]
            history_omitted = True
        # Live @references echo the typed draft, but restored user rows can
        # contain the expanded file, directory listing or Git diff inline.
        if row.role is ConsoleMessageRole.USER and any(
            marker in content
            for marker in ("\n<file:", "\n<folder:", "\n<git-diff>", "\n<git-staged>")
        ):
            history_omitted = True
            continue
        if content.strip():
            messages.append((row.role.value, content))
            remaining -= len(content)

    # Strict providers reject a history that opens with a reply (task-427). The
    # question can be missing because of a limit above or a filtered row.
    while messages and messages[-1][0] == ConsoleMessageRole.ASSISTANT.value:
        messages.pop()
        history_omitted = True

    provider = parent_selection.provider if parent_selection else ""
    endpoint = (
        side_chat_endpoint(parent_selection, app_config or {})
        if parent_selection is not None and parent_destination is None
        else None
    )
    observed = (
        parent_destination.history_disclosure_fingerprint
        if parent_destination is not None
        else None
    )
    return SideChatSnapshot(
        workspace_id,
        tuple(reversed(messages)),
        history_omitted,
        provider,
        fingerprint_console_provider_endpoint(provider, endpoint),
        observed,
    )
