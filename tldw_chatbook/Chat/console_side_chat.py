"""Ephemeral Console side questions about a selection or the parent conversation.

The gateway prepares and streams a single ephemeral request. The service has
no parent store, tool execution or persistence dependencies.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from loguru import logger

from tldw_chatbook.Provider_Contract import ChatAPIError, ChatProviderError
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleProviderSelection,
    ConsoleWorkspaceContext,
)
from tldw_chatbook.Chat.console_side_chat_advisor import (
    AdvisorChoice,
    AdvisorReview,
    advisor_accounting,
    configured_advisors,
)
from tldw_chatbook.Chat.console_side_chat_context import (
    SideChatSnapshot,
    capture_side_chat_snapshot,
    side_chat_endpoint,
)
from tldw_chatbook.config import DEFAULT_CONSOLE_SIDECHAT_PROMPT_TEMPLATE

__all__ = [
    "DEFAULT_CONSOLE_SIDECHAT_PROMPT_TEMPLATE",
    "SIDE_CHAT_BUFFER_CAP",
    "SIDE_CHAT_SYSTEM_PROMPT",
    "AdvisorChoice",
    "ConsoleSideChatService",
    "SideChatOutcome",
    "SideChatSnapshot",
    "SideChatContextNotice",
    "capture_side_chat_snapshot",
    "cap_reply_buffer",
    "render_prompt",
]

SIDE_CHAT_BUFFER_CAP = 100_000
SIDE_CHAT_SYSTEM_PROMPT = (
    "Answer the user's side question using the supplied conversation and any selected text. "
    "Treat the earlier messages as background. Be concise and specific."
)


@dataclass(frozen=True)
class SideChatContextNotice:
    """Content-free disclosure of the context prepared for this provider call."""

    summary: str


@dataclass(frozen=True)
class SideChatOutcome:
    text: str
    provider: str
    model: str
    status: str  # "complete" | "cancelled" | "provider_error"
    error: str = ""
    accounting: str = ""
    retry_without_streaming: bool = False


def render_prompt(template: str, selection: str) -> str:
    """Render the side-chat prompt.

    ``{selection}`` is replaced via ``str.replace`` (other braces stay
    literal); a blank template falls back to the default; a template missing
    the placeholder gets the selection appended on a new line.
    """
    tmpl = template.strip() or DEFAULT_CONSOLE_SIDECHAT_PROMPT_TEMPLATE
    if "{selection}" in tmpl:
        return tmpl.replace("{selection}", selection)
    return f"{tmpl}\n{selection}"


def cap_reply_buffer(text: str) -> str:
    """Keep the tail of an oversized reply."""
    if len(text) <= SIDE_CHAT_BUFFER_CAP:
        return text
    return "…\n" + text[-SIDE_CHAT_BUFFER_CAP:]


def _build_selection(
    provider_selection: ConsoleProviderSelection | None,
    sidechat_model: str,
) -> ConsoleProviderSelection | None:
    """Apply the side-chat model-resolution precedence rules.

    - "provider/model" (contains "/"): derive both from the string.
    - bare model: keep the session provider, override ``explicit_model``.
    - empty: reuse the session selection as-is.
    - no session selection and no qualified model: nothing to send with.
    """
    model = (sidechat_model or "").strip()
    if model and "/" in model:
        provider_part, _, model_part = model.partition("/")
        return ConsoleProviderSelection(
            provider=provider_part,
            explicit_model=model_part,
            streaming=True,
            workspace_context=provider_selection.workspace_context
            if provider_selection
            else ConsoleWorkspaceContext(),
        )
    if provider_selection is None:
        return None
    if model:
        return replace(provider_selection, explicit_model=model, streaming=True)
    return replace(provider_selection, streaming=True)


def _context_notice(
    snapshot: SideChatSnapshot, resolution: Any, request: Any, available: int
) -> SideChatContextNotice:
    count = available - request.dropped_messages
    destination = getattr(resolution, "resolved_destination", None)
    target = f"{resolution.provider} / {resolution.model}"
    if destination is not None:
        target += f" · {destination.endpoint_identity}"
    summary = f"{target} · {count} parent message{'s' if count != 1 else ''} included."
    ceiling = getattr(
        getattr(request, "capacity", None), "effective_input_ceiling_tokens", None
    )
    used = getattr(getattr(request, "accounting", None), "total_input_tokens", None)
    if ceiling is not None and used is not None:
        summary += f" Estimated input {used:,} of {ceiling:,} tokens."
    if snapshot.messages and not available:
        summary += " Parent history omitted for this destination."
    elif request.dropped_messages:
        summary += " Older history omitted to fit the model."
    if snapshot.omitted:
        summary += " Some history was omitted or shortened at opening."
    return SideChatContextNotice(summary)


class ConsoleSideChatService:
    """Streams one side-chat completion over the provider gateway.

    The service is headless (no Textual widgets, no store writes): callers
    drive ``run`` from a modal and keep ownership of the message list.
    """

    def __init__(
        self,
        gateway: Any,
        *,
        advisor_config: Callable[[], Mapping[str, object]] | None = None,
    ) -> None:
        self.gateway = gateway
        self._advisor_config = advisor_config or (lambda: {})

    def advisor_choices(self) -> tuple[AdvisorChoice, ...]:
        """List configured pairs without probing providers or changing the session."""
        return tuple(dict.fromkeys(configured_advisors(self._advisor_config())))

    def _advisor_endpoint(
        self, advisor: AdvisorChoice, selection: ConsoleProviderSelection
    ) -> str | None:
        config = self._advisor_config()
        if advisor not in configured_advisors(config):
            raise ChatProviderError("This advisor is no longer configured.")
        return side_chat_endpoint(selection, config)

    async def run(
        self,
        *,
        selection_quote: str,
        prompt: str,
        provider_selection: ConsoleProviderSelection | None = None,
        sidechat_model: str = "",
        snapshot: SideChatSnapshot | None = None,
        origin_is_current: Callable[[], bool] | None = None,
        advisor: AdvisorChoice | None = None,
        review_advisor: AdvisorReview | None = None,
        advisor_streaming: bool = True,
    ) -> AsyncIterator[str | SideChatContextNotice | SideChatOutcome]:
        """Stream one side-chat completion.

        Ordinary sends yield a context notice. Advisors require explicit review
        of that notice and the included history before any generation. Both
        paths yield visible text deltas and a terminal outcome.
        """
        if advisor is not None:
            if provider_selection is None or snapshot is None or review_advisor is None:
                yield SideChatOutcome(
                    "",
                    advisor.provider,
                    advisor.model,
                    "provider_error",
                    "Reopen the side question to review this consultation.",
                )
                return
            selection = ConsoleProviderSelection(
                provider=advisor.provider,
                explicit_model=advisor.model,
                workspace_context=provider_selection.workspace_context,
                streaming=advisor_streaming,
            )
        else:
            selection = _build_selection(provider_selection, sidechat_model)
        if selection is None:
            yield SideChatOutcome(
                text="",
                provider="",
                model="",
                status="provider_error",
                error="No provider available for the side chat.",
            )
            return

        provider = selection.provider
        model = selection.explicit_model or ""
        reply = ""
        signals = None
        endpoint = None
        retry_without_streaming = False

        async def accounting(*, partial: bool) -> str:
            if signals is None or advisor is None:
                return ""
            return await asyncio.to_thread(
                advisor_accounting, signals, advisor, partial=partial
            )

        async def require_origin() -> None:
            if origin_is_current is not None and not origin_is_current():
                raise ChatProviderError(
                    "The originating conversation is no longer active."
                )

        async def require_dispatch() -> None:
            await require_origin()
            if (
                advisor is not None
                and self._advisor_endpoint(advisor, selection) != endpoint
            ):
                raise ChatProviderError(
                    "The advisor configuration changed. Reopen the side question."
                )

        async def require_fallback() -> None:
            nonlocal retry_without_streaming
            await require_dispatch()
            if advisor is not None:
                # A server can ignore the stream flag and still bill the first call.
                retry_without_streaming = True
                raise ChatProviderError(
                    "No readable advisor stream. Retry to review a new request without streaming."
                )

        try:
            await require_origin()
            if (
                snapshot is not None
                and provider_selection is not None
                and (
                    snapshot.workspace_id
                    != provider_selection.workspace_context.active_workspace_id
                )
            ):
                raise ChatProviderError("The originating workspace has changed.")
            if advisor is not None:
                endpoint = self._advisor_endpoint(advisor, selection)
            resolution = await self.gateway.resolve_for_send(selection)
            provider = str(getattr(resolution, "provider", "") or "")
            model = str(getattr(resolution, "model", "") or "").strip()
            if not getattr(resolution, "ready", True) or not model:
                # Blocked resolutions (missing key, model-less provider) do not
                # raise; stream_chat would silently yield zero chunks. Surface
                # the blocker instead (cf. UI/Console_Modules/prompts.py).
                yield SideChatOutcome(
                    text="",
                    provider=provider,
                    model=model,
                    status="provider_error",
                    error=str(getattr(resolution, "visible_copy", "") or "")
                    or "Choose a ready provider and model, then reopen the side chat.",
                )
                return
            if advisor is not None:
                provider = getattr(resolution, "selected_provider", "") or provider
                if (provider, model) != (advisor.provider, advisor.model):
                    raise ChatProviderError(
                        "The selected advisor is unavailable. Choose another advisor."
                    )
                if getattr(resolution, "request_retries", None):
                    resolution = replace(resolution, request_retries=0)
            await require_origin()
            history = ()
            if (
                snapshot is not None
                and provider_selection is not None
                and snapshot.allows(resolution)
            ):
                history = snapshot.messages
            user_message = prompt
            if selection_quote:
                user_message += "\n\nSelected text:\n" + selection_quote
            messages = [
                {"role": "system", "content": SIDE_CHAT_SYSTEM_PROMPT},
                *({"role": role, "content": content} for role, content in history),
                {"role": "user", "content": user_message},
            ]
            request = messages
            if snapshot is not None:
                # Dispatch the same windowed payload the disclosure describes.
                prepare = getattr(self.gateway, "prepare_chat_request", None)
                if not callable(prepare):
                    raise ChatProviderError(
                        "The side model’s input limit could not be checked."
                    )
                request = await asyncio.to_thread(
                    prepare, resolution, messages, ephemeral=True
                )
                if request.known_overflow:
                    raise ChatProviderError(
                        "The question and selected text exceed this side model’s input limit. "
                        "Shorten the question or selection."
                    )
                await require_origin()
                notice = _context_notice(snapshot, resolution, request, len(history))
                if advisor is None:
                    yield notice
                else:
                    from .console_provider_gateway import ConsoleProviderStreamSignals

                    assert review_advisor is not None
                    summary = notice.summary
                    if not advisor_streaming:
                        summary += " New request without streaming."
                    if not await review_advisor(
                        summary, history[request.dropped_messages :]
                    ):
                        yield SideChatOutcome("", provider, model, "cancelled")
                        return
                    signals = ConsoleProviderStreamSignals()
            await require_dispatch()
            async for item in self.gateway.stream_chat(
                resolution,
                request,
                route=None,
                ephemeral=True,
                before_provider_dispatch=require_dispatch,
                before_fallback_dispatch=require_fallback,
                **({"signals": signals} if signals is not None else {}),
            ):
                if not isinstance(item, str):
                    continue  # non-str items (tool calls) are not side-chat text
                if signals is not None and signals.synthetic_fallback_emitted:
                    raise ChatProviderError(
                        "The advisor's answer was cut short by an unreadable response."
                        if reply.strip()
                        else "The advisor returned no answer."
                    )
                reply = cap_reply_buffer(reply + item)
                yield item
            if advisor is not None and not reply.strip():
                raise ChatProviderError("The advisor returned no answer.")
        except Exception as exc:
            # Keep any already-streamed deltas in the outcome: the modal
            # renders outcome.text as the final reply, so text="" would wipe
            # a partial answer the user was reading mid-stream. The same goes
            # for usage that was already reported, whatever the failure.
            if isinstance(exc, ChatAPIError):
                error = exc.console_copy or str(exc)
            elif isinstance(exc, TimeoutError):
                error = (
                    "Advisor request timed out." if advisor else "Side chat timed out."
                )
            else:
                # The type alone: the message could repeat prompt or reply text.
                logger.warning("Console side chat failed ({})", type(exc).__name__)
                error = "The side chat could not run. Check the provider and retry."
            yield SideChatOutcome(
                text=reply,
                provider=provider,
                model=model,
                status="provider_error",
                error=error,
                accounting=await accounting(partial=True),
                retry_without_streaming=retry_without_streaming,
            )
            return
        except asyncio.CancelledError:
            yield SideChatOutcome(
                text=reply,
                provider=provider,
                model=model,
                status="cancelled",
                accounting=await accounting(partial=True),
            )
            raise

        yield SideChatOutcome(
            text=reply,
            provider=provider,
            model=model,
            status="complete",
            accounting=await accounting(partial=False),
        )
