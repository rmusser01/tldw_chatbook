"""Writing assistant protocol, gateway streaming backend, and thread controller.

Provides a read-only editorial assistant boundary for the Writing harness
sidepanel. UI widgets depend only on ``WritingAssistantController`` and the
narrow ``WritingAssistantBackend`` protocol so future background research and
character-drafting jobs can plug into the same seam without widget churn.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from loguru import logger

from ...Chat.chat_handoff_models import ChatHandoffPayload
from ...Chat.console_chat_controller import (
    build_console_provider_selection_from_settings,
)
from ...Chat.console_chat_models import (
    ConsoleProviderSelection,
    ConsoleWorkspaceContext,
)
from ...Chat.console_provider_gateway import (
    ConsoleProviderGateway,
    apply_custom_endpoint_engine_swap,
)
from ...Chat.console_provider_support import resolve_console_provider_identity
from ...Chat.console_session_settings import (
    custom_endpoint_missing_key_readiness,
    default_console_session_settings,
)
from ...Chat.custom_endpoint_registry import (
    entry_for,
    family_execution_key,
    missing_custom_endpoint_copy,
    split_custom_endpoint_id,
)
from ...Chat.provider_catalog import provider_display_name
from ...Chat.provider_readiness import (
    custom_endpoint_family_readiness,
    get_provider_readiness,
)


logger = logger.bind(module="WritingAssistantController")

DEFAULT_MAX_SCENE_CHARS = 16_000
_TRUNCATED_PREFIX = "[... truncated ...]\n"
_TRUNCATED_SUFFIX = "\n[... truncated ...]"
_UNCONFIGURED_BLOCK_REASON = "No ready provider configured — open Settings (f4)"
_MISSING_MODEL_BLOCK_REASON = "Select a model in Settings before sending."
_EDITORIAL_SYSTEM_PREAMBLE = (
    "You are a concise, read-only editorial writing assistant. "
    "Help the author with craft, clarity, pacing, structure, and feedback "
    "based on the provided manuscript context without claiming to edit files directly."
)


@dataclass(frozen=True)
class WritingAssistantCapabilities:
    """Feature flags exposed by a writing assistant backend implementation."""

    supports_tools: bool = False
    supports_background_jobs: bool = False


@dataclass(frozen=True)
class WritingSceneContext:
    """Read-only snapshot of the active writing scene and editor selection."""

    source: str
    project_id: str | None
    project_title: str
    project_genre: str | None
    project_synopsis: str | None
    chapter_title: str | None
    chapter_synopsis: str | None
    scene_id: str | None
    scene_title: str
    scene_markdown: str
    selected_text: str = ""
    cursor_offset: int = 0


@dataclass(frozen=True)
class WritingChatTurn:
    """One turn in an ephemeral per-scene writing assistant thread."""

    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True)
class WritingAssistantRequest:
    """Complete immutable request handed to a ``WritingAssistantBackend``."""

    prompt: str
    context: WritingSceneContext
    history: tuple[WritingChatTurn, ...] = ()


@runtime_checkable
class WritingAssistantBackend(Protocol):
    """Narrow provider seam consumed by ``WritingAssistantController``."""

    def resolve_provider_label(self) -> tuple[str, str | None]:
        """Return ``(display_label, block_reason)`` for the configured provider."""
        ...

    def stream_reply(self, request: WritingAssistantRequest) -> AsyncIterator[str]:
        """Yield assistant text chunks for ``request``."""
        ...

    def cancel(self) -> None:
        """Cancel any active reply stream."""
        ...

    def capabilities(self) -> WritingAssistantCapabilities:
        """Return backend capability flags."""
        ...


def truncate_scene_window(
    text: str,
    *,
    cursor_offset: int,
    max_chars: int = DEFAULT_MAX_SCENE_CHARS,
) -> str:
    """Return a bounded window of ``text`` centered around ``cursor_offset``.

    When ``text`` exceeds ``max_chars``, inserts ``[... truncated ...]`` markers
    on truncated edge(s) while keeping the returned string within ``max_chars``.

    Args:
        text: Full scene Markdown content.
        cursor_offset: Character offset to center the retained window around.
        max_chars: Maximum character budget for the returned window.

    Returns:
        Original ``text`` when within ``max_chars``, or a truncated window with
        edge markers.
    """
    body = str(text or "")
    if max_chars <= 0:
        return ""
    if len(body) <= max_chars:
        return body

    cursor = max(0, min(int(cursor_offset), len(body)))
    half = max_chars // 2

    if cursor <= half:
        budget = max_chars - len(_TRUNCATED_SUFFIX)
        if budget <= 0:
            return body[:max_chars]
        return f"{body[:budget]}{_TRUNCATED_SUFFIX}"

    if cursor >= len(body) - (max_chars - half):
        budget = max_chars - len(_TRUNCATED_PREFIX)
        if budget <= 0:
            return body[len(body) - max_chars :]
        return f"{_TRUNCATED_PREFIX}{body[len(body) - budget :]}"

    budget = max_chars - len(_TRUNCATED_PREFIX) - len(_TRUNCATED_SUFFIX)
    if budget <= 0:
        start = max(0, min(cursor - half, len(body) - max_chars))
        return body[start : start + max_chars]

    start = cursor - budget // 2
    end = start + budget
    return f"{_TRUNCATED_PREFIX}{body[start:end]}{_TRUNCATED_SUFFIX}"


def build_writing_assistant_messages(
    request: WritingAssistantRequest,
    *,
    max_scene_chars: int = DEFAULT_MAX_SCENE_CHARS,
) -> list[dict[str, str]]:
    """Assemble OpenAI-compatible chat messages for a writing assistant turn.

    Args:
        request: Prompt, active scene context, and prior thread history.
        max_scene_chars: Maximum character window retained from ``scene_markdown``.

    Returns:
        Ordered list of ``{"role": ..., "content": ...}`` dicts beginning with
        the editorial system prompt and ending with ``request.prompt``.
    """
    ctx = request.context
    system_parts: list[str] = [_EDITORIAL_SYSTEM_PREAMBLE]

    meta_lines: list[str] = []
    if ctx.project_title:
        meta_lines.append(f"Project: {ctx.project_title}")
    if ctx.project_genre:
        meta_lines.append(f"Genre: {ctx.project_genre}")
    if ctx.project_synopsis:
        meta_lines.append(f"Project synopsis: {ctx.project_synopsis}")
    if ctx.chapter_title:
        meta_lines.append(f"Chapter: {ctx.chapter_title}")
    if ctx.chapter_synopsis:
        meta_lines.append(f"Chapter synopsis: {ctx.chapter_synopsis}")
    if ctx.scene_title:
        meta_lines.append(f"Scene: {ctx.scene_title}")
    if meta_lines:
        system_parts.append("\n".join(meta_lines))

    selected = str(ctx.selected_text or "")
    scene_markdown = str(ctx.scene_markdown or "")
    if scene_markdown:
        anchor = ctx.cursor_offset
        if selected and anchor <= 0:
            sel_idx = scene_markdown.find(selected)
            if sel_idx >= 0:
                anchor = sel_idx
        windowed = truncate_scene_window(
            scene_markdown,
            cursor_offset=anchor,
            max_chars=max_scene_chars,
        )
        system_parts.append(f"Current scene:\n{windowed}")

    if selected.strip():
        bounded_selection = (
            truncate_scene_window(selected, cursor_offset=0, max_chars=max_scene_chars)
            if len(selected) > max_scene_chars
            else selected
        )
        system_parts.append(
            "Selected passage:\n"
            f"<selected_passage>\n{bounded_selection}\n</selected_passage>"
        )

    messages: list[dict[str, str]] = [
        {"role": "system", "content": "\n\n".join(system_parts)}
    ]
    for turn in request.history:
        messages.append({"role": turn.role, "content": turn.content})
    messages.append({"role": "user", "content": request.prompt})
    return messages


class GatewayWritingAssistantBackend:
    """``WritingAssistantBackend`` powered by ``ConsoleProviderGateway``."""

    def __init__(
        self,
        *,
        config_provider: Callable[[], Mapping[str, Any]] | None = None,
        gateway: Any | None = None,
        gateway_factory: Callable[[], Any] | None = None,
        max_scene_chars: int = DEFAULT_MAX_SCENE_CHARS,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self._config_provider = config_provider or (lambda: {})
        self._gateway = gateway
        self._owns_gateway = False
        self._gateway_factory = gateway_factory
        self._max_scene_chars = max_scene_chars
        self._environ = environ
        self._generation = 0

    def _get_config(self) -> Mapping[str, Any]:
        raw = self._config_provider()
        return raw if isinstance(raw, Mapping) else {}

    def _ensure_gateway(self) -> Any:
        if self._gateway is None:
            if self._gateway_factory is not None:
                self._gateway = self._gateway_factory()
            else:
                self._gateway = ConsoleProviderGateway(
                    config_provider=self._get_config,
                    environ=self._environ,
                )
            self._owns_gateway = True
        return self._gateway

    @staticmethod
    def _selection_from_config(config: Mapping[str, Any]) -> ConsoleProviderSelection:
        """Build a Console provider selection from ``chat_defaults``."""
        raw_defaults = config.get("chat_defaults", {})
        defaults = raw_defaults if isinstance(raw_defaults, Mapping) else {}
        provider = str(defaults.get("provider") or "").strip()
        explicit_model = str(defaults.get("model") or "").strip() or None

        settings = default_console_session_settings(
            config,
            provider=provider,
            model=explicit_model,
        )
        if not settings.provider:
            return ConsoleProviderSelection(provider="", explicit_model=explicit_model)

        selection = build_console_provider_selection_from_settings(
            settings,
            app_config=config,
            workspace_context=ConsoleWorkspaceContext(),
            legacy_model=explicit_model,
        )
        # WritingAssistantBackend always supplies its own editorial system prompt.
        return dataclasses.replace(selection, system_prompt=None)

    def resolve_provider_label(self) -> tuple[str, str | None]:
        """Return ``(display_label, block_reason)`` without network probes."""
        try:
            config = self._get_config()
            selection = self._selection_from_config(config)
            if not selection.provider:
                return ("Unconfigured", _UNCONFIGURED_BLOCK_REASON)

            custom_entry = entry_for(config, selection.provider)
            if split_custom_endpoint_id(selection.provider) and custom_entry is None:
                return (
                    provider_display_name(selection.provider, config),
                    missing_custom_endpoint_copy(config, selection.provider),
                )
            if custom_entry is not None:
                identity = apply_custom_endpoint_engine_swap(
                    resolve_console_provider_identity(
                        family_execution_key(custom_entry.family)
                    ),
                    custom_entry,
                    config,
                )
            else:
                identity = resolve_console_provider_identity(selection.provider)

            provider_label = provider_display_name(selection.provider, config)
            effective_model = (
                selection.explicit_model or selection.configured_model or ""
            ).strip()
            if effective_model:
                label = f"{provider_label} · {effective_model}"
            elif identity.uses_direct_llama_path:
                label = f"{provider_label} · default model"
            else:
                label = provider_label

            if not identity.uses_direct_llama_path:
                if not identity.is_supported:
                    return (
                        label,
                        (
                            f"Provider blocked: '{selection.provider}' is not available "
                            "in Console yet. Choose a supported provider."
                        ),
                    )
                if not effective_model:
                    return (label, _MISSING_MODEL_BLOCK_REASON)

            if custom_entry is not None:
                missing_key = custom_endpoint_missing_key_readiness(
                    custom_entry, identity.readiness_key, self._environ
                )
                if missing_key is not None:
                    reason = (
                        missing_key.user_message or ""
                    ).strip() or _UNCONFIGURED_BLOCK_REASON
                    return (label, reason)
                readiness = custom_endpoint_family_readiness(
                    identity.readiness_key,
                    config,
                    environ=self._environ,
                    background_credentials=True,
                )
            else:
                readiness = get_provider_readiness(
                    identity.readiness_key,
                    config,
                    environ=self._environ,
                    background_credentials=True,
                )
            if readiness.ready:
                return (label, None)
            reason = (readiness.user_message or "").strip() or _UNCONFIGURED_BLOCK_REASON
            return (label, reason)
        except Exception as exc:
            logger.bind(error_type=type(exc).__name__).warning(
                "Could not resolve writing assistant provider label."
            )
            return ("Unconfigured", _UNCONFIGURED_BLOCK_REASON)

    def capabilities(self) -> WritingAssistantCapabilities:
        """Return read-only writing assistant capabilities."""
        return WritingAssistantCapabilities(
            supports_tools=False,
            supports_background_jobs=True,
        )

    def cancel(self) -> None:
        """Invalidate any in-flight stream so it stops yielding immediately."""
        self._generation += 1

    async def aclose(self) -> None:
        """Close an owned provider gateway if one was created lazily."""
        gateway = self._gateway
        if not self._owns_gateway or gateway is None:
            return
        self._gateway = None
        self._owns_gateway = False
        aclose = getattr(gateway, "aclose", None)
        if callable(aclose):
            try:
                await aclose()
            except Exception as exc:
                logger.bind(error_type=type(exc).__name__).warning(
                    "Could not close writing assistant provider gateway."
                )

    async def _consume_gateway_stream(
        self,
        gateway: Any,
        resolution: Any,
        messages: list[dict[str, str]],
        run_id: int,
    ) -> AsyncIterator[str]:
        stream = gateway.stream_chat(resolution, messages, route=None)
        try:
            async for chunk in stream:
                if self._generation != run_id:
                    break
                if isinstance(chunk, str) and chunk:
                    yield chunk
        finally:
            aclose = getattr(stream, "aclose", None)
            if callable(aclose):
                try:
                    await aclose()
                except Exception:
                    pass

    async def stream_reply(
        self, request: WritingAssistantRequest
    ) -> AsyncIterator[str]:
        """Resolve the configured provider and stream reply chunks.

        Retries once with ``streaming=False`` if the initial streaming attempt
        raises before yielding any text and the request was not cancelled.
        Mid-stream errors after partial emission propagate directly rather than
        splicing a fresh non-streamed generation onto an interrupted fragment.

        Args:
            request: Prompt, scene context, and thread history.

        Yields:
            Non-empty assistant response text chunks.

        Raises:
            RuntimeError: If no provider is configured or the provider is not ready.
        """
        self._generation += 1
        run_id = self._generation

        config = self._get_config()
        selection = self._selection_from_config(config)
        if not selection.provider:
            raise RuntimeError(_UNCONFIGURED_BLOCK_REASON)

        gateway = self._ensure_gateway()
        messages = build_writing_assistant_messages(
            request,
            max_scene_chars=self._max_scene_chars,
        )

        resolution = await gateway.resolve_for_send(selection)
        if self._generation != run_id:
            return
        if not resolution.ready:
            raise RuntimeError(
                getattr(resolution, "visible_copy", None) or _UNCONFIGURED_BLOCK_REASON
            )

        emitted_any = False
        try:
            async for chunk in self._consume_gateway_stream(
                gateway, resolution, messages, run_id
            ):
                emitted_any = True
                yield chunk
            return
        except Exception as exc:
            if self._generation != run_id or not selection.streaming or emitted_any:
                raise
            logger.bind(
                provider=selection.provider,
                model=selection.explicit_model or selection.configured_model or "",
                attempt="streaming",
                error_type=type(exc).__name__,
            ).warning(
                "Writing assistant streaming failed; retrying without streaming."
            )

        retry_selection = dataclasses.replace(selection, streaming=False)
        retry_resolution = await gateway.resolve_for_send(retry_selection)
        if self._generation != run_id:
            return
        if not retry_resolution.ready:
            raise RuntimeError(
                getattr(retry_resolution, "visible_copy", None)
                or _UNCONFIGURED_BLOCK_REASON
            )

        async for chunk in self._consume_gateway_stream(
            gateway, retry_resolution, messages, run_id
        ):
            yield chunk

    async def _collect_isolated_stream(
        self,
        gateway: Any,
        resolution: Any,
        messages: list[dict[str, str]],
        cancel_event: asyncio.Event | None,
        chunks: list[str],
    ) -> None:
        stream = gateway.stream_chat(resolution, messages, route=None)
        try:
            async for chunk in stream:
                if cancel_event is not None and cancel_event.is_set():
                    raise asyncio.CancelledError("Writing helper completion cancelled")
                if isinstance(chunk, str) and chunk:
                    chunks.append(chunk)
        finally:
            aclose = getattr(stream, "aclose", None)
            if callable(aclose):
                try:
                    await aclose()
                except Exception:
                    pass

    async def complete_isolated_messages(
        self,
        messages: list[dict[str, str]],
        *,
        cancel_event: asyncio.Event | None = None,
        timeout_s: float = 90.0,
    ) -> tuple[str, str]:
        """Run one isolated completion for a background helper job.

        Constructs a fresh short-lived ``ConsoleProviderGateway`` (closed in
        ``finally:``) and never touches ``self._generation`` or ``self._gateway``,
        keeping background helpers strictly isolated from interactive Chat turns.

        Args:
            messages: OpenAI-compatible chat messages.
            cancel_event: Optional per-job cancellation event.
            timeout_s: Maximum wall-clock seconds to wait for completion.

        Returns:
            Tuple of ``(provider_label, response_text)``.

        Raises:
            RuntimeError: If no provider is ready or resolution fails.
            asyncio.CancelledError: If ``cancel_event`` is set or task cancelled.
            asyncio.TimeoutError: If completion exceeds ``timeout_s``.
        """
        provider_label, block_reason = self.resolve_provider_label()
        if block_reason:
            raise RuntimeError(block_reason)

        config = self._get_config()
        selection = self._selection_from_config(config)
        if not selection.provider:
            raise RuntimeError(_UNCONFIGURED_BLOCK_REASON)

        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("Writing helper completion cancelled")

        gateway = (
            self._gateway_factory()
            if self._gateway_factory is not None
            else ConsoleProviderGateway(
                config_provider=self._get_config,
                environ=self._environ,
            )
        )

        async def _collect() -> str:
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Writing helper completion cancelled")
            resolution = await gateway.resolve_for_send(selection)
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Writing helper completion cancelled")
            if not resolution.ready:
                raise RuntimeError(
                    getattr(resolution, "visible_copy", None)
                    or _UNCONFIGURED_BLOCK_REASON
                )

            chunks: list[str] = []
            try:
                await self._collect_isolated_stream(
                    gateway, resolution, messages, cancel_event, chunks
                )
                return "".join(chunks)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if (
                    (cancel_event is not None and cancel_event.is_set())
                    or not selection.streaming
                    or bool(chunks)
                ):
                    raise
                logger.bind(
                    provider=selection.provider,
                    model=selection.explicit_model or selection.configured_model or "",
                    attempt="streaming",
                    error_type=type(exc).__name__,
                ).warning(
                    "Writing helper streaming failed; retrying without streaming."
                )

            retry_selection = dataclasses.replace(selection, streaming=False)
            retry_resolution = await gateway.resolve_for_send(retry_selection)
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Writing helper completion cancelled")
            if not retry_resolution.ready:
                raise RuntimeError(
                    getattr(retry_resolution, "visible_copy", None)
                    or _UNCONFIGURED_BLOCK_REASON
                )
            retry_chunks: list[str] = []
            await self._collect_isolated_stream(
                gateway, retry_resolution, messages, cancel_event, retry_chunks
            )
            return "".join(retry_chunks)

        collect_task = asyncio.create_task(_collect())
        cancel_task: asyncio.Task[bool] | None = (
            asyncio.create_task(cancel_event.wait())
            if cancel_event is not None
            else None
        )
        wait_tasks: set[asyncio.Task[Any]] = {collect_task}
        if cancel_task is not None:
            wait_tasks.add(cancel_task)

        try:
            done, pending = await asyncio.wait(
                wait_tasks,
                timeout=max(0.0, float(timeout_s)),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if (cancel_task is not None and cancel_task in done) or (
                cancel_event is not None and cancel_event.is_set()
            ):
                if not collect_task.done():
                    collect_task.cancel()
                with contextlib.suppress(BaseException):
                    await collect_task
                raise asyncio.CancelledError("Writing helper completion cancelled")

            if collect_task in done:
                if cancel_task is not None and not cancel_task.done():
                    cancel_task.cancel()
                    with contextlib.suppress(BaseException):
                        await cancel_task
                return (provider_label, collect_task.result())

            for pending_task in pending:
                pending_task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            raise asyncio.TimeoutError(
                f"Provider completion timed out after {timeout_s:g}s"
            )
        except BaseException:
            for subtask in wait_tasks:
                if not subtask.done():
                    subtask.cancel()
            await asyncio.gather(*wait_tasks, return_exceptions=True)
            raise
        finally:
            aclose = getattr(gateway, "aclose", None)
            if callable(aclose):
                try:
                    await aclose()
                except Exception as exc:
                    logger.bind(error_type=type(exc).__name__).warning(
                        "Could not close isolated writing helper provider gateway."
                    )


class WritingAssistantController:
    """Manages ephemeral per-scene writing threads, streaming, and handoffs."""

    def __init__(self, backend: WritingAssistantBackend) -> None:
        self.backend = backend
        self._threads: dict[tuple[str, str | None], list[WritingChatTurn]] = {}
        self._generation = 0
        self._active_stream_key: tuple[str, str | None] | None = None
        self._pending_turn: tuple[tuple[str, str | None], str, list[str]] | None = None

    @staticmethod
    def _thread_key(source: str, scene_id: str | None) -> tuple[str, str | None]:
        normalized_source = str(source or "local").strip() or "local"
        normalized_scene = str(scene_id).strip() if scene_id is not None else None
        return (normalized_source, normalized_scene or None)

    def resolve_provider_label(self) -> tuple[str, str | None]:
        """Return the active backend's provider display label and block reason."""
        return self.backend.resolve_provider_label()

    def capabilities(self) -> WritingAssistantCapabilities:
        """Return the active backend's capability flags."""
        return self.backend.capabilities()

    def build_messages(
        self,
        request: WritingAssistantRequest,
        *,
        max_scene_chars: int = DEFAULT_MAX_SCENE_CHARS,
    ) -> list[dict[str, str]]:
        """Build bounded OpenAI-compatible chat messages for ``request``."""
        return build_writing_assistant_messages(
            request,
            max_scene_chars=max_scene_chars,
        )

    def get_thread(self, source: str, scene_id: str | None) -> list[WritingChatTurn]:
        """Return a copy of the ephemeral thread for ``(source, scene_id)``.

        Args:
            source: Writing source key (``"local"`` or ``"server"``).
            scene_id: Scene identifier, or ``None`` for the scene-less thread.

        Returns:
            Shallow copy of the committed :class:`WritingChatTurn` sequence for
            the addressed thread.
        """
        key = self._thread_key(source, scene_id)
        return list(self._threads.get(key, ()))

    def clear_thread(self, source: str, scene_id: str | None) -> None:
        """Clear the ephemeral thread for ``(source, scene_id)``.

        Args:
            source: Writing source key (``"local"`` or ``"server"``).
            scene_id: Scene identifier, or ``None`` for the scene-less thread.
        """
        key = self._thread_key(source, scene_id)
        self._threads.pop(key, None)
        if self._active_stream_key == key:
            self.cancel()

    def cancel(self) -> None:
        """Cancel any active streaming turn."""
        self._generation += 1
        self._active_stream_key = None
        self._pending_turn = None
        self.backend.cancel()

    async def stream_turn(
        self, context: WritingSceneContext, prompt: str
    ) -> AsyncIterator[str]:
        """Stream one assistant turn and record it in the scene's ephemeral thread.

        Args:
            context: Active writing scene snapshot.
            prompt: User prompt text.

        Yields:
            Streamed assistant text chunks.
        """
        clean_prompt = str(prompt or "").strip()
        if not clean_prompt:
            return

        key = self._thread_key(context.source, context.scene_id)
        history = tuple(self._threads.get(key, ()))
        request = WritingAssistantRequest(
            prompt=clean_prompt,
            context=context,
            history=history,
        )

        self._generation += 1
        run_id = self._generation
        self._active_stream_key = key

        chunks: list[str] = []
        self._pending_turn = (key, clean_prompt, chunks)
        stream = self.backend.stream_reply(request)
        try:
            async for chunk in stream:
                if self._generation != run_id:
                    break
                if chunk:
                    chunks.append(chunk)
                    yield chunk
        finally:
            aclose = getattr(stream, "aclose", None)
            if callable(aclose):
                try:
                    await aclose()
                except Exception:
                    pass
            if self._generation == run_id:
                self._active_stream_key = None
                self._pending_turn = None

        if self._generation != run_id:
            return

        reply = "".join(chunks)
        if reply:
            thread = self._threads.setdefault(key, [])
            thread.append(WritingChatTurn(role="user", content=clean_prompt))
            thread.append(WritingChatTurn(role="assistant", content=reply))

    def build_console_handoff_payload(
        self, context: WritingSceneContext
    ) -> ChatHandoffPayload:
        """Build a ``ChatHandoffPayload`` combining the active scene and Q&A thread.

        Args:
            context: Active writing scene snapshot.

        Returns:
            Serializable handoff payload ready for ``open_chat_with_handoff``.
        """
        source = str(context.source or "local").strip() or "local"
        title = (
            str(context.scene_title or "").strip()
            or str(context.project_title or "").strip()
            or "Untitled Scene"
        )
        key = self._thread_key(source, context.scene_id)
        thread = self.get_thread(source, context.scene_id)
        pending = self._pending_turn
        if pending is not None and pending[0] == key:
            _pending_key, pending_prompt, pending_chunks = pending
            thread.append(WritingChatTurn(role="user", content=pending_prompt))
            partial_reply = "".join(pending_chunks)
            if partial_reply:
                thread.append(WritingChatTurn(role="assistant", content=partial_reply))

        sections: list[str] = []
        header_lines: list[str] = [f"# {title}"]
        if context.project_title:
            header_lines.append(f"- Project: {context.project_title}")
        if context.project_genre:
            header_lines.append(f"- Genre: {context.project_genre}")
        if context.chapter_title:
            header_lines.append(f"- Chapter: {context.chapter_title}")
        if context.project_synopsis:
            header_lines.append(f"- Project synopsis: {context.project_synopsis}")
        if context.chapter_synopsis:
            header_lines.append(f"- Chapter synopsis: {context.chapter_synopsis}")
        sections.append("\n".join(header_lines))

        if context.scene_markdown:
            sections.append(f"## Scene Markdown\n\n{context.scene_markdown}")

        if context.selected_text and context.selected_text.strip():
            sections.append(
                "## Selected Passage\n\n"
                f"<selected_passage>\n{context.selected_text}\n</selected_passage>"
            )

        if thread:
            transcript_lines = ["## Writing Assistant Thread"]
            for turn in thread:
                speaker = "User" if turn.role == "user" else "Assistant"
                transcript_lines.append(f"**{speaker}:** {turn.content}")
            sections.append("\n\n".join(transcript_lines))

        metadata: dict[str, Any] = {
            "writing_source": source,
            "project_id": context.project_id,
            "project_title": context.project_title or None,
            "chapter_title": context.chapter_title,
            "scene_id": context.scene_id,
            "scene_title": context.scene_title or None,
            "thread_turns": len(thread),
        }

        return ChatHandoffPayload.from_source_content(
            source="writing",
            item_type="writing-scene",
            title=title,
            body="\n\n".join(sections),
            source_id=context.scene_id,
            display_summary="Scene and writing assistant thread staged.",
            suggested_prompt="Continue helping with this scene.",
            runtime_backend=source,
            source_owner=source,
            source_selector_state=source,
            metadata={k: v for k, v in metadata.items() if v is not None},
        )


__all__ = [
    "DEFAULT_MAX_SCENE_CHARS",
    "GatewayWritingAssistantBackend",
    "WritingAssistantBackend",
    "WritingAssistantCapabilities",
    "WritingAssistantController",
    "WritingAssistantRequest",
    "WritingChatTurn",
    "WritingSceneContext",
    "build_writing_assistant_messages",
    "truncate_scene_window",
]
