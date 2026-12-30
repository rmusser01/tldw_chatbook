"""App-free off-screen reconciler for Console poll side effects (ADR-385 Rule 5).

When ``ConsoleShellRouteGuard.should_suppress_textual_screen_poll("chat")``
pauses Textual ``ChatScreen``'s 0.2 s sync timer while the external Ratatui
shell owns ``chat``, non-drawing H3 image-edit and speech-context side effects
that used to ride that poll stay alive without Textual:

- Pruning dropped Console sessions from ``ImageEditOperationRegistry``.
- Hydrating durable H3 image-edit completions into ``ConsoleChatStore``,
  consuming their staged attachments, clearing matching session drafts, and
  filtering the app remount stash.
- Hydrating durable privacy-safe H3 failure-guidance system messages into
  ``ConsoleChatStore``.
- Running registered speech-context staleness checks so stale TTS playback
  stops promptly even while Textual is hidden.
- Detecting active-to-idle Console run-settled edges while hidden so registered
  non-DOM listeners (e.g., persisted-rows cache invalidation) fire immediately
  and rollback triggers idle heap re-freeze catch-up.
- Ensuring an active session and its ``ConsoleSessionSettings`` exist when a
  ``build_default_settings`` factory is supplied (skipping creation whenever an
  ordered saved-conversation resume is pending).
- Running registered non-DOM core-state refresh callbacks safely off-screen.

Strictly Textual-free and ``UI.*``-free so both ``ChatScreen`` (when visible)
and ``AppConsoleShellBridge`` (when hidden) share one single source of truth.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_chatbook.Chat.console_chat_models import (
    FEEDBACK_ACTIVE_RUN_STATUSES,
    ConsoleMessageRole,
)
from tldw_chatbook.Chat.console_image_edit_operations import (
    ImageEditCompletion,
    ImageEditFailureNotice,
    ImageEditOperationRegistry,
)
from tldw_chatbook.Chat.console_runtime import attachment_stash

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

#: Canonical privacy-safe H3 failure guidance copy shared by off-screen and UI hydration.
H3_FAILURE_GUIDANCE_COPY: frozenset[str] = frozenset(
    {
        "ComfyUI image edits require one valid in-memory PNG, JPEG, or WebP image.",
        "The source image could not be uploaded. Please try again.",
        "The image-edit operation did not complete. Please try again.",
        "The edited image could not be saved locally. The source remains staged.",
    }
)

#: Attribute name storing the app-lifetime shared reconciler instance.
CONSOLE_OFFSCREEN_RECONCILER_ATTR = "_console_offscreen_reconciler"

#: Default off-screen reconciliation interval while Ratatui owns ``chat``.
DEFAULT_OFFSCREEN_RECONCILE_INTERVAL_SECONDS = 0.5

#: Upper bound on deferred visible-composer draft-clear records kept while hidden.
MAX_PENDING_COMPOSER_DRAFT_CLEARS = 128

_APP_RECONCILER_INIT_LOCK = threading.Lock()
_UNSET = object()
#: Minimum cooldown between off-loop cold config warm-up attempts after a load failure.
_COLD_CONFIG_WARMUP_FAILURE_BACKOFF_SECONDS = 5.0


def _controller_selection_tuple(ctrl: Any) -> tuple[Any, ...]:
    """Snapshot the provider-selection fields compared for off-screen core sync."""
    return (
        getattr(ctrl, "provider", _UNSET),
        getattr(ctrl, "model", _UNSET),
        getattr(ctrl, "configured_model", _UNSET),
        getattr(ctrl, "base_url", _UNSET),
        getattr(ctrl, "temperature", _UNSET),
        getattr(ctrl, "top_p", _UNSET),
        getattr(ctrl, "min_p", _UNSET),
        getattr(ctrl, "top_k", _UNSET),
        getattr(ctrl, "max_tokens", _UNSET),
        getattr(ctrl, "seed", _UNSET),
        getattr(ctrl, "presence_penalty", _UNSET),
        getattr(ctrl, "frequency_penalty", _UNSET),
        getattr(ctrl, "reasoning_effort", _UNSET),
        getattr(ctrl, "reasoning_summary", _UNSET),
        getattr(ctrl, "verbosity", _UNSET),
        getattr(ctrl, "thinking_effort", _UNSET),
        getattr(ctrl, "thinking_budget_tokens", _UNSET),
        getattr(ctrl, "streaming", _UNSET),
        getattr(ctrl, "system_prompt", _UNSET),
    )


def _selection_target_tuple(selection: Any) -> tuple[Any, ...]:
    """Return the comparable tuple for a ``ConsoleProviderSelection``."""
    return (
        selection.provider,
        selection.explicit_model,
        selection.configured_model,
        selection.base_url,
        selection.temperature,
        selection.top_p,
        selection.min_p,
        selection.top_k,
        selection.max_tokens,
        selection.seed,
        selection.presence_penalty,
        selection.frequency_penalty,
        selection.reasoning_effort,
        selection.reasoning_summary,
        selection.verbosity,
        selection.thinking_effort,
        selection.thinking_budget_tokens,
        selection.streaming,
        selection.system_prompt,
    )


def _apply_provider_selection_to_controller(ctrl: Any, selection: Any) -> None:
    """Push ``selection`` onto ``ctrl`` via ``update_provider_selection`` or direct fields."""
    update_selection = getattr(ctrl, "update_provider_selection", None)
    if callable(update_selection):
        update_selection(selection)
        return
    ctrl.provider = selection.provider
    ctrl.model = selection.explicit_model
    ctrl.configured_model = selection.configured_model
    ctrl.base_url = selection.base_url
    ctrl.temperature = selection.temperature
    ctrl.top_p = selection.top_p
    ctrl.min_p = selection.min_p
    ctrl.top_k = selection.top_k
    ctrl.max_tokens = selection.max_tokens
    ctrl.seed = selection.seed
    ctrl.presence_penalty = selection.presence_penalty
    ctrl.frequency_penalty = selection.frequency_penalty
    ctrl.reasoning_effort = selection.reasoning_effort
    ctrl.reasoning_summary = selection.reasoning_summary
    ctrl.verbosity = selection.verbosity
    ctrl.thinking_effort = selection.thinking_effort
    ctrl.thinking_budget_tokens = selection.thinking_budget_tokens
    ctrl.streaming = selection.streaming
    ctrl.system_prompt = selection.system_prompt


def staged_sources_from_launch(pending_launch: Any) -> tuple[Any, ...]:
    """Build ``ConsoleStagedSource`` entries from a staged launch (parity with ``workspace.py``)."""
    if pending_launch is None:
        return ()
    from tldw_chatbook.Chat.console_chat_models import ConsoleStagedSource
    from tldw_chatbook.Chat.console_display_state import evidence_bundle_from_launch

    payload = getattr(pending_launch, "payload", None)
    if not isinstance(payload, Mapping):
        payload = {}
    source_workspace = payload.get("workspace_id")
    launch_workspace_id = str(source_workspace) if source_workspace else None
    staged_sources: list[ConsoleStagedSource] = []
    bundle = evidence_bundle_from_launch(pending_launch)
    references = bundle.references if bundle is not None else ()
    for reference in references:
        chunk_id = reference.metadata.get("chunk_id")
        staged_sources.append(
            ConsoleStagedSource(
                source_id=str(
                    chunk_id
                    if isinstance(chunk_id, str) and chunk_id
                    else reference.source_id
                ),
                label=reference.title,
                source_type=reference.source_type,
                workspace_id=reference.workspace_id or launch_workspace_id,
            )
        )
    if not staged_sources:
        title = getattr(pending_launch, "title", "")
        source_id = (
            payload.get("source_id")
            or payload.get("target_id")
            or payload.get("run_id")
            or title
        )
        staged_sources.append(
            ConsoleStagedSource(
                source_id=str(source_id),
                label=str(title),
                source_type=str(getattr(pending_launch, "source", "")),
                workspace_id=launch_workspace_id,
            )
        )
    return tuple(staged_sources)


def _global_user_name_from_config(app_config: Mapping[str, Any]) -> str:
    """Derive the normalized global chat display name from an already-read config map."""
    from tldw_chatbook.Chat.console_roleplay_identity import normalize_chat_display_name

    chat_defaults = app_config.get("chat_defaults")
    raw_value = (
        chat_defaults.get("user_display_name", "User")
        if isinstance(chat_defaults, Mapping)
        else "User"
    )
    try:
        return normalize_chat_display_name(raw_value, blank_means_none=False) or "User"
    except Exception:  # noqa: BLE001
        return "User"


@dataclass(frozen=True, slots=True)
class ConsoleOffscreenReconcileResult:
    """Summary of one off-screen or in-screen Console reconciliation pass."""

    dropped_sessions: tuple[str, ...] = ()
    acked_completions: tuple[tuple[str, str], ...] = ()
    acked_failure_notices: tuple[str, ...] = ()
    speech_reconciled: bool = False
    session_settings_ensured: bool = False
    provider_runtime_synced: bool = False
    run_settled: bool = False
    core_state_reconciled: bool = False

    @property
    def any_work(self) -> bool:
        return bool(
            self.dropped_sessions
            or self.acked_completions
            or self.acked_failure_notices
            or self.session_settings_ensured
            or self.provider_runtime_synced
            or self.run_settled
        )


def console_runtime_has_active_run(
    runtime: Any = None,
    controller: Any = None,
) -> bool:
    """Return ``True`` when the Console runtime/controller has any live run work.

    Matches ``ChatScreen._console_transcript_poll_needed`` without touching
    Textual widgets or ``Screen.workers``, and also inspects runtime custody
    and change-review publication signals even when ``controller`` is ``None``
    so off-screen polling never misses active-to-idle ``run_settled`` edges.
    """
    ctrl = (
        controller
        if controller is not None
        else getattr(runtime, "chat_controller", None)
    )
    if ctrl is not None:
        run_state = getattr(ctrl, "run_state", None)
        if getattr(run_state, "status", None) in FEEDBACK_ACTIVE_RUN_STATUSES:
            return True
        in_flight = getattr(ctrl, "in_flight_run_count", None)
        if callable(in_flight):
            try:
                if int(in_flight()) > 0:
                    return True
            except Exception:  # noqa: BLE001 - concurrent probe must not abort tick
                pass
        wake = getattr(ctrl, "fleet_wake", None)
        delivering_read = getattr(wake, "delivering_conversation_ids", None)
        if callable(delivering_read):
            try:
                if bool(delivering_read()):
                    return True
            except Exception:  # noqa: BLE001 - unsynchronized set copy may raise RuntimeError
                pass
    if runtime is not None:
        has_custodied = getattr(runtime, "has_custodied_turns", None)
        if callable(has_custodied):
            try:
                if bool(has_custodied()):
                    return True
            except Exception:  # noqa: BLE001 - keep probe isolated
                pass
        review_coordinator = getattr(runtime, "change_review_coordinator", None)
        if review_coordinator is not None:
            pub_signal = getattr(review_coordinator, "publication_signal", None)
            snapshot_fn = getattr(pub_signal, "snapshot", None)
            if callable(snapshot_fn):
                try:
                    snap = snapshot_fn()
                    if int(getattr(snap, "pending", 0)) > 0:
                        return True
                except Exception:  # noqa: BLE001 - keep probe isolated
                    pass
    return False


def filter_h3_attachment_from_app_stash(
    app: Any, session_id: str, attachment_id: str
) -> None:
    """Drop only the initiating H3 source attachment from the app's remount stash."""
    if app is None:
        return
    stash = attachment_stash(app)
    if not isinstance(stash, dict):
        return
    pendings = stash.get(session_id)
    if not isinstance(pendings, (list, tuple)):
        return
    filtered = tuple(
        pending
        for pending in pendings
        if getattr(pending, "attachment_id", None) != attachment_id
    )
    if filtered:
        stash[session_id] = filtered
    else:
        stash.pop(session_id, None)


class ConsoleOffscreenReconciler:
    """Single shared owner for non-drawing Console H3 & speech poll side effects.

    Uses two distinct locks so fast metadata operations (``register_speech_reconciler``,
    ``mark_hidden_dirty``, ``consume_hidden_dirty``, ``peek/ack`` deferred composer clears)
    never stall behind store/SQLite I/O or UI callbacks during reconciliation passes.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._reconcile_lock = threading.RLock()
        self._known_session_ids: set[str] | None = None
        self._known_store_ref: weakref.ReferenceType[Any] | None = None
        self._known_store_id: int | None = None
        self._known_run_owner_ref: weakref.ReferenceType[Any] | None = None
        self._known_run_owner_id: int | None = None
        self._was_run_active: bool | None = None
        self._run_tracking_epoch: int = 0
        self._dirty_while_hidden: bool = False
        self._run_settled_while_hidden: bool = False
        self._pending_composer_draft_clears: OrderedDict[str, str] = OrderedDict()
        self._default_convergences: OrderedDict[str, tuple[int, int]] = OrderedDict()
        self._speech_reconcilers: list[Callable[[], None]] = []
        self._run_settled_listeners: list[Callable[[], None]] = []
        self._core_state_reconcilers: list[Callable[[], None]] = []

    def register_speech_reconciler(self, callback: Callable[[], None]) -> None:
        """Register a speech-context staleness callback (e.g., from a live ChatScreen)."""
        if not callable(callback):
            return
        with self._lock:
            if callback not in self._speech_reconcilers:
                self._speech_reconcilers.append(callback)

    def unregister_speech_reconciler(self, callback: Callable[[], None]) -> None:
        """Unregister a previously registered speech-context callback."""
        with self._lock:
            with contextlib.suppress(ValueError):
                self._speech_reconcilers.remove(callback)

    def register_run_settled_listener(self, callback: Callable[[], None]) -> None:
        """Register a non-DOM listener invoked when live Console runs settle off-screen."""
        if not callable(callback):
            return
        with self._lock:
            if callback not in self._run_settled_listeners:
                self._run_settled_listeners.append(callback)

    def unregister_run_settled_listener(self, callback: Callable[[], None]) -> None:
        """Unregister a previously registered run-settled listener."""
        with self._lock:
            with contextlib.suppress(ValueError):
                self._run_settled_listeners.remove(callback)

    def register_core_state_reconciler(self, callback: Callable[[], None]) -> None:
        """Register a non-DOM core provider/workspace state refresh callback."""
        if not callable(callback):
            return
        with self._lock:
            if callback not in self._core_state_reconcilers:
                self._core_state_reconcilers.append(callback)

    def unregister_core_state_reconciler(self, callback: Callable[[], None]) -> None:
        """Unregister a previously registered core-state refresh callback."""
        with self._lock:
            with contextlib.suppress(ValueError):
                self._core_state_reconcilers.remove(callback)

    @property
    def run_settled_while_hidden(self) -> bool:
        with self._lock:
            return self._run_settled_while_hidden

    def consume_run_settled_while_hidden(self) -> bool:
        """Atomically read and clear whether a run settled while Textual was paused."""
        with self._lock:
            settled = self._run_settled_while_hidden
            self._run_settled_while_hidden = False
            return settled

    def reset_run_activity_tracking(self) -> None:
        """Clear run-activity edge state (used on rollback so Textual-owned transitions never false-fire)."""
        with self._lock:
            self._run_tracking_epoch += 1
            self._known_run_owner_ref = None
            self._known_run_owner_id = None
            self._was_run_active = None

    def seed_run_activity(
        self, runtime: Any = None, controller: Any = None
    ) -> bool:
        """Capture baseline active-run state at the moment ``chat`` becomes shell-owned."""
        owner = runtime if runtime is not None else controller
        if owner is None:
            self.reset_run_activity_tracking()
            return False
        with self._reconcile_lock:
            with self._lock:
                epoch_before = self._run_tracking_epoch
            is_active = console_runtime_has_active_run(runtime, controller)
            with self._lock:
                if self._run_tracking_epoch != epoch_before:
                    # A concurrent reset_run_activity_tracking() won while probing; do not overwrite.
                    return False
                try:
                    self._known_run_owner_ref = weakref.ref(owner)
                    self._known_run_owner_id = None
                except TypeError:
                    self._known_run_owner_ref = None
                    self._known_run_owner_id = id(owner)
                self._was_run_active = is_active
        return is_active

    @property
    def dirty_while_hidden(self) -> bool:
        with self._lock:
            return self._dirty_while_hidden

    def mark_hidden_dirty(self) -> None:
        """Record that a non-drawing change occurred while Textual's Console poll was paused."""
        with self._lock:
            self._dirty_while_hidden = True

    def consume_hidden_dirty(self) -> bool:
        """Atomically read and clear whether off-screen work ran while Textual was paused."""
        with self._lock:
            was_dirty = self._dirty_while_hidden
            self._dirty_while_hidden = False
            return was_dirty

    def peek_pending_composer_draft_clear(self, session_id: str) -> str | None:
        """Return the deferred ``captured_draft`` for ``session_id`` without removing it."""
        with self._lock:
            return self._pending_composer_draft_clears.get(session_id)

    def ack_pending_composer_draft_clear(
        self, session_id: str, expected_draft: str | None = None
    ) -> bool:
        """Acknowledge and remove the deferred draft-clear record for ``session_id``."""
        with self._lock:
            current = self._pending_composer_draft_clears.get(session_id)
            if current is None:
                return False
            if expected_draft is not None and current != expected_draft:
                return False
            self._pending_composer_draft_clears.pop(session_id, None)
            return True

    def pending_composer_draft_clear_sessions(self) -> tuple[str, ...]:
        """Return session ids currently awaiting visible-composer draft cleanup."""
        with self._lock:
            return tuple(self._pending_composer_draft_clears.keys())

    def default_convergence_span(self, session_id: str) -> tuple[int, int] | None:
        """Return the ``(start_rev, end_rev)`` span of off-screen default convergence for ``session_id``."""
        with self._lock:
            return self._default_convergences.get(session_id)

    def _record_default_convergence_span(
        self, session_id: str, before: int, after: int
    ) -> None:
        """Record contiguous ``(start, end)`` settings revisions moved by off-screen convergence."""
        with self._lock:
            span = self._default_convergences.get(session_id)
            start = span[0] if span is not None and span[1] == before else before
            if session_id in self._default_convergences:
                self._default_convergences[session_id] = (start, after)
                self._default_convergences.move_to_end(session_id)
                return
            while (
                len(self._default_convergences) >= MAX_PENDING_COMPOSER_DRAFT_CLEARS
            ):
                self._default_convergences.popitem(last=False)
            self._default_convergences[session_id] = (start, after)

    def _record_deferred_composer_draft_clear(
        self, session_id: str, captured_draft: str
    ) -> None:
        with self._lock:
            if not captured_draft:
                self._pending_composer_draft_clears.pop(session_id, None)
                return
            if session_id in self._pending_composer_draft_clears:
                self._pending_composer_draft_clears[session_id] = captured_draft
                self._pending_composer_draft_clears.move_to_end(session_id)
                return
            while (
                len(self._pending_composer_draft_clears)
                >= MAX_PENDING_COMPOSER_DRAFT_CLEARS
            ):
                self._pending_composer_draft_clears.popitem(last=False)
            self._pending_composer_draft_clears[session_id] = captured_draft

    def _diff_and_update_known_sessions(
        self, store: Any, live_session_ids: set[str]
    ) -> list[str]:
        """Compute vanished session ids for the same ``store`` identity under ``_lock``."""
        with self._lock:
            same_store = False
            if self._known_store_ref is not None:
                same_store = self._known_store_ref() is store
            elif self._known_store_id is not None:
                same_store = self._known_store_id == id(store)

            if not same_store:
                try:
                    self._known_store_ref = weakref.ref(store)
                    self._known_store_id = None
                except TypeError:
                    self._known_store_ref = None
                    self._known_store_id = id(store)
                self._known_session_ids = set(live_session_ids)
                return []

            dropped: list[str] = []
            if self._known_session_ids is not None:
                for missing_session_id in sorted(
                    self._known_session_ids - live_session_ids
                ):
                    self._pending_composer_draft_clears.pop(missing_session_id, None)
                    self._default_convergences.pop(missing_session_id, None)
                    dropped.append(missing_session_id)
            self._known_session_ids = set(live_session_ids)
            return dropped

    def cleanup_h3_completion_in_store(
        self,
        store: ConsoleChatStore,
        completion: ImageEditCompletion,
        *,
        filter_attachment_stash: Callable[[str, str], None] | None = None,
        clear_visible_composer: Callable[[ImageEditCompletion], bool] | None = None,
        log: Any = None,
    ) -> bool:
        """Hydrate durable H3 generation success into ``store`` and clean up staged inputs."""
        session = next(
            (
                candidate
                for candidate in store.sessions()
                if candidate.id == completion.session_id
            ),
            None,
        )
        if session is None:
            return False
        try:
            message = store.merge_persisted_generation_message(
                completion.session_id, completion.message_id
            )
        except Exception:  # noqa: BLE001 - keep cleanup pending for later retry
            return False
        if message is None:
            return False

        try:
            store.consume_pending_attachment(
                completion.session_id, completion.attachment_id
            )
            remaining = store.pending_attachments(completion.session_id)
            if any(
                pending.attachment_id == completion.attachment_id
                for pending in remaining
            ):
                return False
            if store.session_draft(completion.session_id) == completion.captured_draft:
                store.set_session_draft(completion.session_id, "")
        except Exception as exc:  # noqa: BLE001 - committed success is retained
            active_logger = logger if log is None else log
            active_logger.bind(
                component="image_edit",
                phase="persistence",
                error_type=type(exc).__name__,
            ).error("Console image edit cleanup failed")
            return False

        if filter_attachment_stash is not None:
            filter_attachment_stash(completion.session_id, completion.attachment_id)

        if clear_visible_composer is not None:
            try:
                if not clear_visible_composer(completion):
                    return False
            except Exception:  # noqa: BLE001 - retain completion for a later screen
                return False
        return True

    def merge_h3_failure_notice_in_store(
        self,
        store: ConsoleChatStore,
        notice: ImageEditFailureNotice,
    ) -> bool:
        """Idempotently hydrate one exact privacy-safe durable H3 failure system row."""
        session = next(
            (
                candidate
                for candidate in store.sessions()
                if candidate.id == notice.session_id
            ),
            None,
        )
        if session is None:
            return False
        try:
            existing = next(
                (
                    message
                    for message in store.messages_for_session(notice.session_id)
                    if message.persisted_message_id == notice.message_id
                ),
                None,
            )
        except KeyError:
            return False
        if existing is not None:
            return (
                existing.role is ConsoleMessageRole.SYSTEM
                and existing.content in H3_FAILURE_GUIDANCE_COPY
            )
        try:
            recovered = store.merge_persisted_system_message(
                notice.session_id,
                notice.message_id,
                allowed_content=H3_FAILURE_GUIDANCE_COPY,
            )
        except Exception:  # noqa: BLE001 - retain notice for a later retry
            return False
        return recovered is not None

    def reconcile_h3_image_edit_state(
        self,
        store: ConsoleChatStore | None,
        registry: ImageEditOperationRegistry | None,
        *,
        filter_attachment_stash: Callable[[str, str], None] | None = None,
        clear_visible_composer: Callable[[ImageEditCompletion], bool] | None = None,
        prune_dropped_sessions: bool = True,
        mark_hidden: bool = False,
        log: Any = None,
    ) -> ConsoleOffscreenReconcileResult:
        """Prune dropped sessions and hydrate durable H3 completions & failure notices.

        External store, registry, and UI callbacks execute outside ``self._lock``
        so metadata callers never block behind SQLite I/O or UI operations.
        """
        if store is None or registry is None:
            return ConsoleOffscreenReconcileResult()
        with self._reconcile_lock:
            live_session_ids = {session.id for session in store.sessions()}
            dropped: list[str] = []
            if prune_dropped_sessions:
                dropped = self._diff_and_update_known_sessions(store, live_session_ids)
                for missing_session_id in dropped:
                    registry.drop_session(missing_session_id)

            acked_completions: list[tuple[str, str]] = []
            for completion in registry.completions():
                if completion.session_id not in live_session_ids:
                    continue
                if self.cleanup_h3_completion_in_store(
                    store,
                    completion,
                    filter_attachment_stash=filter_attachment_stash,
                    clear_visible_composer=clear_visible_composer,
                    log=log,
                ):
                    registry.ack_completion(
                        completion.session_id, completion.generation
                    )
                    acked_completions.append(
                        (completion.session_id, completion.captured_draft)
                    )
                    if clear_visible_composer is None:
                        self._record_deferred_composer_draft_clear(
                            completion.session_id, completion.captured_draft
                        )
                    else:
                        self.ack_pending_composer_draft_clear(completion.session_id)

            acked_failures: list[str] = []
            for notice in registry.failure_notices():
                if notice.session_id not in live_session_ids:
                    continue
                if self.merge_h3_failure_notice_in_store(store, notice):
                    registry.ack_failure_notice(notice.session_id, notice.generation)
                    acked_failures.append(notice.session_id)

            result = ConsoleOffscreenReconcileResult(
                dropped_sessions=tuple(dropped),
                acked_completions=tuple(acked_completions),
                acked_failure_notices=tuple(acked_failures),
            )
            if mark_hidden and result.any_work:
                self.mark_hidden_dirty()
            return result

    def _log_callback_failure(self, phase: str, exc: Exception) -> None:
        logger.bind(
            component="console_offscreen_reconciler",
            phase=phase,
            error_type=type(exc).__name__,
        ).debug("Off-screen Console reconciliation callback failed")

    def _invoke_callbacks(
        self,
        callbacks: tuple[Callable[[], None], ...],
        *,
        phase: str,
    ) -> bool:
        if not callbacks:
            return False
        ran = False
        for callback in callbacks:
            try:
                callback()
                ran = True
            except Exception as exc:  # noqa: BLE001 - off-screen guard must stay alive
                self._log_callback_failure(phase, exc)
        return ran

    def reconcile_speech_contexts(self) -> bool:
        """Invoke all registered speech-context staleness reconcilers safely."""
        with self._lock:
            callbacks = tuple(self._speech_reconcilers)
        return self._invoke_callbacks(callbacks, phase="speech")

    def reconcile_core_state(self) -> bool:
        """Invoke all registered non-DOM core-state refresh reconcilers safely."""
        with self._lock:
            callbacks = tuple(self._core_state_reconcilers)
        return self._invoke_callbacks(callbacks, phase="core_state")

    def _converge_pristine_session_locked(
        self,
        store: ConsoleChatStore,
        active_session: Any,
        *,
        read_app_config: Callable[[], Mapping[str, Any] | None],
        effective_gen: int,
    ) -> bool:
        """Converge one pristine session onto fresh ``read_app_config()`` defaults.

        Must be called while holding ``self._reconcile_lock``. Records contiguous
        revision spans for ``settings_revision_held`` (TASK-36534) and preserves
        persona identity fields (``system_prompt``, ``character_label``,
        ``persona_memory_mode``).
        """
        app_config = read_app_config()
        if not isinstance(app_config, Mapping):
            return False
        from tldw_chatbook.Chat.console_chat_store import follows_saved_defaults
        from tldw_chatbook.Chat.console_session_settings import (
            blank_console_session_settings,
        )

        if not follows_saved_defaults(store, active_session, effective_gen):
            return False
        current_settings = getattr(active_session, "settings", None)
        if current_settings is None:
            return False
        fresh_defaults = blank_console_session_settings(app_config)
        if getattr(active_session, "assistant_kind", None) == "persona":
            fresh_defaults = replace(
                fresh_defaults,
                system_prompt=current_settings.system_prompt,
                character_label=current_settings.character_label,
                persona_memory_mode=getattr(
                    active_session, "persona_memory_mode", None
                ),
            )
        if fresh_defaults == current_settings:
            return False
        replace_fn = getattr(store, "replace_session_settings", None)
        if not callable(replace_fn):
            return False
        # Re-check before replacing so a concurrent user edit is never overwritten.
        if getattr(active_session, "settings", None) != current_settings or not (
            follows_saved_defaults(store, active_session, effective_gen)
        ):
            return False
        rev_fn = getattr(store, "session_settings_revision", None)
        before_rev: int | None = None
        if callable(rev_fn):
            try:
                raw_before = rev_fn(active_session.id)
                if type(raw_before) is int:
                    before_rev = raw_before
            except KeyError:
                return False
        try:
            replace_fn(
                active_session.id,
                fresh_defaults,
                mark_user_work=False,
                canonical_settings_baseline=fresh_defaults,
            )
        except KeyError:
            return False
        if before_rev is not None and callable(rev_fn):
            with contextlib.suppress(KeyError):
                raw_after = rev_fn(active_session.id)
                if type(raw_after) is int:
                    self._record_default_convergence_span(
                        active_session.id, before_rev, raw_after
                    )
        return True

    def reconcile_active_session_settings(
        self,
        store: ConsoleChatStore | None,
        *,
        build_default_settings: Callable[[], Any] | None = None,
        ordered_resume_pending: Callable[[], bool] | None = None,
        read_default_generation: Callable[[], int] | None = None,
        read_app_config: Callable[[], Mapping[str, Any] | None] | None = None,
        read_workspace_context: Callable[[], Any] | None = None,
        mark_hidden: bool = False,
    ) -> bool:
        """Ensure and converge active session settings without touching Textual DOM.

        Three invariants match ``UI/Console_Modules/session.py``:
        - Blank session creation runs only when ``build_default_settings`` is provided
          and ``ordered_resume_pending()`` is not ``True`` (failing safe if it raises),
          and immediately converges against ``read_app_config`` in the same pass.
        - Missing ``active_session.settings`` is repaired (preferring fresh
          ``read_app_config`` over boot-time ``build_default_settings``) when
          ``follows_saved_defaults`` holds (if ``read_default_generation`` is supplied).
        - When ``read_app_config`` is provided and ``active_session.settings`` is
          already populated, pristine sessions following saved defaults converge onto
          freshly saved defaults while preserving persona identity fields
          (``system_prompt``, ``character_label``, ``persona_memory_mode``) and
          recording revision spans for ``settings_revision_held``.
        """
        if store is None or (
            build_default_settings is None and read_app_config is None
        ):
            return False
        with self._reconcile_lock:
            sessions = store.sessions()
            before_ids = {session.id for session in sessions}
            active_id = getattr(store, "active_session_id", None)
            active_session = next(
                (session for session in sessions if session.id == active_id),
                None,
            )

            default_generation: int | None = None
            if read_default_generation is not None:
                raw_gen = read_default_generation()
                default_generation = (
                    raw_gen if type(raw_gen) is int and raw_gen >= 0 else 0
                )
            effective_gen = (
                default_generation if default_generation is not None else 0
            )

            if (
                active_session is not None
                and getattr(active_session, "settings", None) is not None
            ):
                if read_app_config is None:
                    return False
                converged = self._converge_pristine_session_locked(
                    store,
                    active_session,
                    read_app_config=read_app_config,
                    effective_gen=effective_gen,
                )
                if converged and mark_hidden:
                    self.mark_hidden_dirty()
                return converged

            if active_session is None:
                if build_default_settings is None:
                    return False
                if active_id is not None:
                    # Dangling active_session_id: avoid raising KeyError in ensure_session.
                    return False
                if ordered_resume_pending is not None:
                    try:
                        if bool(ordered_resume_pending()):
                            return False
                    except Exception:  # noqa: BLE001 - fail safe to avoid orphan bootstrap tab
                        return False
                ensure_fn = getattr(store, "ensure_session", None)
                if not callable(ensure_fn):
                    return False
                defaults = build_default_settings()
                if defaults is None:
                    return False
                workspace_ctx = (
                    read_workspace_context()
                    if callable(read_workspace_context)
                    else getattr(store, "workspace_context", None)
                )
                if workspace_ctx is None:
                    workspace_ctx = getattr(store, "workspace_context", None)
                workspace_id = getattr(workspace_ctx, "active_workspace_id", None)
                try:
                    created = ensure_fn(
                        workspace_id=workspace_id,
                        settings=defaults,
                        canonical_settings_baseline=defaults,
                    )
                except KeyError:
                    return False
                created_id = getattr(created, "id", None)
                if created_id in before_ids:
                    # Another thread created/activated a session before ensure_fn ran.
                    return False
                if default_generation is not None and created is not None:
                    with contextlib.suppress(AttributeError, TypeError):
                        created.new_chat_default_generation = default_generation
                # Match session.py:4650 -- immediately converge freshly created blank
                # sessions onto warm saved defaults within the same pass.
                if read_app_config is not None and created is not None:
                    self._converge_pristine_session_locked(
                        store,
                        created,
                        read_app_config=read_app_config,
                        effective_gen=effective_gen,
                    )
            else:
                if default_generation is not None:
                    from tldw_chatbook.Chat.console_chat_store import (
                        follows_saved_defaults,
                    )

                    if not follows_saved_defaults(
                        store, active_session, default_generation
                    ):
                        return False
                replace_fn = getattr(store, "replace_session_settings", None)
                if not callable(replace_fn):
                    return False
                defaults = None
                if read_app_config is not None:
                    app_config = read_app_config()
                    if isinstance(app_config, Mapping):
                        from tldw_chatbook.Chat.console_session_settings import (
                            blank_console_session_settings,
                        )

                        defaults = blank_console_session_settings(app_config)
                if defaults is None and build_default_settings is not None:
                    defaults = build_default_settings()
                if defaults is None:
                    return False
                # Re-check before replacing so a concurrent settings write is not overwritten.
                if getattr(active_session, "settings", None) is not None:
                    return False
                rev_fn = getattr(store, "session_settings_revision", None)
                before_rev: int | None = None
                if callable(rev_fn):
                    try:
                        raw_before = rev_fn(active_session.id)
                        if type(raw_before) is int:
                            before_rev = raw_before
                    except KeyError:
                        return False
                try:
                    replace_fn(
                        active_session.id,
                        defaults,
                        mark_user_work=False,
                        canonical_settings_baseline=defaults,
                    )
                except KeyError:
                    return False
                if before_rev is not None and callable(rev_fn):
                    with contextlib.suppress(KeyError):
                        raw_after = rev_fn(active_session.id)
                        if type(raw_after) is int:
                            self._record_default_convergence_span(
                                active_session.id, before_rev, raw_after
                            )

            if mark_hidden:
                self.mark_hidden_dirty()
            return True

    def reconcile_provider_and_runtime_state(
        self,
        store: ConsoleChatStore | None,
        runtime: Any = None,
        controller: Any = None,
        *,
        read_app_config: Callable[[], Mapping[str, Any] | None] | None = None,
        read_workspace_context: Callable[[], Any] | None = None,
        read_agent_bridge: Callable[[], Any] | None = None,
        ordered_resume_pending: Callable[[], bool] | None = None,
        read_global_user_name: Callable[[], object] | None = None,
        mark_hidden: bool = False,
    ) -> bool:
        """Push workspace/provider selection and ``[console] agent_runtime`` gate off-screen.

        Uses the canonical domain builder ``build_console_provider_selection_from_settings``
        without touching Textual DOM. Respects ``ordered_resume_pending`` (preserving
        ``store.workspace_context`` while a saved-conversation resume owns startup) and
        per-session workspace, endpoint-policy, and character/persona identity invariants.
        """
        if store is None or read_app_config is None:
            return False
        with self._reconcile_lock:
            app_config = read_app_config()
            if not isinstance(app_config, Mapping):
                return False
            from tldw_chatbook.Chat.console_chat_controller import (
                build_console_provider_selection_from_settings,
            )
            from tldw_chatbook.Chat.console_chat_models import ConsoleWorkspaceContext
            from tldw_chatbook.Chat.console_session_settings import (
                blank_console_session_settings,
            )

            ctrl = (
                controller
                if controller is not None
                else getattr(runtime, "chat_controller", None)
            )
            sessions = store.sessions()
            active_id = getattr(store, "active_session_id", None)
            active_session = next(
                (session for session in sessions if session.id == active_id),
                None,
            )
            if active_id is not None and active_session is None:
                return False

            if active_id is not None:
                eff_fn = getattr(store, "effective_session_settings", None)
                try:
                    selection_settings = (
                        eff_fn(active_id)
                        if callable(eff_fn)
                        else getattr(active_session, "settings", None)
                    )
                except KeyError:
                    return False
                if selection_settings is None:
                    return False
            else:
                selection_settings = blank_console_session_settings(app_config)

            prev_ws = getattr(store, "workspace_context", None)
            base_ws = (
                read_workspace_context()
                if callable(read_workspace_context)
                else prev_ws
            )
            if base_ws is None:
                base_ws = ConsoleWorkspaceContext()
            workspace_context = base_ws

            if active_id is None and ordered_resume_pending is not None:
                resume_pending = True
                try:
                    resume_pending = bool(ordered_resume_pending())
                except Exception:  # noqa: BLE001 - fail safe to preserve resume scope
                    resume_pending = True
                if resume_pending and prev_ws is not None:
                    workspace_context = prev_ws

            endpoint_policy = None
            if active_id is not None:
                session_ws_fn = getattr(store, "session_workspace_id", None)
                if callable(session_ws_fn):
                    try:
                        session_ws_id = session_ws_fn(active_id)
                    except KeyError:
                        return False
                    if (
                        getattr(workspace_context, "active_workspace_id", None)
                        != session_ws_id
                    ):
                        workspace_context = (
                            replace(
                                workspace_context, active_workspace_id=session_ws_id
                            )
                            if isinstance(workspace_context, ConsoleWorkspaceContext)
                            else ConsoleWorkspaceContext(
                                active_workspace_id=session_ws_id
                            )
                        )
                ep_fn = getattr(store, "session_ephemeral_endpoint_policy", None)
                if callable(ep_fn):
                    try:
                        endpoint_policy = ep_fn(active_id)
                    except KeyError:
                        return False

            # Preserve staged_sources (and runtime staged evidence), active_run_id,
            # and handoff_id so off-screen ticks never wipe workspace policy blocks
            # or trigger spurious workspace_changed invalidations.
            if isinstance(workspace_context, ConsoleWorkspaceContext):
                staged_sources = workspace_context.staged_sources
                snap_evidence = (
                    getattr(runtime, "snapshot_console_staged_evidence", None)
                    if runtime is not None
                    else None
                )
                if callable(snap_evidence):
                    try:
                        launch, evidence_rev, _sent = snap_evidence(active_id)
                    except Exception:  # noqa: BLE001 - preserve prev_ws on probe error
                        if not staged_sources and isinstance(
                            prev_ws, ConsoleWorkspaceContext
                        ):
                            staged_sources = prev_ws.staged_sources
                    else:
                        # A successful runtime snapshot is authoritative for active_id:
                        # (None, 0, None) on a fresh session must clear any previous
                        # session's staged_sources rather than leaking them across tabs.
                        if launch is not None:
                            staged_sources = staged_sources_from_launch(launch)
                        elif evidence_rev > 0:
                            staged_sources = ()
                        else:
                            staged_sources = workspace_context.staged_sources
                elif not staged_sources and isinstance(
                    prev_ws, ConsoleWorkspaceContext
                ):
                    staged_sources = prev_ws.staged_sources

                active_run_id = (
                    workspace_context.active_run_id
                    if workspace_context.active_run_id is not None
                    else (
                        prev_ws.active_run_id
                        if isinstance(prev_ws, ConsoleWorkspaceContext)
                        else None
                    )
                )
                handoff_id = (
                    workspace_context.handoff_id
                    if workspace_context.handoff_id is not None
                    else (
                        prev_ws.handoff_id
                        if isinstance(prev_ws, ConsoleWorkspaceContext)
                        else None
                    )
                )
                if (
                    staged_sources != workspace_context.staged_sources
                    or active_run_id != workspace_context.active_run_id
                    or handoff_id != workspace_context.handoff_id
                ):
                    workspace_context = replace(
                        workspace_context,
                        staged_sources=staged_sources,
                        active_run_id=active_run_id,
                        handoff_id=handoff_id,
                    )

            if getattr(selection_settings, "source", "derived") == "user":
                legacy_model = getattr(selection_settings, "model", None)
            else:
                chat_defaults = app_config.get("chat_defaults")
                legacy_model = (
                    chat_defaults.get("model")
                    if isinstance(chat_defaults, Mapping)
                    else None
                )

            global_user_name_fn = (
                read_global_user_name
                if read_global_user_name is not None
                else lambda: _global_user_name_from_config(app_config)
            )
            selection = build_console_provider_selection_from_settings(
                selection_settings,
                app_config=app_config,
                workspace_context=workspace_context,
                legacy_model=legacy_model,
                endpoint_policy=endpoint_policy,
                identity_session=active_session,
                global_user_name=global_user_name_fn,
            )

            changed = False
            set_ws = getattr(store, "set_workspace_context", None)
            if callable(set_ws) and prev_ws != selection.workspace_context:
                set_ws(selection.workspace_context)
                changed = True

            if ctrl is not None:
                if _controller_selection_tuple(ctrl) != _selection_target_tuple(
                    selection
                ):
                    _apply_provider_selection_to_controller(ctrl, selection)
                    changed = True

                console_cfg = app_config.get("console")
                raw_enabled = (
                    console_cfg.get("agent_runtime", True)
                    if isinstance(console_cfg, Mapping)
                    else True
                )
                agent_enabled = (
                    bool(raw_enabled) if isinstance(raw_enabled, (bool, int)) else True
                )
                if read_agent_bridge is not None:
                    bridge = read_agent_bridge()
                elif runtime is not None and hasattr(runtime, "agent_bridge"):
                    bridge = runtime.agent_bridge
                else:
                    bridge = getattr(ctrl, "_agent_bridge", None)

                prev_enabled = getattr(ctrl, "_agent_runtime_enabled", _UNSET)
                prev_bridge = getattr(ctrl, "_agent_bridge", _UNSET)
                if prev_enabled != agent_enabled or prev_bridge is not bridge:
                    update_agent_runtime = getattr(ctrl, "update_agent_runtime", None)
                    if callable(update_agent_runtime):
                        update_agent_runtime(enabled=agent_enabled, bridge=bridge)
                    else:
                        ctrl._agent_runtime_enabled = agent_enabled
                        ctrl._agent_bridge = bridge
                    changed = True

            if changed and mark_hidden:
                self.mark_hidden_dirty()
            return changed

    def reconcile_run_settled(
        self,
        runtime: Any = None,
        controller: Any = None,
        *,
        mark_hidden: bool = False,
    ) -> bool:
        """Detect an active-to-idle Console run transition and notify registered listeners."""
        owner = runtime if runtime is not None else controller
        if owner is None:
            self.reset_run_activity_tracking()
            return False
        listeners: tuple[Callable[[], None], ...] = ()
        settled = False
        with self._reconcile_lock:
            with self._lock:
                epoch_before = self._run_tracking_epoch
            is_active = console_runtime_has_active_run(runtime, controller)
            with self._lock:
                if self._run_tracking_epoch != epoch_before:
                    # Concurrent reset_run_activity_tracking() won; discard stale sample.
                    return False
                same_owner = False
                if self._known_run_owner_ref is not None:
                    same_owner = self._known_run_owner_ref() is owner
                elif self._known_run_owner_id is not None:
                    same_owner = self._known_run_owner_id == id(owner)

                if not same_owner or self._was_run_active is None:
                    try:
                        self._known_run_owner_ref = weakref.ref(owner)
                        self._known_run_owner_id = None
                    except TypeError:
                        self._known_run_owner_ref = None
                        self._known_run_owner_id = id(owner)
                    self._was_run_active = is_active
                    return False

                settled = bool(self._was_run_active and not is_active)
                self._was_run_active = is_active
                if settled:
                    if mark_hidden:
                        self._run_settled_while_hidden = True
                        self._dirty_while_hidden = True
                    listeners = tuple(self._run_settled_listeners)

        # Invoke listeners outside both _reconcile_lock and _lock to avoid stalls/deadlocks.
        if settled:
            self._invoke_callbacks(listeners, phase="run_settled")
        return settled

    def reconcile_once(
        self,
        *,
        store: ConsoleChatStore | None,
        registry: ImageEditOperationRegistry | None,
        runtime: Any = None,
        controller: Any = None,
        build_default_settings: Callable[[], Any] | None = None,
        ordered_resume_pending: Callable[[], bool] | None = None,
        read_default_generation: Callable[[], int] | None = None,
        read_app_config: Callable[[], Mapping[str, Any] | None] | None = None,
        read_workspace_context: Callable[[], Any] | None = None,
        read_agent_bridge: Callable[[], Any] | None = None,
        read_global_user_name: Callable[[], object] | None = None,
        filter_attachment_stash: Callable[[str, str], None] | None = None,
        clear_visible_composer: Callable[[ImageEditCompletion], bool] | None = None,
        prune_dropped_sessions: bool = True,
        mark_hidden: bool = False,
    ) -> ConsoleOffscreenReconcileResult:
        """Run one complete non-drawing reconciliation pass with per-phase exception isolation."""
        speech_ran = self.reconcile_speech_contexts()
        core_ran = self.reconcile_core_state()
        settings_ensured = False
        try:
            settings_ensured = self.reconcile_active_session_settings(
                store,
                build_default_settings=build_default_settings,
                ordered_resume_pending=ordered_resume_pending,
                read_default_generation=read_default_generation,
                read_app_config=read_app_config,
                read_workspace_context=read_workspace_context,
                mark_hidden=mark_hidden,
            )
        except Exception as exc:  # noqa: BLE001 - isolate phase so later phases still run
            self._log_callback_failure("session_settings", exc)
        provider_runtime_synced = False
        try:
            provider_runtime_synced = self.reconcile_provider_and_runtime_state(
                store,
                runtime=runtime,
                controller=controller,
                read_app_config=read_app_config,
                read_workspace_context=read_workspace_context,
                read_agent_bridge=read_agent_bridge,
                ordered_resume_pending=ordered_resume_pending,
                read_global_user_name=read_global_user_name,
                mark_hidden=mark_hidden,
            )
        except Exception as exc:  # noqa: BLE001 - isolate phase so H3 & run_settled still run
            self._log_callback_failure("provider_runtime", exc)
        h3 = ConsoleOffscreenReconcileResult()
        try:
            h3 = self.reconcile_h3_image_edit_state(
                store,
                registry,
                filter_attachment_stash=filter_attachment_stash,
                clear_visible_composer=clear_visible_composer,
                prune_dropped_sessions=prune_dropped_sessions,
                mark_hidden=mark_hidden,
            )
        except Exception as exc:  # noqa: BLE001 - isolate phase so run_settled still runs
            self._log_callback_failure("h3_image_edit", exc)
        run_settled = False
        try:
            run_settled = self.reconcile_run_settled(
                runtime=runtime,
                controller=controller,
                mark_hidden=mark_hidden,
            )
        except Exception as exc:  # noqa: BLE001 - keep tick alive
            self._log_callback_failure("run_settled", exc)
        return ConsoleOffscreenReconcileResult(
            dropped_sessions=h3.dropped_sessions,
            acked_completions=h3.acked_completions,
            acked_failure_notices=h3.acked_failure_notices,
            speech_reconciled=speech_ran,
            session_settings_ensured=settings_ensured,
            provider_runtime_synced=provider_runtime_synced,
            run_settled=run_settled,
            core_state_reconciled=core_ran,
        )


def console_offscreen_reconciler_for_app(app: Any) -> ConsoleOffscreenReconciler:
    """Return the app-lifetime shared :class:`ConsoleOffscreenReconciler` (thread-safe lazy init)."""
    existing = getattr(app, CONSOLE_OFFSCREEN_RECONCILER_ATTR, None)
    if isinstance(existing, ConsoleOffscreenReconciler):
        return existing
    with _APP_RECONCILER_INIT_LOCK:
        existing = getattr(app, CONSOLE_OFFSCREEN_RECONCILER_ATTR, None)
        if isinstance(existing, ConsoleOffscreenReconciler):
            return existing
        reconciler = ConsoleOffscreenReconciler()
        if app is not None:
            with contextlib.suppress(AttributeError, TypeError):
                setattr(app, CONSOLE_OFFSCREEN_RECONCILER_ATTR, reconciler)
        return reconciler


class ConsoleOffscreenPollDriver:
    """Background asyncio driver running ``ConsoleOffscreenReconciler`` while ``chat`` is hidden.

    Subscribes to ``ConsoleShellRouteGuard`` so the task exists ONLY while
    ``should_suppress_textual_screen_poll("chat")`` is ``True`` — zero idle CPU
    while Textual owns ``chat``, and zero lost H3/speech side effects while
    Ratatui owns ``chat``.

    Note: ``tick_once()`` executes synchronous store hydration on the asyncio
    event loop thread, matching the pre-existing ``ChatScreen`` poll contract
    until H3 store hydration supports async offloading.
    """

    def __init__(
        self,
        *,
        route_guard: Any,
        reconciler: ConsoleOffscreenReconciler,
        read_store: Callable[[], ConsoleChatStore | None],
        read_registry: Callable[[], ImageEditOperationRegistry | None],
        read_runtime: Callable[[], Any] | None = None,
        build_default_settings: Callable[[], Any] | None = None,
        ordered_resume_pending: Callable[[], bool] | None = None,
        read_default_generation: Callable[[], int] | None = None,
        read_app_config: Callable[[], Mapping[str, Any] | None] | None = None,
        read_workspace_context: Callable[[], Any] | None = None,
        read_agent_bridge: Callable[[], Any] | None = None,
        read_global_user_name: Callable[[], object] | None = None,
        is_app_config_cold: Callable[[], bool] | None = None,
        warm_app_config: Callable[[], None] | None = None,
        filter_attachment_stash: Callable[[str, str], None] | None = None,
        interval_seconds: float = DEFAULT_OFFSCREEN_RECONCILE_INTERVAL_SECONDS,
    ) -> None:
        if (
            isinstance(interval_seconds, bool)
            or not isinstance(interval_seconds, (int, float))
            or not math.isfinite(interval_seconds)
            or interval_seconds <= 0
        ):
            raise ValueError("interval_seconds must be a positive finite number")
        self._route_guard = route_guard
        self._reconciler = reconciler
        self._read_store = read_store
        self._read_registry = read_registry
        self._read_runtime = read_runtime
        self._build_default_settings = build_default_settings
        self._ordered_resume_pending = ordered_resume_pending
        self._read_default_generation = read_default_generation
        self._read_app_config = read_app_config
        self._read_workspace_context = read_workspace_context
        self._read_agent_bridge = read_agent_bridge
        self._read_global_user_name = read_global_user_name
        self._is_app_config_cold = is_app_config_cold
        self._warm_app_config = warm_app_config
        self._filter_attachment_stash = filter_attachment_stash
        self._interval_seconds = float(interval_seconds)
        self._task: asyncio.Task[None] | None = None
        self._config_warmup_task: asyncio.Task[None] | None = None
        self._config_warmup_backoff_until: float = 0.0
        self._started = False
        self._closed = False
        self._loop: asyncio.AbstractEventLoop | None = None

    @property
    def is_polling(self) -> bool:
        return self._task is not None and not self._task.done()

    def _is_chat_suppressed(self) -> bool:
        suppress = getattr(
            self._route_guard, "should_suppress_textual_screen_poll", None
        )
        return bool(callable(suppress) and suppress("chat"))

    def start(self) -> None:
        """Attach to the route guard and begin polling immediately if ``chat`` is suppressed."""
        if self._started:
            return
        self._closed = False
        self._config_warmup_backoff_until = 0.0
        self._loop = asyncio.get_running_loop()
        self._started = True
        add_listener = getattr(self._route_guard, "add_change_listener", None)
        if callable(add_listener):
            add_listener(self._on_route_guard_changed)
        self._sync_task_state()

    def _on_route_guard_changed(self, _flipped: frozenset[str]) -> None:
        if self._closed or not self._started:
            return
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            self._sync_task_state()
        else:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._sync_task_state)

    def _sync_task_state(self) -> None:
        if self._closed or not self._started:
            return
        if self._is_chat_suppressed():
            if self._task is None or self._task.done():
                if self._read_runtime is not None:
                    try:
                        self._reconciler.seed_run_activity(self._read_runtime())
                    except Exception:  # noqa: BLE001 - reset so stale active bit cannot linger
                        self._reconciler.reset_run_activity_tracking()
                self._task = asyncio.create_task(
                    self._poll_loop(), name="console-offscreen-reconciler"
                )
        else:
            self._cancel_task()
            self._reconciler.reset_run_activity_tracking()

    def _cancel_task(self) -> None:
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()
        warmup = self._config_warmup_task
        self._config_warmup_task = None
        if warmup is not None and not warmup.done():
            warmup.cancel()

    def _maybe_schedule_config_warmup(self) -> None:
        """Schedule at most one coalesced off-loop config warm-up when cache is cold."""
        if (
            self._closed
            or self._is_app_config_cold is None
            or self._warm_app_config is None
        ):
            return
        if self._config_warmup_task is not None and not self._config_warmup_task.done():
            return
        loop = asyncio.get_running_loop()
        if loop.time() < self._config_warmup_backoff_until:
            return
        try:
            cold = bool(self._is_app_config_cold())
        except Exception:  # noqa: BLE001 - keep poll loop alive
            return
        if not cold:
            return

        warm_fn = self._warm_app_config

        async def _run_warmup() -> None:
            try:
                await asyncio.to_thread(warm_fn)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - back off on unreadable config
                self._config_warmup_backoff_until = (
                    asyncio.get_running_loop().time()
                    + _COLD_CONFIG_WARMUP_FAILURE_BACKOFF_SECONDS
                )
                self._reconciler._log_callback_failure("config_warmup", exc)
                return
            # Back off when config remained cold after warm-up (e.g. unparseable config.toml).
            try:
                still_cold = bool(
                    self._is_app_config_cold is not None and self._is_app_config_cold()
                )
            except Exception:  # noqa: BLE001
                still_cold = False
            if still_cold:
                self._config_warmup_backoff_until = (
                    asyncio.get_running_loop().time()
                    + _COLD_CONFIG_WARMUP_FAILURE_BACKOFF_SECONDS
                )

        self._config_warmup_task = asyncio.create_task(
            _run_warmup(), name="console-offscreen-config-warmup"
        )

    def tick_once(self) -> ConsoleOffscreenReconcileResult:
        """Execute one off-screen reconciliation pass safely."""
        store = self._read_store()
        registry = self._read_registry()
        runtime = self._read_runtime() if self._read_runtime is not None else None
        return self._reconciler.reconcile_once(
            store=store,
            registry=registry,
            runtime=runtime,
            build_default_settings=self._build_default_settings,
            ordered_resume_pending=self._ordered_resume_pending,
            read_default_generation=self._read_default_generation,
            read_app_config=self._read_app_config,
            read_workspace_context=self._read_workspace_context,
            read_agent_bridge=self._read_agent_bridge,
            read_global_user_name=self._read_global_user_name,
            filter_attachment_stash=self._filter_attachment_stash,
            clear_visible_composer=None,
            prune_dropped_sessions=True,
            mark_hidden=True,
        )

    async def _poll_loop(self) -> None:
        try:
            while not self._closed and self._is_chat_suppressed():
                try:
                    self._maybe_schedule_config_warmup()
                    self.tick_once()
                except Exception as exc:  # noqa: BLE001 - keep background owner alive
                    logger.bind(
                        component="console_offscreen_reconciler",
                        error_type=type(exc).__name__,
                    ).warning("Off-screen Console reconciliation tick failed")
                await asyncio.sleep(self._interval_seconds)
        except asyncio.CancelledError:
            raise

    async def aclose(self) -> None:
        """Unsubscribe from the route guard and stop any running background task."""
        self._closed = True
        self._started = False
        remove_listener = getattr(self._route_guard, "remove_change_listener", None)
        if callable(remove_listener):
            with contextlib.suppress(Exception):
                remove_listener(self._on_route_guard_changed)
        task = self._task
        self._task = None
        warmup = self._config_warmup_task
        self._config_warmup_task = None
        pending = [t for t in (task, warmup) if t is not None and not t.done()]
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._config_warmup_backoff_until = 0.0
        self._reconciler.reset_run_activity_tracking()
