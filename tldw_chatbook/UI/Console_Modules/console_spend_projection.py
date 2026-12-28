"""Cheap, UI-neutral projections for Console current and next-send spend."""

from __future__ import annotations

import asyncio
import copy
import sys
import threading
import time
import weakref
from _thread import LockType
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from functools import partial, wraps
from inspect import getattr_static
from types import FunctionType, MethodType, ModuleType
from typing import Any

from tldw_chatbook import config as _tldw_config

from ...DB.assistant_generation_state import assistant_state_allows_provider_history
from ...Chat.console_chat_controller import (
    ConsoleChatController,
    _CONSOLE_CONTEXT_PRESENTATION_READERS,
    _is_empty_transcript_row,
)
from ...Chat.console_received_dispatch import stock_native_methods
from ...Chat.console_chat_models import (
    ConsoleChatMessage,
    ConsoleDispatchRecoveryKind,
    ConsoleDispatchRecoveryState,
    ConsoleMessageRole,
    ConsoleRunStatus,
    fold_greeting_into_system_prompt,
)
from ...Chat.console_context_policy import (
    ConsoleContextPolicyOverrides,
    context_policy_overrides_from_console_config,
)
from ...Chat.console_cost_tracker import (
    ConsoleCacheState,
    ConsoleCostSnapshot,
    ConsoleCostState,
    build_cost_state,
    build_cost_snapshot as _stock_cost_snapshot,
)
from ...Chat.console_session_settings import (
    _estimate_tokens_locally as _stock_token_estimator,
    build_console_context_estimate as _stock_context_estimate,
)
from ...Chat.console_turn_preparation import (
    ConsoleTurnPreparation,
    ConsoleTurnPreparationState,
)
from ...Provider_Contract.provider_continuation import ProviderContinuationCheckpoint
from ...Utils.egress import latest_rate_limit_headers
from ...Utils.input_validation import validate_console_draft
from ...Widgets.Console.console_context_controls import (
    ConsoleContextControlState,
    ConsoleNextSendSpendState,
    build_console_context_cost_state,
    build_console_next_send_spend_state,
)
from . import pricing_display as _pricing_display
from . import tokenizer_display as _tokenizer_display

_PRICING_DISPLAY_SOURCE = _pricing_display._SOURCE_CAPSULE
_DISPLAY_PRICING_CLASS = _pricing_display.DisplayPricingCatalog
_TRANSCRIPT_CONTEXT_READER = (
    ConsoleChatController.context_control_presentation_inputs,
    ConsoleChatController.context_control_presentation_inputs.__code__,
    ConsoleChatController.context_control_presentation_inputs.__defaults__,
    ConsoleChatController.context_control_presentation_inputs.__kwdefaults__,
)

_ACCEPTED_RECOVERY_KINDS = frozenset(
    {
        ConsoleDispatchRecoveryKind.ACCEPTED,
        ConsoleDispatchRecoveryKind.DISPATCH_STARTED,
        ConsoleDispatchRecoveryKind.EPHEMERAL_ACCEPTED,
        ConsoleDispatchRecoveryKind.EPHEMERAL_DISPATCH_STARTED,
        ConsoleDispatchRecoveryKind.REMOTE_ACCEPTED,
        ConsoleDispatchRecoveryKind.REMOTE_DISPATCH_STARTED,
    }
)
_ACCEPTED_PREPARATION_STATES = frozenset(
    {
        ConsoleTurnPreparationState.ACCEPTED,
        ConsoleTurnPreparationState.DISPATCH_STARTED,
        ConsoleTurnPreparationState.DISPATCHED,
    }
)
_REMOTE_RECOVERY_KINDS = frozenset(
    {
        ConsoleDispatchRecoveryKind.REMOTE_ACCEPTED,
        ConsoleDispatchRecoveryKind.REMOTE_DISPATCH_STARTED,
    }
)


def _screen_readiness_config(screen: Any) -> Any:
    from textual._context import NoActiveAppError

    app_instance = getattr(screen, "app_instance", None)
    if app_instance is None:
        return {}
    try:
        return screen.app.app_config or {}
    except (AttributeError, NoActiveAppError):
        return getattr(app_instance, "app_config", {}) or {}


def provider_readiness_app_config(
    screen: Any, load_current: Callable[[], Any], *, memoize: bool = True
) -> Any:
    """Keep live action reads; synchronous presentation supplies owned data."""
    active = getattr(screen, "_console_readiness_projection_active", None)
    if active is not None and active[0] == threading.get_ident():
        return active[1]
    memo = getattr(screen, "_console_derivation_memo", None) if memoize else None
    if memo is not None and "app_config" in memo:
        return memo["app_config"]
    resolved = _screen_readiness_config(screen)
    if screen._console_config_snapshot_is_disk_loaded(resolved):
        try:
            fresh = load_current()
        except Exception:  # noqa: BLE001, S110 - preserve the existing display snapshot on optional live-read failure.
            pass
        else:
            if isinstance(fresh, Mapping) and fresh:
                resolved = fresh
    if memo is not None:
        memo["app_config"] = resolved
    return resolved


@dataclass(frozen=True, eq=False)
class _CheckedDisplayProof:
    """Detached display provenance; no operation, lease, or disk authority."""

    projection: Any
    screen: Any
    reader: Callable
    key_reader: Callable
    value: Mapping
    source: tuple[int, str]
    owner: tuple
    config: Any
    participants: Any
    raw: Any
    storage: Any
    aliases: tuple
    participant: Any
    participant_state: Any
    loop: Any
    thread: Any
    at: float
    pricing: Any = None


_checked_display_proofs = weakref.WeakSet()
_standard_readiness_projections = weakref.WeakSet()
_standard_readiness_readers = weakref.WeakKeyDictionary()


@dataclass(frozen=True)
class ConsoleReadinessConfigRead:
    """Source tags captured inside the same checked finite mapping read."""

    source_before: tuple[int, str]
    value: Mapping
    source_after: tuple[int, str]
    context_policy: ConsoleContextPolicyOverrides | None = None
    _display_proof: _CheckedDisplayProof | None = None
    pricing: Any = None
    model_token_caps: tuple[str, str | None, int | None, int | None] | None = None


def _readiness_runtime(screen: Any) -> Any:
    """Inspect an already published owner without creating a runtime."""
    from ...Chat.console_runtime import CONSOLE_RUNTIME_ATTR

    app = getattr(screen, "app_instance", None)
    runtime = vars(app).get(CONSOLE_RUNTIME_ATTR) if app is not None else None
    return (
        runtime
        if runtime is not None
        else vars(screen).get("_console_runtime_fallback")
    )


#: TASK-33620.15.4: while the run poll ticks, a projection that finds the
#: checked display past this share of its life re-reads it ahead while the
#: current one still renders. Run work projects at least once a second (the
#: config-sync backstop), so its projections keep finding a fresh display
#: instead of an expired one, whose native fallback ran the checked config
#: operation on the UI loop and whose deferrals each replayed a whole sync.
#: With no run poll the display is re-read only once it has expired.
REFRESH_AHEAD_SHARE = 0.5
#: TASK-38649: a refresh that fails or is refused asks for the coalesced
#: control-bar retry after this delay, doubled for each consecutive failure on
#: the same owner key up to the cap. A lasting refusal (a storage pause, a
#: replaced reader) then stops costing a native read every 0.2 s, yet the
#: controls still converge once it clears.
RETRY_FIRST_DELAY = 0.2
RETRY_MAX_DELAY = 5.0
#: Reads one explicit Settings open may ask for before it gives up, whether the
#: last one was refused or its chat changed under it.
SETTINGS_WARM_TRIES = 5
#: Seconds after which it keeps the thinking policy it has, which is only shown,
#: instead of reading it again for a changed chat. One read alone may wait 30 s
#: for a slow provider, so five would leave the key press unanswered for minutes.
SETTINGS_REREAD_SECONDS = 15.0
#: TASK-38703: tokenizer preparations one projection keeps, one per (model,
#: provider config key). The cost chip asks for the selected model and the
#: context estimates for the session's; with a single slot each ask recaptured
#: the other's request, and every recapture refreshed and synced again.
# ponytail: least-recently-asked eviction; a sync asking for more pairs than
# this would recapture again, so raise it if a surface ever shows more models.
TOKENIZER_SLOTS = 8


@dataclass(eq=False)
class _TokenizerSlot:
    """One captured stock-tokenizer preparation and its last finite outcome."""

    request: Callable[[], bool]
    prepared: bool = False
    retry_at: float = 0.0
    #: Asked for since the last refresh began. Only asked slots make a
    #: refresh due or are read by one, so a slot left behind when its screen
    #: moved to another model stops costing every refresh (re-review
    #: 2026-11-03).
    asked: bool = True


@dataclass(eq=False, repr=False, slots=True)
class _DisplayReadAttempt:
    key: tuple
    reader: Callable[[], Any]
    runtime: Any
    entered: threading.Event | None
    busy: bool = False
    display_proof: _CheckedDisplayProof | None = None


class ConsoleReadinessConfigProjection:
    """Own finite config reads shared only by synchronous presentation work."""

    def __init__(
        self, screen: Any, *, read_current: Callable[[], Any], max_age: float = 1.0
    ) -> None:
        self.screen = screen
        self.read_current = read_current
        self.max_age = max_age
        self.key = self.value = None
        self.at = 0.0
        self.pending = False
        #: The current FULL's display met a lock another thread held (TASK-48721).
        self.contended = False
        self.context_policy = None
        self.pricing = None
        self.model_token_caps = None
        self._display_proof = None
        self._read_request = None
        self._handoff_read = None
        self._admission: _DisplayReadAttempt | None = None
        self._reads = set()
        self._runtime_owner = None
        self._tokenizers: dict[tuple[str, str], _TokenizerSlot] = {}
        self._retry_delay = 0.0
        self._failed_key = None
        self._retry_timer = None
        #: The newest timer's own token until its retry runs, else None.
        self._retry_token: object | None = None
        self._settled = asyncio.Event()
        self._settled.set()

    @classmethod
    def for_screen(cls, screen: Any) -> ConsoleReadinessConfigProjection:
        projection = getattr(screen, "_console_readiness_config_projection", None)
        if projection is None or (
            type(projection) is ConsoleReadinessConfigProjection
            and projection.screen is not screen
        ):

            def read_current():
                from tldw_chatbook import config
                from tldw_chatbook.Backup_Recovery import (
                    config_participants as participants,
                )
                from tldw_chatbook.Backup_Recovery import (
                    raw_participants as raw,
                )
                from tldw_chatbook.Backup_Recovery import (
                    storage_admission as storage,
                )

                from ..Screens import chat_screen

                request = projection._read_request
                attempt = projection._admission
                entered = attempt.entered if attempt is not None else None
                if attempt is not None and (
                    request is None
                    or attempt.key is not request[2]
                    or attempt.reader is not read_current
                ):
                    if entered is not None:
                        raise _CheckedDisplayRefused()
                    attempt = None
                loader = chat_screen.load_settings
                aliases = (
                    config.current_config_identity,
                    config._get_effective_config_path,
                    participants.binding,
                    raw.participant_identity,
                    loader,
                )
                stock = (
                    type(projection) is ConsoleReadinessConfigProjection
                    and projection in _standard_readiness_projections
                    and projection.read_current is read_current
                    and request is not None
                    and loader is config.load_settings
                )
                if entered is not None and not stock:
                    raise _CheckedDisplayRefused()
                with ExitStack() as admission:
                    if stock and entered is None:
                        # Passive reads must not park FULL before native entry.
                        for lock in (
                            config._settings_rebuild_lock(),
                            config._config_file_lock(),
                        ):
                            if not lock.acquire(blocking=False):
                                raise _DisplayConfigBusy(attempt)
                            admission.callback(lock.release)
                    active = admission.enter_context(participants.operation(config))
                    if entered is not None:
                        entered.set()
                    before = participants.checked_config_identity(config, active)
                    value = copy.deepcopy(loader())
                    # Match live get_cli_setting's sparse CLI lookup, rather
                    # than deriving policy from the merged application map.
                    console = config.load_cli_config_and_ensure_existence().get(
                        "console"
                    )
                    try:
                        policy = context_policy_overrides_from_console_config(
                            console if isinstance(console, dict) else None
                        )
                    except (TypeError, ValueError):
                        # The existing display reader treats invalid policy as
                        # unavailable; provider readiness still has its mapping.
                        policy = None
                    pricing = (
                        _pricing_display.prepare_pricing_display()
                        if _pricing_display_sources_current()
                        else None
                    )
                    model_token_caps = None
                    settings = request[3] if request is not None else None
                    if settings is not None and not settings.provider.startswith(
                        "custom-ep:"
                    ):
                        # Local catalog facts only; never resolve readiness or
                        # schedule serving metadata/provider contact for display.
                        from ...model_capabilities import get_model_capabilities
                        from ...Chat.console_prepared_request import positive_token_cap

                        try:
                            capabilities = (
                                get_model_capabilities().get_model_capabilities(
                                    settings.provider, settings.model or ""
                                )
                            )
                            model_token_caps = (
                                settings.provider,
                                settings.model,
                                positive_token_cap(
                                    capabilities,
                                    "max_input_tokens",
                                    "input_token_limit",
                                    "provider_input_cap",
                                ),
                                positive_token_cap(
                                    capabilities,
                                    "max_output_tokens",
                                    "output_token_limit",
                                    "provider_output_cap",
                                ),
                            )
                        except Exception:  # noqa: BLE001 - unknown metadata is not zero overhead.
                            pass
                    after = participants.checked_config_identity(config, active)
                    with storage._lock:
                        participant = raw.operation_state(active).participant
                        participant_state = raw.participant_identity(participant)
                proof = None
                if (
                    type(projection) is ConsoleReadinessConfigProjection
                    and projection in _standard_readiness_projections
                    and projection.read_current is read_current
                    and request is not None
                    and loader is config.load_settings
                    and before == after == request[2][0]
                ):
                    proof = _CheckedDisplayProof(
                        projection,
                        screen,
                        read_current,
                        _standard_readiness_key,
                        value,
                        before,
                        request[2],
                        config,
                        participants,
                        raw,
                        storage,
                        aliases,
                        participant,
                        participant_state,
                        request[0],
                        request[1],
                        time.monotonic(),
                        pricing,
                    )
                    _checked_display_proofs.add(proof)
                return ConsoleReadinessConfigRead(
                    before, value, after, policy, proof, pricing, model_token_caps
                )

            projection = cls(screen, read_current=read_current)
            if type(projection) is ConsoleReadinessConfigProjection:
                _standard_readiness_projections.add(projection)
                _standard_readiness_readers[projection] = (
                    weakref.ref(read_current), read_current.__code__, read_current.__globals__
                )
            screen._console_readiness_config_projection = projection
        return projection

    def _key(self) -> tuple:
        from tldw_chatbook import config

        screen = self.screen
        app = getattr(screen, "app_instance", None)
        store = getattr(screen, "_console_chat_store", None)
        session_id = getattr(store, "active_session_id", None)
        owner = (
            next((item for item in store.sessions() if item.id == session_id), None)
            if store is not None
            else None
        )
        return (
            config.current_config_identity(),
            app,
            id(getattr(app, "app_config", None)),
            getattr(app, "chachanotes_db", None),
            store,
            session_id,
            getattr(owner, "workspace_id", None),
            store.session_settings_revision(session_id) if owner is not None else None,
            id(owner),
            owner,
            getattr(app, "app_config", None),
        )

    def run(
        self,
        body: Callable[[], Any],
        *,
        life: float | None = None,
        _wait_for_config: bool = False,
    ) -> bool:
        """Defer a cold owner; use only its own last mapping during expiry.

        ``life`` re-reads a display younger than ``max_age`` (``warm()``).
        """
        screen = self.screen
        runtime = _readiness_runtime(screen)
        if getattr(screen, "_closing", False) or getattr(runtime, "_disposed", False):
            return False
        key = self._key()
        current = (
            _same_readiness_key(key, self.key)
            and self.value is not None
            and self._runtime_owner is runtime
        )
        if life is None:
            life = self.max_age
            if getattr(screen, "_console_transcript_sync_timer", None) is not None:
                life *= REFRESH_AHEAD_SHARE
        now = time.monotonic()
        tokenizer_due = any(
            slot.asked and not slot.prepared and now >= slot.retry_at
            for slot in self._tokenizers.values()
        )
        if (
            not current or time.monotonic() - self.at >= life or tokenizer_due
        ) and not self.pending:
            self.pending = True
            self._admission = _DisplayReadAttempt(
                key,
                self.read_current,
                runtime,
                threading.Event() if _wait_for_config else None,
            )
            self._settled.clear()
            from .config_sync import _bind_identity_config_read

            handoff_read = self._handoff_read = [key, {}, None]
            _bind_identity_config_read(screen, self, handoff_read)
            refresh_method = self._refresh
            if (
                type(refresh_method) is MethodType
                and refresh_method.__func__ is _standard_readiness_refresh
            ):
                refresh = refresh_method(key, _handoff_read=handoff_read)
            else:
                refresh = refresh_method(key)  # Preserve custom override call shape.
            try:
                worker = handoff_read[2] = screen.run_worker(
                    refresh, exclusive=False, group="console-readiness-config"
                )
                # TASK-40324: a worker cancelled before its first step (App
                # shutdown's sweep, without an eager task factory) never runs
                # the read's finally; settle it here, or warm() waits forever.
                task = getattr(worker, "_task", None)
                if task is not None:
                    task.add_done_callback(
                        lambda _task, read=handoff_read: self._settle_unstarted(read)
                    )
            except BaseException as error:
                # Scheduling did not take ownership of this coroutine. A cold
                # presentation read remains retryable; cancellation propagates.
                refresh.close()
                self.pending = False
                self._admission = None
                self._settled.set()
                if not isinstance(error, Exception):
                    raise
        if not current:
            return False
        previous = getattr(screen, "_console_readiness_projection_active", None)
        screen._console_readiness_projection_active = (
            threading.get_ident(),
            self.value,
            self,
        )
        try:
            with screen._console_derivation_scope():
                return body() is not False
        finally:
            screen._console_readiness_projection_active = previous

    def tokenizer_ready(self, model: str, provider: str) -> bool:
        """Prepare cold stock tokenizers under this display's finite read owner."""
        runtime = _readiness_runtime(self.screen)
        if getattr(self.screen, "_closing", False) or getattr(runtime, "_disposed", False):
            return False
        # TASK-38703: callers pass a provider's label ("OpenAI") or its config
        # key ("openai"), and the cost chip and the context estimates may ask
        # for different models; one slot per pair, or each recapture
        # re-refreshes (``TOKENIZER_SLOTS``).
        key = (model, _tldw_config.normalize_provider_config_key(provider))
        # Pop and re-insert so the dict's order is least recently asked first.
        slot = self._tokenizers.pop(key, None)
        if slot is None or not _tokenizer_display.preparation_current(slot.request):
            request = _tokenizer_display.capture_tokenizer_preparation(model, provider)
            # Unqualified/custom backends retain their original synchronous route.
            if request is None:
                return True
            slot = _TokenizerSlot(request)
        slot.asked = True
        self._tokenizers[key] = slot
        while len(self._tokenizers) > TOKENIZER_SLOTS:
            del self._tokenizers[next(iter(self._tokenizers))]
        self.run(lambda: None)
        return (
            slot.prepared
            and self._tokenizers.get(key) is slot
            and self._runtime_owner is runtime
            and _same_readiness_key(self._key(), self.key)
            and _tokenizer_display.preparation_current(slot.request)
        )

    async def _wait_for_refresh(
        self, *, wait_unadmitted: bool = False
    ) -> _DisplayReadAttempt | None:
        attempt = self._admission
        entered = attempt.entered if attempt is not None else None
        if self.pending and (wait_unadmitted or entered is None or entered.is_set()):
            await self._settled.wait()
        return attempt

    async def warm(
        self, *, retry_busy_if_current: Callable[[], bool] | None = None
    ) -> bool:
        """Wait for the same checked owner when a modal needs cold display data."""
        if getattr(self.screen, "_closing", False) or getattr(
            _readiness_runtime(self.screen), "_disposed", False
        ):
            return False
        key = self._key()
        # TASK-38967: a proof handed back close to its expiry expired in the
        # FULL render that followed, which refused it and replayed the whole
        # sync 0.2 s later; re-read one past the run poll's refresh-ahead share.
        # Not while reads fail: each failure arms a retry sync of its own.
        ahead = None if self._retry_delay else self.max_age * REFRESH_AHEAD_SHARE
        self.run(lambda: None, life=ahead)
        def explicit_owner_current(attempt: _DisplayReadAttempt) -> bool:
            return (
                retry_busy_if_current is not None
                and attempt.reader is self.read_current
                and attempt.runtime is _readiness_runtime(self.screen)
                and _same_readiness_key(key, self._key())
                and retry_busy_if_current()
            )

        pending = self._admission
        attempt = await self._wait_for_refresh(
            wait_unadmitted=(
                pending is not None
                and pending.entered is not None
                and _same_readiness_key(pending.key, key)
                and explicit_owner_current(pending)
            ),
        )
        if (
            attempt is not None
            and self._admission is not attempt
            and not _same_readiness_key(attempt.key, key)
            and explicit_owner_current(attempt)
        ):
            # The older read retired without publishing for this Settings owner.
            self.run(lambda: None, life=ahead)
            pending = self._admission
            if pending is not None and _same_readiness_key(pending.key, key):
                attempt = await self._wait_for_refresh()
        if (
            attempt is not None
            and attempt.busy
            and not self.pending
            and _same_readiness_key(attempt.key, key)
            and explicit_owner_current(attempt)
        ):
            # Only the explicit owner may continue an authentic busy read.
            self.run(lambda: None, life=ahead, _wait_for_config=True)
            attempt = await self._wait_for_refresh(wait_unadmitted=True)
        if (
            attempt is not None
            and not self.pending
            and attempt.display_proof is not None
            and attempt.display_proof is self._display_proof
            and time.monotonic() - attempt.display_proof.at >= self.max_age
            and _same_readiness_key(attempt.key, key)
            and explicit_owner_current(attempt)
        ):
            # This was our own read, but it aged out before Settings could use it.
            self.run(lambda: None, life=ahead, _wait_for_config=True)
            await self._wait_for_refresh(wait_unadmitted=True)
        return (
            _same_readiness_key(key, self._key())
            and _same_readiness_key(key, self.key)
            and self.value is not None
            and time.monotonic() - self.at < self.max_age
        )

    def _settle_unstarted(self, read: list) -> None:
        """Settle a read whose worker ended before its body (and finally) ran."""
        if self._handoff_read is not read:
            return  # Its own finally settled it, or a newer read owns the slot.
        from .config_sync import _finish_identity_config_read

        self._handoff_read = None
        self.pending = False
        try:
            _finish_identity_config_read(self, read, False)
        except BaseException:  # noqa: BLE001 - advisory, as in _refresh's finally
            pass
        finally:
            self._settled.set()

    def _retired(self) -> bool:
        return bool(
            getattr(self.screen, "_closing", False)
            or getattr(_readiness_runtime(self.screen), "_disposed", False)
        )

    @property
    def retry_owed(self) -> bool:
        """Whether a retry will still run; a quiet-Console wait reads it.

        TASK-48992: unmounting cancels the timer, so its token is never cleared.
        """
        return self._retry_token is not None and not self._retired()

    def _retry(self, token: object) -> None:
        """Ask for the coalesced control-bar sync a failed cold read owes."""
        # Keep the handle: Textual delivers this through call_next, after a
        # newer failure may already have stored its own timer, and stopping
        # a timer that has fired is a no-op.
        if token is self._retry_token:
            self._retry_token = None
        if not self._retired():
            self.screen._request_console_control_bar_sync()

    async def _refresh(self, key: tuple, *, _handoff_read=None) -> None:
        retry = True
        installed = False
        handoff_read = _handoff_read  # Captured before the original worker enqueue.
        attempt = self._admission
        try:
            reader = self.read_current
            if (
                attempt is not None
                and attempt.entered is not None
                and reader is not attempt.reader
            ):
                return
            # Only slots asked for before this read may be marked by it; an
            # ask that arrives while it runs is kept for the next refresh.
            tokenizers = [item for item in self._tokenizers.items() if item[1].asked]
            for _slot_key, slot in tokenizers:
                slot.asked = False
            tokenizers_prepared = set()
            store = getattr(self.screen, "_console_chat_store", None)
            settings_reader = getattr(store, "session_settings", None)
            settings = (
                settings_reader(key[5])
                if callable(settings_reader) and key[5] is not None
                else None
            )
            self._read_request = (
                asyncio.get_running_loop(),
                threading.current_thread(),
                key,
                settings,
            )
            from ...Chat.console_preparation_reads import run_preparation_read
            from ...Chat.console_runtime import ConsoleRuntime

            runtime = _readiness_runtime(self.screen)
            observers = (
                (runtime._preparation_reads,) if type(runtime) is ConsoleRuntime else ()
            )
            if getattr(self.screen, "_closing", False) or getattr(
                runtime, "_disposed", False
            ):
                return
            try:
                result = await run_preparation_read(
                    reader,
                    creator=self,
                    session_id=key[5],
                    reads=self._reads,
                    observers=observers,
                    require_current=lambda: None,
                )
            except _DisplayConfigBusy as error:
                if attempt is not None and error.attempt is attempt:
                    attempt.busy = self.contended = True
                return
            read_at = time.monotonic()
            for slot_key, slot in tokenizers:
                if (
                    self._tokenizers.get(slot_key) is not slot
                    or not _same_readiness_key(key, self._key())
                    or getattr(self.screen, "_closing", False)
                    or getattr(runtime, "_disposed", False)
                ):
                    continue
                if (
                    slot.prepared
                    and _tokenizer_display.preparation_current(slot.request)
                ) or await run_preparation_read(
                    slot.request,
                    creator=self,
                    session_id=key[5],
                    reads=self._reads,
                    observers=observers,
                    require_current=lambda: None,
                ):
                    tokenizers_prepared.add(slot_key)
            if (
                getattr(self.screen, "_closing", False)
                or getattr(runtime, "_disposed", False)
                or _readiness_runtime(self.screen) is not runtime
                or not isinstance(result, ConsoleReadinessConfigRead)
                or result.source_before != key[0]
                or result.source_after != key[0]
                or not _same_readiness_key(key, self._key())
            ):
                return
            # Pricing equality is user-replaceable code too. Refuse before
            # comparing or publishing an adapter whose source changed in flight.
            if (self.pricing is not None or result.pricing is not None) and (
                not _pricing_display_sources_current()
            ):
                return
            value = result.value
            controller = getattr(self.screen, "_session", None)
            store = getattr(self.screen, "_console_chat_store", None)
            owner = (
                next((item for item in store.sessions() if item.id == key[5]), None)
                if store is not None
                else None
            )
            if controller is not None and owner is not None:
                controller._maybe_refresh_stale_default_console_settings(
                    store, owner, checked_config=value
                )
            # Convergence may change this same owner's settings revision. It
            # cannot authorize publishing to a different profile or owner.
            current_key = self._key()
            if not _same_readiness_key(current_key, key, ignore_settings=True):
                return
            changed = (
                not _same_readiness_key(self.key, current_key)
                or self.value != value
                or self.context_policy != result.context_policy
                or self.pricing != result.pricing
                or self.model_token_caps != result.model_token_caps
            )
            retry_at = time.monotonic() + self.max_age
            for slot_key, slot in tokenizers:
                if self._tokenizers.get(slot_key) is not slot:
                    continue
                if slot_key in tokenizers_prepared and (
                    _tokenizer_display.preparation_current(slot.request)
                ):
                    changed = changed or not slot.prepared
                    slot.prepared = True
                else:
                    slot.prepared = False
                slot.retry_at = retry_at
            self._runtime_owner = runtime
            self.key, self.value, self.at = current_key, value, read_at
            self.context_policy = result.context_policy
            self.pricing = result.pricing
            self.model_token_caps = result.model_token_caps
            proof = result._display_proof
            self._display_proof = None
            if (
                type(proof) is _CheckedDisplayProof
                and proof in _checked_display_proofs
                and proof.projection is self
                and proof.screen is self.screen
                and proof.reader is reader is self.read_current
                and proof.value is value
                and _same_readiness_key(proof.owner, key)
            ):
                # The existing pristine-default handoff may change only this
                # owner's settings revision. Bind the issued display copy to
                # that final exact owner and its original one-second clock.
                published = replace(proof, owner=current_key)
                self.at = proof.at
                _checked_display_proofs.add(published)
                self._display_proof = published
                if attempt is not None:
                    attempt.display_proof = published
            self._retry_delay = 0.0
            installed = True
            retry = False
            from .config_sync import sync_config_unreadable_notice

            sync_config_unreadable_notice(self.screen)  # A good load clears it.
        except Exception:  # noqa: BLE001 - remain cold and retryable.
            return
        except BaseException:
            retry = False  # Cancellation belongs to whoever cancelled.
            raise
        finally:
            self._read_request = None
            self.pending = False
            self._admission = None
            from .config_sync import _finish_identity_config_read

            try:
                _finish_identity_config_read(self, handoff_read, installed)
            except BaseException:
                pass  # Advisory scheduling cannot replace physical outcome/settlement.
            finally:
                if self._handoff_read is handoff_read:
                    self._handoff_read = None
                self._settled.set()
            if retry and not self._retired():
                # TASK-38649: this read publishes nothing, so a cold caller
                # that deferred to it converges only through the coalesced
                # retry, backed off while the same owner keeps failing.
                if not _same_readiness_key(key, self._failed_key):
                    self._retry_delay = 0.0
                self._failed_key = key
                self._retry_delay = min(
                    max(self._retry_delay * 2, RETRY_FIRST_DELAY), RETRY_MAX_DELAY
                )
                # One timer per projection: whoever started this read, a new
                # failure replaces the pending retry instead of adding a chain.
                if self._retry_timer is not None:
                    self._retry_timer.stop()
                self._retry_token = None  # In case the new timer cannot start.
                token = object()
                self._retry_timer = self.screen.set_timer(
                    self._retry_delay, partial(self._retry, token)
                )
                self._retry_token = token
        if changed:
            try:
                self.screen.run_worker(
                    self.screen._sync_native_console_chat_ui,
                    exclusive=False,
                    group="console-readiness-publication",
                )
            except BaseException as error:
                if not isinstance(error, Exception):
                    raise


def _same_readiness_key(
    left: Any, right: Any, *, ignore_settings: bool = False
) -> bool:
    """Compare semantic tokens only after exact retained owner references."""
    if (
        type(left) is not tuple
        or type(right) is not tuple
        or len(left) != 11
        or len(right) != 11
    ):
        return False
    # App, database, store, session owner, and app mapping are receivers,
    # not values. Keep revision index 7's existing pristine-default exception.
    if any(left[index] is not right[index] for index in (1, 3, 4, 9, 10)):
        return False
    if ignore_settings:
        return (*left[:7], *left[8:]) == (*right[:7], *right[8:])
    return left == right


def console_tokenizer_display_ready(screen: Any, model: str, provider: str) -> bool:
    """Gate only the disk-backed Console display; live/action counters stay live."""
    if not model:
        return True
    value = _screen_readiness_config(screen)
    if not value or not screen._console_config_snapshot_is_disk_loaded(value):
        return True
    from ..Screens import chat_screen

    if (
        chat_screen.build_console_context_estimate is not _stock_context_estimate
        or chat_screen._estimate_tokens_locally is not _stock_token_estimator
        or chat_screen.build_cost_snapshot is not _stock_cost_snapshot
    ):
        return True
    projection = ConsoleReadinessConfigProjection.for_screen(screen)
    if type(projection) is not ConsoleReadinessConfigProjection:
        return True
    return projection.tokenizer_ready(model, provider)


_standard_readiness_key = ConsoleReadinessConfigProjection._key
_standard_readiness_refresh = ConsoleReadinessConfigProjection._refresh

_standard_handoff_methods = tuple(
    (name, method, method.__code__, method.__globals__)
    for name in ("warm", "run", "_refresh", "_key")
    for method in (getattr(ConsoleReadinessConfigProjection, name),)
)


def _handoff_projection_is_stock(projection: Any) -> bool:
    """Qualify scheduling only; this is never a configuration verdict."""
    if (
        type(projection) is not ConsoleReadinessConfigProjection
        or projection not in _standard_readiness_projections
    ):
        return False
    reader = _standard_readiness_readers.get(projection)
    original = reader[0]() if reader is not None else None
    return (
        original is not None
        and projection.read_current is original
        and original.__code__ is reader[1]
        and original.__globals__ is reader[2]
        and all(
            type(bound := getattr(projection, name)) is MethodType
            and bound.__self__ is projection
            and bound.__func__ is method
            and method.__code__ is code
            and method.__globals__ is namespace
            for name, method, code, namespace in _standard_handoff_methods
        )
    )



def _checked_display_status(projection: Any) -> bool | None:
    """Return fresh display acceptance, owner refusal, or native fallback.

    All checks here are in-memory identity or lexical source checks. The
    coordinator lock protects the installed participant mappings. Contention
    defers presentation to the existing retry; it never grants acceptance.
    """
    if type(projection) is not ConsoleReadinessConfigProjection:
        return None
    proof = projection._display_proof
    key_reader = projection._key
    if (
        type(proof) is not _CheckedDisplayProof
        or proof not in _checked_display_proofs
        or projection not in _standard_readiness_projections
        or proof.projection is not projection
        or proof.reader is not projection.read_current
        or proof.value is not projection.value
        or type(key_reader) is not MethodType
        or key_reader.__func__ is not proof.key_reader
        or key_reader.__self__ is not projection
        or proof.thread is not threading.current_thread()
    ):
        return None
    try:
        if asyncio.get_running_loop() is not proof.loop:
            return None
    except RuntimeError:
        return None
    active = getattr(projection.screen, "_console_readiness_projection_active", None)
    if (
        active is None
        or len(active) != 3
        or active[0] != threading.get_ident()
        or active[1] is not proof.value
        or active[2] is not projection
    ):
        return None
    if (projection.screen is not proof.screen
        or getattr(projection.screen, "_closing", False)
        or _readiness_runtime(projection.screen) is not projection._runtime_owner
        or getattr(projection._runtime_owner, "_disposed", False)):
        return False
    from ..Screens import chat_screen

    config, participants, raw, storage = (
        proof.config,
        proof.participants,
        proof.raw,
        proof.storage,
    )
    if (
        sys.modules.get("tldw_chatbook.config") is not config
        or sys.modules.get("tldw_chatbook.Backup_Recovery.config_participants")
        is not participants
        or sys.modules.get("tldw_chatbook.Backup_Recovery.raw_participants") is not raw
        or sys.modules.get("tldw_chatbook.Backup_Recovery.storage_admission")
        is not storage
        or config._config_participants is not participants
        or not all(
            current is issued
            for current, issued in zip(
                (
                    config.current_config_identity,
                    config._get_effective_config_path,
                    participants.binding,
                    raw.participant_identity,
                    chat_screen.load_settings,
                ),
                proof.aliases,
            )
        )
        or chat_screen.load_settings is not config.load_settings
    ):
        return False
    if not _checked_pricing_current(projection, proof):
        return None
    # These lexical checks include the current generation and raw selected path.
    # A different owner/source may never enter a body around an old mapping.
    if (
        not _same_readiness_key(projection._key(), projection.key)
        or not _same_readiness_key(projection.key, proof.owner)
        or projection.key[0] != proof.source
    ):
        return False
    bound = participants.binding(config)
    if bound is None or str(bound[1]) != proof.source[1]:
        return False
    from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired

    if not storage._lock.acquire(blocking=False):
        projection.contended = True
        return False
    try:
        try:
            state = raw.participant_identity(proof.participant)
        except RecoveryRequired as error:
            if error.args != ("raw_participant_not_installed",):
                raise
            return False
        if (
            state is not proof.participant_state
            or state.source() is not config
            or state.owner != "config"
            or str(state.selected) != proof.source[1]
            or state.closed
            or storage._pause is not None
        ):
            return False
    finally:
        storage._lock.release()
    if not _same_readiness_key(projection._key(), projection.key):
        return False
    if projection.at != proof.at:
        return None
    if time.monotonic() - proof.at >= min(1.0, projection.max_age):
        # run() already requested the existing finite checked refresh. Direct
        # presentation must also wait for it instead of entering native work
        # on the event loop; refusal retains the existing coalesced retry.
        return False
    return True


class _CheckedDisplayRefused(Exception):
    """Display ownership changed or its coordinator is busy; request a retry."""


class _DisplayConfigBusy(_CheckedDisplayRefused):
    """The exact stock read refused a native lock before admission."""

    def __init__(self, attempt: _DisplayReadAttempt | None) -> None:
        super().__init__()
        self.attempt = attempt


def _original_capacity_method(owner: Any, module: Any, entry: tuple) -> Any:
    name, function, code = entry
    if (
        type(function) is not FunctionType
        or function.__globals__ is not vars(module)
        or function.__code__ is not code
        or getattr_static(type(owner), "__getattribute__")
        is not object.__getattribute__
        or getattr_static(owner, name, None) is not function
    ):
        return None
    method = getattr(owner, name, None)
    if (
        type(method) is not MethodType
        or method.__self__ is not owner
        or method.__func__ is not function
    ):
        return None
    return method


def _context_capacity_display_sources(gateway: Any, app: Any) -> Any:
    """Capture only the standard synchronous metadata route, without IO."""
    module = sys.modules.get("tldw_chatbook.Chat.console_provider_gateway")
    runtime = sys.modules.get("tldw_chatbook.Chat.console_runtime")
    if type(module) is not ModuleType or type(runtime) is not ModuleType:
        return None
    namespace, runtime_namespace = vars(module), vars(runtime)
    originals = namespace.get("_CONTEXT_CAPACITY_DISPLAY_ORIGINALS")
    provider_original = runtime_namespace.get("_PROVIDER_CONFIG_FOR_APP_ORIGINAL")
    if (
        type(originals) is not tuple
        or len(originals) != 3
        or originals[0] is not vars(module)
        or originals[1] is not namespace.get("ConsoleProviderGateway")
        or type(gateway) is not originals[1]
        or getattr_static(type(gateway), "__getattribute__")
        is not object.__getattribute__
        or type(provider_original) is not tuple
        or len(provider_original) != 3
        or provider_original[0] is not vars(runtime)
    ):
        return None
    provider_function, provider_code = provider_original[1:]
    missing = object()
    provider = getattr_static(gateway, "_config_provider", missing)
    cache_lock = getattr_static(gateway, "_context_windows_lock", missing)
    cache = getattr_static(gateway, "_context_windows", missing)
    environ = getattr_static(gateway, "_environ", missing)
    if (
        type(provider_function) is not FunctionType
        or runtime_namespace.get("_provider_config_for_app") is not provider_function
        or provider_function.__globals__ is not vars(runtime)
        or provider_function.__code__ is not provider_code
        or type(provider) is not partial
        or provider.func is not provider_function
        or len(provider.args) != 1
        or provider.args[0] is not app
        or provider.keywords
        or type(cache_lock) is not LockType
        or (environ is not None and type(environ) is not dict)  # custom maps stay fresh.
    ):
        return None
    methods = tuple(
        _original_capacity_method(gateway, module, entry) for entry in originals[2]
    )
    if len(methods) != 3 or any(method is None for method in methods):
        return None
    refs = (
        module,
        runtime,
        originals,
        provider_original,
        provider,
        provider.keywords,
        cache_lock,
        environ,
        cache,
    )
    read_cached = None
    if cache is not None:
        cache_module = sys.modules.get("tldw_chatbook.Chat.console_context_window")
        if type(cache_module) is not ModuleType:
            return None
        cache_namespace = vars(cache_module)
        cache_original = cache_namespace.get("_CONTEXT_CAPACITY_CACHE_ORIGINAL")
        if (
            type(cache_original) is not tuple
            or len(cache_original) != 4
            or cache_original[0] is not vars(cache_module)
            or cache_original[1] is not cache_namespace.get("ContextWindowCache")
            or type(cache) is not cache_original[1]
            or getattr_static(type(cache), "__getattribute__")
            is not object.__getattribute__
        ):
            return None
        read_cached = _original_capacity_method(
            cache, cache_module, ("cached", cache_original[2], cache_original[3])
        )
        if read_cached is None:
            return None
        serving_lock = getattr_static(cache, "_lock", missing)
        serving_records = getattr_static(cache, "_cache", missing)
        if (
            type(serving_lock) is not LockType
            or type(serving_records) is not OrderedDict
        ):
            return None
        refs += (cache_module, cache_original, serving_lock, serving_records)
    # Bound method objects are ephemeral; retain their exact function/receiver.
    refs += tuple(
        item for method in methods for item in (method.__func__, method.__self__)
    )
    if read_cached is not None:
        refs += (read_cached.__func__, read_cached.__self__)
    return refs, methods[2], methods[1], cache, read_cached


def model_token_caps_for_display(
    screen: Any, settings: Any
) -> tuple[int | None, int | None] | None:
    """Read only cap facts published for this exact current display owner."""
    projection = getattr(screen, "_console_readiness_config_projection", None)
    if (
        type(projection) is not ConsoleReadinessConfigProjection
        or projection.screen is not screen
        or getattr(screen, "_closing", False)
        or projection._runtime_owner is not _readiness_runtime(screen)
        or not _same_readiness_key(projection.key, projection._key())
    ):
        return None
    caps = projection.model_token_caps
    if caps is None or caps[:2] != (settings.provider, settings.model):
        return None
    return caps[2:]


def cached_context_window_for_display(screen: Any, gateway: Any, settings: Any) -> Any:
    """Use an issued copy for metadata only; custom/direct routes stay fresh."""
    projection = getattr(screen, "_console_readiness_config_projection", None)
    status = _checked_display_status(projection)
    if status is False:
        raise _CheckedDisplayRefused()
    if status is None:
        return gateway.cached_context_window(settings)
    proof = projection._display_proof
    captured = _context_capacity_display_sources(gateway, proof.owner[1])
    if captured is None:
        return gateway.cached_context_window(settings)
    refs, display, project_target, cache, read_cached = captured
    value = display(
        settings,
        proof.value,
        cache=cache,
        project_target=project_target,
        read_cached=read_cached,
    )
    current = _context_capacity_display_sources(gateway, proof.owner[1])
    if (
        current is None
        or len(current[0]) != len(refs)
        or any(now is not before for now, before in zip(current[0], refs))
        or projection._display_proof is not proof
        or _checked_display_status(projection) is not True
    ):
        raise _CheckedDisplayRefused()
    return value


def _pricing_display_sources_current() -> bool:
    # Inspect retained original objects before invoking any mutable helper.
    if (
        sys.modules.get(_pricing_display.__name__) is not _pricing_display
        or _pricing_display._SOURCE_CAPSULE is not _PRICING_DISPLAY_SOURCE
        or _pricing_display.DisplayPricingCatalog is not _DISPLAY_PRICING_CLASS
    ):
        return False
    for owner, name, original, code, defaults, kwdefaults in _PRICING_DISPLAY_SOURCE:
        if (
            getattr_static(owner or _pricing_display, name, None) is not original
            or original.__code__ is not code
            or original.__defaults__ is not defaults
            or original.__kwdefaults__ is not kwdefaults
        ):
            return False
    return True


def _checked_pricing_current(projection, proof) -> bool:
    from ...Chat import console_cost_tracker
    from ...LLM_Calls import pricing_catalog
    from ..Screens import chat_screen

    if not _pricing_display_sources_current():
        return False

    snapshot, code, defaults, kwdefaults = console_cost_tracker._COST_SNAPSHOT_SOURCE
    return (
        projection.pricing is proof.pricing
        and _pricing_display.pricing_display_current(proof.pricing)
        and chat_screen.get_pricing_catalog is pricing_catalog.get_pricing_catalog
        and console_cost_tracker.get_pricing_catalog
        is pricing_catalog.get_pricing_catalog
        and chat_screen.build_cost_snapshot
        is snapshot
        is console_cost_tracker.build_cost_snapshot
        and snapshot.__code__ is code
        and snapshot.__defaults__ is defaults
        and snapshot.__kwdefaults__ is kwdefaults
    )


def pricing_catalog_for_display(screen: Any, get_catalog: Callable) -> Any:
    """Supply detached prices only inside the qualified synchronous UI route."""
    projection = getattr(screen, "_console_readiness_config_projection", None)
    status = _checked_display_status(projection)
    if status is False:
        raise _CheckedDisplayRefused()
    if status is True:
        return projection.pricing
    return get_catalog()


def pricing_snapshot_options(catalog: Any) -> dict[str, Any]:
    """Keep original snapshot/custom calls unchanged outside checked display."""
    from .pricing_display import DisplayPricingCatalog

    return (
        {"pricing_catalog": catalog} if type(catalog) is DisplayPricingCatalog else {}
    )


def _run_checked_display_sync(
    projection: Any,
    sync: Callable[[], None],
    request_retry: Callable[[], None],
) -> bool | None:
    status = _checked_display_status(projection)
    if status is None:
        return None
    if not status:
        request_retry()
        return False
    failure = None
    try:
        sync()
    except BaseException as error:  # noqa: BLE001 - preserve the body exception.
        failure = error
    try:
        accepted = _checked_display_status(projection) is True
        if not accepted:
            request_retry()
    except BaseException as error:
        if failure is not None and error is not failure:
            raise error from failure
        raise
    if type(failure) is _CheckedDisplayRefused:
        if accepted:
            request_retry()
        return False
    if failure is not None:
        raise failure
    return accepted


def _native_config_locks_held() -> bool:
    """Whether this thread renders under the native config locks (TASK-35645).

    run_console_config_sync's live fallback holds both while it renders, so a
    nested presentation read there is live, matches the rest of that pass, and
    cannot wait on another thread.
    """
    return (
        _tldw_config._settings_rebuild_lock()._is_owned()
        and _tldw_config._config_file_lock()._is_owned()
    )


def live_config_read_is_cold(screen: Any) -> bool:
    """Whether this screen's live config read would rebuild config (TASK-36511).

    Only a disk-loaded snapshot reads live (``provider_readiness_app_config``).
    Callers hold both config locks, so no other thread rebuilds meanwhile.
    """
    loaded = getattr(screen, "_console_config_snapshot_is_disk_loaded", None)
    if loaded is None or not loaded(_screen_readiness_config(screen)):
        return False
    return _tldw_config._warm_config_cache_hit() is None or (
        _tldw_config._settings_cache_hit(_tldw_config._get_effective_config_path())
        is None
    )


def defer_cold_live_read(screen: Any, owner: str) -> bool:
    """Whether ``owner`` defers its live read once for a cold config (TASK-36511).

    An unparseable config.toml never installs either cache, so config can stay
    cold for good: deferring every cold read replayed an idle Console 5 times a
    second. Each owner defers once per cold episode; its next call reads live,
    as before. Any warm read ends the episode for every owner, so a rarely
    called owner keeps no stale entry. TASK-38949: so does any successful
    config load, whoever made it; a failed load installs nothing.
    """
    deferred = getattr(screen, "_console_cold_read_deferrals", None)
    installs = _tldw_config._CONFIG_CACHE_INSTALLS
    if deferred is None or getattr(screen, "_console_cold_read_installs", None) != installs:
        deferred = screen._console_cold_read_deferrals = set()
        screen._console_cold_read_installs = installs
    if not live_config_read_is_cold(screen):
        deferred.clear()
        return False
    if owner in deferred:
        return False
    deferred.add(owner)
    return True


def retry_after_config_rebuild(function: Callable) -> Callable:
    return _retry_after_config_rebuild(function, identity=False)


def retry_console_identity_after_config_rebuild(function: Callable) -> Callable:
    return _retry_after_config_rebuild(function, identity=True)


def _retry_after_config_rebuild(function: Callable, *, identity: bool) -> Callable:
    """Retry a screen refresh shortly while a config rebuild holds a cold cache.

    TASK-35836: refreshes the Console mount schedules (the identity surfaces a
    roleplay refresh syncs, the width rail rules) read config live on the UI
    loop. While ``config_read_would_wait()`` the call runs 0.2 s later instead,
    once per refresh; the latest call's arguments win.

    TASK-36511: a cold cache defers too, once per cold episode, and the
    readiness projection warms it off the loop; the identity refresh rebuilt
    config on the UI loop (80 ms). The retry after that deferral runs even if
    config is still cold.
    """

    @wraps(function)
    def wrapped(screen, *args, **kwargs):
        from .config_sync import _owe_console_config_sync

        request = _owe_console_config_sync(screen, "identity") if identity else None
        ready_token = None
        if request is not None and request.eligible():
            ready_token = request.token
        pending = getattr(screen, "_console_config_retries", None)
        with ExitStack() as acquired:
            if not _tldw_config.config_read_would_wait():
                # Retain both locks through this synchronous render: a rebuild
                # can start after the optimistic cache/probe check above.
                for lock in (
                    _tldw_config._settings_rebuild_lock(),
                    _tldw_config._config_file_lock(),
                ):
                    if not lock.acquire(blocking=False):
                        break
                    acquired.callback(lock.release)
                else:
                    waiting = (
                        request is not None
                        and request.token is not None
                        and request.token.active
                        and request.receipt is None
                    )
                    if not waiting:
                        if not defer_cold_live_read(screen, function.__name__):
                            if pending is not None:
                                pending.pop(function.__name__, None)
                            callback_token = (
                                request.token if request is not None else None
                            )
                            try:
                                return function(screen, *args, **kwargs)
                            finally:
                                if (
                                    request is not None
                                    and request.token is callback_token
                                ):
                                    request.retire()
                        projection = ConsoleReadinessConfigProjection.for_screen(screen)
                        if request is not None:
                            if ready_token is not None and request.token is ready_token:
                                request.retire(owed=True)
                            request.begin(projection)
                        projection.run(lambda: None)
                        if (
                            request is not None
                            and not projection.pending
                            and request.receipt is None
                        ):
                            request.retire()  # No issued read, or scheduling refused.
        if (
            request is not None
            and ready_token is not None
            and request.token is ready_token
        ):
            request.retire(owed=True)  # One READY attempt; preserve its original retry.
        if pending is None:
            pending = screen._console_config_retries = {}
        first = function.__name__ not in pending
        pending[function.__name__] = (args, kwargs)
        if first:

            def retry() -> None:
                call = pending.pop(function.__name__, None)
                if call is not None and not (
                    getattr(screen, "_closing", False)
                    or getattr(screen, "_closed", False)
                ):
                    wrapped(screen, *call[0], **call[1])
                elif request is not None:
                    request.retire()

            screen.set_timer(0.2, retry)
        return None

    return wrapped


def console_readiness_presentation(function: Callable) -> Callable:
    """Limit disposable configuration data to named synchronous UI refreshes."""

    @wraps(function)
    def wrapped(screen, *args, **kwargs):
        config = _screen_readiness_config(screen)
        if (
            not config
            or not screen._console_config_snapshot_is_disk_loaded(config)
            or _native_config_locks_held()
        ):
            return function(screen, *args, **kwargs)
        return ConsoleReadinessConfigProjection.for_screen(screen).run(
            lambda: function(screen, *args, **kwargs)
        )

    return wrapped


def _context_presentation_source_key(controller: Any) -> tuple:
    """Retain callback identities so restored stock readers cannot reuse custom UI."""
    from ...Chat.console_chat_controller import _CONTEXT_DISPLAY_CALLBACKS

    sources = []
    for name in (
        "context_control_presentation_inputs",
        *(item[0] for item in _CONTEXT_DISPLAY_CALLBACKS),
    ):
        bound = getattr(controller, name, None)
        method = type(bound) is MethodType
        function = bound.__func__ if method else bound
        if type(function) is FunctionType:
            sources.append(
                (
                    bound.__self__ if method else None,
                    function,
                    id(function.__code__),
                    function.__code__,
                    id(function.__defaults__),
                    function.__defaults__,
                    id(function.__kwdefaults__),
                    function.__kwdefaults__,
                )
            )
        else:
            sources.append((id(bound), bound))
    return tuple(sources)


class ConsoleContextReadSnapshot:
    """Share disposable presentation inputs behind exact owner/revision fences.

    Presentation callers outside the general refresh (spend and credentials)
    share this memo too. Live controller action/dispatch reads never use it.

    The store's display token is not part of the memo's key (TASK-46217): a
    change it alone saw keeps the value last read for this chat and is read
    again, at once or, while the run poll's ticks keep asking about the
    viewed chat, when the memo is due.
    """

    def __init__(
        self,
        *,
        max_age: float = 1.0,
        schedule: Callable | None = None,
        refresh: Callable | None = None,
        config_projection: ConsoleReadinessConfigProjection | None = None,
        screen: Any | None = None,
        publish: Callable[[], None] | None = None,
    ) -> None:
        self.screen = screen
        self.publish = publish
        self.config_projection = config_projection
        self.task = None
        self.key = None
        self.value = None
        #: The store's display token ``value`` was read at (TASK-46217).
        self.display = None
        self.at = 0.0
        self.unpublished = False
        self.max_age = max_age
        self.schedule = schedule
        self.refresh = refresh
        self.pending_key = None
        #: The display token the pending read was asked for (TASK-46217).
        self.pending_display = None
        self.lock = asyncio.Lock()

    @classmethod
    def for_screen(cls, screen: Any, *, max_age: float) -> ConsoleContextReadSnapshot:
        """Reuse one screen-owned disposable presentation reader."""
        snapshot = getattr(screen, "_console_context_read_snapshot", None)
        if snapshot is None:
            from .config_sync import publish_console_presentation

            snapshot = cls(
                max_age=max_age,
                screen=screen,
                schedule=screen.run_worker,
                refresh=screen._sync_native_console_chat_ui,
                publish=partial(
                    publish_console_presentation, screen, "console-context-publication"
                ),
                config_projection=(
                    ConsoleReadinessConfigProjection.for_screen(screen)
                    if _screen_readiness_config(screen)
                    and screen._console_config_snapshot_is_disk_loaded(
                        _screen_readiness_config(screen)
                    )
                    else None
                ),
            )
            screen._console_context_read_snapshot = snapshot
        return snapshot

    @contextmanager
    def scope(self) -> Iterator[None]:
        """Keep the refresh owner while retaining its fenced presentation memo."""
        previous = self.task
        self.task = asyncio.current_task()
        try:
            yield
        finally:
            self.task = previous

    def _closed(self, controller: Any) -> bool:
        screen = self.screen
        return bool(
            getattr(controller, "_disposed", False)
            or (screen is not None and (
                getattr(screen, "_closing", False)
                or getattr(_readiness_runtime(screen), "_disposed", False)
            ))
        )

    def _key(self, controller: Any, session_id: str) -> tuple | None:
        """Repaint token first, config last: an explicit open slices them off."""
        if self._closed(controller):
            return None
        try:
            store = controller.store
            owner = next(item for item in store.sessions() if item.id == session_id)
            dependency = (
                ("stock-echo", controller._held_send_echo_id(session_id))
                if type(controller) is ConsoleChatController
                and stock_native_methods(
                    controller, _CONSOLE_CONTEXT_PRESENTATION_READERS
                )
                else (
                    "legacy-lifecycle",
                    getattr(owner, "active_run_id", None),
                    controller.run_state_for(session_id).status,
                )
            )
            return (
                store.display_projection_revision(session_id),
                controller,
                store,
                getattr(store, "persistence", None),
                getattr(controller, "_context_repository", None),
                getattr(getattr(controller, "_context_repository", None), "db", None),
                getattr(getattr(store, "persistence", None), "db", None),
                getattr(getattr(controller, "app", None), "chachanotes_db", None),
                store.active_session_id,
                session_id,
                id(owner),
                owner,
                owner.persisted_conversation_id,
                owner.workspace_id,
                dependency,
                owner.context_policy_overrides,
                store.payload_revision(session_id),
                store.conversation_context_epoch(session_id),
                store.session_settings_revision(session_id),
                store.session_context_summary(session_id),
                _context_presentation_source_key(controller),
                self.config_projection._key() if self.config_projection else None,
            )
        except (AttributeError, KeyError, StopIteration):
            return None

    def _memo(self, controller: Any, session_id: str) -> tuple[tuple | None, Any]:
        """Return the memo's key and, apart from it, the display token.

        TASK-46217: every streamed chunk moves the display token, and a chunk
        cannot change policy (it changes memory only while a message inside a
        memory's covered prefix is regenerated). So the key is ``_key``
        without that token, and names the messages on the chat's path: a
        message that joins or leaves it with no payload change (a rolled-back
        append) is still a changed owner. What only the token then sees is a
        change inside a message already on the path: streamed text, usage and
        thinking mostly, and also a reset stream, a status or persisted id
        rewritten in place, and a tool marker.
        """
        owner = self._key(controller, session_id)
        if owner is None:
            return None, None
        path = getattr(controller.store, "active_path_message_ids", None)
        try:
            ids = tuple(path(session_id)) if callable(path) else None
        except KeyError:
            return None, None
        key, display = (*owner[1:], ids), owner[0]
        projection = self.config_projection
        if projection is None:
            return key, display
        if (
            not _same_readiness_key(projection.key, projection._key())
            or projection.value is None
            or getattr(projection.screen, "_console_chat_store", None)
            is not controller.store
            or projection.key[5] != session_id
        ):
            return None, None
        return (*key, projection.context_policy), display

    def _cache_key(self, controller: Any, session_id: str) -> tuple | None:
        return self._memo(controller, session_id)[0]

    def _left_to_the_run_poll(self, controller: Any, session_id: str) -> bool:
        """Leave a change only the display token saw to the run poll's ticks.

        While the poll ticks with live work it calls ``inputs`` for the
        viewed chat again and again, so such a change can wait for the memo's
        age limit: a later tick finds the memo due and re-reads it. Asking
        the poll, as its starters do, keeps the tick that waited from being
        its last (TASK-34789's rule); the tick after it still has live work
        or re-reads at once. With no poll, no live work, another chat or
        another controller, nothing promises another call and nothing waits.
        """
        screen = self.screen
        needed = getattr(screen, "_console_transcript_poll_needed", None)
        ask = getattr(screen, "_start_console_transcript_sync_timer", None)
        if (
            getattr(screen, "_console_transcript_sync_timer", None) is None
            or getattr(screen, "_console_chat_controller", None) is not controller
            or getattr(controller.store, "active_session_id", None) != session_id
            or not callable(needed)
            or not callable(ask)
            or not needed()
        ):
            return False
        ask()
        return True

    async def warm(
        self,
        controller: Any,
        session_id: str,
        *,
        retry_busy_if_current: Callable[[], bool] | None = None,
    ) -> bool:
        """Publish only a result whose captured owner survived the await."""
        async with self.lock:
            return await self._warm(
                controller, session_id, retry_busy_if_current=retry_busy_if_current
            )

    async def _warm(
        self,
        controller: Any,
        session_id: str,
        *,
        retry_busy_if_current: Callable[[], bool] | None = None,
    ) -> bool:
        projection = self.config_projection
        if projection is not None:
            ready = (
                await projection.warm(retry_busy_if_current=retry_busy_if_current)
                if retry_busy_if_current is not None
                and type(projection) is ConsoleReadinessConfigProjection
                else await projection.warm()
            )
            if not ready:
                return False
        key, display = self._memo(controller, session_id)
        if key is None:
            return False
        if (
            key == self.key
            and self.value is not None
            and display == self.display
            and time.monotonic() - self.at < self.max_age
        ):
            return True
        if key != self.key:
            self.key = self.value = None
        held = self.value
        read = getattr(controller, "context_control_presentation_inputs", None)
        if not callable(read):
            return False
        try:
            if projection is not None:
                value = await read(
                    session_id, _presentation_global_overrides=projection.context_policy
                )
            else:
                value = await read(session_id)
        except Exception:  # noqa: BLE001 - the existing live reader owns error policy.
            if display != self.display:
                # The store moved since ``held`` was read and the read that
                # would confirm it failed: no value, as before TASK-46217.
                self.key = self.value = None
            return False
        now, repainted_to = self._memo(controller, session_id)
        if now is None or key != now:
            return False
        if repainted_to != display:
            # TASK-48907: a streamed chunk or a sync's refresh repaints the chat
            # under most reads. The user's own open keeps the read, due again at
            # once; passive display readers take no new value from it and ask
            # again: the memo's token stays behind the store's.
            if retry_busy_if_current is not None and retry_busy_if_current():
                self.key, self.value, self.display = key, value, display
                self.at = float("-inf")
                self.unpublished = True
                return True
            if held is None or value != held:
                if held is not None:
                    # TASK-46217: it disagrees with the value held across the
                    # display change, so that value goes too.
                    self.key = self.value = None
                return False
            # TASK-46217: it agrees with the value held, which stays, due again
            # at the age limit. A read of a chat whose memory may apply folds the
            # text streamed since the last fold, which repaints under it;
            # refusing this one too would re-read on every poll tick while such
            # a reply streams.
            self.key, self.value, self.display = key, value, display
            self.at = time.monotonic()
            self.unpublished = True
            return True
        self.key, self.value, self.display = key, value, display
        self.at = time.monotonic()
        self.unpublished = True
        return True

    def inputs(self, controller: Any, session_id: str) -> tuple:
        """Read cheap UI state, scheduling finite work for cold/expired owners."""
        if self.config_projection is not None:
            self.config_projection.run(lambda: None)
        key, display = self._memo(controller, session_id)
        read = getattr(controller, "context_control_presentation_inputs", None)
        if not callable(read) and not self._closed(controller):
            return controller.context_control_inputs(session_id)
        current = key is not None and self.key == key and self.value is not None
        # TASK-46217: a change only the display token saw is never skipped.
        # It is read at once unless the run poll will ask again; then it
        # waits for the age limit.
        at_once = (
            current
            and display != self.display
            and not self._left_to_the_run_poll(controller, session_id)
        )
        due = not current or at_once or time.monotonic() - self.at >= self.max_age
        if (
            due
            and self.schedule is not None
            and key is not None
            and (
                self.pending_key != key
                # A read pending for an earlier token may have been taken
                # before this one moved.
                or (at_once and self.pending_display != display)
            )
        ):
            self.pending_key, self.pending_display = key, display
            self.schedule(
                self._refresh(controller, session_id, key),
                exclusive=False,
                group="console-context-presentation",
            )
        if current:
            # Expiry, or a moved display token, keeps the last rendered
            # presentation for this exact owner until its finite refresh
            # publishes. It is never send authority.
            return self.value
        owner = next(
            (item for item in controller.store.sessions() if item.id == session_id),
            None,
        )
        if owner is None:
            raise KeyError(session_id)
        return owner.context_policy_overrides, None, None

    async def _refresh(self, controller: Any, session_id: str, key: tuple) -> None:
        previous = entered = self.key, self.value
        try:
            async with self.lock:
                entered = self.key, self.value
                published = key == self._cache_key(
                    controller, session_id
                ) and await self._warm(controller, session_id)
        finally:
            if self.pending_key == key:
                self.pending_key = self.pending_display = None
        now = self.key, self.value
        # TASK-46217: a value this read withdrew is announced like one it
        # stored, so no screen goes on showing it. Only a value held when the
        # read began counts: a cold read that fails announces nothing, or it
        # would loop.
        withdrawn = (
            not published
            and entered[0] == key
            and entered[1] is not None
            and now[1] is None
            and not self._closed(controller)
        )
        # ``previous`` predates the lock, so a refresh that waited there also sees
        # the holder's fill as new. Settings fills never publish; a refresh's does.
        # ``entered`` is the memo as the lock handed it over: a value another
        # read withdrew meanwhile and this one restored is new to the screen.
        if previous == now and entered == now:
            return
        if published and self.unpublished:
            self.unpublished = False
        elif not withdrawn:
            return
        if self.publish:
            self.publish()  # TASK-33620.15.4: the next run tick, while one runs.
        elif self.refresh is not None:
            self.schedule(
                self.refresh, exclusive=False, group="console-context-publication"
            )


def console_transcript_context_inputs(
    screen: Any,
    controller: Any,
    session_id: str,
) -> tuple | None:
    """Share disposable memory display inputs without holding transcript paint."""
    from ...Chat.console_chat_controller import (
        _CONTEXT_DISPLAY_CALLBACKS,
    )

    reader = getattr(controller, "context_control_presentation_inputs", None)
    function, code, defaults, kwdefaults = _TRANSCRIPT_CONTEXT_READER
    if (
        type(controller) is ConsoleChatController
        and type(reader) is MethodType
        and reader.__self__ is controller
        and reader.__func__ is function
        and function.__code__ is code
        and function.__defaults__ is defaults
        and function.__kwdefaults__ is kwdefaults
    ):
        for (
            name,
            function,
            code,
            defaults,
            kwdefaults,
            static,
        ) in _CONTEXT_DISPLAY_CALLBACKS:
            bound = getattr(controller, name, None)
            original = (
                bound is function
                if static
                else (
                    type(bound) is MethodType
                    and bound.__self__ is controller
                    and bound.__func__ is function
                )
            )
            if (
                not original
                or function.__code__ is not code
                or function.__defaults__ is not defaults
                or function.__kwdefaults__ is not kwdefaults
            ):
                break
        else:
            return screen._context_spend._context_inputs(controller, session_id)
    return None  # The transcript retains its original post-gate custom read.


async def prepare_console_settings_context(
    screen: Any, controller: Any, store: Any, session_id: str, origin: Any,
    *, max_age: float, hold_settings: bool = False,
) -> tuple[Any, Callable[[], bool], tuple | None] | None:
    """Warm explicit settings presentation for the exact captured chat owner.

    A change to the same chat meanwhile (a saved default it takes, a reply's
    message) is read again rather than dropping the user's open (TASK-48907).
    A config save or a continuation checkpoint is not such a change, so the policy
    and inputs may predate one; the next open shows it.

    Args:
        screen: The Console screen that opens Chat settings.
        controller: The chat controller the open started with.
        store: The chat store the open started with.
        session_id: The chat whose settings open.
        origin: That chat's binding when the open started.
        max_age: Seconds a warmed context read stays usable.
        hold_settings: Refuse if the chat's own settings change from here on, for
            a handed-over draft that must not land on other settings.

    Returns:
        The effective thinking policy, a check that the chat is still as it was
        read, and the context inputs read (``None`` without a reader); or
        ``None`` when the open must not continue.
    """
    reader = (
        ConsoleContextReadSnapshot.for_screen(screen, max_age=max_age)
        if callable(getattr(controller, "context_control_presentation_inputs", None))
        else None
    )
    active = store.active_session_id
    held = key = policy = None
    reread_until = time.monotonic() + SETTINGS_REREAD_SECONDS

    def chat_key() -> tuple | None:
        """The chat without repaints or config, neither of which is a new owner."""
        if reader is None:
            return ()
        chat = reader._key(controller, session_id)
        # The path too: a rolled-back message leaves it with no payload change.
        return chat and (*chat[1:-1], *store.active_path_message_ids(session_id))

    def owned() -> bool:
        if (
            getattr(screen, "_closing", False)
            or getattr(controller, "_disposed", False)
            or getattr(_readiness_runtime(screen), "_disposed", False)
            or screen._ensure_console_chat_controller() is not controller
            or screen._ensure_console_chat_store() is not store
            or store.active_session_id != active
        ):
            return False
        try:
            return store.capture_console_settings_origin(session_id) == origin and (
                held is None or store.session_settings_revision(session_id) == held
            )
        except KeyError:
            return False

    def current() -> bool:
        return owned() and key is not None and chat_key() == key

    if not owned():
        return None
    if hold_settings:
        held = store.session_settings_revision(session_id)
    # A refused read (config busy, expired, or overtaken by a Console sync's
    # own read) must not drop the open either while the same chat owns it.
    for _ in range(SETTINGS_WARM_TRIES):
        if policy is None or not current():
            key = chat_key()
            if not current():
                return None
            if policy is None or time.monotonic() < reread_until:
                try:
                    policy = (
                        await controller.effective_thinking_history_policy_for_session(
                            session_id
                        )
                    )
                except KeyError:
                    if current():
                        raise
                if not current():
                    continue
        ready = (
            reader is None
            or await (
                reader.warm(controller, session_id, retry_busy_if_current=current)
                if type(reader) is ConsoleContextReadSnapshot
                else reader.warm(controller, session_id)
            )
        )
        if ready and current():
            return policy, current, getattr(reader, "value", None)
    return None


def fold_system_prompt(system_prompt: str | None, greeting: str) -> str:
    """Fold the seeded greeting exactly as the provider send path does.

    Args:
        system_prompt: Configured system text, if any.
        greeting: Seeded assistant greeting folded into system context.

    Returns:
        Combined system text.
    """
    return fold_greeting_into_system_prompt(system_prompt or "", greeting)


@dataclass(frozen=True, slots=True)
class ConsoleSpendHistoryProjection:
    """Message ownership split for the next request and realized Current."""

    request_ids: frozenset[str]
    current_ids: frozenset[str]


def _remote_active_user_id(
    messages: Sequence[ConsoleChatMessage],
    recovery: ConsoleDispatchRecoveryState | None,
) -> str | None:
    if recovery is None or recovery.kind not in _REMOTE_RECOVERY_KINDS:
        return None
    assistant = next(
        (
            message
            for message in messages
            if message.role is ConsoleMessageRole.ASSISTANT
            and message.persisted_message_id == recovery.assistant_message_id
        ),
        None,
    )
    if assistant is None or assistant.parent_message_id is None:
        return None
    return next(
        (
            message.id
            for message in messages
            if message.role is ConsoleMessageRole.USER
            and message.persisted_message_id == assistant.parent_message_id
        ),
        None,
    )


def build_console_spend_history_projection(
    messages: Sequence[ConsoleChatMessage],
    recovery: ConsoleDispatchRecoveryState | None,
    preparation: ConsoleTurnPreparation | None,
    run_status: ConsoleRunStatus,
    has_submit_task: bool,
) -> ConsoleSpendHistoryProjection:
    """Project provider-request and billed-history rows without reading media.

    Args:
        messages: Ordered transcript rows for the active session.
        recovery: Recovery ownership, whose checkpoint uses persisted IDs.
        preparation: Local preparation ownership using transient message IDs.
        run_status: Current provider-run lifecycle state.
        has_submit_task: Whether a submission is currently in progress.

    Returns:
        Transient IDs admitted to request context and settled spend history.
    """
    request_excluded_user_id: str | None = None
    current_excluded_user_id: str | None = None
    checkpoint = recovery.checkpoint if recovery is not None else None
    remote_user = _remote_active_user_id(messages, recovery)
    if checkpoint is not None:
        current_excluded_user_id = next(
            (
                message.id
                for message in messages
                if message.role is ConsoleMessageRole.USER
                and message.persisted_message_id == checkpoint.user_message_id
            ),
            checkpoint.user_message_id,
        )
        if recovery.kind not in _ACCEPTED_RECOVERY_KINDS:
            request_excluded_user_id = current_excluded_user_id
    elif remote_user is not None:
        current_excluded_user_id = remote_user
    elif preparation is not None and preparation.transient_user_message_id is not None:
        current_excluded_user_id = preparation.transient_user_message_id
        if preparation.state not in _ACCEPTED_PREPARATION_STATES:
            request_excluded_user_id = preparation.transient_user_message_id
    elif (
        run_status is ConsoleRunStatus.VALIDATING
        and has_submit_task
        and messages
        and messages[-1].role is ConsoleMessageRole.USER
    ):
        request_excluded_user_id = current_excluded_user_id = messages[-1].id

    request_ids: set[str] = set()
    current_ids: set[str] = set()
    seen_user = False
    for message in messages:
        if message.role not in {ConsoleMessageRole.USER, ConsoleMessageRole.ASSISTANT}:
            continue
        excluded_request = message.id == request_excluded_user_id
        excluded_current = message.id == current_excluded_user_id
        if message.status == "failed":
            if (
                not excluded_current
                and message.role is ConsoleMessageRole.ASSISTANT
                and seen_user
            ):
                current_ids.add(message.id)
            continue
        if _is_empty_transcript_row(message):
            continue
        if not seen_user and message.role is ConsoleMessageRole.ASSISTANT:
            continue
        if message.role is ConsoleMessageRole.USER:
            seen_user = True
        provider_eligible = not (
            message.role is ConsoleMessageRole.ASSISTANT
            and not assistant_state_allows_provider_history(
                state=message.assistant_generation_state,
                has_valid_continuation=(
                    isinstance(
                        message.provider_continuation, ProviderContinuationCheckpoint
                    )
                    and message.provider_continuation.state == "active"
                ),
                content=message.content,
            )
        )
        if (
            not excluded_current
            and message.role is ConsoleMessageRole.ASSISTANT
            and message.status == "stopped"
        ):
            current_ids.add(message.id)
        if not provider_eligible:
            continue
        if not excluded_request:
            request_ids.add(message.id)
        if not excluded_current:
            current_ids.add(message.id)
    return ConsoleSpendHistoryProjection(frozenset(request_ids), frozenset(current_ids))


def build_console_current_cost_messages(
    messages: Sequence[ConsoleChatMessage],
    current_ids: Collection[str],
) -> list[ConsoleChatMessage]:
    """Return settled cost rows without estimating input already in real usage.

    Args:
        messages: Ordered session transcript.
        current_ids: Transient IDs admitted to settled spend history.

    Returns:
        Settled rows, omitting user estimates covered by assistant usage.
    """
    rows = [
        message
        for message in messages
        if message.id in current_ids
        and getattr(message, "status", "complete") not in {"pending", "streaming"}
    ]
    accounted_users: set[str] = set()
    current_user: ConsoleChatMessage | None = None
    for message in rows:
        if message.role is ConsoleMessageRole.USER:
            current_user = message
        elif (
            message.role is ConsoleMessageRole.ASSISTANT
            and message.usage is not None
            and current_user is not None
        ):
            accounted_users.add(current_user.id)
    return [message for message in rows if message.id not in accounted_users]


def build_console_context_messages(
    messages: Sequence[ConsoleChatMessage],
    request_ids: Collection[str] | None,
    draft_text: str,
) -> list[dict[str, str]]:
    """Return lifecycle-filtered text rows plus the mounted draft.

    Args:
        messages: Ordered session transcript.
        request_ids: Admitted transient IDs, or None to include all rows.
        draft_text: Current composer text.

    Returns:
        Role/content dictionaries with a nonblank draft appended.
    """
    rows = [
        {
            "role": str(getattr(message.role, "value", message.role)),
            "content": message.content,
        }
        for message in messages
        if request_ids is None or message.id in request_ids
    ]
    if draft_text.strip():
        rows.append({"role": "user", "content": draft_text})
    return rows


def build_console_next_send_projection(
    has_historical_media: bool,
    has_pending_attachments: bool,
    request_tokens: int | None,
    input_per_mtok: float | None,
    draft_text: str,
) -> ConsoleNextSendSpendState:
    """Build the input-only forecast from text and admitted media metadata.

    Args:
        has_historical_media: Whether provider-admitted history carries media,
            after lifecycle filtering, capability checks, and image budgeting.
        has_pending_attachments: Whether the draft carries staged media.
        request_tokens: Estimated next-request text tokens, if available.
        input_per_mtok: Uncached input price per million tokens, if known.
        draft_text: Composer text before canonical validation.

    Returns:
        Additional input-charge estimate or an explicit unavailable state.
    """
    validated_draft, validation_error = validate_console_draft(
        draft_text, allow_empty=True
    )
    if validation_error is not None:
        return ConsoleNextSendSpendState(
            "unavailable",
            "On next send: unavailable\n"
            "This message cannot be sent until the draft is corrected.",
        )
    return build_console_next_send_spend_state(
        request_tokens=request_tokens,
        input_per_mtok=input_per_mtok,
        sendable_text=bool(validated_draft.strip()),
        has_media=has_pending_attachments or has_historical_media,
    )


def console_rate_limit_line(provider_key: str) -> str | None:
    """The remaining rate limit the provider's last response reported (TASK-28229).

    Args:
        provider_key: The session provider's config key.

    Returns:
        The tooltip line, or ``None`` when the provider sent no rate-limit
        headers in this process.
    """
    entry = latest_rate_limit_headers(provider_key)
    if entry is None:
        return None
    # Imported only once an entry exists, so it is never loaded before the
    # UI is ready (Tests/Performance/test_ui_ready_module_census.py).
    from ...Chat.provider_rate_limits import format_rate_limit_line

    captured_at, headers = entry
    return format_rate_limit_line(headers, captured_at)


def build_console_spend_cost_state(
    snapshot: ConsoleCostSnapshot,
    cache_state: ConsoleCacheState,
    break_reason: str | None,
    projected_delta_usd: float | None,
    ttl_remaining_s: float | None,
    pricing_as_of: str | None,
    pricing_available: bool,
    context_state: ConsoleContextControlState | None,
    has_historical_media: bool,
    has_pending_attachments: bool,
    input_per_mtok: float | None,
    draft_text: str,
    rate_limit_line: str | None = None,
) -> ConsoleCostState:
    """Compose Current and next-send display state from captured pure inputs.

    Args:
        snapshot: Settled current-spend totals and availability.
        cache_state: Observed prompt-cache status.
        break_reason: Safe description of a cache invalidation, if any.
        projected_delta_usd: Estimated extra charge from cache invalidation.
        ttl_remaining_s: Remaining cache lifetime in seconds, if known.
        pricing_as_of: Pricing catalog timestamp, if known.
        pricing_available: Whether the selected model has known pricing.
        context_state: Context usage presentation, if available.
        has_historical_media: Whether admitted request history includes media.
        has_pending_attachments: Whether the draft carries staged media.
        input_per_mtok: Uncached input price per million tokens, if known.
        draft_text: Current composer text before canonical validation.
        rate_limit_line: The provider's remaining rate limit, if reported.

    Returns:
        Current spend, optionally combined with context and next-send copy.
    """
    empty_priced = (
        snapshot.available
        and snapshot.row_count == 0
        and snapshot.fleet_tokens == 0
        and pricing_available
    )
    if empty_priced:
        snapshot = replace(snapshot, total_usd=0.0, pricing_known=True)
    current = build_cost_state(
        snapshot,
        cache_state=cache_state,
        break_reason=break_reason,
        projected_delta_usd=projected_delta_usd,
        ttl_remaining_s=ttl_remaining_s,
        pricing_as_of=pricing_as_of,
    )
    if empty_priced:
        current = replace(current, label="$0.00", compact_label="$0.00")
    if context_state is None:
        return current
    next_send = build_console_next_send_projection(
        has_historical_media,
        has_pending_attachments,
        context_state.request_tokens,
        input_per_mtok,
        draft_text,
    )
    return build_console_context_cost_state(
        context_state, current, next_send, rate_limit_line
    )


@dataclass(slots=True, kw_only=True)
class ConsoleDraftSpendRefresh:
    """Own the single coalesced timer used for idle draft spend refreshes."""

    schedule_timer: Callable[[float, Callable[[], None]], Any]
    sync_settings_summary: Callable[[], None]
    sync_cost_chip: Callable[[], None]
    delay_seconds: float = 0.2
    timer: Any | None = None

    def schedule(self) -> None:
        """Replace any pending timer with one coalesced refresh."""
        self.stop()
        self.timer = self.schedule_timer(self.delay_seconds, self.refresh)

    def route_edit(self, *, run_active: bool) -> None:
        """Schedule an idle edit or cancel refreshes during an active run.

        Args:
            run_active: Whether provider work currently owns the draft.
        """
        if run_active:
            self.stop()
        else:
            self.schedule()

    def stop(self) -> None:
        """Cancel the pending refresh timer, if one exists."""
        if self.timer is not None:
            self.timer.stop()
        self.timer = None

    def refresh(self) -> None:
        """Clear timer ownership and refresh context and spend displays."""
        self.timer = None
        self.sync_settings_summary()
        self.sync_cost_chip()
