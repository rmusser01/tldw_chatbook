"""Identity-safe lifecycle primitives for local LLM server subprocesses."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import subprocess
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from tldw_chatbook.LLM_Management.llamacpp_comparison_lock import ComparisonRunLock
    from tldw_chatbook.LLM_Management.llamacpp_fit import (
        FitCapability,
        FitLaunchDraft,
        RequestedLaunchSettings,
    )
    from tldw_chatbook.Event_Handlers.LLM_Management_Events.llamacpp_runtime_qualification import (
        RuntimeQualificationLaunch,
    )
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRef
    from tldw_chatbook.Utils.local_process_pins import ProcessPin

    from .llm_management_events import _LlamaCppResources
    from tldw_chatbook.LLM_Management.snapshot_models import (
        FileIdentity,
        LaunchDescriptor,
    )


SERVER_PROCESS_ATTRS = {
    "llamacpp": "llamacpp_server_process",
    "llamafile": "llamafile_server_process",
    "vllm": "vllm_server_process",
    "onnx": "onnx_server_process",
    "transformers": "transformers_server_process",
    "mlx": "mlx_server_process",
    "ollama": "ollama_server_process",
}

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SnapshotLaunchContext:
    """Private snapshot context separate from the claim's managed-model lease."""

    descriptor: LaunchDescriptor = field(repr=False)
    directory: Path | None = field(repr=False)


@dataclass(eq=False)
class ServerLaunchClaim:
    """An identity-bearing reservation for one provider launch generation.

    Attributes:
        provider: Local runtime provider reserved by this claim.
        authority: Path-free label for the selected model source.
        cancel_event: Signal set when the reserved launch is cancelled.
        purpose: Serving or an isolated comparison.
    """

    provider: str
    authority: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    _resource: Any | None = field(default=None, repr=False)
    _spawning: bool = field(default=False, repr=False)
    _retiring: bool = field(default=False, repr=False)
    _projector_identity: FileIdentity | None = field(default=None, repr=False)
    _projector_revalidate: Callable[[], None] | None = field(default=None, repr=False)
    _snapshot_context: SnapshotLaunchContext | None = field(default=None, repr=False)
    _diagnostics: Any | None = field(default=None, repr=False)
    _launch_preview: str | None = field(default=None, repr=False)
    _configured_context: int | None = field(default=None, repr=False)
    _requested_settings: RequestedLaunchSettings | None = field(
        default=None, repr=False
    )
    _fit_request: FitLaunchDraft | None = field(default=None, repr=False)
    _fit_capability: FitCapability | None = field(default=None, repr=False)
    _fit_launch_label: tuple[str, str] | None = field(default=None, repr=False)
    _fit_model_revalidate: Callable[[], None] | None = field(default=None, repr=False)
    _process_pin: ProcessPin | None = field(default=None, repr=False)
    _connection_url: str | None = field(default=None, repr=False)
    _connection_exposed: bool = field(default=False, repr=False)
    _runtime_ref: RuntimeRef | None = field(default=None, repr=False)
    _runtime_revalidate: Callable[[], None] | None = field(default=None, repr=False)
    _runtime_resources: _LlamaCppResources | None = field(default=None, repr=False)
    _qualification_launch: RuntimeQualificationLaunch | None = field(
        default=None, repr=False
    )
    _qualification_notice: str | None = field(default=None, repr=False)
    purpose: Literal["serving", "comparison"] = field(default="serving", kw_only=True)
    _serving_interlock: ComparisonRunLock | None = field(default=None, repr=False)
    _comparison_stop: Callable[[float], bool] | None = field(default=None, repr=False)


def _validate_provider(provider: str) -> str:
    try:
        return SERVER_PROCESS_ATTRS[provider]
    except KeyError as exc:
        raise ValueError(f"Unsupported local server provider: {provider}") from exc


def _lock(app: Any):
    return app._llm_server_lifecycle_lock


def process_is_running(process: Any) -> bool:
    """Return whether a process handle is known to still be live."""

    if process is None:
        return False
    try:
        return process.poll() is None
    except Exception:
        return True


def reserve_server_launch(
    app: Any,
    provider: str,
    authority: str | None = None,
    *,
    purpose: Literal["serving", "comparison"] = "serving",
) -> ServerLaunchClaim | None:
    """Atomically reserve a provider launch unless it is already active."""

    process_attr = _validate_provider(provider)
    if purpose != "serving" and (purpose != "comparison" or provider != "llamacpp"):
        raise ValueError("Unsupported local server claim purpose")
    with _lock(app):
        if app._llm_server_launch_claims.get(provider) is not None:
            return None
        process = getattr(app, process_attr, None)
        if process_is_running(process):
            return None
        if process is not None:
            setattr(app, process_attr, None)
        claim = ServerLaunchClaim(
            provider=provider, authority=authority, purpose=purpose
        )
        app._llm_server_launch_claims[provider] = claim
        return claim


def attach_serving_interlock(
    app: Any, claim: ServerLaunchClaim, interlock: ComparisonRunLock
) -> bool:
    """Transfer the profile lock before worker preparation or probing starts."""
    with _lock(app):
        if (
            claim.purpose != "serving"
            or app._llm_server_launch_claims.get("llamacpp") is not claim
            or claim.cancel_event.is_set()
            or claim._serving_interlock is not None
        ):
            return False
        claim._serving_interlock = interlock
        return True


def attach_comparison_stop(
    app: Any, claim: ServerLaunchClaim, stop: Callable[[float], bool]
) -> bool:
    """Protect a private comparison claim until its owner settles it."""
    with _lock(app):
        if (
            claim.purpose != "comparison"
            or app._llm_server_launch_claims.get("llamacpp") is not claim
            or claim._comparison_stop is not None
            or claim.cancel_event.is_set()
        ):
            return False
        claim._comparison_stop = stop
        return True


def release_comparison_claim(
    app: Any, claim: ServerLaunchClaim, stop: Callable[[float], bool]
) -> bool:
    """Settle the claim only from its bound exact comparison owner."""
    with _lock(app):
        if (
            claim.purpose != "comparison"
            or app._llm_server_launch_claims.get("llamacpp") is not claim
            or claim._comparison_stop is not stop
        ):
            return False
        claim._comparison_stop = None
        return release_server_claim(app, "llamacpp", claim)


def attach_server_claim_resource(
    app: Any,
    provider: str,
    claim: ServerLaunchClaim,
    resource: Any,
    *,
    process_resources: _LlamaCppResources | None = None,
) -> bool:
    """Transfer one closable resource to the exact current uncancelled claim.

    ``resource`` must expose a callable ``close``. When this returns ``False``,
    ownership remains with the caller.

    Args:
        app: Application that owns server lifecycle state.
        provider: Local runtime provider reserved by ``claim``.
        claim: Exact launch claim that should take ownership.
        resource: Closable resource to retain for the launch lifetime.
        process_resources: Optional process group hooks for the same owner.

    Returns:
        ``True`` when ownership transfers to the claim; otherwise ``False``.

    Raises:
        ValueError: If ``provider`` is not a supported local runtime.
    """

    _validate_provider(provider)
    if not callable(getattr(resource, "close", None)):
        return False
    with _lock(app):
        if (
            claim.purpose != "serving"
            or claim.provider != provider
            or app._llm_server_launch_claims.get(provider) is not claim
            or claim.cancel_event.is_set()
            or claim._resource is not None
        ):
            return False
        claim._resource = resource
        if process_resources is not None:
            claim._runtime_resources = process_resources
        return True


def _begin_server_process_spawn(
    app: Any,
    provider: str,
    claim: ServerLaunchClaim,
) -> bool:
    """Protect the exact current claim while its process is not yet published."""

    _validate_provider(provider)
    with _lock(app):
        if (
            claim.purpose != "serving"
            or claim.provider != provider
            or app._llm_server_launch_claims.get(provider) is not claim
            or claim.cancel_event.is_set()
            or claim._spawning
            or claim._retiring
        ):
            return False
        claim._spawning = True
        return True


def _finish_server_process_spawn(
    app: Any,
    provider: str,
    claim: ServerLaunchClaim,
) -> bool:
    """Clear spawn protection only for the exact current claim."""

    _validate_provider(provider)
    with _lock(app):
        if (
            claim.provider != provider
            or app._llm_server_launch_claims.get(provider) is not claim
            or not claim._spawning
        ):
            return False
        claim._spawning = False
        return True


def current_server_claim(app: Any, provider: str) -> ServerLaunchClaim | None:
    """Return the current launch claim for a provider."""

    _validate_provider(provider)
    with _lock(app):
        return app._llm_server_launch_claims.get(provider)


def claim_is_current(app: Any, provider: str, claim: ServerLaunchClaim) -> bool:
    """Return whether ``claim`` is still the provider's current generation."""

    _validate_provider(provider)
    return claim.provider == provider and current_server_claim(app, provider) is claim


def snapshot_claim_is_live(app: Any, claim: ServerLaunchClaim) -> bool:
    """Require the exact uncancelled claim and its published live child."""
    with _lock(app):
        if (
            claim.provider != "llamacpp"
            or claim.purpose != "serving"
            or app._llm_server_launch_claims.get("llamacpp") is not claim
            or claim.cancel_event.is_set()
        ):
            return False
        process = getattr(app, "llamacpp_server_process", None)
        if process is None:
            return False
        try:
            return process.poll() is None
        except Exception:  # noqa: BLE001 - uncertain liveness cannot authorize management
            return False


@contextmanager
def qualification_claim(app: Any, claim: ServerLaunchClaim) -> Iterator[bool]:
    """Hold exact lifecycle authority across an atomic qualification replace."""
    with _lock(app):
        yield snapshot_claim_is_live(app, claim)


def _notify_snapshot_published(app: Any, claim: ServerLaunchClaim) -> None:
    """Run on the app loop after publication, with the captured launch context."""
    owner = getattr(app, "llamacpp_snapshot_service", None)
    context = claim._snapshot_context
    if owner is not None and context is not None and snapshot_claim_is_live(app, claim):
        owner.attach(context.descriptor)
        owner.start_readiness()


def _notify_snapshot_stopped(app: Any, claim: ServerLaunchClaim) -> None:
    """Schedule exact-generation settlement on the application loop."""
    owner = getattr(app, "llamacpp_snapshot_service", None)
    if owner is not None and claim._snapshot_context is not None:
        owner._spawn(owner.server_stopped(claim, confirmed=True))


def publish_server_process(
    app: Any,
    provider: str,
    claim: ServerLaunchClaim,
    process: Any,
) -> bool:
    """Publish a process only for the current provider generation."""

    process_attr = _validate_provider(provider)
    with _lock(app):
        if (
            claim.purpose != "serving"
            or claim.provider != provider
            or app._llm_server_launch_claims.get(provider) is not claim
            or claim.cancel_event.is_set()
        ):
            return False
        existing = getattr(app, process_attr, None)
        if (
            existing is not None
            and existing is not process
            and process_is_running(existing)
        ):
            return False
        setattr(app, process_attr, process)
        claim._spawning = False
    _notify_snapshot_published(app, claim)
    return True


def retain_cancelled_server_process(
    app: Any,
    provider: str,
    claim: ServerLaunchClaim,
    process: Any,
) -> bool:
    """Retain a stubborn cancelled process only for its current generation."""

    process_attr = _validate_provider(provider)
    with _lock(app):
        if (
            claim.purpose != "serving"
            or claim.provider != provider
            or app._llm_server_launch_claims.get(provider) is not claim
        ):
            return False
        existing = getattr(app, process_attr, None)
        if (
            existing is not None
            and existing is not process
            and process_is_running(existing)
        ):
            return False
        setattr(app, process_attr, process)
        claim._spawning = False
        return True


def _server_group_gone(claim: ServerLaunchClaim) -> bool:
    if claim._runtime_resources is not None:
        return claim._runtime_resources.group_gone()
    if claim._serving_interlock is not None and claim._process_pin is not None:
        from tldw_chatbook.Utils.local_process_pins import child_group_absent

        pid = claim._process_pin.child_pid
        return pid is None or child_group_absent(pid)
    return True


def _detach_server_claim_resource_locked(
    app: Any,
    provider: str,
    claim: ServerLaunchClaim,
    *,
    process: Any = None,
    require_process_identity: bool = False,
) -> tuple[bool, Any | None]:
    """Settle one exact claim and return its resource while the lock is held."""

    process_attr = SERVER_PROCESS_ATTRS[provider]
    current_process = getattr(app, process_attr, None)
    if (
        claim.provider != provider
        or app._llm_server_launch_claims.get(provider) is not claim
        or claim._spawning
        or claim._retiring
        or claim._comparison_stop is not None
        or not _server_group_gone(claim)
        or (
            require_process_identity
            and (current_process is not process or process_is_running(process))
        )
        or (not require_process_identity and process_is_running(current_process))
    ):
        return False, None
    resource = claim._resource
    if claim._serving_interlock is not None or (
        claim._runtime_resources is not None and resource is not None
    ):
        claim._retiring = True
    else:
        _forget_server_claim_locked(app, provider, claim, process_attr)
    return True, resource


def _forget_server_claim_locked(
    app: Any, provider: str, claim: ServerLaunchClaim, process_attr: str
) -> None:
    setattr(app, process_attr, None)
    del app._llm_server_launch_claims[provider]
    claim._resource = None
    claim._serving_interlock = None
    claim._runtime_revalidate = None
    claim._runtime_resources = None
    claim._projector_revalidate = None
    claim._projector_identity = None


def _close_server_claim_resource(
    app: Any, provider: str, claim: ServerLaunchClaim, resource: Any | None
) -> bool:
    """Close outside the lifecycle lock and retain retryable process owners."""
    interlock = claim._serving_interlock
    if resource is None and interlock is None:
        return True
    closed = False
    try:
        if resource is not None:
            resource.close()
        if interlock is not None:
            interlock.close()
        closed = True
    except Exception:
        logger.error(
            "%s server claim resource close failed (category=resource_close_failed)",
            provider,
        )
    settled = True
    with _lock(app):
        if claim._retiring and app._llm_server_launch_claims.get(provider) is claim:
            claim._retiring = False
            settled = closed
            if closed:
                _forget_server_claim_locked(
                    app, provider, claim, SERVER_PROCESS_ATTRS[provider]
                )
    return settled


def release_server_claim(
    app: Any,
    provider: str,
    claim: ServerLaunchClaim,
) -> bool:
    """Release a current claim with no spawn in flight or published live process."""

    _validate_provider(provider)
    with _lock(app):
        settled, resource = _detach_server_claim_resource_locked(
            app,
            provider,
            claim,
        )
    return settled and _close_server_claim_resource(app, provider, claim, resource)


def clear_server_process(
    app: Any,
    provider: str,
    claim: ServerLaunchClaim,
    process: Any,
) -> bool:
    """Clear only the current claim's exact process after confirmed exit."""

    _validate_provider(provider)
    with _lock(app):
        settled, resource = _detach_server_claim_resource_locked(
            app,
            provider,
            claim,
            process=process,
            require_process_identity=True,
        )
    return settled and _close_server_claim_resource(app, provider, claim, resource)


def clear_unclaimed_process(app: Any, provider: str, process: Any) -> bool:
    """Clear an exact exited legacy handle only when no generation owns it."""

    process_attr = _validate_provider(provider)
    with _lock(app):
        if (
            app._llm_server_launch_claims.get(provider) is not None
            or getattr(app, process_attr, None) is not process
            or process_is_running(process)
        ):
            return False
        setattr(app, process_attr, None)
        return True


def server_is_active(app: Any, provider: str) -> bool:
    """Return whether a launch is reserved or a process is live."""

    process_attr = _validate_provider(provider)
    with _lock(app):
        return app._llm_server_launch_claims.get(
            provider
        ) is not None or process_is_running(getattr(app, process_attr, None))


def server_process(app: Any, provider: str) -> Any:
    """Return the app-owned process handle for a provider."""

    process_attr = _validate_provider(provider)
    with _lock(app):
        return getattr(app, process_attr, None)


def server_lifecycle_snapshot(
    app: Any,
    provider: str,
) -> tuple[ServerLaunchClaim | None, Any]:
    """Return one provider's claim and process from the same lock epoch."""

    process_attr = _validate_provider(provider)
    with _lock(app):
        return (
            app._llm_server_launch_claims.get(provider),
            getattr(app, process_attr, None),
        )


def current_llm_destination(app: Any) -> Any | None:
    """Return the currently mounted Models destination, if it is active."""

    try:
        for screen in reversed(app.screen_stack):
            window = getattr(screen, "llm_window", None)
            if window is not None and window.is_mounted:
                return window
        return None
    except Exception:
        return None


def sync_current_llm_destination(
    app: Any,
    provider: str,
    status: str | None = None,
) -> None:
    """Refresh only the current mounted Models destination."""

    window = current_llm_destination(app)
    if window is not None:
        window._handle_server_process_state_change(provider, status)


async def stop_server_process(
    app: Any,
    provider: str,
    label: str,
    *,
    expected_claim: ServerLaunchClaim | None = None,
) -> bool:
    """Cancel or stop one provider without blocking Textual's event loop."""
    from tldw_chatbook.Utils.input_validation import escape_markup

    with _lock(app):
        claim, process = server_lifecycle_snapshot(app, provider)
        if expected_claim is not None and claim is not expected_claim:
            return False
        comparison_stop = None
        if claim is not None:
            if claim.purpose == "comparison":
                comparison_stop = claim._comparison_stop
            if comparison_stop is None:
                claim.cancel_event.set()
    if claim is not None and claim.purpose == "comparison":
        stopped = (
            await asyncio.to_thread(comparison_stop, 0.0)
            if comparison_stop is not None
            else release_server_claim(app, provider, claim)
        )
        sync_current_llm_destination(app, provider)
        return stopped
    if process is None:
        if (
            claim is not None
            and claim._runtime_resources is not None
            and await asyncio.to_thread(release_server_claim, app, provider, claim)
        ):
            _notify_snapshot_stopped(app, claim)
            sync_current_llm_destination(app, provider)
            app.notify(f"{escape_markup(label)} stopped.", severity="information")
            return True
        sync_current_llm_destination(app, provider)
        if claim is not None:
            app.notify(
                f"{escape_markup(label)} startup cancellation requested.",
                severity="information",
            )
        else:
            app.notify(f"{escape_markup(label)} is not running.", severity="warning")
        return False
    if process_is_running(process):
        stopped = await asyncio.to_thread(terminate_process_bounded, process)
    else:
        stopped = True
    owns_resources = claim is not None and (
        claim._runtime_resources is not None or claim._serving_interlock is not None
    )
    if stopped and claim is not None:
        stopped = _server_group_gone(claim)
    if stopped and claim is not None:
        if owns_resources:
            settled = await asyncio.to_thread(
                clear_server_process, app, provider, claim, process
            )
            if not settled:
                with _lock(app):
                    # The monitor may already be closing this exact dead claim.
                    # Report stopped if it settled and pending if it is closing.
                    owner = app._llm_server_launch_claims.get(provider)
                    closing = owner is claim and claim._retiring
                stopped = owner is not claim
                if closing:
                    app.notify(
                        f"{escape_markup(label)} stopped. Releasing managed resources.",
                        severity="information",
                    )
                    sync_current_llm_destination(app, provider)
                    return True
        else:
            clear_server_process(app, provider, claim, process)
        if stopped:
            _notify_snapshot_stopped(app, claim)
            app.notify(f"{escape_markup(label)} stopped.", severity="information")
        else:
            app.notify(
                f"{escape_markup(label)} resources could not be released. Retry Stop.",
                severity="error",
            )
    elif stopped:
        clear_unclaimed_process(app, provider, process)
        app.notify(f"{escape_markup(label)} stopped.", severity="information")
    elif not stopped:
        message = (
            f"{escape_markup(label)} process group is still in use. Managed files remain protected."
            if owns_resources and not process_is_running(process)
            else f"{escape_markup(label)} did not stop; retry Stop."
        )
        app.notify(message, severity="error")
    sync_current_llm_destination(app, provider)
    return stopped


def _signal_server_process_group(process: Any, *, hard: bool) -> None:
    """Signal the whole group a local server was spawned into.

    TASK-32806.5: these servers fork workers. Signalling only the direct
    child left the worker running and holding the port while the app
    cleared the handle and reported "stopped" -- measured with a parent
    that forks one grandchild: ``terminate_process_bounded`` returned True
    and the grandchild was still alive a second later.

    ``run_server_subprocess`` starts them with ``start_new_session`` so the
    child is a session leader and its pid IS the group id. A process that
    did not get that treatment (an injected double, or Windows) resolves to
    OUR group, and signalling that would take the app down with it -- hence
    the guard, which is the same one ``skill_script_runner._kill_group``
    uses.
    """
    if os.name != "posix":
        return
    # Resolved HERE, not at the call site: Windows has no SIGKILL, and an
    # argument is evaluated before the call, so naming it in the caller
    # raised AttributeError on Windows before this guard could run.
    sig = signal.SIGKILL if hard else signal.SIGTERM
    pid = getattr(process, "pid", None)
    if not isinstance(pid, int) or pid <= 0:
        return
    try:
        pgid = os.getpgid(pid)
    except (ProcessLookupError, PermissionError, OSError):
        return
    if pgid <= 0 or pgid == os.getpgrp():
        return
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def terminate_process_bounded(process: Any, timeout: float = 5.0) -> bool:
    """Terminate, then kill and reap if needed; never wait without a bound.

    The group is signalled alongside the direct child so a forked worker
    cannot outlive the server it belongs to (TASK-32806.5).
    """

    if not process_is_running(process):
        return True
    try:
        _signal_server_process_group(process, hard=False)
        process.terminate()
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            pass
    except Exception:
        pass
    if process_is_running(process):
        try:
            _signal_server_process_group(process, hard=True)
            process.kill()
            process.wait(timeout=timeout)
        except Exception:
            pass
    else:
        # The leader is gone; its workers must not outlive it.
        _signal_server_process_group(process, hard=True)
    return not process_is_running(process)


def stop_all_server_processes(app: Any, timeout: float = 5.0) -> list[str]:
    """Stop every local LLM server this app still holds a handle for.

    TASK-32806.5: nothing in unmount stopped these, so quitting the app
    orphaned every running server -- each one still holding its port, so
    the next launch failed to bind. Called from ``TldwCli.on_unmount``
    inside the exit watchdog's deadline, and deliberately forgiving: a
    handle that is already dead, or an app double without the attribute,
    is skipped rather than raising during teardown.

    Args:
        app: The application holding the per-provider process attributes.
        timeout: Per-server bound handed to ``terminate_process_bounded``.

    Returns:
        The providers whose server was running and is now stopped.
    """
    stopped: list[str] = []
    for provider, attribute in SERVER_PROCESS_ATTRS.items():
        process = getattr(app, attribute, None)
        try:
            claims = app._llm_server_launch_claims
        except AttributeError:
            claims = {}
        claim = claims.get(provider)
        try:
            if claim is not None and claim.purpose == "comparison":
                stop = claim._comparison_stop
                if stop is not None:
                    if stop(timeout):
                        stopped.append(provider)
                else:
                    claim.cancel_event.set()
                continue
            if process is None:
                continue
            owns_resources = claim is not None and (
                claim._runtime_resources is not None
                or claim._serving_interlock is not None
            )
            running = process_is_running(process)
            if not running and not owns_resources:
                continue
            dead = not running or terminate_process_bounded(process, timeout=timeout)
            if dead and (claim is None or _server_group_gone(claim)):
                if not owns_resources or clear_server_process(
                    app, provider, claim, process
                ):
                    stopped.append(provider)
            if not owns_resources:
                setattr(app, attribute, None)
        except Exception:
            logger.warning(
                "Stopping %s during shutdown failed; continuing teardown.",
                provider,
            )
    return stopped


def run_server_subprocess(
    app: Any,
    provider: str,
    command: list[str],
    claim: ServerLaunchClaim,
    subprocess_module: Any,
    *,
    cwd: Any = None,
    nonzero_status: str | None = None,
    env: Mapping[str, str] | None = None,
    private_umask: int | None = None,
    diagnostics: Any | None = None,
) -> str:
    """Run one claimed server while discarding potentially sensitive output."""

    def notify_state_change(status: str | None = None) -> None:
        try:
            app.call_from_thread(
                sync_current_llm_destination,
                app,
                provider,
                status,
            )
        except Exception:
            pass

    def settle_lifecycle(
        callback: Any,
        *args: Any,
        status: str | None = None,
    ) -> bool:
        """Settle the exact generation and refresh only its mounted destination."""

        if (
            resources is not None or claim._serving_interlock is not None
        ) and callback in (
            clear_server_process,
            release_server_claim,
        ):
            settled = bool(callback(*args))
            if settled:
                notify_state_change(status)
            return settled

        def settle_on_main_thread() -> bool:
            settled = bool(callback(*args))
            if settled:
                sync_current_llm_destination(app, provider, status)
            return settled

        try:
            return bool(app.call_from_thread(settle_on_main_thread))
        except Exception:
            try:
                return bool(callback(*args))
            except Exception:
                return False

    process = None
    spawn_started = False
    retained = False
    published = False
    final_status = None
    diagnostic_pump = None
    resources = None
    try:
        spawn_started = _begin_server_process_spawn(app, provider, claim)
        if not spawn_started:
            return f"{provider} launch cancelled"
        kwargs = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "text": True,
            # TASK-32806.5: makes the child a session leader, so stopping
            # the server can signal its whole group and a forked worker
            # cannot survive holding the port. Nine other subprocess sites
            # in this repo already do this.
            "start_new_session": os.name == "posix",
        }
        if diagnostics is not None:
            kwargs.update(
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=False, bufsize=0
            )
        if cwd is not None:
            kwargs["cwd"] = cwd
        if env is not None:
            kwargs["env"] = dict(env)
        if private_umask is not None and os.name == "posix":
            kwargs["umask"] = private_umask
        resources = claim._runtime_resources
        if resources is not None:
            resources.prepare_spawn()
        if claim._projector_revalidate is not None:
            claim._projector_revalidate()
        if claim._fit_model_revalidate is not None:
            claim._fit_model_revalidate()
        transient_pin = None
        if provider == "llamacpp" and resources is None:
            from tldw_chatbook.Utils.local_process_pins import ProcessPin

            transient_pin = ProcessPin.begin()
        if claim.cancel_event.is_set():
            return f"{provider} launch cancelled"
        process = subprocess_module.Popen(command, **kwargs)
        if resources is not None:
            resources.record_child(process.pid)
            if provider == "llamacpp":
                claim._process_pin = getattr(resources, "process_pin", None)
        elif transient_pin is not None and type(getattr(process, "pid", None)) is int:
            claim._process_pin = transient_pin.with_child(process.pid)
        if diagnostics is not None:
            from tldw_chatbook.LLM_Management.llamacpp_diagnostics import DiagnosticPump

            diagnostic_pump = DiagnosticPump(process, diagnostics)
        published = bool(
            app.call_from_thread(
                publish_server_process,
                app,
                provider,
                claim,
                process,
            )
        )
        notify_state_change()
        if not published or claim.cancel_event.is_set():
            if not terminate_process_bounded(process):
                retained = bool(
                    app.call_from_thread(
                        retain_cancelled_server_process,
                        app,
                        provider,
                        claim,
                        process,
                    )
                )
                notify_state_change()
            return f"{provider} launch cancelled"
        return_code = (
            diagnostic_pump.wait() if diagnostic_pump is not None else process.wait()
        )
        if return_code and not claim.cancel_event.is_set():
            final_status = nonzero_status or (
                f"{provider} server exited (code={return_code})"
            )
        return f"{provider} server exited (code={return_code})"
    except Exception as exc:
        exception_category = type(exc).__name__
        result = f"{provider} server failed (category={exception_category})"
        if not claim.cancel_event.is_set():
            from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
                RuntimeRegistryError,
            )

            final_status = str(exc) if isinstance(exc, RuntimeRegistryError) else result
        return result
    finally:
        if diagnostic_pump is not None:
            diagnostic_pump.close()
        if process is not None and not published:
            claim.cancel_event.set()
            if process_is_running(process):
                terminate_process_bounded(process)
            if process_is_running(process) or not _server_group_gone(claim):
                retained = settle_lifecycle(
                    retain_cancelled_server_process,
                    app,
                    provider,
                    claim,
                    process,
                )
        if retained and not process_is_running(process) and _server_group_gone(claim):
            retained = False
        if not retained:
            if spawn_started and (process is None or not process_is_running(process)):
                _finish_server_process_spawn(app, provider, claim)
            if process is None or not published:
                settled = settle_lifecycle(
                    release_server_claim,
                    app,
                    provider,
                    claim,
                    status=final_status,
                )
            else:
                settled = settle_lifecycle(
                    clear_server_process,
                    app,
                    provider,
                    claim,
                    process,
                    status=final_status,
                )
                if (
                    not settled
                    and (resources is not None or claim._serving_interlock is not None)
                    and not process_is_running(process)
                ):
                    notify_state_change(
                        "The server exited. Retry Stop to settle its managed resources."
                    )
            if spawn_started and settled:
                try:
                    app.call_from_thread(_notify_snapshot_stopped, app, claim)
                except Exception:  # noqa: BLE001,S110 - the closed app loop cannot accept safe cleanup
                    # No worker-thread service/UI mutation after the app loop closes.
                    pass
