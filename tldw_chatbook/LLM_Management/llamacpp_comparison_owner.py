"""Own the private runtime and children for one llama.cpp profile comparison."""

from __future__ import annotations

import asyncio
import hashlib
import os
import secrets
import signal
import socket
import subprocess
import threading
import time
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TypeVar

import httpx
import psutil

from tldw_chatbook.Backup_Recovery.bootstrap import RecoveryRequired
from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
    ServerLaunchClaim,
    attach_comparison_stop,
    claim_is_current,
    release_comparison_claim,
)
from tldw_chatbook.LLM_Management.llamacpp_profile_comparison import (
    COMPARISON_ALIAS,
    REVIEWED_BUILD,
    REVIEWED_RELEASE_TAG,
    REVIEWED_BUNDLE_FINGERPRINT,
    ComparisonError,
    ComparisonRequest,
    ComparisonSubmission,
    EffectiveSettings,
    read_effective_settings,
    validate_comparison,
)
from tldw_chatbook.LLM_Management.llamacpp_comparison_lock import (
    ComparisonLockError,
    ComparisonRunLock,
    comparison_host_supported,
)
from tldw_chatbook.LLM_Management.llamacpp_connection import MAX_RESPONSE_BYTES
from tldw_chatbook.LLM_Management.llamacpp_diagnostics import (
    DiagnosticPump,
    DiagnosticSink,
)
from tldw_chatbook.LLM_Management.llamacpp_observations import (
    owns_llamacpp_listener,
    serving_properties,
)
from tldw_chatbook.LLM_Management.llamacpp_profiles import (
    LlamaCppTuning,
    build_tuning_arguments,
)
from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
    RuntimeRegistryError,
    RuntimeRepository,
    RuntimeUse,
    managed_launch_environment,
)
from tldw_chatbook.Model_Artifacts.gguf_admission import (
    GGUFSourceIdentity,
    inspect_gguf_structure,
    model_part_paths,
    open_local_gguf,
)
from tldw_chatbook.Model_Artifacts.leases import ArtifactLeaseError
from tldw_chatbook.Model_Artifacts.local_server_pins import LocalServerArtifactPin
from tldw_chatbook.Model_Artifacts.service import (
    ArtifactError,
    LeasedLlamaCppArtifacts,
    ModelArtifactService,
)
from tldw_chatbook.Utils.input_validation import strict_json_loads
from tldw_chatbook.Utils.private_http_logs import private_http_logs
from tldw_chatbook.Utils.local_process_pins import ProcessPin, child_group_absent


_PROVIDER = "llamacpp"
_HOST = "127.0.0.1"
_MAX_MODEL_BYTES = 2 * 1024**3
_FILE_CHUNK = 1024**2
_POLL_SECONDS = 0.05
_SIGNAL_TIMEOUT = 2.0
_REVIEWED_PROPS_BUILD = "b13144-279ba5e94"
_FIXED_ARGS = (
    "--device",
    "none",
    "--fit",
    "off",
    "--no-mmproj",
    "--offline",
    "--no-context-shift",
    "--no-warmup",
    "--cache-ram",
    "0",
    "--no-webui",
    "--no-slots",
    "--verbosity",
    "4",
)
_T = TypeVar("_T")


async def _owned_thread(
    operation: Callable[..., _T],
    *args: object,
    on_cancel: Callable[[], None] | None = None,
) -> _T:
    """Wait for any off-loop ownership change even when the app cancels its task."""
    task = asyncio.create_task(asyncio.to_thread(operation, *args))
    interruption = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as error:
            interruption = error
            if on_cancel is not None:
                on_cancel()
        except Exception:
            break
    if interruption is not None:
        if not task.cancelled():
            task.exception()
        raise interruption
    return task.result()


class ComparisonOwner:
    """Attach one exact comparison to the app's already reserved launch claim."""

    def __init__(
        self,
        app: object,
        claim: ServerLaunchClaim,
        runtime_repository: RuntimeRepository,
        artifact_service_factory: Callable[[], ModelArtifactService],
        *,
        root: Path | None = None,
    ) -> None:
        self._app = app
        self._claim = claim
        self._runtime_repository = runtime_repository
        self._artifact_service_factory = artifact_service_factory
        self._root = root
        self._state_lock = threading.Lock()
        self._finished = threading.Event()
        self._started = False
        self._run: _ComparisonRun | None = None
        self._submission: ComparisonSubmission | None = None
        self._stop_callback = self._stop
        if not attach_comparison_stop(app, claim, self._stop_callback):
            raise ComparisonError("busy")

    def release_unstarted(self) -> bool:
        """Release an admission whose app worker could not be started."""
        with self._state_lock:
            return self._release_unstarted_locked()

    def _release_unstarted_locked(self) -> bool:
        if self._started:
            return False
        self._started = True
        settled = release_comparison_claim(self._app, self._claim, self._stop_callback)
        self._finished.set()
        return settled

    def _stop(self, wait: float) -> bool:
        with self._state_lock:
            submission = self._submission
            if submission is None:
                self._claim.cancel_event.set()
                if not self._started:
                    return self._release_unstarted_locked()
        if submission is not None:
            submission.cancel()
            self._claim.cancel_event.set()
        if not self._finished.wait(max(0.0, wait)):
            return False
        # The worker no longer mutates ownership. Only an exact retained run
        # can be retried here, and concurrent Stop requests serialize.
        with self._state_lock:
            return self._finish(retry_child=True)

    def _finish(self, *, retry_child: bool = False) -> bool:
        try:
            if self._run is not None:
                self._run.close(retry_child=retry_child)
                self._run = None
            release_comparison_claim(self._app, self._claim, self._stop_callback)
            return True
        except Exception:
            # Never drop the app reservation, pins, or profile lock when exact
            # retirement or resource release could not be completed.
            return False
        finally:
            self._finished.set()

    @asynccontextmanager
    async def open_run(
        self,
        request: ComparisonRequest,
        deadline: float,
        submission: ComparisonSubmission,
    ) -> AsyncIterator[_ComparisonRun]:
        """Keep the exact model and runtime leased through result publication."""
        with self._state_lock:
            if self._started:
                code = "cancelled" if self._claim.cancel_event.is_set() else "busy"
                raise ComparisonError(code)
            self._started = True
            self._submission = submission
        run = _ComparisonRun(self, request, deadline, submission)
        self._run = run
        try:
            await _owned_thread(run.admit, on_cancel=self._claim.cancel_event.set)
            yield run
        except asyncio.CancelledError:
            await _owned_thread(submission.cancel)
            raise
        finally:
            if not await _owned_thread(self._finish):
                raise ComparisonError("cleanup_pending")


class _ComparisonRun:
    def __init__(
        self,
        owner: ComparisonOwner,
        request: ComparisonRequest,
        deadline: float,
        submission: ComparisonSubmission,
    ) -> None:
        self.owner = owner
        self.request = request
        self.deadline = deadline
        self.submission = submission
        self.lock: ComparisonRunLock | None = None
        self.runtime: RuntimeUse | None = None
        self.artifacts: LeasedLlamaCppArtifacts | None = None
        self.service: ModelArtifactService | None = None
        self.child: _ComparisonChild | None = None
        self._model_stamp: GGUFSourceIdentity | None = None
        self.model_sha256 = ""
        self._ports: set[int] = set()

    @property
    def model_path(self) -> Path:
        assert self.artifacts is not None
        return self.artifacts.handle.model_paths[0]

    def _cancelled(self) -> bool:
        claim = self.owner._claim
        return claim.cancel_event.is_set() or self.submission.is_cancelled()

    def _check(self, deadline: float) -> None:
        if self._cancelled():
            raise ComparisonError("cancelled")
        if time.monotonic() >= min(deadline, self.deadline):
            raise ComparisonError("timeout")
        if not claim_is_current(self.owner._app, _PROVIDER, self.owner._claim):
            raise ComparisonError("input_changed")

    def admit(self) -> None:
        self._check(self.deadline)
        validate_comparison(self.request)
        if not comparison_host_supported():
            raise ComparisonError("unsupported")
        repository = self.owner._runtime_repository
        try:
            self.lock = ComparisonRunLock.acquire(exclusive=True, root=self.owner._root)
        except ComparisonLockError as error:
            raise ComparisonError(str(error)) from None
        try:
            if repository.has_retained_server(include_serving=True):
                raise ComparisonError("busy")
            self.service = self.owner._artifact_service_factory()
            if self.service.has_retained_local_server():
                raise ComparisonError("busy")
            self.runtime = repository.resolve_for_launch(
                self.request.runtime_ref, require_selected=True
            )
            if (
                self.runtime.installed_tag != REVIEWED_RELEASE_TAG
                or self.runtime.checked_build != REVIEWED_BUILD
                or self.runtime.ref.fingerprint != REVIEWED_BUNDLE_FINGERPRINT
            ):
                raise ComparisonError("unsupported")
            marker = self.runtime.marker
            if None in (
                marker.machine_id,
                marker.boot_id,
                marker.owner_birth,
                marker.pid_namespace,
            ):
                raise ComparisonError("unsupported")
            self._check(self.deadline)
            self.artifacts = self.service.acquire_llamacpp_artifacts(
                self.request.model_ref, None, cancelled=self._cancelled
            )
            handle = self.artifacts.handle
            payload = handle.single_model_file
            if (
                handle.closure != (self.request.model_ref,)
                or payload is None
                or len(handle.model_paths) != 1
                or not 0 < payload.size_bytes <= _MAX_MODEL_BYTES
                or handle.projector_path is not None
                or tuple(model_part_paths(self.model_path, max_parts=1))
                != (self.model_path,)
            ):
                raise ComparisonError("unsupported")
            self.model_sha256 = payload.sha256
            self._verify_inputs(self.deadline, hash_contents=True, first=True)
        except RecoveryRequired:
            raise ComparisonError("storage_unavailable") from None
        except (
            ArtifactError,
            ArtifactLeaseError,
            RuntimeRegistryError,
            OSError,
            ValueError,
        ):
            self._check(self.deadline)
            raise ComparisonError("input_changed") from None

    def _verify_inputs(
        self, deadline: float, *, hash_contents: bool, first: bool = False
    ) -> None:
        self._check(deadline)
        assert self.runtime is not None and self.artifacts is not None
        payload = self.artifacts.handle.single_model_file
        assert payload is not None
        try:
            with open_local_gguf(self.model_path) as opened:
                if (
                    opened.identity.size_bytes != payload.size_bytes
                    or self._model_stamp not in (None, opened.identity)
                ):
                    raise ComparisonError("input_changed")
                if first:
                    metadata = inspect_gguf_structure(
                        opened.handle, file_size=opened.identity.size_bytes
                    )
                    if (
                        metadata.architecture != "llama"
                        or metadata.vision_encoder is True
                        or metadata.audio_encoder is True
                    ):
                        raise ComparisonError("unsupported")
                if hash_contents:
                    opened.handle.seek(0)
                    digest = hashlib.sha256()
                    while block := opened.handle.read(_FILE_CHUNK):
                        self._check(deadline)
                        digest.update(block)
                    if digest.hexdigest() != self.model_sha256:
                        raise ComparisonError("input_changed")
                opened.recheck()
                self._model_stamp = opened.identity
            self.runtime.revalidate(hash_contents=hash_contents and not first)
        except (OSError, RuntimeRegistryError, ValueError):
            raise ComparisonError("input_changed") from None
        self._check(deadline)

    def _next_port(self) -> int:
        for _ in range(16):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as candidate:
                candidate.bind((_HOST, 0))
                port = candidate.getsockname()[1]
            if port not in self._ports:
                self._ports.add(port)
                return port
        raise ComparisonError("failed")

    @asynccontextmanager
    async def open_child(
        self, tuning: LlamaCppTuning, ready_deadline: float
    ) -> AsyncIterator[_ComparisonChild]:
        """Start, attest, and retire one fresh child before opening another."""
        self._check(ready_deadline)
        if self.child is not None:
            raise ComparisonError("cleanup_pending")
        if tuning not in (self.request.a.tuning, self.request.b.tuning):
            raise ComparisonError("input_changed")
        child = self.child = _ComparisonChild(self)
        drain = None
        try:
            await _owned_thread(
                child._spawn,
                tuning,
                ready_deadline,
                on_cancel=self.owner._claim.cancel_event.set,
            )
            drain = asyncio.create_task(child._drain())
            await child.ready(ready_deadline)
            yield child
        finally:
            try:
                if drain is not None:
                    drain.cancel()
                    await asyncio.gather(drain, return_exceptions=True)
            finally:
                await _owned_thread(self._close_child)

    def _close_child(self) -> None:
        child = self.child
        if child is not None:
            child.close()
            self.child = None

    async def verify_current(self) -> None:
        """Recheck the full bundle and model digest after the last child exits."""
        if self.child is not None:
            raise ComparisonError("cleanup_pending")
        await _owned_thread(
            self._verify_for_publication, on_cancel=self.owner._claim.cancel_event.set
        )

    def _verify_for_publication(self) -> None:
        self._verify_inputs(self.deadline, hash_contents=True)

    def close(self, *, retry_child: bool) -> None:
        if self.child is not None:
            if not retry_child:
                raise ComparisonError("cleanup_pending")
            self._close_child()
        if self.artifacts is not None:
            self.artifacts.close()
            self.artifacts = None
        if self.runtime is not None:
            self.runtime.close()
            self.runtime = None
        if self.lock is not None:
            self.lock.close()
            self.lock = None


class _ComparisonChild:
    def __init__(self, run: _ComparisonRun) -> None:
        self.run = run
        self.runtime: RuntimeUse | None = None
        self.artifact_pin: LocalServerArtifactPin | None = None
        self.process: subprocess.Popen[bytes] | None = None
        self.base_url = ""
        self.credential = ""
        self.effective: EffectiveSettings
        self._diagnostics = DiagnosticSink()
        self._pump: DiagnosticPump | None = None

    def _spawn(self, tuning: LlamaCppTuning, deadline: float) -> None:
        self.run._verify_inputs(deadline, hash_contents=False)
        try:
            assert self.run.service is not None and self.run.artifacts is not None
            assert self.run.runtime is not None
            runtime = self.run.runtime.repository.resolve_for_launch(
                self.run.request.runtime_ref
            )
            self.runtime = runtime
            runtime.prepare_spawn(
                [list(self.run.request.model_ref.to_dict().values())],
                purpose="comparison",
            )
            self.artifact_pin = self.run.service.pin_local_server_artifacts(
                self.run.artifacts, runtime.marker
            )
            self.run._verify_inputs(deadline, hash_contents=False)
            port = self.run._next_port()
            self.base_url = f"http://{_HOST}:{port}"
            self.credential = secrets.token_urlsafe(32)
            argv = [
                str(runtime.executable),
                "--model",
                str(self.run.model_path),
                "--alias",
                COMPARISON_ALIAS,
                "--host",
                _HOST,
                "--port",
                str(port),
                *_FIXED_ARGS,
                *build_tuning_arguments(tuning, ()),
                "--threads-batch",
                str(tuning.threads),
            ]
            self.run._check(deadline)
            self.process = subprocess.Popen(
                argv,
                cwd=runtime.working_directory,
                env=managed_launch_environment({"LLAMA_API_KEY": self.credential}),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
                umask=0o077,
                bufsize=0,
            )
            try:
                runtime.record_child(self.process.pid)
            finally:
                self.artifact_pin.record_child(runtime.marker)
            if runtime.marker.child_birth is None:
                raise ComparisonError("evidence_unavailable")
            self._pump = DiagnosticPump(self.process, self._diagnostics)
        except RecoveryRequired:
            raise ComparisonError("storage_unavailable") from None
        except (
            ArtifactError,
            ArtifactLeaseError,
            RuntimeRegistryError,
            OSError,
            ValueError,
        ):
            self.run._check(deadline)
            raise ComparisonError("failed") from None

    def _owns_listener(self) -> bool:
        assert self.process is not None and self.runtime is not None
        if self.process.poll() is not None:
            raise ComparisonError("failed")
        return owns_llamacpp_listener(
            self.runtime.marker, self.base_url, require_exact_host=True
        )

    def _verify_current(self) -> None:
        self.run._verify_inputs(self.run.deadline, hash_contents=False)
        if not self._owns_listener():
            raise ComparisonError("unverified_listener")

    async def verify_current(self) -> None:
        """Prove the exact loopback listener and leased stamps for a request."""
        await _owned_thread(
            self._verify_current, on_cancel=self.run.owner._claim.cancel_event.set
        )

    async def _drain(self) -> None:
        assert self._pump is not None
        while True:
            self._pump.drain_available()
            await asyncio.sleep(_POLL_SECONDS)

    async def _watch_startup_cancellation(self, deadline: float) -> None:
        # A blocking Event.wait would outlive each completed startup.
        while not self.run._cancelled():  # noqa: ASYNC110
            await asyncio.sleep(_POLL_SECONDS)
        self.run._check(deadline)

    async def ready(self, deadline: float) -> None:
        """Verify pinned model and startup facts before handing off to protocol."""
        headers = {
            "accept": "application/json",
            "accept-encoding": "identity",
            "authorization": f"Bearer {self.credential}",
        }
        try:
            with private_http_logs():
                async with asyncio.timeout(max(0.0, deadline - time.monotonic())):
                    async with httpx.AsyncClient(
                        trust_env=False,
                        follow_redirects=False,
                        timeout=httpx.Timeout(30.0, connect=2.0),
                    ) as client:
                        probe = asyncio.create_task(
                            self._await_properties(client, headers, deadline)
                        )
                        cancellation = asyncio.create_task(
                            self._watch_startup_cancellation(deadline)
                        )
                        try:
                            await asyncio.wait(
                                (probe, cancellation),
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            self.run._check(deadline)
                            probe.result()
                        finally:
                            probe.cancel()
                            cancellation.cancel()
                            await asyncio.gather(
                                probe, cancellation, return_exceptions=True
                            )
        except (TimeoutError, httpx.TimeoutException):
            raise ComparisonError("timeout") from None
        except (httpx.HTTPError, ValueError, RecursionError):
            self.run._check(deadline)
            raise ComparisonError("evidence_unavailable") from None

    async def _await_properties(
        self, client: httpx.AsyncClient, headers: Mapping[str, str], deadline: float
    ) -> None:
        while True:
            self.run._check(deadline)
            if await _owned_thread(self._owns_listener):
                await self.verify_current()
                health = await _get_json(
                    client, self.base_url + "/health", headers, wait_for_model=True
                )
                await self.verify_current()
                if health is not None:
                    if health.get("status") != "ok":
                        raise ComparisonError("evidence_unavailable")
                    break
            await asyncio.sleep(_POLL_SECONDS)
        await self.verify_current()
        props = await _get_json(client, self.base_url + "/props", headers)
        await self.verify_current()
        if props is None or (
            props.get("model_alias") != COMPARISON_ALIAS
            or props.get("model_path") != str(self.run.model_path)
            or props.get("build_info") != _REVIEWED_PROPS_BUILD
        ):
            raise ComparisonError("evidence_unavailable")
        properties = serving_properties(props)
        if properties is None:
            raise ComparisonError("evidence_unavailable")
        assert self._pump is not None
        self._pump.drain_available()
        self.effective = read_effective_settings(self._diagnostics, properties)
        self.run._check(deadline)

    def close(self) -> None:
        process = self.process
        if process is not None:
            try:
                assert self.runtime is not None
                if not _stop_exact_child(process, self.runtime.marker):
                    raise ComparisonError("cleanup_pending")
            except (OSError, subprocess.SubprocessError):
                raise ComparisonError("cleanup_pending") from None
            finally:
                self.credential = ""
                if self._pump is not None:
                    self._pump.close()
                    self._pump = None
                else:
                    for stream in (process.stdout, process.stderr):
                        if stream is not None:
                            stream.close()
            self.process = None
        try:
            if self.artifact_pin is not None:
                self.artifact_pin.close()
                self.artifact_pin = None
            if self.runtime is not None:
                self.runtime.close()
                self.runtime = None
        except (ArtifactError, ArtifactLeaseError, RuntimeRegistryError, OSError):
            raise ComparisonError("cleanup_pending") from None


def _stop_exact_child(process: subprocess.Popen[bytes], marker: ProcessPin) -> bool:
    # This owner is the sole reaper of the Popen session leader. While unreaped,
    # its PID cannot be recycled. After reaping, only observe the group.
    pid = process.pid
    if process.poll() is None:
        try:
            if (
                marker.child_pid not in (None, pid)
                or os.getpgid(pid) != pid
                or (
                    marker.child_birth is not None
                    and psutil.Process(pid).create_time() != marker.child_birth
                )
            ):
                return False
        except (ProcessLookupError, psutil.NoSuchProcess):
            return process.poll() is not None and child_group_absent(pid)
        except psutil.Error:
            return False
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(pid, sig)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=_SIGNAL_TIMEOUT)
                break
            except subprocess.TimeoutExpired:
                if process.poll() is not None:
                    break
    return process.returncode is not None and child_group_absent(pid)


async def _get_json(
    client: httpx.AsyncClient,
    url: str,
    headers: Mapping[str, str],
    *,
    wait_for_model: bool = False,
) -> dict[str, object] | None:
    body = bytearray()
    async with client.stream("GET", url, headers=headers) as response:
        if response.status_code == 503 and wait_for_model:
            return None
        if (
            response.status_code != 200
            or response.headers.get("content-encoding", "identity").lower()
            != "identity"
        ):
            raise ComparisonError("evidence_unavailable")
        async for chunk in response.aiter_raw():
            if len(body) + len(chunk) > MAX_RESPONSE_BYTES:
                raise ComparisonError("evidence_unavailable")
            body.extend(chunk)
    parsed = strict_json_loads(body.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ComparisonError("evidence_unavailable")
    return parsed
