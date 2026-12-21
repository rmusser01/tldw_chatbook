"""Bounded argv-only commands with retained launch and terminal custody."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from tldw_chatbook.Utils.path_validation import validate_existing_absolute_directory
from tldw_chatbook.Utils.process_tree import (
    _WindowsJobApi,
    windows_job_object_available,
)

from .budgets import HookTicket
from .models import HookEvent, HookHandler, HookResult
from .ownership import HookProcessOwner, join_hook_worker
from .validation import decode_result

STDOUT_BYTES = 16 * 1024
STDERR_BYTES = 4 * 1024
REAP_SECONDS = 5.0


class _Capture(asyncio.SubprocessProtocol):
    def __init__(self, on_transport=None) -> None:
        self.on_transport = on_transport
        self.transport = None
        self.done = asyncio.get_running_loop().create_future()
        self.exited = asyncio.get_running_loop().create_future()
        self.stdout = bytearray()
        self.stderr = bytearray()
        self.stdout_overflow = False
        self.stderr_truncated = False

    def connection_made(self, transport) -> None:
        # Save even before subprocess_exec returns: cancellation during spawn
        # cannot erase a handle already delivered by the event loop.
        self.transport = transport
        if self.on_transport:
            self.on_transport()

    def pipe_data_received(self, fd: int, data: bytes) -> None:
        if fd not in (1, 2):
            return
        output, cap = (
            (self.stdout, STDOUT_BYTES) if fd == 1 else (self.stderr, STDERR_BYTES)
        )
        overflow = len(output) + len(data) > cap
        output.extend(data[: max(0, cap - len(output))])
        if fd == 1:
            self.stdout_overflow |= overflow
        else:
            self.stderr_truncated |= overflow

    def process_exited(self) -> None:
        if not self.exited.done():
            self.exited.set_result(None)

    def connection_lost(self, exc) -> None:
        if not self.done.done():
            self.done.set_result(None)


@dataclass(frozen=True, repr=False)
class CommandLaunchValues:
    """Ephemeral launch arguments; never retained in job/result metadata."""

    argv: tuple[str, ...]
    cwd: str | None
    environment: dict[str, str]


@dataclass
class CommandResult:
    result: HookResult | None = None
    failure: str | None = None
    cleanup_pending: bool = False
    duration: float = 0.0
    stderr_bytes: int = 0
    stderr_truncated: bool = False


@dataclass
class CommandJob:
    id: str
    ticket: HookTicket
    cancel: asyncio.Event = field(default_factory=asyncio.Event)
    capture: _Capture | None = None
    token: str | None = None
    owner: HookProcessOwner | None = None
    task: asyncio.Task | None = None
    cleanup_deadline: float | None = None
    native_target: object | None = None
    native_terminal: bool = False
    native_cancelled: bool = False
    win_job_api: Any = None
    win_job_handle: int = 0

    def stop(self) -> None:
        if not self.cancel.is_set():
            self.cleanup_deadline = time.monotonic() + REAP_SECONDS
            self.cancel.set()
        self.signal_child()

    def signal_child(self) -> None:
        if self.cancel.is_set() and self.capture and self.capture.transport:
            if os.name == "nt":
                if self.win_job_api is not None and self.win_job_handle:
                    try:
                        self.win_job_api.terminate_job(self.win_job_handle)
                    except OSError:
                        pass
            else:
                try:
                    os.killpg(self.capture.transport.get_pid(), signal.SIGKILL)
                except OSError:
                    pass


class CommandExecutor:
    """Own tasks/handles until positive terminal evidence and owner settlement.

    Owner callbacks run on workers, never under scheduler/admission locks. Their
    exceptions are reduced to fixed codes: exception messages can contain secrets.
    """

    def __init__(
        self, process_owner: HookProcessOwner, *, launch_guard: Callable | None = None
    ) -> None:
        self.owner = process_owner
        self._launch_guard = launch_guard
        self.records: dict[str, CommandJob] = {}

    def start(
        self,
        handler: HookHandler,
        event: HookEvent,
        ticket: HookTicket,
        payload: bytes,
        authority_check: Callable,
        environment: Callable,
        deadline: float,
        process_owner_factory: Callable | None = None,
        command_launch: Callable | None = None,
    ) -> CommandJob:
        from ..legacy_hook_ownership import current_target

        target = current_target()
        job = CommandJob(uuid4().hex, ticket, native_target=target)
        if target is not None:
            target.process_attempted()
            target.retain_callback()
        job.owner = (
            process_owner_factory(job.stop) if process_owner_factory else None
        ) or self.owner
        self.records[job.id] = job
        job.task = asyncio.create_task(
            self._run(
                job,
                handler,
                event,
                payload,
                authority_check,
                environment,
                deadline,
                command_launch,
            )
        )
        if target is not None:

            def returned(done):
                target.process_terminal(job.native_terminal)
                target.callback_returned()

            job.task.add_done_callback(returned)
        return job

    async def wait(self, job: CommandJob, deadline: float) -> CommandResult:
        try:
            done, _ = await asyncio.wait(
                {job.task}, timeout=max(0, deadline - time.monotonic())
            )
            if done:
                return job.task.result()
            job.stop()
            done, _ = await asyncio.wait(
                {job.task}, timeout=max(0, job.cleanup_deadline - time.monotonic())
            )
            if done:
                value = job.task.result()
                value.result = None
                value.failure = value.failure or "timeout"
                return value
            return CommandResult(failure="timeout", cleanup_pending=True)
        except asyncio.CancelledError:
            job.stop()
            raise

    async def _thread_call(self, job: CommandJob, callback, *args):
        if job.native_target is None:
            return await asyncio.to_thread(callback, *args)
        task = asyncio.create_task(asyncio.to_thread(callback, *args))
        try:
            return await join_hook_worker(task, job.stop)
        except asyncio.CancelledError:
            # The original worker has returned. Preserve its token/transport
            # result so cancellation can settle the actual resource it created.
            job.native_cancelled = True
            return task.result()

    async def _run(
        self,
        job,
        handler,
        event,
        payload,
        authority_check,
        environment,
        deadline,
        command_launch,
    ):
        started = time.monotonic()
        outcome = CommandResult()
        launched = False
        terminal = False
        capture = job.capture = _Capture(job.signal_child)
        try:
            # TASK-48307 (ADR-427): allow Windows command hooks when Win32 Job
            # Object containment is available; fail closed otherwise.
            if sys.platform == "win32" and not windows_job_object_available():
                terminal = True
                outcome.failure = "unsupported_platform"
                return outcome
            job.token = await self._thread_call(job, job.owner.reserve_launch, event)
            baseline = dict(os.environ)
            launch_values = (
                await self._thread_call(job, command_launch, handler, event, baseline)
                if command_launch
                else None
            )
            if launch_values is None:
                launch_values = CommandLaunchValues(
                    handler.argv,
                    handler.cwd,
                    await self._thread_call(job, environment, handler, event),
                )
            if not isinstance(launch_values, CommandLaunchValues):
                raise TypeError("invalid command launch values")
            if handler.vendor_protocol:
                from tldw_chatbook.Plugins.adapters.vendor_hooks import (
                    encode_vendor_payload,
                )

                payload = encode_vendor_payload(handler, event)
            cwd = launch_values.cwd
            if cwd is not None:
                current_cwd = str(
                    await self._thread_call(
                        job, validate_existing_absolute_directory, cwd
                    )
                )
                if current_cwd != cwd:
                    raise ValueError("hook cwd changed")
            if job.cancel.is_set() or time.monotonic() >= deadline:
                outcome.failure = "cancelled"
                terminal = True  # reserve succeeded, no launch attempted
                return outcome
            if not await self._thread_call(
                job, authority_check, handler, event, "launch"
            ):
                outcome.failure = "authority_refused"
                terminal = True
                return outcome
            # Recheck cancellation immediately before the launch transaction.
            if job.cancel.is_set() or time.monotonic() >= deadline:
                outcome.failure = "cancelled"
                terminal = True
                return outcome
            try:
                loop = asyncio.get_running_loop()

                async def launch():
                    return await loop.subprocess_exec(
                        lambda: capture,
                        *launch_values.argv,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        cwd=cwd,
                        env=launch_values.environment,
                        start_new_session=os.name != "nt",
                    )

                if self._launch_guard is None:
                    transport, _ = await launch()
                else:
                    # Same consent transaction as legacy Popen. The worker owns
                    # its thread-affine locks; the retained job owns any late
                    # transport publication through cancellation/teardown.
                    def guarded_launch():
                        with self._launch_guard(handler, event):
                            if job.cancel.is_set() or time.monotonic() >= deadline:
                                raise ValueError("launch cancelled")
                            return asyncio.run_coroutine_threadsafe(
                                launch(), loop
                            ).result()

                    transport, _ = await self._thread_call(job, guarded_launch)
                launched = True
                if os.name == "nt":
                    job_api = _WindowsJobApi()
                    job_handle = job_api.create_kill_on_close_job()
                    try:
                        job_api.assign_process(job_handle, transport.get_pid())
                        job.win_job_api = job_api
                        job.win_job_handle = job_handle
                    except OSError:
                        try:
                            job_api.close_handle(job_handle)
                        except OSError:
                            pass
                        # Fast-exiting hooks may exit before AssignProcessToJobObject runs;
                        # only fail launch if the process is still alive without containment.
                        if transport.get_returncode() is None:
                            raise
            except (OSError, ValueError):
                # subprocess_exec has positively reported no child; a transport
                # already delivered still needs the terminal path below.
                terminal = capture.transport is None
                outcome.failure = "launch_failed"
                return outcome
            await self._thread_call(
                job,
                job.owner.publish_process,
                job.token,
                {
                    "pid": transport.get_pid(),
                    "process_group": transport.get_pid() if os.name != "nt" else None,
                    "platform": os.name,
                },
            )
            if not job.cancel.is_set():
                stdin = transport.get_pipe_transport(0)
                stdin.write(payload)
                stdin.close()
            cancelled = asyncio.create_task(job.cancel.wait())
            try:
                done, _ = await asyncio.wait(
                    {capture.done, cancelled},
                    timeout=max(0, deadline - time.monotonic()),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if cancelled in done or capture.done not in done or job.cancel.is_set():
                    outcome.failure = "cancelled" if job.cancel.is_set() else "timeout"
                    job.stop()
                elif transport.get_returncode() != 0 and not (
                    handler.vendor_protocol
                    and transport.get_returncode() == 2
                    and "deny" in handler.effects
                ):
                    outcome.failure = "nonzero_exit"
                elif capture.stdout_overflow:
                    outcome.failure = "stdout_overflow"
                elif not await self._thread_call(
                    job, authority_check, handler, event, "accept"
                ):
                    outcome.failure = "authority_refused"
                elif time.monotonic() >= deadline or job.cancel.is_set():
                    outcome.failure = "timeout"
                else:
                    try:
                        if handler.vendor_protocol:
                            from tldw_chatbook.Plugins.adapters.vendor_hooks import (
                                decode_vendor_result,
                            )

                            outcome.result = decode_vendor_result(
                                bytes(capture.stdout),
                                handler,
                                transport.get_returncode(),
                            )
                        else:
                            outcome.result = decode_result(
                                bytes(capture.stdout), handler
                            )
                    except ValueError:
                        outcome.failure = "invalid_output"
            finally:
                cancelled.cancel()
                await asyncio.gather(cancelled, return_exceptions=True)
        except asyncio.CancelledError:
            # Loop teardown is not launch-failure evidence. Never release an
            # uncertain token/ticket even if no transport has arrived yet.
            job.stop()
            outcome.failure = "owner_loop_cancelled"
            raise
        except Exception:  # noqa: BLE001 - callbacks may contain secret exception text
            outcome.failure = "owner_or_launch_refused"
            terminal = not launched and capture.transport is None
        finally:
            outcome.duration = time.monotonic() - started
            if capture.transport is not None:
                job.stop()
                terminal = await self._terminate(job)
            if job.token is not None:
                try:
                    await self._thread_call(
                        job, job.owner.settle_process, job.token, terminal
                    )
                except Exception:  # noqa: BLE001
                    # Any owner failure preserves unresolved custody.
                    terminal = False
                    outcome.failure = outcome.failure or "settlement_failed"
            if job.native_cancelled:
                outcome.result = None
                outcome.failure = outcome.failure or "cancelled"
            outcome.stderr_bytes = len(capture.stderr)
            outcome.stderr_truncated = capture.stderr_truncated
            outcome.cleanup_pending = not terminal
            job.native_terminal = terminal
            if terminal:
                job.ticket.release()
                self.records.pop(job.id, None)
            else:
                outcome.result = None
                outcome.failure = outcome.failure or "cleanup_pending"
        return outcome

    async def _terminate(self, job: CommandJob) -> bool:
        capture = job.capture
        if capture is None or capture.transport is None:
            return False
        transport = capture.transport
        pid = transport.get_pid()
        if os.name == "nt":
            if job.win_job_api is not None and job.win_job_handle:
                try:
                    await asyncio.to_thread(
                        job.win_job_api.terminate_job, job.win_job_handle
                    )
                except OSError:
                    pass
            else:
                from tldw_chatbook.Utils.windows_system_programs import (
                    taskkill_process_tree,
                )

                try:
                    await asyncio.to_thread(taskkill_process_tree, pid, timeout=1)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        else:
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
                # Darwin can transiently return EPERM for an already-signalled
                # process group before reap. Attempted kill is not proof either
                # way; retain custody and inspect actual terminal evidence.
                pass
        for fd in (0, 1, 2):
            pipe = transport.get_pipe_transport(fd)
            if pipe is not None:
                pipe.close()
        while time.monotonic() < job.cleanup_deadline:
            if os.name == "nt":
                if capture.exited.done() and transport.get_returncode() is not None:
                    if job.win_job_api is not None and job.win_job_handle:
                        try:
                            empty = await asyncio.to_thread(
                                job.win_job_api.wait_for_job_empty,
                                job.win_job_handle,
                                0.05,
                            )
                        except OSError:
                            empty = False
                        if empty:
                            try:
                                job.win_job_api.close_handle(job.win_job_handle)
                            except OSError:
                                pass
                            job.win_job_handle = 0
                            transport.close()
                            return True
                    else:
                        transport.close()
                        return True
            elif (
                capture.exited.done()
                and transport.get_returncode() is not None
            ):
                try:
                    os.killpg(pid, 0)
                except ProcessLookupError:
                    transport.close()
                    return True
                except OSError:
                    pass
            await asyncio.sleep(0.01)
        # Retain win_job_handle across reap_pending() retries so later calls can
        # prove job emptiness without leaking the job or stranding job.ticket.
        return False

    async def reap_pending(self) -> None:
        """Retry retained terminal evidence without granting a new wait window."""
        for job in tuple(self.records.values()):
            if (
                job.task is not None
                and job.task.done()
                and job.capture.transport is not None
            ):
                # A new caller can observe terminal evidence now; do not wait or
                # extend the original cleanup allowance.
                capture = job.capture
                if capture.exited.done() and os.name == "nt":
                    if (
                        job.win_job_api is not None
                        and job.win_job_handle
                        and await asyncio.to_thread(
                            job.win_job_api.wait_for_job_empty,
                            job.win_job_handle,
                            0.01,
                        )
                    ):
                        try:
                            job.win_job_api.close_handle(job.win_job_handle)
                        except OSError:
                            pass
                        job.win_job_handle = 0
                        capture.transport.close()
                        job.native_terminal = True
                        job.ticket.release()
                        self.records.pop(job.id, None)
                        continue
                if capture.exited.done() and os.name != "nt":
                    try:
                        os.killpg(capture.transport.get_pid(), 0)
                    except ProcessLookupError:
                        if job.native_target is not None:
                            job.native_target.retain_callback()
                        try:
                            await self._thread_call(
                                job, job.owner.settle_process, job.token, True
                            )
                        except Exception:  # noqa: BLE001, S112
                            # Retained metadata is the diagnostic.
                            continue
                        finally:
                            if job.native_target is not None:
                                job.native_target.callback_returned()
                        capture.transport.close()
                        job.ticket.release()
                        self.records.pop(job.id, None)
                        if job.native_target is not None:
                            job.native_target.process_terminal(True)
                            job.native_target.event.reconcile()
