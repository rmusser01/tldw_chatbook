"""MCP execution admission from actual local settings, never imported grants."""

import asyncio
import sys
import threading
import weakref
from collections.abc import Mapping
from contextlib import ExitStack, asynccontextmanager, contextmanager
from contextvars import Context, ContextVar, copy_context
from functools import partial, wraps
from pathlib import Path

from tldw_chatbook.Backup_Recovery import bootstrap, profile_paths
from tldw_chatbook.Backup_Recovery.admission_runtime import RecoveryAdmissionGuard, execution_identity


class MCPActivationRequired(PermissionError):
    """Local recovery review is required before this MCP effect."""

    def __init__(self):
        super().__init__("mcp_activation_required")


def _sources(service):
    """Observe installed paths without loading credentials or writing settings."""
    selector = bootstrap.effective_config_path()
    config = sys.modules.get("tldw_chatbook.config")
    cached = getattr(config, "_CONFIG_CACHE", None)
    if getattr(config, "_CONFIG_CACHE_SOURCE", None) != selector:
        cached = None
    data = profile_paths.user_data_dir(cached or {})
    local = getattr(service, "local_service", service)
    store = getattr(local, "store", None)
    if store is None:
        store = getattr(service, "_definition_store", None)
    local_path = getattr(store, "_recovery_original_path", getattr(store, "path", data / "local_mcp_store.json"))
    permission = getattr(service, "_permission_store", None)
    paths = [
        ("config", selector),
        ("mcp.local", local_path),
        (
            "mcp.permissions",
            getattr(
                permission, "_recovery_original_path", getattr(permission, "path", Path(local_path).with_name("mcp_permissions.json"))
            ),
        ),
    ]
    for name, owner in (
        ("target_store", "mcp.targets"),
        ("context_store", "mcp.context"),
    ):
        store = getattr(service, name, None)
        path = getattr(store, "_recovery_original_path", getattr(store, "path", None))
        if path is not None:
            paths.append((owner, path))
    return tuple((owner, profile_paths.lexical_path(path)) for owner, path in paths)


def _admit_config_witness(stack, owner, path, lease):
    """Witness generation state for plain config bytes instead of scoping."""
    if owner != "config":
        return False
    from tldw_chatbook.Backup_Recovery.generation_witnesses import _witnesses

    _witnesses(path, lease)
    return True


def _final_review(observed, leases):
    """Enforce MCP's finite current-generation review after source admission."""
    from .recovery_activation import allowed

    return allowed(observed, retained=leases)


_guard = RecoveryAdmissionGuard(
    "mcp",
    error=MCPActivationRequired,
    sources=_sources,
    admit_source=_admit_config_witness,
    finalize=_final_review,
)


def execution(service, *, sources=()):
    """Hold real leases in this task/thread/PID through the accepted effect.

    Sources are observations, not permissions. Worker threads reacquire them;
    copied contexts cannot borrow another execution's accepted leases.
    """
    return _guard.execution(service, sources=sources)


# Keep sequential tool calls warm. Overlapping calls retain exclusive workers;
# limiting idle threads never makes a parent wait for its own isolated child.
_MAX_IDLE_TOOL_WORKERS = 4
_tool_worker = ContextVar("mcp_tool_admission_worker", default=None)


def _shutdown_idle_workers(idle: list) -> None:
    while idle:
        executor = idle.pop()
        if executor is not None:
            executor.shutdown(wait=False)


class _ToolWorker:
    """Own the native execution contexts for one asyncio tool-call task."""

    def __init__(self):
        from concurrent.futures import ThreadPoolExecutor

        self.owner = execution_identity()
        self.bindings = (_guard.context,)
        self.context = copy_context()
        # A surrounding *synchronous* guard may supply observations. The
        # worker obtains all its own leases, and never borrows that state.
        self.context.run(_guard.context.set, None)
        loop = asyncio.get_running_loop()
        cache = getattr(loop, "_tldw_mcp_admission_workers", None)
        if cache is None or cache[0] != self.owner[0]:
            if cache is not None:
                _shutdown_idle_workers(cache[1])
            idle: list = []
            cache = (self.owner[0], idle)
            loop._tldw_mcp_admission_workers = cache
            weakref.finalize(loop, _shutdown_idle_workers, idle)
        self.idle = cache[1]
        self.executor = (
            self.idle.pop()
            if self.idle
            else ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="mcp-tool-admission"
            )
        )

    def close(self):
        executor = self.executor
        self.executor = None
        self.context = None
        if len(self.idle) < _MAX_IDLE_TOOL_WORKERS:
            self.idle.append(executor)
        else:
            executor.shutdown(wait=False)

    async def submit(self, function, *args):
        from tldw_chatbook.Agents.hooks_v2.ownership import join_hook_worker

        if self.executor is None or self.owner != execution_identity():
            raise MCPActivationRequired()
        submitted = threading.Event()
        accepted = False

        def invoke():
            # ThreadPoolExecutor can enqueue and then raise on thread startup.
            # Such an abandoned job must never enter a lease on a later call.
            submitted.wait()
            if accepted:
                try:
                    return function(*args)
                except StopIteration as error:
                    raise RuntimeError("MCP tool callback raised StopIteration") from error

        try:
            # Do not leak the issuing task's ambient context into a new thread.
            pending = Context().run(
                asyncio.get_running_loop().run_in_executor, self.executor, invoke
            )
            accepted = True
        finally:
            submitted.set()
        return await join_hook_worker(pending)


@contextmanager
def tool_worker_isolation():
    """Deliberately start independent admission for a physically owned child."""
    token = _tool_worker.set(None)
    try:
        with _guard.worker_isolation():
            yield
    finally:
        _tool_worker.reset(token)


def tool_worker_active() -> bool:
    """Whether this task is executing within its own tool admission."""
    worker = _tool_worker.get()
    return (
        worker is not None
        and worker.executor is not None
        and worker.owner == execution_identity()
    )


def retain_admission():
    """Another owner of this execution's native hold, for work that outlives it.

    TASK-43105: the scope ends when its call returns; an MCP request whose
    deadline passed is still running on its server. None when nothing native
    is held.
    """
    from tldw_chatbook.Backup_Recovery.storage_admission import retain_storage

    state = (
        _tool_worker.get().context.get(_guard.context)
        if tool_worker_active()
        else _guard.context.get()
    )
    for lease in state.leases.values() if state is not None else ():
        retained = retain_storage(lease)
        if retained is not None:
            return retained
    return None


def tool_worker_sources(guard: RecoveryAdmissionGuard) -> tuple | None:
    """Read the issuing task's source observations from its live native guard."""
    worker = _tool_worker.get()
    if not tool_worker_active() or guard.context not in worker.bindings:
        return None
    state = worker.context.get(guard.context)
    if state is None:
        raise guard.error()
    state.check(guard.error)
    return state.sources


async def tool_io(function, /, *args, **kwargs):
    """Run and join a synchronous tool operation with its issuing context."""
    worker = _tool_worker.get()
    operation = partial(function, *args, **kwargs)
    if worker is None:
        from .console_snapshot import _owned_worker

        return await _owned_worker(operation)
    caller = copy_context()

    def invoke():
        # Dispatch/hook context can change between awaits. Install only the
        # native guard state from this worker, in the latest caller context.
        for variable in worker.bindings:
            caller.run(variable.set, worker.context.get(variable))
        return caller.run(operation)

    return await worker.submit(invoke)


@asynccontextmanager
async def tool_io_scope(factory, *, bindings=()):
    """Retain a physical native context until the issuing coroutine returns.

    The optional ContextVars belong to the native guard and stay on its
    owning thread, including during transient tool I/O callbacks.
    """
    worker = _tool_worker.get()
    token = None
    if worker is None:
        worker = _ToolWorker()
        token = _tool_worker.set(worker)
    elif worker.executor is None or worker.owner != execution_identity():
        raise MCPActivationRequired()
    stack = ExitStack()
    previous = worker.bindings
    worker.bindings = tuple(dict.fromkeys((*previous, *bindings)))

    def enter():
        stack.enter_context(factory())

    try:
        # Even if cancellation arrives during entry, the submitted operation
        # physically returns before this finally block unwinds the same stack.
        await worker.submit(worker.context.run, enter)
        yield
    finally:
        try:
            await worker.submit(worker.context.run, stack.close)
        finally:
            worker.bindings = previous
            if token is not None:
                _tool_worker.reset(token)
                worker.close()


def _tool_execution(service):
    parent = _guard.context.get()
    sources = ()
    if parent is not None:
        if parent.identity != execution_identity():
            raise MCPActivationRequired()
        parent.check(MCPActivationRequired)
        sources = parent.sources
    return tool_io_scope(lambda: execution(service, sources=sources))


def tool_guarded(function):
    """Gate a tool effect without doing physical admission on its transport loop."""
    @wraps(function)
    async def call(self, *args, **kwargs):
        async with _tool_execution(self):
            return await function(self, *args, **kwargs)

    call._mcp_activation_guarded = True
    return call


def guarded(function):
    """Gate actual effects, retaining a tool call's native admission owner."""

    @wraps(function)
    async def call(self, *args, **kwargs):
        if _tool_worker.get() is not None:
            async with _tool_execution(self):
                return await function(self, *args, **kwargs)
        with execution(self):
            return await function(self, *args, **kwargs)

    call._mcp_activation_guarded = True
    return call


def server_branch_guard(function):
    """Gate only the server branch of a local/server control-plane method."""

    @wraps(function)
    async def call(self, *args, **kwargs):
        if getattr(self, "selected_source", None) == "server":
            with execution(self):
                return await function(self, *args, **kwargs)
        return await function(self, *args, **kwargs)

    call._mcp_activation_guarded = True
    return call


async def in_worker(service, function, *args):
    """Worker admission survives cancellation of its asyncio waiter."""
    worker = _tool_worker.get()
    if worker is not None:
        sources = await worker.submit(
            worker.context.run, _guard.captured_sources, service
        )
    else:
        sources = _guard.captured_sources(service)

    def run():
        with tool_worker_isolation():
            with execution(service, sources=sources):
                return function(*args)

    # The tool body owns a fresh, independent scope until physical return.
    # Its established API permits the UI waiter to time out or cancel first.
    # Tool bodies read and write ChaChaNotes and Media; the worker retires
    # the handles it opened (TASK-34100.16.1.5).
    from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

    return await asyncio.to_thread(run_finite_local_worker, run)


# These protocol calls only inspect saved local descriptors/status. Resource and
# prompt dispatch can execute code; they must enter admission even for local data.
_INSPECTION = frozenset(
    {"initialize", "status/get", "tools/list", "resources/list", "prompts/list"}
)


def request_guard(function):
    @wraps(function)
    async def call(self, method, *args, **kwargs):
        if str(method or "").strip() in _INSPECTION:
            return await function(self, method, *args, **kwargs)
        with execution(self):
            return await function(self, method, *args, **kwargs)

    return call


def _inspection_batch(requests):
    return isinstance(requests, (list, tuple)) and all(
        isinstance(request, Mapping)
        and str(request.get("method") or "").strip() in _INSPECTION
        for request in requests
    )


def batch_guard(function):
    @wraps(function)
    async def call(self, requests, *args, **kwargs):
        if _inspection_batch(requests):
            return await function(self, requests, *args, **kwargs)
        with execution(self):
            return await function(self, requests, *args, **kwargs)

    return call


def action_guard(function):
    @wraps(function)
    async def call(self, action_name, payload=None):
        if action_name == "tool.execute":
            async with _tool_execution(self):
                return await function(self, action_name, payload)
        if getattr(self, "selected_source", None) == "server":
            with execution(self):
                return await function(self, action_name, payload)
        inspection = isinstance(payload, Mapping) and (
            action_name == "runtime.request"
            and str(payload.get("method") or "").strip() in _INSPECTION
            or action_name == "runtime.batch"
            and _inspection_batch(payload.get("requests"))
        )
        if not inspection and action_name in {
            "profile.connect",
            "profile.test",
            "profile.refresh",
            "tool.execute",
            "resource.read",
            "prompt.get",
            "runtime.request",
            "runtime.batch",
        }:
            with execution(self):
                return await function(self, action_name, payload)
        return await function(self, action_name, payload)

    call._mcp_activation_guarded = True
    return call


def client_guard(function):
    """Keep the public client bool/error-result refusal convention."""
    return _client_result_guard(function, guarded)


def tool_client_guard(function):
    """Preserve the client refusal result when a direct tool needs native admission."""
    return _client_result_guard(function, tool_guarded)


def _client_result_guard(function, decorator):
    checked = decorator(function)

    @wraps(function)
    async def call(self, *args, **kwargs):
        try:
            return await checked(self, *args, **kwargs)
        except MCPActivationRequired:
            return (
                False
                if function.__name__ in {"connect_to_server", "connect_profile"}
                else {"error": "mcp_activation_required"}
            )

    return call
