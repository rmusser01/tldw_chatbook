"""Census: executor offloads of the app's ChaChaNotes and Media stores retire.

TASK-34100.16.1.5. A bare ``asyncio.to_thread`` (or ``run_in_executor``, or a
Textual thread worker, which Textual 8 runs on the same default executor:
``textual/worker.py`` ``loop.run_in_executor(None, runner, work)``) that reads
or writes the app's live ChaChaNotes or Media store leaves that pool thread's
cached connection open. A backup's local pause cannot revoke a foreign-thread
lease, so after the user reaches such a surface every idle Create backup ends
in ``admission_timeout`` until the app quits. The fix per site is
``participants.run_finite_local_worker``, which retires only the caches the
call itself opened. Owner ruling 2026-11-28: per site plus this census.

The census reads the code, not a hand-kept list of call sites. It parses every
module under ``tldw_chatbook/`` with the running interpreter and never skips
one: a module this interpreter cannot parse fails the census (the 2026-11-28
re-triage under-counted by 19 because Python 3.9 silently skipped 14 modules).

An offload site is ``asyncio.to_thread(f, ...)``, ``<loop>.run_in_executor(
<executor>, f, ...)``, ``run_worker(f, thread=True)`` or the grouped
``run_exclusive_worker(f, group=..., thread=True)``, a ``@work(thread=True)``
method, or a forwarding helper in ``FORWARDING_HELPERS``. A site is a store
offload when its callable, resolved through the code (a lambda body, a nested
or module-level def, a ``self.``/``cls.`` method, ``functools.partial``'s
arguments, a local binding, a receiver's binding, the offload's own
arguments), or its enclosing function names a marker in ``STORE_MARKERS``.
A store offload must be wrapped (see ``is_finite_wrapped``) or allowlisted in
``ALLOWLIST`` with one of the reasons in ``REASONS``. A retires-own-handle or
not-user-reachable entry that matches no site fails too, so those claims cannot
go stale; a false-positive entry that lapses only warns (``EXACT_REASONS``).

Residual limits: the census is a heuristic over names and annotations.
- A receiver bound by a dynamic ``getattr(obj, name)`` with a non-literal name
  reads as no store.
- A literal ``getattr`` on an untyped parameter reads as no store when neither
  the attribute nor the parameter names one: Console delete's ``_finalize``
  takes ``store: Any`` and releases through ``getattr(store.persistence,
  "release_recovered_media_references", None)`` handed to
  ``run_durable_off_loop`` (``UI/Console_Modules/message_delete.py``). That
  forwarder wraps its work, and the lease test
  ``test_console_message_delete_undo_and_release_retire`` guards the release.
- A dedicated ``ThreadPoolExecutor.submit`` is not an offload site
  (TASK-34100.16.1.5.1 owns executor recognition).
- The census follows a value into its binding, so a value computed from a
  store read marks a later offload of it that reads no store (most of the
  no-store-handle rows).
- Only ChaChaNotes and Media are marked; the other ``finite_worker=True``
  stores are TASK-34100.16.1.5.5's.
- The untyped-receiver rule (``classes_of``, ``declared_holder_classes``)
  types ``x.<holder>.<store field>`` by attribute names alone: an unrelated
  ``.storage.media`` on an untyped receiver reads as ``ProfileStorage.media``,
  a possible false positive. It still misses a store field read by a literal
  ``getattr(services.storage, "chachanotes")``; a holder returned by a
  provider (``storage = self._storage_provider(); storage.chachanotes``,
  ADR-250's ``storage_provider`` lambda handed through constructor
  parameters typed ``Callable[[], Any]``); and a holder reached through a
  ``@property`` annotated ``-> ProfileStorage`` (a call of a def with that
  return annotation is typed; an attribute read of a property is not).
"""

from __future__ import annotations

import ast
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[2] / "tldw_chatbook"

# Source text that names the app's ChaChaNotes (``CharactersRAGDB``, store
# ``db.chachanotes.primary``) or Media (``MediaDatabase``, ``db.media.primary``)
# store, or the attribute through which a surface reaches one. Kept as data so a
# new spelling is one line here.
STORE_MARKERS: tuple[str, ...] = (
    "chachanotes_db",
    "chacha_db",
    "notes_db",
    "media_db",
    "CharactersRAGDB",
    "MediaDatabase",
    "_character_db",
    "character_db",
    "notes_service",
    *(
        # App wiring attributes of services built over ChaChaNotes that the
        # constructor pass below cannot tie to a store, because the service
        # comes back from a builder function (review r1 F2).
        _SERVICE_MARKERS := (
            "local_chat_conversation_service",
            "conversation_local_marks_service",
            "actor_pack_creation_service",
        )
    ),
)

# A package class built with an argument that reaches a store holds that store
# (``ConversationLocalMarksService(trace_db)``, ``db: Any``). Its instance
# attribute, and the app attribute it is wired to, then name the store.
STORE_SERVICE = "store service"

# The store classes. A method defined on one of them (or a package base of
# one) and on no other class names that store wherever it is called, however
# the receiver was reached (``admission.database.get_local_authority_id``).
STORE_CLASSES: tuple[str, ...] = ("CharactersRAGDB", "MediaDatabase")
STORE_METHOD = "store method"

# Receivers that name a different store. An offload through one of them is
# not a ChaChaNotes or Media offload, whatever else its enclosing function names.
OTHER_STORE_RECEIVERS: tuple[str, ...] = (
    "dreams_db",
    "subscriptions_db",
    "workspace_db",
    "prompts_db",
    "evals_db",
    "runs_db",
)

# A marker counts inside a longer identifier (``self._character_db_accessor``,
# ``get_chachanotes_db``) but not in an exception class (``CharactersRAGDBError``),
# which names the store without holding it.
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NOT_A_HANDLE = ("Error", "Exception", "Warning")


# STORE_MARKERS found in each identifier, computed once per identifier.
_TOKEN_MARKERS: dict[str, frozenset[str]] = {}


def _markers_in(
    text: str,
    store_methods: frozenset[str] = frozenset(),
    service_attributes: frozenset[str] = frozenset(),
) -> set[str]:
    found: set[str] = set()
    for token in set(_IDENTIFIER.findall(text)):
        if token.endswith(_NOT_A_HANDLE):
            continue
        markers = _TOKEN_MARKERS.get(token)
        if markers is None:
            markers = _TOKEN_MARKERS[token] = frozenset(
                marker for marker in STORE_MARKERS if marker in token
            )
        found.update(markers)
        if token in store_methods:
            found.add(STORE_METHOD)
        if token in service_attributes:
            found.add(STORE_SERVICE)
    return found


# Helpers that forward their first argument to an executor thread. The census
# also finds forwarders in the code: a function whose offloaded callable is its
# own parameter (``_off(func)``, ``partial(operation, *args)``, a nested def
# that calls it). Their body's site is marked ``forwards`` and not judged; each
# call site is judged instead, by the callable it hands the forwarder.
FORWARDING_HELPERS: frozenset[str] = frozenset({"drain_thread", "_drain_to_thread"})

# The finite wrapper. TASK-34100.16.1.5.1 (OPT-96) may add an app-owned
# executor; it extends ``is_finite_wrapped`` and nothing else.
FINITE_WRAPPERS: frozenset[str] = frozenset({"run_finite_local_worker"})

# How far the resolver follows a callable into the code it calls.
RESOLVE_DEPTH = 3


_AST = ast.AST


def _children(node: ast.AST) -> list[ast.AST]:
    """``ast.iter_child_nodes(node)`` as a list, in its order, without its generators."""
    found = []
    for name in node._fields:
        value = getattr(node, name, None)
        if isinstance(value, _AST):
            found.append(value)
        elif isinstance(value, list):
            found.extend(item for item in value if isinstance(item, _AST))
    return found


def _walk(node: ast.AST) -> list[ast.AST]:
    """``ast.walk(node)``'s nodes in its (breadth-first) order, as a list.

    The census walks about 9 million nodes; ``ast.walk``'s per-node generators
    were most of its runtime (review of r2: 44 s per product PR).
    """
    queue = [node]
    append, extend = queue.append, queue.extend
    index = 0
    while index < len(queue):
        current = queue[index]
        index += 1
        for name in current._fields:
            value = getattr(current, name, None)
            if isinstance(value, _AST):
                append(value)
            elif isinstance(value, list):
                extend(item for item in value if isinstance(item, _AST))
    return queue


def _name_of(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _is_context_runner(node: ast.AST, module: "_Module | None" = None) -> bool:
    """``copy_context().run``, or ``context.run`` of a ``copy_context()`` local.

    A context's ``run`` calls its next argument: it is transparent to the
    census (review r2 R2-2, ``partial(copy_context().run, call)``).
    """
    if not (isinstance(node, ast.Attribute) and node.attr == "run"):
        return False
    value = node.value
    if isinstance(value, ast.Call):
        return _name_of(value.func) == "copy_context"
    if isinstance(value, ast.Name) and module is not None:
        bindings = module.resolve_name(value)
        return bool(bindings) and all(
            isinstance(binding, ast.Call) and _name_of(binding.func) == "copy_context"
            for binding in bindings
        )
    return False


def _partial_callable(node: ast.AST, module: "_Module | None" = None) -> ast.AST | None:
    """The callable ``functools.partial`` binds, past a context's ``run``."""
    if not (isinstance(node, ast.Call) and _name_of(node.func) == "partial" and node.args):
        return None
    first = node.args[0]
    if _is_context_runner(first, module) and len(node.args) > 1:
        return node.args[1]
    return first


def is_finite_wrapped(callable_node: ast.AST, module: "_Module | None" = None) -> bool:
    """True when the offloaded callable is the finite wrapper.

    ``run_finite_local_worker`` as a Name or an Attribute, or
    ``functools.partial(run_finite_local_worker, ...)``, also behind a copied
    context's ``run`` (``partial(copy_context().run, run_finite_local_worker,
    call)``).
    """
    if _name_of(callable_node) in FINITE_WRAPPERS:
        return True
    if isinstance(callable_node, ast.Lambda):
        # ``lambda: run_finite_local_worker(fn, *args)`` whose arguments call
        # nothing (a call evaluated as an argument would run bare first).
        body = callable_node.body
        return (
            isinstance(body, ast.Call)
            and _name_of(body.func) in FINITE_WRAPPERS
            and not any(
                isinstance(node, ast.Call)
                for argument in (*body.args, *(keyword.value for keyword in body.keywords))
                for node in _walk(argument)
            )
        )
    bound = _partial_callable(callable_node, module)
    return bound is not None and _name_of(bound) in FINITE_WRAPPERS


def _body_runs_through_finite_wrapper(function: ast.AST) -> bool:
    """A ``@work(thread=True)`` body that only hands its work to the wrapper.

    Besides a docstring and imports, the body is one ``run_finite_local_worker
    (...)`` call (or a ``return`` of one) whose arguments call nothing: a store
    read beside the call, or one evaluated as its argument, runs bare on the
    worker thread (review r1 F3).
    """
    statements = [
        statement
        for index, statement in enumerate(getattr(function, "body", ()))
        if not isinstance(statement, (ast.Import, ast.ImportFrom))
        and not (
            index == 0
            and isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
            and isinstance(statement.value.value, str)
        )
    ]
    if len(statements) != 1 or not isinstance(statements[0], (ast.Expr, ast.Return)):
        return False
    call = statements[0].value
    return (
        isinstance(call, ast.Call)
        and _name_of(call.func) in FINITE_WRAPPERS
        and not any(
            isinstance(node, ast.Call)
            for argument in (*call.args, *(keyword.value for keyword in call.keywords))
            for node in _walk(argument)
        )
    )


@dataclass(frozen=True)
class OffloadSite:
    path: str
    qualname: str
    callable: str
    lineno: int
    wrapped: bool
    markers: tuple[str, ...]
    # A forwarder's own body: its callable is its parameter, so the census
    # judges each call site instead (``_Forwarder``).
    forwards: bool = False

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.path, self.qualname, self.callable)


@dataclass(frozen=True)
class _Forwarder:
    """Where a forwarder takes the callable it offloads, and its thread switch."""

    function: str  # the forwarder's own name, to pre-filter call sites
    index: int | None  # positional index at a call site (``self`` dropped)
    name: str  # the parameter's name, for a keyword call
    thread: str | None = None  # a ``thread=`` parameter the offload depends on


_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_NAMED_SCOPES = (*_FUNCTIONS, ast.ClassDef)
_SCOPES = (*_NAMED_SCOPES, ast.Lambda)
_SCOPE_KINDS = frozenset(_SCOPES)
# Cheap pre-filter: a module whose text names none of these has no site.
_OFFLOAD_TEXT = (
    "to_thread",
    "run_in_executor",
    "run_worker",
    "run_exclusive_worker",
    "thread=True",
    *FORWARDING_HELPERS,
)
# Textual's ``run_worker`` and the screen helper that wraps it with a mandatory
# group (``BaseAppScreen.run_exclusive_worker``) hand work to a thread the same way.
_RUN_WORKER_NAMES = frozenset({"run_worker", "run_exclusive_worker"})


def _is_thread_true(call: ast.Call) -> bool:
    """``thread=True``, or a ``thread=`` value that is not a literal (it may be)."""
    for keyword in call.keywords:
        if keyword.arg == "thread":
            value = keyword.value
            return not isinstance(value, ast.Constant) or bool(value.value)
    return False


def _to_thread_names(tree: ast.Module) -> frozenset[str]:
    """Local names bound to ``asyncio.to_thread`` by ``from asyncio import``."""
    return frozenset(
        alias.asname or alias.name
        for node in _walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "asyncio"
        for alias in node.names
        if alias.name == "to_thread"
    )


def _offload_callable(
    node: ast.Call,
    to_thread_names: frozenset[str] = frozenset(),
    module: "_Module | None" = None,
) -> ast.AST | None:
    """The callable an offload call hands to a thread, or None if not one.

    A copied context's ``run`` handed first is transparent: the callable is
    the argument after it (``run_in_executor(None, context.run, call)``).
    """
    func = node.func
    name = _name_of(func)
    index = None
    if (name == "to_thread" and isinstance(func, ast.Attribute)) or (
        isinstance(func, ast.Name) and func.id in to_thread_names
    ):
        index = 0
    elif name == "run_in_executor" and isinstance(func, ast.Attribute):
        index = 1
    elif name in _RUN_WORKER_NAMES and _is_thread_true(node):
        index = 0
    elif name in FORWARDING_HELPERS:
        index = 0
    if index is None or len(node.args) <= index:
        return None
    if _is_context_runner(node.args[index], module) and len(node.args) > index + 1:
        return node.args[index + 1]
    return node.args[index]


def _thread_work_decorator(function: ast.AST) -> ast.Call | None:
    for decorator in getattr(function, "decorator_list", ()):
        if (
            isinstance(decorator, ast.Call)
            and _name_of(decorator.func) == "work"
            and _is_thread_true(decorator)
        ):
            return decorator
    return None


def _bound_names(target: ast.AST):
    """Names an assignment target binds: ``x``, ``x, y``, ``*x``.

    Not the receiver of ``self.x = ...`` or ``items[i] = ...``: those bind no
    name (review r1: ``self`` once resolved to every attribute value).
    """
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            yield from _bound_names(element)
    elif isinstance(target, ast.Starred):
        yield from _bound_names(target.value)


class _Module:
    """One parsed module: scopes, bindings and the store markers a node reaches."""

    def __init__(
        self,
        source: str,
        path: str,
        tree: ast.Module | None = None,
        package: "_Package | None" = None,
    ) -> None:
        self.path = path
        self.package = package
        self.source = source.encode("utf-8")
        self.tree = tree if tree is not None else ast.parse(source, filename=path)
        if package is not None and path in package.to_thread_names:
            self.to_thread_names = package.to_thread_names[path]
        else:
            self.to_thread_names = (
                _to_thread_names(self.tree) if "to_thread" in source else frozenset()
            )
        # Built on first use (review of r2): many modules are opened only to
        # look up one definition, and never need the scope index.
        self._line_starts: list[int] | None = None
        self._scope_of: dict[int, ast.AST] | None = None
        self._parent_scope: dict[int, ast.AST | None] = {}
        self._calls: list[ast.Call] = []
        self._arg_owner: dict[int, ast.AST] = {}
        self._bindings: dict[int, dict[str, list[ast.AST]]] = {}
        self._members: dict[int, dict[str, list[ast.AST]]] = {}
        self._reached: dict[tuple[int, int], frozenset[str]] = {}
        self._classes: dict[int, frozenset[str]] = {}
        self._offload_index: list[tuple[ast.Call, ast.AST | None, str | None]] | None = None

    def _index(self) -> None:
        """One pass: the innermost scope (def, class, lambda or module) holding
        each node, every call, and which def or lambda owns each parameter."""
        scope_of: dict[int, ast.AST] = {}
        parent_scope: dict[int, ast.AST | None] = {id(self.tree): None}
        calls: list[ast.Call] = []
        arg_owner: dict[int, ast.AST] = {}
        stack: list[tuple[ast.AST, ast.AST]] = [
            (child, self.tree) for child in _children(self.tree)
        ]
        pop, push = stack.pop, stack.append
        while stack:
            node, scope = pop()
            scope_of[id(node)] = scope
            inner = scope
            kind = node.__class__
            if kind is ast.Call:
                calls.append(node)
            elif kind in _SCOPE_KINDS:
                parent_scope[id(node)] = scope
                inner = node
                if kind is not ast.ClassDef:
                    arguments = node.args
                    for argument in (
                        *arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs,
                        arguments.vararg, arguments.kwarg,
                    ):
                        if argument is not None:
                            arg_owner[id(argument)] = node
            for name in node._fields:
                value = getattr(node, name, None)
                if isinstance(value, _AST):
                    push((value, inner))
                elif isinstance(value, list):
                    for item in value:
                        if isinstance(item, _AST):
                            push((item, inner))
        calls.sort(key=lambda call: (call.lineno, call.col_offset))
        self._scope_of, self._parent_scope = scope_of, parent_scope
        self._calls, self._arg_owner = calls, arg_owner

    @property
    def scope_of(self) -> dict[int, ast.AST]:
        if self._scope_of is None:
            self._index()
        return self._scope_of

    @property
    def parent_scope(self) -> dict[int, ast.AST | None]:
        if self._scope_of is None:
            self._index()
        return self._parent_scope

    @property
    def calls(self) -> list[ast.Call]:
        if self._scope_of is None:
            self._index()
        return self._calls

    @property
    def arg_owner(self) -> dict[int, ast.AST]:
        if self._scope_of is None:
            self._index()
        return self._arg_owner

    @property
    def line_starts(self) -> list[int]:
        if self._line_starts is None:
            starts = [0]
            for line in self.source.splitlines(keepends=True):
                starts.append(starts[-1] + len(line))
            self._line_starts = starts
        return self._line_starts

    @property
    def store_methods(self) -> frozenset[str]:
        return self.package.store_methods if self.package else frozenset()

    @property
    def service_attributes(self) -> frozenset[str]:
        return self.package.service_attributes if self.package else frozenset()

    def markers_in(self, text: str) -> set[str]:
        return _markers_in(text, self.store_methods, self.service_attributes)

    def enclosing_class(self, node: ast.AST) -> ast.ClassDef | None:
        return next((s for s in self.chain(node) if isinstance(s, ast.ClassDef)), None)

    def holds_store(self, cls: ast.ClassDef | None, attribute: str) -> bool:
        """``self.<attribute>`` of ``cls`` keeps a store its constructor was given."""
        return (
            cls is not None
            and self.package is not None
            and (cls.name, attribute) in self.package.store_attributes
        )

    # -- typed receivers (review r2 R2-1) ----------------------------------

    def classes_of(self, node: ast.AST, depth: int = RESOLVE_DEPTH) -> frozenset[str]:
        """Package classes an expression may hold, from what the code says.

        ``self`` is its class; a parameter is its annotation's classes; a name
        is what it was bound to; ``Cls(...)`` is ``Cls``; a call of a def is
        its return annotation; ``x.attr`` is ``attr``'s declared or assigned
        class on each class of ``x`` (``state.snapshot`` of an annotated
        ``AuthoringState``). Nothing else is guessed.
        """
        if self.package is None or depth < 0:
            return frozenset()
        cached = self._classes.get(id(node))
        if cached is not None:
            return cached
        self._classes[id(node)] = frozenset()  # a cycle contributes nothing
        package = self.package
        found: set[str] = set()
        if isinstance(node, ast.Name):
            if node.id in {"self", "cls"}:
                cls = self.enclosing_class(node)
                found = {cls.name} if cls is not None else set()
            else:
                for binding in self.resolve_name(node):
                    if isinstance(binding, ast.arg):
                        found |= package.annotation_classes(binding.annotation)
                    elif not isinstance(binding, (*_FUNCTIONS, ast.ClassDef, ast.Lambda)):
                        found |= self.classes_of(binding, depth - 1)
        elif isinstance(node, ast.Await):
            found = set(self.classes_of(node.value, depth))
        elif isinstance(node, (ast.IfExp, ast.BoolOp)):
            parts = (node.body, node.orelse) if isinstance(node, ast.IfExp) else node.values
            for part in parts:
                found |= self.classes_of(part, depth)
        elif isinstance(node, ast.Call):
            name = _name_of(node.func)
            if name in package.classes:
                found = {name}
            else:
                for definition in self.callee_defs(node.func):
                    found |= package.annotation_classes(getattr(definition, "returns", None))
        elif isinstance(node, ast.Attribute):
            owners = self.classes_of(node.value, depth - 1)
            for owner in owners:
                found |= package.field_classes(owner, node.attr)
            if not owners:
                # An untyped receiver (``self.app_instance: Any``): the
                # attribute is the store holder some class body declares under
                # that name (``ApplicationServices.storage: ProfileStorage``),
                # however the holder was reached (code review of r2: /doctor).
                found = set(package.declared_holder_classes(node.attr))
        result = frozenset(found)
        self._classes[id(node)] = result
        return result

    def typed_store_field(self, node: ast.AST) -> bool:
        """``x.attr`` where a class ``x`` may hold keeps a store in ``attr``."""
        return (
            isinstance(node, ast.Attribute)
            and self.package is not None
            and any(
                (owner, node.attr) in self.package.store_attributes
                for owner in self.classes_of(node.value)
            )
        )

    # -- forwarders --------------------------------------------------------

    def callee_defs(self, func: ast.AST) -> list[ast.AST]:
        """The defs a call's ``func`` may run: a local name, ``self.m``, a unique name."""
        if isinstance(func, ast.Name):
            bindings = self.resolve_name(func)
            if bindings:
                return [b for b in bindings if isinstance(b, _FUNCTIONS)]
            defs = self.package.defs.get(func.id, ()) if self.package else ()
            return [node for _, node in defs]
        if isinstance(func, ast.Attribute):
            if isinstance(func.value, ast.Name) and func.value.id in {"self", "cls"}:
                found = [
                    member
                    for member in self.members(func).get(func.attr, [])
                    if isinstance(member, _FUNCTIONS)
                ]
                if found:
                    return found
            defs = self.package.defs.get(func.attr, ()) if self.package else ()
            return [node for _, node in defs] if len(defs) == 1 else []
        return []

    def forwarded_params(
        self, target: ast.AST, depth: int = RESOLVE_DEPTH
    ) -> tuple[ast.arg, ...]:
        """The enclosing function's parameters an offloaded ``target`` runs.

        ``func``; ``partial(operation, ...)``; a local bound to either; or a
        nested def or lambda that calls parameters of an enclosing function
        (every one it calls: ``run_preparation_read``'s ``invoke`` runs both
        ``callback`` and ``require_current`` on the worker).
        """
        if depth < 0:
            return ()
        bound = _partial_callable(target, self)
        if bound is not None:
            return self.forwarded_params(bound, depth - 1)
        if isinstance(target, ast.Lambda):
            return self._calls_outer_params(target)
        if not isinstance(target, ast.Name):
            return ()
        bindings = self.resolve_name(target)
        if len(bindings) != 1:
            return ()
        binding = bindings[0]
        if isinstance(binding, ast.arg):
            return (binding,)
        if isinstance(binding, (*_FUNCTIONS, ast.Lambda)):
            return self._calls_outer_params(binding)
        return self.forwarded_params(binding, depth - 1)

    def _calls_outer_params(self, function: ast.AST) -> tuple[ast.arg, ...]:
        found: list[ast.arg] = []
        for node in _walk(function):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                bindings = self.resolve_name(node.func)
                if (
                    len(bindings) == 1
                    and isinstance(bindings[0], ast.arg)
                    and self.arg_owner.get(id(bindings[0])) is not function
                    and all(bindings[0] is not seen for seen in found)
                ):
                    found.append(bindings[0])
        return tuple(found)

    def forwarder_spec(self, argument: ast.arg, site: ast.Call | None) -> tuple[ast.AST, _Forwarder] | None:
        """The def that owns ``argument`` and where its callers pass it."""
        owner = self.arg_owner.get(id(argument))
        if not isinstance(owner, _FUNCTIONS):
            return None
        arguments = owner.args
        positional = [*arguments.posonlyargs, *arguments.args]
        is_method = (
            isinstance(self.scope_of.get(id(owner)), ast.ClassDef)
            and not any(_name_of(d) == "staticmethod" for d in owner.decorator_list)
        )
        if is_method and positional and positional[0].arg in {"self", "cls"}:
            positional = positional[1:]
        index = next((i for i, a in enumerate(positional) if a is argument), None)
        thread = None
        if site is not None and _name_of(site.func) in _RUN_WORKER_NAMES:
            value = next((k.value for k in site.keywords if k.arg == "thread"), None)
            if isinstance(value, ast.Name):
                bound = self.resolve_name(value)
                if len(bound) == 1 and self.arg_owner.get(id(bound[0])) is owner:
                    thread = value.id
        return owner, _Forwarder(
            function=owner.name, index=index, name=argument.arg, thread=thread
        )

    def forwarded_callables(
        self, call: ast.Call, forwarders: dict[int, tuple[_Forwarder, ...]]
    ) -> list[ast.AST]:
        """The callables a call to a forwarder hands it, if it is one."""
        defs = self.callee_defs(call.func)
        specs = {forwarders.get(id(d)) for d in defs}
        if not defs or None in specs or len(specs) != 1:
            return []
        found = []
        for spec in next(iter(specs)):
            if spec.thread is not None:
                value = next((k.value for k in call.keywords if k.arg == spec.thread), None)
                if value is None or (isinstance(value, ast.Constant) and not value.value):
                    continue
            if (
                spec.index is not None
                and spec.index < len(call.args)
                and not any(isinstance(a, ast.Starred) for a in call.args[: spec.index + 1])
            ):
                found.append(call.args[spec.index])
                continue
            keyword = next((k.value for k in call.keywords if k.arg == spec.name), None)
            if keyword is not None:
                found.append(keyword)
        return found

    def text(self, node: ast.AST) -> str:
        start = self.line_starts[node.lineno - 1] + node.col_offset
        end = self.line_starts[node.end_lineno - 1] + node.end_col_offset
        return self.source[start:end].decode("utf-8", "replace")

    def chain(self, node: ast.AST) -> list[ast.AST]:
        """Enclosing scopes of ``node``, innermost first, ending at the module."""
        scopes = []
        scope = self.scope_of.get(id(node))
        while scope is not None:
            scopes.append(scope)
            scope = self.parent_scope.get(id(scope))
        return scopes

    def qualname(self, node: ast.AST) -> str:
        names = [s.name for s in reversed(self.chain(node)) if isinstance(s, _NAMED_SCOPES)]
        return ".".join(names) or "<module>"

    def bindings(self, scope: ast.AST) -> dict[str, list[ast.AST]]:
        """What each name is bound to in ``scope`` (defs, values, annotations)."""
        cached = self._bindings.get(id(scope))
        if cached is not None:
            return cached
        found: dict[str, list[ast.AST]] = {}

        def add(name: str, node: ast.AST | None) -> None:
            if node is not None:
                found.setdefault(name, []).append(node)

        if isinstance(scope, (*_FUNCTIONS, ast.Lambda)):
            arguments = scope.args
            for argument in (
                *arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs,
                arguments.vararg, arguments.kwarg,
            ):
                if argument is not None:
                    add(argument.arg, argument)
        stack = list(_children(scope))
        while stack:
            node = stack.pop()
            if isinstance(node, _NAMED_SCOPES):
                add(node.name, node)
                stack.extend(getattr(node, "decorator_list", ()))
                continue
            if isinstance(node, ast.Lambda):
                continue
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    for name in _bound_names(target):
                        add(name, node.value)
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
                for name in _bound_names(node.target):
                    add(name, node.value)
                    if isinstance(node, ast.AnnAssign):
                        add(name, node.annotation)
            elif isinstance(node, ast.withitem) and node.optional_vars is not None:
                for name in _bound_names(node.optional_vars):
                    add(name, node.context_expr)
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
                for name in _bound_names(node.target):
                    add(name, node.iter)
            stack.extend(_children(node))
        self._bindings[id(scope)] = found
        return found

    def members(self, node: ast.AST) -> dict[str, list[ast.AST]]:
        """Methods and attributes of the class enclosing ``node``, if any."""
        cls = next((s for s in self.chain(node) if isinstance(s, ast.ClassDef)), None)
        if cls is None:
            return {}
        cached = self._members.get(id(cls))
        if cached is None:
            cached = {}
            for item in cls.body:
                if isinstance(item, _FUNCTIONS):
                    cached.setdefault(item.name, []).append(item)
                elif isinstance(item, ast.Assign):
                    for target in item.targets:
                        for name in _bound_names(target):
                            cached.setdefault(name, []).append(item.value)
            # Instance attributes: ``self.x = value`` in any method.
            for item in cls.body:
                if not isinstance(item, _FUNCTIONS):
                    continue
                for node in _walk(item):
                    if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
                        continue
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for target in targets:
                        if (
                            isinstance(target, ast.Attribute)
                            and isinstance(target.value, ast.Name)
                            and target.value.id in {"self", "cls"}
                        ):
                            cached.setdefault(target.attr, []).append(node.value)
            self._members[id(cls)] = cached
        return cached

    def resolve_name(self, name_node: ast.Name) -> list[ast.AST]:
        for scope in self.chain(name_node):
            if isinstance(scope, ast.ClassDef):
                continue  # a class body does not enclose its methods' names
            found = self.bindings(scope).get(name_node.id)
            if found:
                return found
        return []

    def opaque(self, target: ast.AST, depth: int = RESOLVE_DEPTH) -> bool:
        """True when the resolver cannot see what the callable works on.

        Its root is an imported or global name, a parameter, or an inherited
        ``self.`` member; or it is a nested def or lambda whose free names come
        from a parameter. The enclosing function is then the only evidence.
        """
        if depth < 0:
            return True
        if isinstance(target, ast.Lambda) or isinstance(target, _FUNCTIONS):
            return any(
                self.opaque(child, depth - 1)
                for child in _walk(target.body if isinstance(target, ast.Lambda) else target)
                if isinstance(child, ast.Name)
                and isinstance(child.ctx, ast.Load)
                and child.id not in {"self", "cls"}
                and self._free_in(child, target)
            )
        while True:
            if isinstance(target, ast.Call):
                bound = _partial_callable(target, self)
                if bound is not None:
                    target = bound
                elif _name_of(target.func) == "getattr" and target.args:
                    target = target.args[0]
                elif isinstance(target.func, ast.Name) and not self.resolve_name(target.func):
                    # Built here by an imported callable (``Path(...)``): what it
                    # works on is in its arguments, which the resolver reads.
                    return False
                else:
                    target = target.func
            elif isinstance(target, ast.Attribute):
                if isinstance(target.value, ast.Name) and target.value.id in {"self", "cls"}:
                    members = self.members(target).get(target.attr)
                    if not members:
                        return True
                    return any(
                        not isinstance(member, _FUNCTIONS) and self.opaque(member, depth - 1)
                        for member in members
                    )
                target = target.value
            elif isinstance(target, ast.Subscript):
                target = target.value
            else:
                break
        if isinstance(target, (ast.Lambda, ast.Constant)):
            return False
        if not isinstance(target, ast.Name):
            # ``base / "name"``, a conditional, a tuple: opaque when a part is.
            return any(
                self.opaque(child, depth - 1)
                for child in _children(target)
                if isinstance(child, ast.expr)
            )
        bindings = self.resolve_name(target)
        if not bindings:
            return True
        return any(
            isinstance(binding, ast.arg) or self.opaque(binding, depth - 1)
            for binding in bindings
        )

    def _free_in(self, name: ast.Name, function: ast.AST) -> bool:
        """``name`` is not bound inside ``function`` itself."""
        for scope in self.chain(name):
            if scope is function:
                return name.id not in self.bindings(function)
            if name.id in self.bindings(scope):
                return False
        return False

    def reached(self, node: ast.AST, depth: int) -> frozenset[str]:
        """Store markers in ``node`` and in what its names resolve to."""
        key = (id(node), depth)
        cached = self._reached.get(key)
        if cached is not None:
            return cached
        if isinstance(node, ast.arg):
            # A parameter: its annotation's own text (``db: CharactersRAGDB``),
            # never the annotated class's body; or a constructor parameter the
            # package is seen to pass a store.
            annotation = node.annotation
            markers = self.markers_in(self.text(annotation)) if annotation else set()
            owner = self.arg_owner.get(id(node))
            cls = self.enclosing_class(owner) if owner is not None else None
            if (
                isinstance(owner, _FUNCTIONS)
                and owner.name == "__init__"
                and cls is not None
                and self.package is not None
                and node.arg in self.package.fed_params.get(cls.name, ())
            ):
                markers.add(STORE_SERVICE)
            return frozenset(markers)
        self._reached[key] = frozenset()  # a cycle contributes nothing
        markers = self.markers_in(self.text(node))
        held = self.package.store_attribute_names if self.package else frozenset()
        for child in _walk(node):
            if not isinstance(child, ast.Attribute) or child.attr not in held:
                continue
            # ``self.db`` of a service built over a store, at any depth; or
            # ``snapshot.db`` / ``state.snapshot.db`` of a class that keeps
            # one in that field (review r2 R2-1).
            if (
                isinstance(child.value, ast.Name)
                and child.value.id in {"self", "cls"}
                and self.holds_store(self.enclosing_class(child), child.attr)
            ) or self.typed_store_field(child):
                markers.add(STORE_SERVICE)
        if depth > 0:
            for child in _walk(node):
                if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                    if child.id in {"self", "cls"}:
                        continue
                    targets = self.resolve_name(child)
                elif (
                    isinstance(child, ast.Attribute)
                    and isinstance(child.value, ast.Name)
                    and child.value.id in {"self", "cls"}
                ):
                    targets = self.members(child).get(child.attr, [])
                    if not targets and self.package is not None:
                        markers |= self.package.reached_unique(child.attr, depth - 1)
                    targets = targets or []
                elif isinstance(child, ast.Attribute) and self.package is not None:
                    # ``self._character.picker_options``, ``service.load``: a
                    # method defined exactly once in the package, wherever.
                    markers |= self.package.reached_unique(child.attr, depth - 1)
                    continue
                else:
                    continue
                for target in targets:
                    if target is not node:
                        markers |= self.reached(target, depth - 1)
        result = frozenset(markers)
        self._reached[key] = result
        return result


def _standard_attributes() -> frozenset[str]:
    """Attribute names of the built-in and common standard-library types."""
    import asyncio
    import io
    import pathlib
    import sqlite3
    import threading

    types = (
        str, bytes, bytearray, dict, list, set, tuple, int, float, object,
        pathlib.Path, io.StringIO, io.BytesIO, threading.Event, threading.Thread,
        threading.Lock().__class__, asyncio.Queue, asyncio.Event,
        sqlite3.Connection, sqlite3.Cursor,
    )
    return frozenset(name for kind in types for name in dir(kind))


_STANDARD_ATTRIBUTES = _standard_attributes()


# The attribute names that hold a store handle itself.
_HANDLE_ATTRIBUTES: tuple[str, ...] = ("chachanotes_db", "chacha_db", "media_db", "notes_db")
_NOT_A_HANDLE_NAME = ("_path", "_dir", "_directory", "_getter", "_accessor", "_factory")


def _value_parts(value: ast.AST):
    """``value`` itself, or the branches of a conditional or ``or``, or a call's arguments."""
    if isinstance(value, ast.IfExp):
        yield from _value_parts(value.body)
        yield from _value_parts(value.orelse)
    elif isinstance(value, ast.BoolOp):
        for part in value.values:
            yield from _value_parts(part)
    elif isinstance(value, ast.Call):
        yield value
        for argument in (*value.args, *(keyword.value for keyword in value.keywords)):
            yield from _value_parts(argument)
    else:
        yield value


def _declared_fields(cls: ast.ClassDef) -> list[ast.arg] | None:
    """A dataclass's or NamedTuple's ``__init__`` parameters: its annotated fields.

    None for any other class. ``ClassVar`` and ``field(init=False)`` are no
    parameters.
    """
    decorated = any(
        _name_of(decorator.func if isinstance(decorator, ast.Call) else decorator)
        == "dataclass"
        for decorator in cls.decorator_list
    )
    if not decorated and not any(_name_of(base) == "NamedTuple" for base in cls.bases):
        return None
    fields = []
    for item in cls.body:
        if not (isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)):
            continue
        if "ClassVar" in ast.unparse(item.annotation):
            continue
        value = item.value
        if (
            isinstance(value, ast.Call)
            and _name_of(value.func) == "field"
            and any(
                keyword.arg == "init"
                and isinstance(keyword.value, ast.Constant)
                and keyword.value.value is False
                for keyword in value.keywords
            )
        ):
            continue
        fields.append(ast.arg(arg=item.target.id, annotation=item.annotation))
    return fields


def _holds_handle(
    module: "_Module",
    value: ast.AST,
    wired: set[str],
    depth: int = 3,
    held: frozenset[str] = frozenset(),
) -> bool:
    """``value`` is a store handle (or a service over one), not a path or a getter.

    ``self.chachanotes_db``; ``getattr(app, "media_db", None)``; ``CharactersRAGDB(
    ...)``; ``self.conversation_local_marks_service``; a store-annotated
    parameter; or a local name bound to one of those. A value built from one
    holds it too (review r2 R2-3/R2-4): ``NavigationService(database)``, or a
    snapshot ``read_saved_buddy(PersonaVisualRepository(db), ...)`` returned,
    whose ``is_current`` reads that repository again. So does an attribute some
    store-holding class keeps a store in (``held``), read from a value that
    holds a store (review r2 R2-1: ``getattr(scope, "local_service", None)`` of
    the app's ``character_persona_scope_service``).
    """
    if depth < 0:
        return False

    def holds(node: ast.AST, depth: int = depth) -> bool:
        return _holds_handle(module, node, wired, depth, held)

    if isinstance(value, ast.Await):
        return holds(value.value)
    if isinstance(value, ast.IfExp):
        return any(holds(v) for v in (value.body, value.orelse))
    if isinstance(value, ast.BoolOp):
        return any(holds(v) for v in value.values)
    if isinstance(value, ast.Attribute):
        return value.attr in wired or (value.attr in held and holds(value.value))
    if isinstance(value, ast.Call):
        name = _name_of(value.func)
        if name == "getattr" and len(value.args) >= 2:
            attribute = value.args[1]
            if not isinstance(attribute, ast.Constant):
                return False
            return attribute.value in wired or (
                attribute.value in held and holds(value.args[0])
            )
        if name in STORE_CLASSES:
            return True
        if (
            name
            and any(marker in name for marker in _HANDLE_ATTRIBUTES)
            and not name.endswith(_NOT_A_HANDLE_NAME)
        ):
            return True
        # Built from a store handed in as an argument.
        return any(
            holds(argument)
            for argument in (*value.args, *(keyword.value for keyword in value.keywords))
            if not isinstance(argument, ast.Starred)
        )
    if isinstance(value, ast.Name):
        if value.id in wired:
            return True
        if value.id in {"self", "cls"}:
            return False
        for binding in module.resolve_name(value):
            if isinstance(binding, ast.arg):
                annotation = binding.annotation
                if annotation is not None and set(
                    _IDENTIFIER.findall(ast.unparse(annotation))
                ) & set(STORE_CLASSES):
                    return True
            elif not isinstance(binding, (*_FUNCTIONS, ast.ClassDef, ast.Lambda)):
                if holds(binding, depth - 1):
                    return True
    return False


class _Package:
    """Every parsed module, its classes and defs, and the store methods."""

    def __init__(self, sources: dict[str, str], trees: dict[str, ast.Module]) -> None:
        self.sources = sources
        self.trees = trees
        self._modules: dict[str, _Module] = {}
        self.defs: dict[str, list[tuple[str, ast.AST]]] = {}
        self.def_paths: dict[int, str] = {}
        classes: dict[str, list[ast.ClassDef]] = {}
        # One shared walk per tree (review of r2): defs and classes, every
        # named call, the assignments to a compound attribute, and the names
        # ``from asyncio import to_thread`` binds. The derivation below reads
        # these instead of walking every tree again.
        self.named_calls: dict[str, list[tuple[ast.Call, str]]] = {}
        self.attribute_assignments: dict[str, list[ast.AST]] = {}
        self.to_thread_names: dict[str, frozenset[str]] = {}
        self.functions: dict[str, list[ast.AST]] = {}
        for path, tree in trees.items():
            functions: list[ast.AST] = []
            calls: list[tuple[ast.Call, str]] = []
            assignments: list[ast.AST] = []
            to_thread: set[str] = set()
            for node in _walk(tree):
                kind = node.__class__
                if kind is ast.Call:
                    name = _name_of(node.func)
                    if name is not None:
                        calls.append((node, name))
                elif kind is ast.FunctionDef or kind is ast.AsyncFunctionDef:
                    self.defs.setdefault(node.name, []).append((path, node))
                    self.def_paths[id(node)] = path
                    functions.append(node)
                elif kind is ast.ClassDef:
                    classes.setdefault(node.name, []).append(node)
                elif (kind is ast.Assign or kind is ast.AnnAssign) and node.value is not None:
                    targets = node.targets if kind is ast.Assign else [node.target]
                    if any(
                        isinstance(target, ast.Attribute) and "_" in target.attr.strip("_")
                        for target in targets
                    ):
                        assignments.append(node)
                elif kind is ast.ImportFrom and node.module == "asyncio":
                    to_thread.update(
                        alias.asname or alias.name
                        for alias in node.names
                        if alias.name == "to_thread"
                    )
            self.functions[path] = functions
            self.named_calls[path] = calls
            self.attribute_assignments[path] = assignments
            self.to_thread_names[path] = frozenset(to_thread)
        store_family: set[str] = set()
        pending = list(STORE_CLASSES)
        while pending:
            name = pending.pop()
            if name in store_family:
                continue
            store_family.add(name)
            for cls in classes.get(name, ()):
                pending.extend(_name_of(base) for base in cls.bases if _name_of(base))
        def methods(names):
            return {
                item.name
                for name in names
                for cls in classes.get(name, ())
                for item in cls.body
                if isinstance(item, _FUNCTIONS)
            }
        store = methods(store_family)
        elsewhere = methods(set(classes) - store_family)
        # A compound name only: a one-word method (``learning``) reads as an
        # ordinary variable wherever it appears.
        self.store_methods = frozenset(
            name
            for name in store - elsewhere
            if not name.startswith("__") and "_" in name.strip("_")
        )
        self._unique: dict[tuple[str, int], frozenset[str]] = {}
        self._fields: dict[tuple[str, str], frozenset[str]] = {}
        self._holding: dict[tuple[str, frozenset[str]], set[tuple[str, str]]] = {}
        self._assignments_in: dict[int, list[ast.AST]] = {}
        self._declared: dict[str, frozenset[str]] | None = None
        self.classes = classes
        self.fed_params: dict[str, frozenset[str]] = {}
        self.store_attributes: frozenset[tuple[str, str]] = frozenset()
        self.store_attribute_names: frozenset[str] = frozenset()
        self.service_attributes: frozenset[str] = frozenset()
        self._derive_store_services(store_family)

    def _derive_store_services(self, store_family: set[str]) -> None:
        """Services the package builds over a store (review r1 F2).

        A constructor parameter is fed a store when a call of that package class
        passes it a store handle (see ``_holds_handle``), or when it is
        annotated with a store class. The instance attribute it is kept in
        (``self.db = db``) and the attribute a service built that way is wired
        to (``self.conversation_local_marks_service =
        ConversationLocalMarksService(trace_db)``) then name the store too. A
        service built over such a service is one as well (a fixpoint).
        """
        # Each class's constructor parameters: (positional, keyword-only). A
        # dataclass's (or NamedTuple's) are its annotated fields, which are
        # also its attributes (review r2 R2-1: ``snapshot.db``).
        init_params: dict[str, tuple[list[ast.arg], list[ast.arg]]] = {}
        field_classes: set[str] = set()
        for name, nodes in self.classes.items():
            if name in store_family:
                continue
            for cls in nodes:
                init = next(
                    (item for item in cls.body
                     if isinstance(item, _FUNCTIONS) and item.name == "__init__"),
                    None,
                )
                if init is not None:
                    positional = [*init.args.posonlyargs, *init.args.args][1:]
                    init_params[name] = (positional, list(init.args.kwonlyargs))
                    break
                fields = _declared_fields(cls)
                if fields is not None:
                    init_params[name] = (fields, [])
                    field_classes.add(name)
                    break
        fed: dict[str, set[str]] = {}
        for name, (positional, keyword_only) in init_params.items():
            for param in (*positional, *keyword_only):
                if param.annotation is not None and set(
                    _IDENTIFIER.findall(ast.unparse(param.annotation))
                ) & set(STORE_CLASSES):
                    fed.setdefault(name, set()).add(param.arg)
        # One walk per tree: constructor calls of package classes, and the
        # attribute assignments whose value builds one.
        calls: dict[str, list[tuple[ast.Call, str, list]]] = {}
        assignments: list[tuple[ast.AST, set[int]]] = []
        builders: dict[str, list[ast.AST]] = {}
        for path in self.trees:
            for node, name in self.named_calls[path]:
                if name not in init_params:
                    continue
                positional = init_params[name][0]
                arguments = []
                for index, argument in enumerate(node.args):
                    if isinstance(argument, ast.Starred) or index >= len(positional):
                        break
                    arguments.append((positional[index].arg, argument))
                arguments.extend(
                    (keyword.arg, keyword.value)
                    for keyword in node.keywords
                    if keyword.arg
                )
                if arguments:
                    calls.setdefault(path, []).append((node, name, arguments))
            for node in self.attribute_assignments[path]:
                built = {
                    id(call)
                    for call in _walk(node.value)
                    if isinstance(call, ast.Call) and _name_of(call.func) in init_params
                }
                if built:
                    assignments.append((node, built))
                elif isinstance(node.value, ast.Call) and (
                    node.value.args or node.value.keywords
                ):
                    # ``self.local_character_persona_service =
                    # build_persona_service(self.chachanotes_db)``: a builder
                    # handed a store (review r2 R2-1).
                    builders.setdefault(path, []).append(node)
        wired: set[str] = {*_HANDLE_ATTRIBUTES, *_SERVICE_MARKERS}
        store_calls: set[int] = set()
        held: frozenset[str] = frozenset()
        # Which modules' text names a handle: each needle is searched for once
        # per module, as the wired set grows (it only grows).
        needles: list[str] = []
        searched: dict[str, int] = {}
        named: set[str] = set()

        def names_a_handle(path: str) -> bool:
            if path not in named:
                source = self.sources[path]
                if any(needle in source for needle in needles[searched.get(path, 0):]):
                    named.add(path)
                searched[path] = len(needles)
            return path in named

        for _ in range(6):
            before = (sum(map(len, fed.values())), len(wired), len(held))
            needles.extend(
                needle
                for needle in sorted({*wired, *STORE_CLASSES})
                if needle not in needles
            )
            for path, entries in calls.items():
                # A handle is named in this module's text, or nothing here is one.
                if not names_a_handle(path):
                    continue
                module = self.module(path)
                for node, name, arguments in entries:
                    for param, argument in arguments:
                        if _holds_handle(module, argument, wired, held=held):
                            fed.setdefault(name, set()).add(param)
                            store_calls.add(id(node))
            for path, nodes in builders.items():
                if not names_a_handle(path):
                    continue
                module = self.module(path)
                for node in nodes:
                    if _holds_handle(module, node.value, wired, held=held):
                        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                        wired.update(
                            target.attr
                            for target in targets
                            if isinstance(target, ast.Attribute)
                            and "_" in target.attr.strip("_")
                        )
            for node, built in assignments:
                if built & store_calls:
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for target in targets:
                        # A compound attribute name only (``self.marks_service``);
                        # a one-word one (``self.service``) reads as anything.
                        if isinstance(target, ast.Attribute) and "_" in target.attr.strip("_"):
                            wired.add(target.attr)
            attributes = self._attributes_holding(fed, field_classes)
            held = frozenset(attr for _, attr in attributes)
            if (sum(map(len, fed.values())), len(wired), len(held)) == before:
                break
        self.fed_params = {name: frozenset(params) for name, params in fed.items()}
        attributes = self._attributes_holding(fed, field_classes)
        self.store_attributes = frozenset(attributes)
        self.store_attribute_names = frozenset(attr for _, attr in attributes)
        self.service_attributes = frozenset(wired - {*_HANDLE_ATTRIBUTES, *_SERVICE_MARKERS})
        # The derivation read through empty service sets; read again.
        self._declared = None
        for module in self._modules.values():
            module._reached.clear()
            module._classes.clear()
        self._unique.clear()

    def _attributes_holding(
        self, fed: dict[str, set[str]], field_classes: set[str]
    ) -> set[tuple[str, str]]:
        """(class, attribute) pairs that keep a store a constructor was given.

        A dataclass's fed field; ``self.db = db``, ``self.db = db or x``,
        ``self.repo = Repo(db)`` of a fed constructor parameter.
        """
        attributes: set[tuple[str, str]] = set()
        for name, params in fed.items():
            key = (name, frozenset(params))
            cached = self._holding.get(key)
            if cached is None:
                cached = set()
                if name in field_classes:
                    cached |= {(name, param) for param in params}
                for cls in self.classes.get(name, ()):
                    for node in self._class_assignments(cls):
                        if not any(
                            isinstance(n, ast.Name) and n.id in params
                            for n in _value_parts(node.value)
                        ):
                            continue
                        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                        for target in targets:
                            if (
                                isinstance(target, ast.Attribute)
                                and isinstance(target.value, ast.Name)
                                and target.value.id in {"self", "cls"}
                            ):
                                cached.add((name, target.attr))
                self._holding[key] = cached
            attributes |= cached
        return attributes

    def _class_assignments(self, cls: ast.ClassDef) -> list[ast.AST]:
        """Every assignment with a value anywhere in ``cls``, walked once."""
        found = self._assignments_in.get(id(cls))
        if found is None:
            found = [
                node
                for node in _walk(cls)
                if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None
            ]
            self._assignments_in[id(cls)] = found
        return found

    def annotation_classes(self, annotation: ast.AST | None) -> frozenset[str]:
        """Package classes an annotation names (``X | None``, ``"X"``)."""
        if annotation is None:
            return frozenset()
        return frozenset(
            token
            for token in _IDENTIFIER.findall(ast.unparse(annotation))
            if token in self.classes
        )

    def declared_holder_classes(self, attribute: str) -> frozenset[str]:
        """Store-keeping classes a class body declares ``attribute`` to hold.

        ``storage: ProfileStorage`` in a dataclass body, where ``ProfileStorage``
        keeps a store in a field (``chachanotes: CharactersRAGDB | None``).
        Only a class that keeps a store counts, so an untyped receiver's other
        attributes stay untyped.
        """
        if self._declared is None:
            declared: dict[str, set[str]] = {}
            for nodes in self.classes.values():
                for cls in nodes:
                    for item in cls.body:
                        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                            declared.setdefault(item.target.id, set()).update(
                                self.annotation_classes(item.annotation)
                            )
            holders = {owner for owner, _ in self.store_attributes}
            self._declared = {
                name: frozenset(classes & holders)
                for name, classes in declared.items()
                if classes & holders
            }
        return self._declared.get(attribute, frozenset())

    def field_classes(self, owner: str, attribute: str) -> frozenset[str]:
        """Classes ``owner().<attribute>`` is declared or assigned to hold.

        A class-body annotation (a dataclass field), ``self.x: T = ...``,
        ``self.x = param`` of an annotated parameter, or ``self.x = Cls(...)``.
        """
        key = (owner, attribute)
        cached = self._fields.get(key)
        if cached is not None:
            return cached
        found: set[str] = set()
        for cls in self.classes.get(owner, ()):
            for item in cls.body:
                if (
                    isinstance(item, ast.AnnAssign)
                    and isinstance(item.target, ast.Name)
                    and item.target.id == attribute
                ):
                    found |= self.annotation_classes(item.annotation)
            for method in cls.body:
                if not isinstance(method, _FUNCTIONS):
                    continue
                parameters = {
                    argument.arg: argument
                    for argument in (
                        *method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs
                    )
                }
                for node in _walk(method):
                    if isinstance(node, ast.AnnAssign):
                        targets, value = [node.target], node.value
                        found_here = self.annotation_classes(node.annotation)
                    elif isinstance(node, ast.Assign):
                        targets, value, found_here = node.targets, node.value, set()
                    else:
                        continue
                    if not any(
                        isinstance(target, ast.Attribute)
                        and target.attr == attribute
                        and isinstance(target.value, ast.Name)
                        and target.value.id in {"self", "cls"}
                        for target in targets
                    ):
                        continue
                    found |= found_here
                    if isinstance(value, ast.Name) and value.id in parameters:
                        found |= self.annotation_classes(parameters[value.id].annotation)
                    elif isinstance(value, ast.Call) and _name_of(value.func) in self.classes:
                        found.add(_name_of(value.func))
        result = frozenset(found)
        self._fields[key] = result
        return result

    def module(self, path: str) -> "_Module":
        module = self._modules.get(path)
        if module is None:
            module = _Module(self.sources[path], path, self.trees[path], self)
            self._modules[path] = module
        return module

    def reached_unique(self, name: str, depth: int) -> frozenset[str]:
        """Markers of the one def named ``name`` in the package, if exactly one.

        Never a dunder, and never a name the standard types answer to
        (``path.read_text``): that receiver may as well be one of them.
        """
        if depth < 0 or name.startswith("__") or name in _STANDARD_ATTRIBUTES:
            return frozenset()
        key = (name, depth)
        cached = self._unique.get(key)
        if cached is not None:
            return cached
        self._unique[key] = frozenset()
        found = self.defs.get(name, ())
        result = frozenset()
        if len(found) == 1:
            path, node = found[0]
            result = self.module(path).reached(node, depth)
        self._unique[key] = result
        return result


_REPORTED = (*STORE_MARKERS, STORE_METHOD, STORE_SERVICE)


def _self_retiring_keys() -> frozenset[tuple[str, str, str]]:
    """Allowlisted sites whose own callable retires the handle it opened.

    A forwarder of that kind (``run_owned_db_call``'s ``invoke``) is not an
    offload site at its callers.
    """
    return frozenset(
        key for key, (reason, _) in ALLOWLIST.items() if reason == RETIRES_OWN_HANDLE
    )


def _site_key(module: _Module, node: ast.AST, target: ast.AST) -> tuple[str, str, str]:
    return (
        module.path.removeprefix("tldw_chatbook/"),
        module.qualname(node),
        ast.unparse(target),
    )


def _offload_targets(module: _Module, forwarders: dict[int, tuple[_Forwarder, ...]]):
    """Each offload call in ``module`` and the callable(s) it hands a thread."""
    names = {spec.function for specs in forwarders.values() for spec in specs}
    index = module._offload_index
    if index is None:
        # Fixed per module; the forwarder passes walk it several times.
        index = module._offload_index = [
            (node, _offload_callable(node, module.to_thread_names, module), _name_of(node.func))
            for node in module.calls
        ]
    for node, target, name in index:
        if target is not None:
            yield node, target
        elif name in names:
            for target in module.forwarded_callables(node, forwarders):
                yield node, target


def find_forwarders(modules: list[_Module]) -> dict[int, tuple[_Forwarder, ...]]:
    """Functions whose bare offload runs their own parameter, to a fixpoint.

    A forwarder that hands its parameter to another forwarder is one too.
    """
    excluded = _self_retiring_keys()
    forwarders: dict[int, tuple[_Forwarder, ...]] = {}
    for _ in range(6):
        added = False
        for module in modules:
            for node, target in _offload_targets(module, forwarders):
                if (
                    is_finite_wrapped(target, module)
                    or _site_key(module, node, target) in excluded
                ):
                    continue
                for argument in module.forwarded_params(target):
                    found = module.forwarder_spec(
                        argument, node if _name_of(node.func) in _RUN_WORKER_NAMES else None
                    )
                    if found is not None and found[1] not in forwarders.get(id(found[0]), ()):
                        forwarders[id(found[0])] = (
                            *forwarders.get(id(found[0]), ()), found[1]
                        )
                        added = True
        if not added:
            break
    return forwarders


def _scan_module(
    module: _Module, forwarders: dict[int, tuple[_Forwarder, ...]]
) -> list[OffloadSite]:
    sites: list[OffloadSite] = []
    for node, target in _offload_targets(module, forwarders):
        # The call (its callable and its arguments), resolved; plus the
        # enclosing function, which names the store when the callable
        # reaches it through something the resolver cannot follow.
        markers = set(module.reached(node, RESOLVE_DEPTH))
        enclosing = next(
            (s for s in module.chain(node) if isinstance(s, _FUNCTIONS)), None
        )
        if (
            enclosing is not None
            and module.opaque(target)
            and not set(_IDENTIFIER.findall(ast.unparse(target))) & set(OTHER_STORE_RECEIVERS)
        ):
            # The data markers and store methods only: a derived service name
            # in the enclosing text says nothing about this callable.
            markers |= _markers_in(module.text(enclosing), module.store_methods)
        # A forwarder's own body runs whatever its callers hand it: judged at
        # each call site, unless its own code reaches a store besides.
        forwards = any(
            id(module.arg_owner.get(id(argument))) in forwarders
            for argument in module.forwarded_params(target)
        ) and not set(module.reached(target, RESOLVE_DEPTH)) & set(_REPORTED)
        sites.append(
            OffloadSite(
                path=module.path,
                qualname=module.qualname(node),
                callable=ast.unparse(target),
                lineno=node.lineno,
                wrapped=is_finite_wrapped(target, module),
                markers=tuple(m for m in _REPORTED if m in markers),
                forwards=forwards,
            )
        )
    functions = (
        module.package.functions[module.path]
        if module.package is not None and module.path in module.package.functions
        else [node for node in _walk(module.tree) if isinstance(node, _FUNCTIONS)]
    )
    for node in functions:
        decorator = _thread_work_decorator(node)
        if decorator is None:
            continue
        markers = module.reached(node, RESOLVE_DEPTH)
        sites.append(
            OffloadSite(
                path=module.path,
                qualname=f"{module.qualname(node)}.{node.name}".removeprefix("<module>."),
                callable="@" + ast.unparse(decorator),
                lineno=node.lineno,
                wrapped=_body_runs_through_finite_wrapper(node),
                markers=tuple(m for m in _REPORTED if m in markers),
            )
        )
    return sites


def scan_source(
    source: str, path: str, package: _Package | None = None
) -> list[OffloadSite]:
    """Every offload site in one module, with its wrap state and store markers.

    Forwarders are found within this module only (``scan_package`` finds them
    across the package). Raises SyntaxError when this interpreter cannot parse
    the module.
    """
    if not any(text in source for text in _OFFLOAD_TEXT):
        ast.parse(source, filename=path)  # never skip a module this cannot parse
        return []
    module = package.module(path) if package is not None else _Module(source, path)
    return _scan_module(module, find_forwarders([module]))


def scan_package(root: Path = PACKAGE) -> list[OffloadSite]:
    """Scan every module under ``root``; a module that does not parse raises."""
    import warnings

    sources: dict[str, str] = {}
    trees: dict[str, ast.Module] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        for path in sorted(root.rglob("*.py")):
            relative = path.relative_to(root.parent).as_posix()
            sources[relative] = path.read_text(encoding="utf-8")
            trees[relative] = ast.parse(sources[relative], filename=relative)
    package = _Package(sources, trees)
    offloading = [
        package.module(relative)
        for relative, source in sources.items()
        if any(text in source for text in _OFFLOAD_TEXT)
    ]
    forwarders = find_forwarders(offloading)
    # A forwarder's callers may live in a module that offloads nothing itself:
    # one that names a forwarder found in the offloading modules.
    names = {spec.function for specs in forwarders.values() for spec in specs}
    candidates = [
        relative
        for relative, source in sources.items()
        if not any(text in source for text in _OFFLOAD_TEXT)
        and any(name in source for name in names)
    ]
    # Of those, only a module that can reach a forwarder is indexed: one that
    # defines a forwarder (a local or ``self.`` call), or names a call whose
    # every package definition is a forwarder with one spec (``callee_defs``
    # resolves an unbound name to all of them). Generic names (``run``,
    # ``submit``) otherwise index nearly the whole package for nothing.
    callers: list[str] = []
    tokens = {relative: set(_IDENTIFIER.findall(sources[relative])) for relative in candidates}
    while candidates:
        defined = {package.def_paths[key] for key in forwarders}
        reachable = {
            name
            for name, defs in package.defs.items()
            if all(id(node) in forwarders for _, node in defs)
            and len({forwarders[id(node)] for _, node in defs}) == 1
        }
        active = [
            relative
            for relative in candidates
            if relative in defined or not reachable.isdisjoint(tokens[relative])
        ]
        if active == callers:
            break
        callers = active
        forwarders = find_forwarders(
            [*offloading, *(package.module(relative) for relative in callers)]
        )
    sites: list[OffloadSite] = []
    for module in (*offloading, *(package.module(relative) for relative in callers)):
        sites.extend(_scan_module(module, forwarders))
    return sites


# AC#3 permits exactly two reasons to leave a store offload bare. The other two
# keep a census false positive visible: no store handle at all, or a store this
# task does not cover (code review of r2: another ``finite_worker=True`` store,
# Subscriptions, Dreams or the Notes device state, whose offloads leave the same
# kind of lease; TASK-34100.16.1.5.5 wraps them and extends the markers).
RETIRES_OWN_HANDLE = "retires-own-handle"
NOT_USER_REACHABLE = "not-user-reachable"
NO_STORE_HANDLE = "no-store-handle"
OTHER_STORE_OUT_OF_SCOPE = "other-store-out-of-scope"
REASONS = frozenset(
    {RETIRES_OWN_HANDLE, NOT_USER_REACHABLE, NO_STORE_HANDLE, OTHER_STORE_OUT_OF_SCOPE}
)
# A row with one of these reasons is a claim about one site and must keep
# matching it; any other row lapses with a warning when the census stops
# flagging its site (code review of r2: the exact check was brittle).
EXACT_REASONS = frozenset({RETIRES_OWN_HANDLE, NOT_USER_REACHABLE})

# Keyed by (path under tldw_chatbook/, enclosing qualname, unparsed callable),
# never by line number. Every entry carries its reason and a pointer.
ALLOWLIST: dict[tuple[str, str, str], tuple[str, str]] = {
    # The callable retires its own handle (the mechanism is named).
    ("RAG_Search/simplified/db_connection_pool.py", "PoolMaintenance._maintenance_drain", "close_all_pools"): (
        RETIRES_OWN_HANDLE, "closes every pool's Media connection on that pool's own thread and opens none (db_connection_pool.py _retire_pool)"),
    ("Backup_Recovery/profile_open.py", "acknowledge_mounted", "_check_local_content"): (
        RETIRES_OWN_HANDLE, "worker_databases() closes each Library source DB handle this read opened (Backup_Recovery/local_content_lifetime.py worker_databases)"),
    ("Chat/chat_conversation_scope_service.py", "ChatConversationScopeService.list_conversations", "list_and_close"): (
        RETIRES_OWN_HANDLE, "list_and_close closes the conversation DB's connection in its finally (Chat/chat_conversation_scope_service.py list_and_close)"),
    ("Chat/console_launch_wake.py", "deliver_launch_wakes", "_read_pending_launch_conversations"): (
        RETIRES_OWN_HANDLE, "the launch read opens a private read-only agent_runs.db connection and closes it (Chat/console_launch_wake.py _read_pending_launch_conversations)"),
    ("Chat/console_conversation_hydration.py", "prepare_console_session_data", "read"): (
        RETIRES_OWN_HANDLE, "the hydration read closes every database it read in its finally (Chat/console_conversation_hydration.py prepare_console_session_data.read)"),
    ("Chat/console_library_policy_coordinator.py", "ConsoleLibraryPolicyCoordinator._run_repository_call", "owned_call"): (
        RETIRES_OWN_HANDLE, "owned_call runs the callback under operation_owned_connection (DB/base_db.py operation_owned_connection)"),
    ("Backup_Recovery/dictionary_source_job.py", "_DictionaryJob.run", "self._work"): (
        RETIRES_OWN_HANDLE, "_work closes the dictionary source's connection (close_connection) and refuses an unretired handle (Backup_Recovery/dictionary_source_job.py _DictionaryJob._work)"),
    ("Chat/console_native_commit.py", "_run_owned_native_call", "invoke"): (
        RETIRES_OWN_HANDLE, "invoke runs under operation_owned_connection (DB/base_db.py operation_owned_connection)"),
    ("Chat/console_chat_store.py", "ConsoleChatStore.reconcile_pending_workspace_projection", "self.retry_pending_workspace_projection"): (
        RETIRES_OWN_HANDLE, "ChatPersistenceService.project_workspace_membership reads ChaChaNotes and links the registry under operation_owned_connection (Chat/chat_persistence_service.py project_workspace_membership)"),
    ("DB/base_db.py", "run_owned_db_call", "invoke"): (
        RETIRES_OWN_HANDLE, "run_owned_db_call's own invoke owns and closes its operation connection (DB/base_db.py run_owned_db_call)"),
    ("Dreams/cycle_service.py", "_guardian_snapshot_authorized", "_guardian_snapshot_authorized_sync"): (
        RETIRES_OWN_HANDLE, "the Guardian snapshot reads under operation_owned_connection (Dreams/cycle_service.py _guardian_snapshot_authorized_sync)"),
    ("Notes/notes_scope_service.py", "NotesScopeService.count_notes", "count_in_worker"): (
        RETIRES_OWN_HANDLE, "count_in_worker closes the notes DB connection in its finally (Notes/notes_scope_service.py count_notes.count_in_worker)"),
    ("RAG_Search/simplified/rag_service.py", "RAGService._media_keyword_subleg", "self._perform_fts5_search"): (
        RETIRES_OWN_HANDLE, "runs on the RAG FTS pool's own thread, whose Media connection stays warm between searches by design (TASK-38714); a backup's local pause retires every pool through a storage_admission pause listener and the next search builds a fresh one (RAG_Search/simplified/db_connection_pool.py _retire_pools_for_local_pause; drain shown by Tests/Backup_Recovery/test_bare_offload_leases_services.py test_rag_media_keyword_pool_retires_on_local_pause)"),
    ("Chat/chat_conversation_scope_service.py", "ChatConversationScopeService.get_conversation_tree", "read_local_tree"): (
        RETIRES_OWN_HANDLE, "read_local_tree closes the conversation DB's connection in its finally (Chat/chat_conversation_scope_service.py get_conversation_tree.read_local_tree)"),
    ("UI/Navigation/buddy_conversation.py", "BuddyConversationCoordinator._read_saved_availability", "read"): (
        RETIRES_OWN_HANDLE, "read closes the conversation DB's connection in its finally (UI/Navigation/buddy_conversation.py _read_saved_availability.read)"),
    ("UI/Navigation/buddy_management.py", "BuddyManagementCoordinator._saved_binding_metadata", "read"): (
        RETIRES_OWN_HANDLE, "read closes the conversation DB's connection in its finally (UI/Navigation/buddy_management.py _saved_binding_metadata.read)"),
    ("UI/Navigation/buddy_workspace.py", "BuddyWorkspaceCoordinator.snapshot", "read_members"): (
        RETIRES_OWN_HANDLE, "read_members reads under operation_owned_connection for both stores (UI/Navigation/buddy_workspace.py snapshot.read_members)"),
    ("UI/bug_report_capture.py", "BugReportCollector.collect_tools", "self._read_tools"): (
        RETIRES_OWN_HANDLE, "_read_tools reads under operation_owned_connection (UI/bug_report_capture.py _read_tools)"),
    ("RAG_Search/simplified/rag_service.py", "RAGService._chacha_keyword_sublegs", "self._chacha_fts_rows"): (
        RETIRES_OWN_HANDLE, "opens a private read-only connection from the DB path and closes it (closing(conn)); never the app's store object (RAG_Search/simplified/rag_service.py _chacha_fts_rows)"),
    ("RAG_Search/simplified/rag_service.py", "RAGService._prompts_keyword_subleg", "self._prompts_fts_rows"): (
        RETIRES_OWN_HANDLE, "opens a private read-only connection from the DB path and closes it (closing(conn)); never the app's store object (RAG_Search/simplified/rag_service.py _prompts_fts_rows)"),
    ("RAG_Search/simplified/rag_service.py", "RAGService._admitted_note_results", "self._readable_result_note_ids"): (
        RETIRES_OWN_HANDLE, "opens a private read-only connection from the DB path and closes it (closing(conn)); never the app's store object (RAG_Search/simplified/rag_service.py _readable_result_note_ids)"),
    ("Chat/console_change_review_read.py", "_MarkerRead.run", "self.read"): (
        RETIRES_OWN_HANDLE, "closes its AgentRunsDB connection in its finally under core_closing (Chat/console_change_review_read.py _MarkerRead.read)"),
    ("Chat/console_reasoning_store.py", "refresh_reasoning_prefill_for_admission", "read_saved_pin"): (
        RETIRES_OWN_HANDLE, "reads under operation_owned_connection(persistence.db, read_only=True) (Chat/console_reasoning_store.py refresh_reasoning_prefill_for_admission.read_saved_pin)"),
    ("UI/Console_Modules/message.py", "ConsoleMessageController.save_console_selection_note", "save_local"): (
        RETIRES_OWN_HANDLE, "save_local writes under operation_owned_connection (UI/Console_Modules/message.py save_console_selection_note.save_local)"),
    ("UI/Console_Modules/session.py", "ConsoleSessionController._open_console_reaction_picker", "_visual_identity_options_for_db"): (
        RETIRES_OWN_HANDLE, "_visual_identity_options_for_db reads under operation_owned_connection (UI/Console_Modules/session.py _visual_identity_options_for_db)"),
    ("UI/Console_Modules/session.py", "ConsoleSessionController._select_console_reaction", "_visual_identity_options_for_db"): (
        RETIRES_OWN_HANDLE, "_visual_identity_options_for_db reads under operation_owned_connection (UI/Console_Modules/session.py _visual_identity_options_for_db)"),
    ("UI/Console_Modules/workspace.py", "ConsoleWorkspaceController._persisted_console_browser_rows", "read_in_worker"): (
        RETIRES_OWN_HANDLE, "read_in_worker reads under operation_owned_connection (UI/Console_Modules/workspace.py _persisted_console_browser_rows)"),
    ("UI/Console_Modules/workspace.py", "ConsoleWorkspaceController._revalidate_character_conversation_target", "self._revalidate_character_conversation_target_sync"): (
        RETIRES_OWN_HANDLE, "the revalidation reads under operation_owned_connection (UI/Console_Modules/workspace.py _revalidate_character_conversation_target_sync)"),
    ("UI/Screens/chat_screen.py", "ChatScreen._resolve_resumed_character_name", "_read_card"): (
        RETIRES_OWN_HANDLE, "_read_card reads under operation_owned_connection (UI/Screens/chat_screen.py _resolve_resumed_character_name._read_card)"),
    ("UI/Screens/library_screen.py", "LibraryScreen._run_library_export_worker", "@work(thread=True, exclusive=True, group='library_export')"): (
        RETIRES_OWN_HANDLE, "worker_databases() closes each export source DB handle this worker opened (Backup_Recovery/local_content_lifetime.py worker_databases)"),
    ("UI/Screens/personas_screen.py", "PersonasScreen._persona_visual_thread", "work"): (
        RETIRES_OWN_HANDLE, "work closes the persona DB connection it opened (close_connection) in its finally and refuses an unretired handle (UI/Screens/personas_screen.py _persona_visual_thread.work)"),
    ("UI/Screens/personas_screen.py", "PersonasScreen._visual_identity_thread", "work"): (
        RETIRES_OWN_HANDLE, "work closes the persona DB connection it opened (close_connection) in its finally and refuses an unretired handle (UI/Screens/personas_screen.py _visual_identity_thread.work)"),
    ("app.py", "TldwCli._migrate_legacy_citations_idle_unit", "migrate_in_worker"): (
        RETIRES_OWN_HANDLE, "migrate_in_worker closes the citation DB connection in its finally (app.py _migrate_legacy_citations_idle_unit)"),
    ("app.py", "TldwCli._reconcile_citation_artifact_ownership", "reconcile_in_worker"): (
        RETIRES_OWN_HANDLE, "reconcile_in_worker closes the citation DB connection in its finally (app.py _reconcile_citation_artifact_ownership)"),
    ("app_ingest_queue.py", "LibraryIngestQueueMixin._run_library_ingest_queue", "@work(exclusive=True, thread=True, group='library_ingest_queue')"): (
        RETIRES_OWN_HANDLE, "the ingest writer closes its media connection in its finally (app_ingest_queue.py _run_library_ingest_queue)"),
    # Not user-reachable: the app's quit path.
    ("app_lifecycle.py", "LifecycleMixin._close_main_databases", "close_idle"): (
        NOT_USER_REACHABLE, "quit path: _close_main_databases runs while the app shuts down (app_lifecycle.py _close_main_databases)"),
    ("app_lifecycle.py", "LifecycleMixin.on_unmount", "monitor.close"): (
        NOT_USER_REACHABLE, "quit path: on_unmount closes the monitor while the app shuts down (app_lifecycle.py on_unmount)"),
    ("app_lifecycle.py", "LifecycleMixin.on_unmount", "stop_all_server_processes"): (
        NOT_USER_REACHABLE, "quit path: on_unmount stops server processes while the app shuts down (app_lifecycle.py on_unmount)"),
    # No ChaChaNotes or Media handle: census false positives, kept visible.
    ("Dreams/cycle_service.py", "run_cycle", "discovery.guard_invocation(deps.perform_search, invocation_allowed)"): (
        NO_STORE_HANDLE, "a web search handed to the discovery forwarder (Dreams/discovery.py run_queries)"),
    ("UI/Console_Modules/retrieval.py", "ConsoleRetrievalController.refresh_active_world_books_summary", "get_cli_setting"): (
        NO_STORE_HANDLE, "a config read, not ChaChaNotes or Media (UI/Console_Modules/retrieval.py refresh_active_world_books_summary)"),
    ("Library/library_local_rag_search_service.py", "LibraryLocalRagSearchService._semantic_index_is_empty", "get_stats"): (
        NO_STORE_HANDLE, "vector store collection stats, not ChaChaNotes or Media (Library/library_local_rag_search_service.py _semantic_index_is_empty)"),
    ("RAG_Search/semantic_availability.py", "semantic_index_is_empty", "get_stats"): (
        NO_STORE_HANDLE, "vector store collection stats, not ChaChaNotes or Media (RAG_Search/semantic_availability.py semantic_index_is_empty)"),
    ("Notes/notes_sync_runtime.py", "NotesSyncRuntimeOwner._ensure_lease", "self._coordinator.try_acquire"): (
        NO_STORE_HANDLE, "cross-process root ownership through portalocker file locks (Notes/notes_sync_coordinator.py try_acquire)"),
    ("Notes/notes_sync_runtime.py", "NotesSyncRuntimeOwner._activate_root", "self._store.create_root"): (
        OTHER_STORE_OUT_OF_SCOPE, "the Notes device-state store (notes.sync_state), not ChaChaNotes; declared with no closer, so TASK-34100.16.1.5.5 probes its lease first (Notes/notes_device_state_store.py create_root)"),
    ("Persona_Buddy/controller.py", "PersonaBuddyController.resolve_current_visual.serialized", "self._prepare_resolution"): (
        NO_STORE_HANDLE, "prepares terminal frames from a resolution already read (Persona_Buddy/controller.py _prepare_resolution)"),
    ("app.py", "TldwCli.boot_worker_starters.start_actor_pack_staging_sweep", "self.ensure_actor_pack_staging_sweep"): (
        NO_STORE_HANDLE, "sweeps the Actor Pack staging folder on disk (Actor_Packs/importer.py sweep_staging)"),
    ("Dreams/cycle_service.py", "_refresh_profile_signals", "_pc_distillate_cache_path"): (
        NO_STORE_HANDLE, "computes a cache path (Dreams/cycle_service.py _pc_distillate_cache_path)"),
    ("Dreams/cycle_service.py", "run_cycle", "interest_profile.snapshot"): (
        OTHER_STORE_OUT_OF_SCOPE, "reads the Dreams DB, another finite-worker store; TASK-34100.16.1.5.5 wraps it (Dreams/cycle_service.py run_cycle)"),
    ("MCP/tools.py", "MCPTools.chat_with_character", "chat_with_provider"): (
        NO_STORE_HANDLE, "calls a chat provider (MCP/tools.py chat_with_character)"),
    ("Media/media_reading_scope_service.py", "MediaReadingScopeService._call_local_leaf", "fn"): (
        NO_STORE_HANDLE, "runs only when the service is not the local MediaDatabase reader; the local branch above it is wrapped (Media/media_reading_scope_service.py _call_local_leaf)"),
    ("Petdex/review.py", "export_native_buddy", "export_target_identity"): (
        NO_STORE_HANDLE, "stats the export target file (Petdex/review.py export_target_identity)"),
    ("Petdex/review.py", "export_native_buddy", "write_native_export"): (
        NO_STORE_HANDLE, "writes the export file (Petdex/review.py write_native_export)"),
    ("Petdex/review.py", "review_petdex_import", "archive.write_bytes"): (
        NO_STORE_HANDLE, "writes the reviewed archive to a temporary folder (Petdex/review.py review_petdex_import)"),
    ("RAG_Search/recovery.py", "rebuild_projection", "service.vector_store.recovery_snapshot"): (
        NO_STORE_HANDLE, "vector store snapshot (RAG_Search/recovery.py rebuild_projection)"),
    ("UI/Console_Modules/character.py", "ConsoleCharacterController._refresh_avatar_request", "cache.prepare"): (
        NO_STORE_HANDLE, "image render cache over bytes already read (UI/Console_Modules/character.py _refresh_avatar_request)"),
    ("UI/Console_Modules/character.py", "ConsoleCharacterController._refresh_avatar_request", "expression_image_size"): (
        NO_STORE_HANDLE, "image header geometry from bytes already read (UI/Console_Modules/character.py _refresh_avatar_request)"),
    ("UI/Console_Modules/message.py", "ConsoleMessageController._save_console_message_image", "_write_images_to_disk"): (
        NO_STORE_HANDLE, "writes image files to disk (UI/Console_Modules/message.py _write_images_to_disk)"),
    ("UI/Console_Modules/wiring.py", "build_console_controllers", "lambda: persist_console_workspace_tree_expansion_preferences(workspace_ids)"): (
        NO_STORE_HANDLE, "writes the CLI config TOML (UI/Console_Modules/workspace.py persist_console_workspace_tree_expansion_preferences)"),
    ("UI/Navigation/buddy_conversation.py", "BuddyConversationCoordinator._start_voice", "capture.session.start"): (
        NO_STORE_HANDLE, "starts voice capture (UI/Navigation/buddy_conversation.py _start_voice)"),
    ("UI/Screens/chat_screen.py", "ChatScreen._coordinate_console_settings_submission.persist_default", "apply_console_default_intent"): (
        NO_STORE_HANDLE, "writes the CLI config TOML (Chat/console_settings_defaults.py apply_console_default_intent)"),
    ("UI/Screens/chunking_lab_screen.py", "ChunkingLabScreen._load_local_media", "lambda: len(text.encode('utf-8'))"): (
        NO_STORE_HANDLE, "measures text already read (UI/Screens/chunking_lab_screen.py _load_local_media)"),
    ("UI/Screens/library_screen.py", "LibraryScreen._configure_transcribe_cpp_gguf", "@work(thread=True, group='library_transcribe_cpp_gguf', exclusive=True, exit_on_error=False)"): (
        NO_STORE_HANDLE, "configures a local transcription model (UI/Screens/library_screen.py _configure_transcribe_cpp_gguf)"),
    ("UI/Screens/library_screen.py", "LibraryScreen._prepare_library_external_submission", "@work(thread=True, group='library_external_parakeet_prepare', exclusive=True, exit_on_error=False)"): (
        NO_STORE_HANDLE, "prepares an external transcription submission (UI/Screens/library_screen.py _prepare_library_external_submission)"),
    ("UI/Screens/library_screen.py", "LibraryScreen._save_library_ingest_backend", "@work(thread=True)"): (
        NO_STORE_HANDLE, "saves the ingest backend setting (UI/Screens/library_screen.py _save_library_ingest_backend)"),
    ("UI/Screens/personas_screen.py", "PersonasScreen._export_expression_set", "build_expression_set_zip"): (
        NO_STORE_HANDLE, "zips bytes already read (UI/Screens/personas_screen.py _export_expression_set)"),
    ("UI/Screens/personas_screen.py", "PersonasScreen._export_expression_set", "temp.replace"): (
        NO_STORE_HANDLE, "renames the export file (UI/Screens/personas_screen.py _export_expression_set)"),
    ("UI/Screens/personas_screen.py", "PersonasScreen._export_expression_set", "temp.write_bytes"): (
        NO_STORE_HANDLE, "writes the export file (UI/Screens/personas_screen.py _export_expression_set)"),
    ("UI/Screens/llm_screen.py", "LLMScreen._run_curated_preflight", "@work(thread=True, group='llm_curated_preflight', exit_on_error=False)"): (
        NO_STORE_HANDLE, "provisions or probes a local model; reads no ChaChaNotes or Media (UI/Screens/llm_screen.py)"),
    ("UI/Screens/llm_screen.py", "LLMScreen._run_curated_provision", "@work(thread=True, group='llm_curated_install', exit_on_error=False)"): (
        NO_STORE_HANDLE, "provisions or probes a local model; reads no ChaChaNotes or Media (UI/Screens/llm_screen.py)"),
    ("UI/Screens/llm_screen.py", "LLMScreen._run_remote_preflight", "@work(thread=True, group='llm_remote_preflight', exit_on_error=False)"): (
        NO_STORE_HANDLE, "provisions or probes a local model; reads no ChaChaNotes or Media (UI/Screens/llm_screen.py)"),
    ("UI/Screens/llm_screen.py", "LLMScreen._run_remote_provision", "@work(thread=True, group='llm_remote_install', exit_on_error=False)"): (
        NO_STORE_HANDLE, "provisions or probes a local model; reads no ChaChaNotes or Media (UI/Screens/llm_screen.py)"),
    ("UI/Screens/llm_screen.py", "LLMScreen._start_audio_cpp_operation.runner", "lambda: asyncio.run(self._preflight_curated(reference))"): (
        NO_STORE_HANDLE, "provisions or probes a local model; reads no ChaChaNotes or Media (UI/Screens/llm_screen.py)"),
    ("UI/Screens/llm_screen.py", "LLMScreen._start_audio_cpp_operation.runner", "self._audio_cpp_installed_result"): (
        NO_STORE_HANDLE, "provisions or probes a local model; reads no ChaChaNotes or Media (UI/Screens/llm_screen.py)"),
    ("Widgets/Settings_Widgets/personal_context_provenance.py", "PersonalContextProvenanceDetails._read", "@work(thread=True, group='personal-context-provenance-read', exit_on_error=False)"): (
        NO_STORE_HANDLE, "reads Personal Context settings provenance, not ChaChaNotes or Media (Widgets/Settings_Widgets/personal_context_provenance.py _read)"),
    ("UI/Screens/personas_screen.py", "PersonasScreen._render_inspector_avatar", "cache.prepare"): (
        NO_STORE_HANDLE, "image render cache over bytes already read (UI/Screens/personas_screen.py _render_inspector_avatar)"),
    ("UI/Screens/personas_screen.py", "PersonasScreen._render_character_expression_slot", "cache.prepare"): (
        NO_STORE_HANDLE, "image render cache over bytes already read (UI/Screens/personas_screen.py _render_character_expression_slot)"),
    ("UI/Screens/personas_screen.py", "PersonasScreen._stage_persona_shared_visual_identity_clear", "state.candidate.stage_clear"): (
        NO_STORE_HANDLE, "stages a clear in memory (Character_Chat/visual_identity.py stage_clear)"),
    ("UI/Screens/personas_screen.py", "PersonasScreen._stage_persona_shared_visual_identity_replacement", "state.candidate.stage_replacement"): (
        NO_STORE_HANDLE, "stages bytes in memory (Character_Chat/visual_identity.py stage_replacement)"),
    ("UI/Screens/personas_screen.py", "PersonasScreen._stage_visual_identity_clear", "state.candidate.stage_clear"): (
        NO_STORE_HANDLE, "stages a clear in memory (Character_Chat/visual_identity.py stage_clear)"),
    ("UI/Screens/personas_screen.py", "PersonasScreen._stage_visual_identity_replacement", "state.candidate.stage_replacement"): (
        NO_STORE_HANDLE, "stages bytes in memory (Character_Chat/visual_identity.py stage_replacement)"),
    ("UI/Screens/settings_screen.py", "SettingsScreen._add_settings_workspace_ssh_binding", "@work(thread=True, exclusive=True, group='settings-ssh-add', exit_on_error=False)"): (
        NO_STORE_HANDLE, "SSH binding add; no app store (UI/Screens/settings_screen.py _add_settings_workspace_ssh_binding)"),
    ("UI/Screens/settings_screen.py", "SettingsScreen._privacy_check_worker", "@work(exclusive=True, group='settings-privacy-check', thread=True)"): (
        NO_STORE_HANDLE, "privacy posture from config (UI/Screens/settings_screen.py _privacy_check_results)"),
    ("UI/Screens/settings_screen.py", "SettingsScreen._probe_settings_workspace_ssh_binding", "@work(thread=True, exclusive=True, group='settings-ssh-probe')"): (
        NO_STORE_HANDLE, "SSH probe; no app store (UI/Screens/settings_screen.py _probe_settings_workspace_ssh_binding)"),
    ("UI/Screens/watchlists_collections_screen.py", "WatchlistsCollectionsScreen._cast_script", "latest_row_id"): (
        OTHER_STORE_OUT_OF_SCOPE, "reads the Subscriptions DB's briefing_scripts, another finite-worker store; TASK-34100.16.1.5.5 wraps it (UI/Screens/watchlists_collections_screen.py _cast_script)"),
    ("Chat/console_change_review_read.py", "_MarkerRead.run", "self.require_current"): (
        NO_STORE_HANDLE, "in-memory currency check handed to run_preparation_read (Chat/console_change_review_read.py _MarkerRead.run)"),
    ("Chat/console_reasoning_store.py", "refresh_reasoning_prefill_for_admission", "require_current"): (
        NO_STORE_HANDLE, "in-memory currency check handed to run_preparation_read (Chat/console_reasoning_store.py refresh_reasoning_prefill_for_admission)"),
    ("UI/Screens/research_workspace_screen.py", "ResearchWorkspaceScreen._apply_catalog_state", "self.overlay_store.load"): (
        NO_STORE_HANDLE, "reads the device-only JSON overlay store, not ChaChaNotes or Media (Research_Workspace/overlay_store.py load)"),
    ("Sync_Interop/server_sync_service.py", "ServerSyncService.bootstrap_notes_organization_profile", "enrollment_features"): (
        OTHER_STORE_OUT_OF_SCOPE, "reads/writes SyncStateRepository, not ChaChaNotes or Media (Sync_Interop/notes_purge_sync.py enrollment_features)"),
    ("Sync_Interop/server_sync_service.py", "ServerSyncService.run_v2_dry_run", "enrollment_features"): (
        OTHER_STORE_OUT_OF_SCOPE, "reads/writes SyncStateRepository, not ChaChaNotes or Media (Sync_Interop/notes_purge_sync.py enrollment_features)"),
    ("Sync_Interop/manual_media.py", "exchange", "source.check_transfer"): (
        OTHER_STORE_OUT_OF_SCOPE, "checks SyncStateRepository profile state and server identity, not ChaChaNotes or Media (Sync_Interop/manual_media.py _MediaSource.check_transfer)"),
    ("Utils/db_status_manager.py", "DBStatusManager.update_db_sizes", "self._collect_db_sizes"): (
        NO_STORE_HANDLE, "stats the DB files on disk; opens no connection (Utils/db_status_manager.py _collect_db_sizes)"),
    # Review r2: found once the census read snapshot fields, values built from
    # a store and copied-context forwarders. Each reaches no store itself.
    ("Chat/console_chat_controller.py", "ConsoleChatController._run_direct_provider_reply.finish_plugin_when_terminal", "plugin_service.complete_run"): (
        NO_STORE_HANDLE, "the plugin host's run bookkeeping; PluginService holds no ChaChaNotes or Media handle (Plugins/service.py complete_run; built in app_skill_wiring.py _build_plugin_service)"),
    ("Chat/console_chat_controller.py", "ConsoleChatController._run_direct_provider_reply.enter_provider_dispatch", "plugin_service.bind_run"): (
        NO_STORE_HANDLE, "the plugin host's run bookkeeping; PluginService holds no ChaChaNotes or Media handle (Plugins/service.py bind_run; built in app_skill_wiring.py _build_plugin_service)"),
    ("Chat/console_runtime.py", "ConsoleRuntime._dispose_owned.close_gateway", "close"): (
        NO_STORE_HANDLE, "closes the provider gateway at dispose (Chat/console_runtime.py _dispose_owned.close_gateway)"),
    ("UI/Screens/personas_screen.py", "PersonasScreen._render_persona_shared_visual_identity_preview", "cache.prepare"): (
        NO_STORE_HANDLE, "image render cache over bytes already read (UI/Screens/personas_screen.py _render_persona_shared_visual_identity_preview)"),
    ("UI/Screens/personas_screen.py", "PersonasScreen._generate_visual_identity_assets_admitted.generate", "state.candidate.stage_replacement"): (
        NO_STORE_HANDLE, "stages generated bytes in memory (Character_Chat/visual_identity.py stage_replacement)"),
    ("Notes/notes_sync_runtime.py", "NotesSyncRuntimeOwner._fresh_authority", "plan_reconciliation"): (
        NO_STORE_HANDLE, "pure planning over observations already read (Notes/notes_sync_reconciler.py plan_reconciliation)"),
    ("Notes/notes_sync_runtime.py", "NotesSyncRuntimeOwner._review_candidate", "plan_reconciliation"): (
        NO_STORE_HANDLE, "pure planning over observations already read (Notes/notes_sync_reconciler.py plan_reconciliation)"),
    ("Notes/notes_sync_runtime.py", "NotesSyncRuntimeOwner.conflict_labels", "plan_reconciliation"): (
        NO_STORE_HANDLE, "pure planning over observations already read (Notes/notes_sync_reconciler.py plan_reconciliation)"),
    ("Notes/notes_sync_runtime.py", "NotesSyncRuntimeOwner.binding_labels", "plan_reconciliation"): (
        NO_STORE_HANDLE, "pure planning over observations already read (Notes/notes_sync_reconciler.py plan_reconciliation)"),
    ("Notes/notes_sync_runtime.py", "NotesSyncRuntimeOwner.compare_conflict", "plan_reconciliation"): (
        NO_STORE_HANDLE, "pure planning over observations already read (Notes/notes_sync_reconciler.py plan_reconciliation)"),
    ("Notes/notes_sync_runtime.py", "NotesSyncRuntimeOwner.apply_reviewed", "plan_reconciliation"): (
        NO_STORE_HANDLE, "pure planning over observations already read (Notes/notes_sync_reconciler.py plan_reconciliation)"),
    ("Notes/notes_sync_runtime.py", "NotesSyncRuntimeOwner.conflict_labels", "_observation_token"): (
        NO_STORE_HANDLE, "hashes observations already read (Notes/notes_sync_reconciler.py _observation_token)"),
    ("Notes/notes_sync_runtime.py", "NotesSyncRuntimeOwner.binding_labels", "_observation_token"): (
        NO_STORE_HANDLE, "hashes observations already read (Notes/notes_sync_reconciler.py _observation_token)"),
    ("Notes/notes_sync_runtime.py", "NotesSyncRuntimeOwner.compare_conflict", "_observation_token"): (
        NO_STORE_HANDLE, "hashes observations already read (Notes/notes_sync_reconciler.py _observation_token)"),
    ("Notes/notes_sync_runtime.py", "NotesSyncRuntimeOwner.apply_reviewed", "_observation_token"): (
        NO_STORE_HANDLE, "hashes observations already read (Notes/notes_sync_reconciler.py _observation_token)"),
    ("Notes/notes_sync_runtime.py", "NotesSyncRuntimeOwner.resolve_cleanup", "pending"): (
        OTHER_STORE_OUT_OF_SCOPE, "the sync executor's cleanup_pending reads the Notes device-state store (notes.sync_state), not ChaChaNotes; TASK-34100.16.1.5.5 probes its lease first (Notes/notes_sync_executor.py _cleanup_pending)"),
    ("Notes/notes_sync_runtime.py", "NotesSyncRuntimeOwner._activate_root", "self._store.assign_root_folder"): (
        OTHER_STORE_OUT_OF_SCOPE, "the Notes device-state store (notes.sync_state), not ChaChaNotes; declared with no closer, so TASK-34100.16.1.5.5 probes its lease first (Notes/notes_device_state_store.py assign_root_folder)"),
    ("Notes/notes_sync_runtime.py", "NotesSyncRuntimeOwner._activate_root", "self._store.activate_migration_candidate"): (
        OTHER_STORE_OUT_OF_SCOPE, "the Notes device-state store (notes.sync_state), not ChaChaNotes; declared with no closer, so TASK-34100.16.1.5.5 probes its lease first (Notes/notes_device_state_store.py activate_migration_candidate)"),
    ("Notes/notes_sync_runtime.py", "NotesSyncRuntimeOwner._activate_root", "self._store.record_root_activation_recovery"): (
        OTHER_STORE_OUT_OF_SCOPE, "the Notes device-state store (notes.sync_state), not ChaChaNotes; declared with no closer, so TASK-34100.16.1.5.5 probes its lease first (Notes/notes_device_state_store.py record_root_activation_recovery)"),
    # Review r2: callers of run_preparation_read (Backup_Recovery/runtime_producer_lifetime.py),
    # which runs a callback and its validator on the default pool. Its work item
    # and frames are pinned by Console lifetime tests, so its callers are judged
    # here, one row per callable, instead of wrapping it centrally.
    ("UI/Console_Modules/character_context.py", "ConsoleCharacterContextController._await_database_work", "invoke"): (
        RETIRES_OWN_HANDLE, "invoke runs the operation under operation_owned_connection and core_operation on the exact database (UI/Console_Modules/character_context.py _await_database_work)"),
    ("Chat/console_context_repository.py", "read_context_presentation_inputs.finite", "native"): (
        RETIRES_OWN_HANDLE, "native runs the read under operation_owned_connection and core_operation for each database (Chat/console_context_repository.py read_context_presentation_inputs.finite)"),
    ("Chat/console_context_repository.py", "read_context_presentation_inputs.finite", "current"): (
        NO_STORE_HANDLE, "a source validator: identity checks on objects in memory, no store read (Chat/console_context_repository.py read_context_presentation_inputs.current)"),
    ("app.py", "TldwCli.boot_worker_starters.start_actor_pack_recovery", "self.ensure_actor_pack_recovery"): (
        RETIRES_OWN_HANDLE, "ensure_actor_pack_recovery runs under operation_owned_connection(self.chachanotes_db) (app_service_wiring.py ensure_actor_pack_recovery)"),
    ("Chat/console_configuration_preparation.py", "capture_console_skill_catalog_owned", "capture"): (
        NO_STORE_HANDLE, "reads the file-indexed skill catalog and the plugin store, not ChaChaNotes or Media (Skills_Interop/local_skills_service.py _visible_records)"),
    ("Chat/console_configuration_preparation.py", "capture_console_skill_catalog_owned", "lambda: _require_skill_catalog_current(catalog, on_loop=False)"): (
        NO_STORE_HANDLE, "a source validator: identity checks on objects in memory, no store read (Chat/console_configuration_preparation.py _require_skill_catalog_current)"),
    ("Chat/console_configuration_preparation.py", "finish_console_skill_catalog_owned", "project"): (
        NO_STORE_HANDLE, "projects the file-indexed skill catalog and the plugin store, not ChaChaNotes or Media (Chat/console_configuration_capture.py _capture_skill_context_from_records)"),
    ("Chat/console_configuration_preparation.py", "finish_console_skill_catalog_owned", "current"): (
        NO_STORE_HANDLE, "a source validator: identity checks on objects in memory, no store read (Chat/console_configuration_preparation.py finish_console_skill_catalog_owned.current)"),
    ("Chat/console_configuration_preparation.py", "capture_console_turn_configuration_owned.run_native", "current"): (
        NO_STORE_HANDLE, "a source validator: identity checks on objects in memory, no store read (Chat/console_configuration_preparation.py capture_console_turn_configuration_owned.current)"),
    ("Chat/console_configuration_preparation.py", "capture_console_turn_configuration_owned", "capture"): (
        RETIRES_OWN_HANDLE, "capture holds operation_owned_connection on each source database for its store reads (Chat/console_configuration_preparation.py capture_console_turn_configuration_owned.capture)"),
    ("Chat/console_configuration_preparation.py", "capture_console_turn_configuration_owned", "lambda: (resolve_turn_tool_policy_profile_id(app, session.workspace_id), resolve_turn_persona_policy_rules(app, session))"): (
        RETIRES_OWN_HANDLE, "get_workspace reads the registry under operation_owned_connection (Workspaces/registry_service.py get_workspace); get_persona_profile reads memory (Chat/console_turn_context.py)"),
    ("Chat/console_library_preparation.py", "retry_searches_library", "lambda: None"): (
        NO_STORE_HANDLE, "a no-op source validator"),
    ("Chat/console_ordinary_tree.py", "admit_ordinary_turn", "tree.check"): (
        NO_STORE_HANDLE, "a source validator: identity checks on objects in memory, no store read (Agents/ordinary_tree.py OrdinaryTurn.check)"),
    ("Chat/console_ordinary_tree.py", "admit_ordinary_turn", "worker_guard(controller._agent_bridge)(capture)"): (
        RETIRES_OWN_HANDLE, "worker_guard closes each worker database handle the call opened (Agents/activation.py worker_guard)"),
    ("Chat/console_ordinary_tree.py", "admit_ordinary_turn", "worker_guard(controller._agent_bridge)(lambda: _capture_maximum(tree))"): (
        RETIRES_OWN_HANDLE, "worker_guard closes each worker database handle the call opened (Agents/activation.py worker_guard)"),
    ("Chat/console_plugin_hook_preparation.py", "_Preparation.resolve_compaction_mcp", "publication_current"): (
        NO_STORE_HANDLE, "a source validator: identity checks on objects in memory, no store read (Chat/console_plugin_hook_preparation.py resolve_compaction_mcp.publication_current)"),
    ("Chat/console_plugin_hook_preparation.py", "_Preparation.resolve_compaction_mcp", "publisher.permission_owner"): (
        NO_STORE_HANDLE, "loads the MCP permission JSON store, not ChaChaNotes or Media (MCP/console_snapshot.py permission_owner)"),
    ("Chat/console_prompt_mixin_service.py", "ConsolePromptMixinService.retry_snapshot", "callback"): (
        RETIRES_OWN_HANDLE, "get_conversation_mixin_attempt reads under operation_owned_connection (Chat/chat_persistence_service.py get_conversation_mixin_attempt)"),
    ("Chat/console_prompt_mixin_service.py", "ConsolePromptMixinService.retry_snapshot", "current"): (
        NO_STORE_HANDLE, "a source validator: identity checks on objects in memory, no store read (Chat/console_prompt_mixin_service.py retry_snapshot.current)"),
    ("Chat/console_received_dispatch.py", "capture_received_library_policy", "current_library"): (
        NO_STORE_HANDLE, "a source validator: identity checks on objects in memory, no store read (Chat/console_received_dispatch.py capture_received_library_policy.current_library)"),
    ("Chat/console_runtime.py", "ConsoleRuntime.ensure_activity_hydration.hydrate", "lambda: None"): (
        NO_STORE_HANDLE, "a no-op source validator"),
    ("Chat/console_runtime.py", "ConsoleRuntime.ensure_activity_hydration.hydrate", "read_receipts"): (
        RETIRES_OWN_HANDLE, "read_receipts holds operation_owned_connection on AgentRuns and ChaChaNotes (Chat/console_runtime.py ensure_activity_hydration.read_receipts)"),
    ("Chat/console_workflow_preparation.py", "_PreparedWorkflowReply.close", "close_unused"): (
        RETIRES_OWN_HANDLE, "_read runs it inside owned_goal_storage, operation_owned_connection on each goal database (Agents/activation.py owned_goal_storage)"),
    ("Chat/console_workflow_preparation.py", "_PreparedWorkflowReply.run_planning", "invoke"): (
        RETIRES_OWN_HANDLE, "invoke runs inside owned_goal_storage and _planning_storage_return (Chat/console_workflow_preparation.py run_planning.invoke)"),
    ("Chat/console_received_dispatch.py", "resolve_received_provider", "current_gateway"): (
        NO_STORE_HANDLE, "a source validator: identity checks on objects in memory, no store read (Chat/console_received_dispatch.py resolve_received_provider.current_gateway)"),
    ("Chat/console_tool_surface_preview.py", "owned_preflight_tool_surface", "current"): (
        NO_STORE_HANDLE, "a source validator: identity checks on objects in memory, no store read (Chat/console_tool_surface_preview.py owned_preflight_tool_surface.current)"),
    ("Chat/console_workflow_preparation.py", "_PreparedWorkflowReply._read_planning", "self._planning_return_source"): (
        NO_STORE_HANDLE, "a source validator: identity checks on objects in memory, no store read (Chat/console_workflow_preparation.py _planning_return_source)"),
    ("Chat/console_workflow_preparation.py", "_PreparedWorkflowReply.run_planning", "self._planning_return_source"): (
        NO_STORE_HANDLE, "a source validator: identity checks on objects in memory, no store read (Chat/console_workflow_preparation.py _planning_return_source)"),
    ("Chat/console_workflow_runs.py", "_accept_remaining_workflow_phase", "settle_unused"): (
        RETIRES_OWN_HANDLE, "settle_unused runs inside owned_goal_storage and _remaining_storage_return (Chat/console_workflow_runs.py _accept_remaining_workflow_phase.settle_unused)"),
    ("Chat/console_workflow_runs.py", "_accept_remaining_workflow_phase", "originals"): (
        NO_STORE_HANDLE, "a source validator: identity checks on objects in memory, no store read (Chat/console_workflow_runs.py _accept_remaining_workflow_phase.originals)"),
    ("Chat/console_workflow_runs.py", "ConsoleWorkflowCoordinator._accounting", "invoke"): (
        RETIRES_OWN_HANDLE, "invoke runs inside _remaining_storage_return, which refuses the call unless every source database's worker handle is back to the one it started with (Chat/console_workflow_runs.py _remaining_storage_return)"),
    ("Chat/console_workflow_runs.py", "ConsoleWorkflowCoordinator._accounting", "lambda: _quiescence_source(cell)"): (
        NO_STORE_HANDLE, "a source validator: identity checks on objects in memory, no store read (Chat/console_workflow_runs.py _quiescence_source)"),
    ("MCP/console_snapshot.py", "capture_console_effective_states", "lambda: captured.permission_call(lambda owner: captured.effective_reader(tools, profile_id=profile_id, _captured_permission_store=owner, _captured_execution_log=captured.log_owner))"): (
        NO_STORE_HANDLE, "reads the MCP permission store and execution log, not ChaChaNotes or Media (MCP/console_snapshot.py capture_console_effective_states)"),
    ("MCP/local_control_service.py", "LocalMCPControlService.execute_tool", "self._admit_builtin_tool"): (
        NO_STORE_HANDLE, "MCP tool governance over the LocalMCPStore, not ChaChaNotes or Media (MCP/local_control_service.py _admit_builtin_tool)"),
    ("MCP/local_control_service.py", "LocalMCPControlService.execute_tool", "self._record_runtime_activity"): (
        NO_STORE_HANDLE, "records runtime activity in the LocalMCPStore, not ChaChaNotes or Media (MCP/local_control_service.py _record_runtime_activity)"),
    ("UI/Console_Modules/character.py", "ConsoleCharacterController._apply_console_character_choice_async", "lambda: None"): (
        NO_STORE_HANDLE, "a no-op source validator"),
    ("UI/Console_Modules/character.py", "ConsoleCharacterController._apply_console_character_choice_async", "owned_fetch"): (
        RETIRES_OWN_HANDLE, "owned_fetch reads under operation_owned_connection and core_operation (UI/Console_Modules/character.py _apply_console_character_choice_async.owned_fetch)"),
    ("UI/Console_Modules/console_browser_read.py", "_StockBrowserRead.run", "partial(self._read_pair, kwargs_pair)"): (
        RETIRES_OWN_HANDLE, "_read_pair retires the handle it created (_retire_created_handle) before returning (UI/Console_Modules/console_browser_read.py _StockBrowserRead._read_pair)"),
    ("UI/Console_Modules/console_browser_read.py", "_StockBrowserRead.run", "self.require_source_current"): (
        NO_STORE_HANDLE, "a source validator: identity checks on objects in memory, no store read (UI/Console_Modules/console_browser_read.py require_source_current)"),
    ("UI/Console_Modules/tools_inspector_wiring.py", "ensure_tools_controller._dispatch_gather._gather_worker", "_require_current"): (
        NO_STORE_HANDLE, "a source validator: identity checks on objects in memory, no store read (UI/Console_Modules/tools_inspector_wiring.py _dispatch_gather._require_current)"),
    ("UI/Console_Modules/tools_inspector_wiring.py", "ensure_tools_controller._dispatch_gather._gather_worker", "lambda: _resolve_service_inputs(app=app, session_copy=session_copy, registry=registry, persona_svc=persona_svc, skills_svc=skills_svc, ephemeral=ephemeral, library_allowed=library_allowed, direct_lib=direct_lib, **runtime_surface_hints)"): (
        RETIRES_OWN_HANDLE, "_resolve_service_inputs holds operation_owned_connection on the registry and persona databases (UI/Console_Modules/tools_inspector_wiring.py _resolve_service_inputs)"),
    ("UI/Console_Modules/workspace.py", "ConsoleWorkspaceController._read_owned_workspace_availability", "current"): (
        NO_STORE_HANDLE, "a source validator: identity checks on objects in memory, no store read (UI/Console_Modules/workspace.py _read_owned_workspace_availability.current)"),
    ("UI/Console_Modules/workspace.py", "ConsoleWorkspaceController._read_owned_workspace_availability", "read_captured_availability"): (
        RETIRES_OWN_HANDLE, "read_captured_availability reads under operation_owned_connection and core_operation (UI/Console_Modules/workspace.py _read_owned_workspace_availability)"),
    # Research Radar.
    ("Subscriptions/radar_collection.py", "collect", "_load"): (
        OTHER_STORE_OUT_OF_SCOPE, "uses the Subscriptions DB, and run_db_off_loop closes that DB's worker connection after the call (Subscriptions/db_offload.py run_and_close)"),
    ("Subscriptions/radar_collection.py", "collect.request", "RadarStore(db).authorized"): (
        OTHER_STORE_OUT_OF_SCOPE, "uses the Subscriptions DB, and run_db_off_loop closes that DB's worker connection after the call (Subscriptions/db_offload.py run_and_close)"),
    ("Subscriptions/radar_collection.py", "collect", "_commit"): (
        OTHER_STORE_OUT_OF_SCOPE, "uses the Subscriptions DB, and run_db_off_loop closes that DB's worker connection after the call (Subscriptions/db_offload.py run_and_close)"),
    ("UI/Watchlists_Modules/radar_dialog.py", "RadarDialog._write", "RadarStore(db).edit"): (
        OTHER_STORE_OUT_OF_SCOPE, "uses the Subscriptions DB, and run_db_off_loop closes that DB's worker connection after the call (Subscriptions/db_offload.py run_and_close)"),
    ("UI/Watchlists_Modules/radar_dialog.py", "RadarDialog._write", "radar.save_watch"): (
        OTHER_STORE_OUT_OF_SCOPE, "uses the Subscriptions DB, and run_db_off_loop closes that DB's worker connection after the call (Subscriptions/db_offload.py run_and_close)"),
    ("Subscriptions/radar_review.py", "ReviewSession.compare", "retrieve"): (
        NO_STORE_HANDLE, "ranks paper and excerpt text already in memory, no store read (Subscriptions/radar_review.py retrieve)"),
}


@pytest.fixture(scope="module")
def census() -> list[OffloadSite]:
    return scan_package()


def _key(site: OffloadSite) -> tuple[str, str, str]:
    return (site.path.removeprefix("tldw_chatbook/"), site.qualname, site.callable)


def test_every_store_offload_is_wrapped_or_allowlisted(census):
    """AC#1/#2: a bare executor offload of ChaChaNotes or Media fails the census.

    Wrap the callable: ``await asyncio.to_thread(run_finite_local_worker, fn,
    *args)`` (import it inside the function), ``run_worker(partial(
    run_finite_local_worker, fn, ...), thread=True)`` (the same for
    ``run_exclusive_worker``), or a ``@work(thread=True)``
    body that runs ``run_finite_local_worker(self._x_sync, ...)``. Allowlist
    only a callable that retires its own handle or a quit path, with its reason.
    """
    unlisted = [
        f"{site.path}:{site.lineno} {site.qualname}: {site.callable} "
        f"(names {', '.join(site.markers)})"
        for site in census
        if site.markers
        and not site.wrapped
        and not site.forwards
        and _key(site) not in ALLOWLIST
    ]
    assert unlisted == [], (
        "bare executor offloads of the app's ChaChaNotes/Media store leave a "
        "pool-thread lease that a backup's local pause cannot drain "
        "(TASK-34100.16.1.5):\n" + "\n".join(unlisted)
    )


def stale_allowlist_entries(
    allowlist: dict[tuple[str, str, str], tuple[str, str]],
    bare: set[tuple[str, str, str]],
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """Entries that match no bare store offload: (must fail, may lapse).

    See ``EXACT_REASONS``.
    """
    unmatched = sorted(set(allowlist) - bare)
    failing = [key for key in unmatched if allowlist[key][0] in EXACT_REASONS]
    lapsed = [key for key in unmatched if allowlist[key][0] not in EXACT_REASONS]
    return failing, lapsed


def test_every_allowlist_entry_matches_a_bare_store_offload(census):
    """A stale claim fails: wrapped, renamed or removed sites leave the list.

    A lapsed false-positive row (``NO_STORE_HANDLE``,
    ``OTHER_STORE_OUT_OF_SCOPE``) only warns; delete it when you see it.
    """
    bare = {
        _key(site) for site in census if site.markers and not site.wrapped and not site.forwards
    }
    failing, lapsed = stale_allowlist_entries(ALLOWLIST, bare)
    if lapsed:
        warnings.warn(
            f"false-positive allowlist rows the census no longer flags: {lapsed}",
            stacklevel=1,
        )
    assert failing == [], (
        f"retires-own-handle / not-user-reachable rows that match no bare store "
        f"offload: {failing}"
    )


def test_only_a_retiring_or_unreachable_entry_must_match_exactly():
    """Code review of r2: the stale check failed on any lapsed entry.

    A row that says the callable retires its own handle, or runs only on a
    quit path, is a claim about one site, so it must still match a bare store
    offload. A census false positive (no store handle, or another store this
    task does not cover) lapses when the census stops flagging that site;
    it is reported, not failed.
    """
    allowlist = {
        ("a.py", "f", "retire"): (RETIRES_OWN_HANDLE, "closes its connection"),
        ("a.py", "f", "quit"): (NOT_USER_REACHABLE, "the quit path only"),
        ("a.py", "f", "pure"): (NO_STORE_HANDLE, "pure planning in memory"),
        ("a.py", "f", "subs"): (OTHER_STORE_OUT_OF_SCOPE, "reads the Subscriptions DB"),
        ("a.py", "f", "live"): (RETIRES_OWN_HANDLE, "closes its connection"),
    }

    failing, lapsed = stale_allowlist_entries(allowlist, {("a.py", "f", "live")})

    assert failing == [("a.py", "f", "quit"), ("a.py", "f", "retire")]
    assert lapsed == [("a.py", "f", "pure"), ("a.py", "f", "subs")]


def test_every_allowlist_entry_names_a_permitted_reason():
    bad = {
        key: value
        for key, value in ALLOWLIST.items()
        if value[0] not in REASONS or len(value[1].strip()) < 10
    }
    assert bad == {}


def test_census_runs_on_every_product_pull_request():
    """Review r2 R2-5: a PR into dev runs only its light tier.

    The census is one of the contracts ``scripts/ci/tier_policy.py`` adds for
    every changed product module (``SUBSYSTEM_TESTS``; ``select_changes`` takes
    the FIRST key a path starts with). Every module under ``tldw_chatbook/``
    must land on a key listing it, or a PR adding a bare offload there passes
    its checks and turns dev red after the merge. Loaded by path, stdlib only.
    """
    import importlib.util

    repo = PACKAGE.parent
    spec = importlib.util.spec_from_file_location(
        "tier_policy_for_store_offload_census", repo / "scripts" / "ci" / "tier_policy.py"
    )
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    this_file = Path(__file__).resolve().relative_to(repo).as_posix()

    assert policy.BARE_STORE_OFFLOAD_CENSUS == this_file
    unselected = []
    for path in sorted(PACKAGE.rglob("*.py")):
        relative = path.relative_to(repo).as_posix()
        key = next((k for k in policy.SUBSYSTEM_TESTS if relative.startswith(k)), None)
        if key is None or this_file not in policy.SUBSYSTEM_TESTS[key]:
            unselected.append((relative, key))
    assert not unselected, (
        f"{len(unselected)} modules select no store-offload census on dev PRs, "
        f"e.g. {unselected[:5]}"
    )


def test_census_fails_on_a_module_this_interpreter_cannot_parse(tmp_path):
    """Never skip a module: the 2026-11-28 count lost 19 rows that way."""
    package = tmp_path / "tldw_chatbook"
    package.mkdir()
    (package / "ok.py").write_text("import asyncio\n")
    (package / "broken.py").write_text("def f(:\n    pass\n")
    with pytest.raises(SyntaxError):
        scan_package(package)


_PLANTED_BARE = '''
import asyncio
from textual import work

class Planted:
    async def read_notes(self):
        return await asyncio.to_thread(self.app_instance.chachanotes_db.list_notes)

    def start(self):
        self.run_worker(self._load, thread=True, exclusive=True)

    def start_grouped(self):
        self.run_exclusive_worker(self._load, group="planted", thread=True)

    def _load(self):
        return self.app_instance.media_db.get_media_by_id(1)

    async def executor(self):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._load)

    async def drained(self):
        return await _drain_to_thread(self._load, task_name="planted")

    @work(thread=True)
    def decorated(self):
        self.app_instance.chachanotes_db.list_notes()

    async def rename(self):
        db = getattr(self.app_instance, "chachanotes_db", None)

        async def _run():
            def _write():
                db.update_conversation("c", {"title": "t"}, expected_version=1)

            await asyncio.to_thread(_write)

        await _run()
'''


def test_census_flags_planted_bare_store_offloads():
    """RED for the scanner: every offload shape is found and flagged bare."""
    sites = scan_source(_PLANTED_BARE, "tldw_chatbook/planted.py")
    flagged = {(s.qualname, s.callable) for s in sites if s.markers and not s.wrapped}
    assert flagged == {
        ("Planted.read_notes", "self.app_instance.chachanotes_db.list_notes"),
        ("Planted.start", "self._load"),
        ("Planted.start_grouped", "self._load"),
        ("Planted.executor", "self._load"),
        ("Planted.drained", "self._load"),
        ("Planted.decorated", "@work(thread=True)"),
        ("Planted.rename._run", "_write"),
    }


_PLANTED_WRAPPED = '''
import asyncio
from functools import partial
from textual import work
from tldw_chatbook.Backup_Recovery import participants
from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

class Planted:
    async def read_notes(self):
        return await asyncio.to_thread(
            run_finite_local_worker, self.app_instance.chachanotes_db.list_notes
        )

    async def read_attribute(self):
        return await asyncio.to_thread(
            participants.run_finite_local_worker, self.app_instance.media_db.get_media_by_id, 1
        )

    def start(self):
        self.run_worker(partial(run_finite_local_worker, self._load), thread=True)

    def start_grouped(self):
        self.run_exclusive_worker(
            partial(run_finite_local_worker, self._load), group="planted", name="load", thread=True
        )

    def _load(self):
        return self.app_instance.media_db.get_media_by_id(1)

    async def executor(self):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, run_finite_local_worker, self._load)

    async def drained(self):
        return await _drain_to_thread(run_finite_local_worker, self._load, task_name="p")

    @work(thread=True)
    def decorated(self):
        run_finite_local_worker(self._decorated_sync)

    def _decorated_sync(self):
        self.app_instance.chachanotes_db.list_notes()
'''


def test_census_accepts_each_finite_wrapper_form():
    sites = scan_source(_PLANTED_WRAPPED, "tldw_chatbook/planted.py")
    assert len(sites) == 7
    assert all(site.markers for site in sites), sites
    assert [s for s in sites if not s.wrapped] == []


_PLANTED_NOT_STORE = '''
import asyncio
from pathlib import Path

class Planted:
    async def export(self):
        db = self.app_instance.chachanotes_db
        target = Path("/tmp") / "x"
        await asyncio.to_thread(target.write_bytes, b"data")

    async def dreams(self, deps):
        chacha = deps.chachanotes_db_getter()
        dreams_db = deps.dreams_db
        await asyncio.to_thread(dreams_db.prune_seen)

    async def error_only(self, service):
        try:
            await asyncio.to_thread(service.quick_note_receipts)
        except CharactersRAGDBError:
            pass
'''


def test_census_drops_offloads_that_reach_no_store():
    """Precision: file I/O, another store's receiver, an exception class name."""
    sites = scan_source(_PLANTED_NOT_STORE, "tldw_chatbook/planted.py")
    assert len(sites) == 3
    assert [s for s in sites if s.markers] == []


def test_census_reads_store_methods_and_private_methods_across_modules(tmp_path):
    """Found live (g24 base run): both offloads kept a ChaChaNotes lease.

    ``admission.database.get_local_authority_id`` reaches the store only
    through a parameter, and ``self._character._console_character_picker_options``
    is a method of another module's class. A method defined only on a store
    class names the store; a private method defined once in the package
    resolves across modules. A one-word store method reads as a variable.
    """
    package = tmp_path / "tldw_chatbook"
    (package / "DB").mkdir(parents=True)
    (package / "DB" / "store.py").write_text(
        "class CharactersRAGDB:\n"
        "    def get_local_authority_id(self):\n        return 'a'\n"
        "    def learning(self):\n        return 1\n"
    )
    (package / "controller.py").write_text(
        "class Controller:\n"
        "    def _picker_options(self):\n"
        "        return self._character_db_accessor().get_local_authority_id()\n"
    )
    (package / "screen.py").write_text(
        "import asyncio\n"
        "async def admit(admission):\n"
        "    return await asyncio.to_thread(admission.database.get_local_authority_id)\n"
        "class Screen:\n"
        "    async def pick(self):\n"
        "        return await asyncio.to_thread(self._controller._picker_options)\n"
        "    async def learn(self, store):\n"
        "        return await asyncio.to_thread(store.learning)\n"
    )

    sites = {site.qualname: site for site in scan_package(package)}

    assert STORE_METHOD in sites["admit"].markers
    assert sites["Screen.pick"].markers
    assert sites["Screen.learn"].markers == ()


_PLANTED_HOLES = '''
import asyncio
from asyncio import to_thread
from asyncio import to_thread as off_thread
from functools import partial
from textual import work
from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker

class Planted:
    async def name_form(self):
        return await to_thread(self.app_instance.chachanotes_db.list_notes)

    async def alias_form(self):
        return await off_thread(self.app_instance.media_db.get_media_by_id, 1)

    async def local_forwarder(self):
        def _off(func):
            return asyncio.to_thread(func)

        await _off(self.app_instance.chachanotes_db.list_notes)
        await _off(partial(run_finite_local_worker, self.app_instance.chachanotes_db.list_notes))

    async def _run_io(self, operation, /, *args, **kwargs):
        call = partial(operation, *args, **kwargs)
        return await asyncio.to_thread(call)

    async def fork(self):
        await self._run_io(self.app_instance.chachanotes_db.add_conversation, {})
        await self._run_io(run_finite_local_worker, self.app_instance.chachanotes_db.add_conversation, {})

    async def toggle(self, cid):
        marks_service = getattr(self.app_instance, "conversation_local_marks_service")

        def _toggle():
            marks_service.star_conversation(cid)

        await asyncio.to_thread(_toggle)

    @work(thread=True)
    def half_wrapped(self):
        self.app_instance.chachanotes_db.list_notes()
        run_finite_local_worker(self._noop)

    @work(thread=True)
    def wrapped_with_eager_read(self):
        run_finite_local_worker(self._noop, self.app_instance.chachanotes_db.list_notes())

    def _noop(self, *args):
        return None

    def start(self, flag):
        self.run_worker(self._load, thread=flag)

    def _load(self):
        return self.app_instance.media_db.get_media_by_id(1)
'''


def test_census_flags_the_shapes_review_r1_found_unseen():
    """Review r1 (F2, F3, F6, g24-TE-4): each shape slipped past the census.

    A bare ``to_thread`` name imported from asyncio; a forwarder whose callable
    is its own parameter (judged at each call site, by the argument it is
    handed); a store service reached through its app wiring attribute; a
    ``@work`` body that calls the wrapper but also reads the store itself (or
    evaluates a read as the wrapper's argument, on the worker thread); and a
    ``run_worker`` whose ``thread=`` is not a literal.
    """
    sites = scan_source(_PLANTED_HOLES, "tldw_chatbook/planted.py")
    flagged = {
        (s.qualname, s.callable) for s in sites if s.markers and not s.wrapped and not s.forwards
    }
    assert flagged == {
        ("Planted.name_form", "self.app_instance.chachanotes_db.list_notes"),
        ("Planted.alias_form", "self.app_instance.media_db.get_media_by_id"),
        ("Planted.local_forwarder", "self.app_instance.chachanotes_db.list_notes"),
        ("Planted.fork", "self.app_instance.chachanotes_db.add_conversation"),
        ("Planted.toggle", "_toggle"),
        ("Planted.half_wrapped", "@work(thread=True)"),
        ("Planted.wrapped_with_eager_read", "@work(thread=True)"),
        ("Planted.start", "self._load"),
    }
    forwarder_bodies = {(s.qualname, s.callable) for s in sites if s.forwards}
    assert forwarder_bodies == {
        ("Planted.local_forwarder._off", "func"),
        ("Planted._run_io", "call"),
    }
    wrapped = {(s.qualname, s.callable) for s in sites if s.wrapped}
    assert (
        "Planted.local_forwarder",
        "partial(run_finite_local_worker, self.app_instance.chachanotes_db.list_notes)",
    ) in wrapped
    assert ("Planted.fork", "run_finite_local_worker") in wrapped


def test_census_reads_a_service_built_over_a_store(tmp_path):
    """Review r1 F2: a service that holds the store reaches it through ``self.db``.

    ``ConversationLocalMarksService(db: Any)`` names no store, but the app builds
    it over ChaChaNotes. A constructor argument that reaches a store marks the
    parameter, the instance attribute it is kept in, and the app attribute the
    service is wired to.
    """
    package = tmp_path / "tldw_chatbook"
    package.mkdir()
    (package / "marks.py").write_text(
        "class MarksStore:\n"
        "    def __init__(self, db):\n"
        "        self.db = db\n"
        "    def pin_conversation(self, cid):\n"
        "        with self.db.transaction() as cursor:\n"
        "            cursor.execute('x', (cid,))\n"
    )
    (package / "wiring.py").write_text(
        "from .marks import MarksStore\n"
        "class App:\n"
        "    def wire(self):\n"
        "        trace_db = getattr(self, 'chachanotes_db', None)\n"
        "        self.pinned_marks = MarksStore(trace_db) if trace_db is not None else None\n"
    )
    (package / "screen.py").write_text(
        "import asyncio\n"
        "class Screen:\n"
        "    async def pin(self, service, cid):\n"
        "        return await asyncio.to_thread(service.pin_conversation, cid)\n"
        "    async def pin_through_app(self, cid):\n"
        "        marks = self.app_instance.pinned_marks\n"
        "        return await asyncio.to_thread(lambda: marks.refresh(cid))\n"
        "    async def unrelated(self, path):\n"
        "        return await asyncio.to_thread(path.read_text)\n"
    )

    sites = {site.qualname: site for site in scan_package(package)}

    assert sites["Screen.pin"].markers
    assert sites["Screen.pin_through_app"].markers
    assert sites["Screen.unrelated"].markers == ()


def _flagged_bare(root: Path) -> set[tuple[str, str]]:
    return {
        (site.qualname, site.callable)
        for site in scan_package(root)
        if site.markers and not site.wrapped and not site.forwards
    }


def test_census_reads_a_store_held_in_a_snapshot_field(tmp_path):
    """Review r2 R2-1 (Persona Reactions): the store rides in a dataclass.

    ``_PersonaSharedVisualIdentityAuthorSnapshot(db=db, ...)`` is built from
    ``chachanotes_db``; the offloads read ``snapshot.db`` through an annotated
    parameter, and ``state.snapshot.db`` through an annotated attribute
    holding a second dataclass. ``snapshot.local_service`` came from the app's
    scope service, whose ``local_service`` holds a service over the store.
    Another field of the same snapshot is no store.
    """
    package = tmp_path / "tldw_chatbook"
    package.mkdir()
    (package / "state.py").write_text(
        "import dataclasses\n"
        "@dataclasses.dataclass(frozen=True, slots=True)\n"
        "class AuthorSnapshot:\n"
        "    db: object\n"
        "    local_service: object\n"
        "    persona_id: str\n"
        "@dataclasses.dataclass(slots=True)\n"
        "class AuthoringState:\n"
        "    snapshot: AuthorSnapshot\n"
        "    candidate: object\n"
    )
    (package / "services.py").write_text(
        "class LocalService:\n"
        "    def __init__(self, db):\n"
        "        self.db = db\n"
        "class ScopeService:\n"
        "    def __init__(self, *, local_service):\n"
        "        self.local_service = local_service\n"
        "class App:\n"
        "    def wire(self):\n"
        "        self.local_persona_service = LocalService(self.chachanotes_db)\n"
        "        self.persona_scope_service = ScopeService(\n"
        "            local_service=self.local_persona_service\n"
        "        )\n"
    )
    (package / "helpers.py").write_text(
        "def capture_authority(local_service, persona_id):\n"
        "    return local_service.read(persona_id)\n"
        "def capture(db, persona_id):\n"
        "    return db.execute_query('x', (persona_id,))\n"
        "def publish_candidate(db, candidate):\n"
        "    return db.execute_query('y', (candidate,))\n"
    )
    (package / "screen.py").write_text(
        "import asyncio\n"
        "from .helpers import capture, capture_authority, publish_candidate\n"
        "from .state import AuthorSnapshot, AuthoringState\n"
        "class Screen:\n"
        "    def __init__(self):\n"
        "        self._authoring: AuthoringState | None = None\n"
        "    def _snapshot(self) -> AuthorSnapshot | None:\n"
        "        db = getattr(self.app_instance, 'chachanotes_db', None)\n"
        "        scope = getattr(self.app_instance, 'persona_scope_service', None)\n"
        "        local_service = getattr(scope, 'local_service', None)\n"
        "        return AuthorSnapshot(db=db, local_service=local_service, persona_id='p')\n"
        "    async def recheck(self, snapshot: AuthorSnapshot):\n"
        "        return await asyncio.to_thread(capture, snapshot.db, snapshot.persona_id)\n"
        "    async def recheck_authority(self, snapshot: AuthorSnapshot):\n"
        "        return await asyncio.to_thread(\n"
        "            capture_authority, snapshot.local_service, snapshot.persona_id\n"
        "        )\n"
        "    async def publish(self):\n"
        "        state = self._authoring\n"
        "        return await _drain_to_thread(\n"
        "            publish_candidate, state.snapshot.db, state.candidate, task_name='x'\n"
        "        )\n"
        "    async def unrelated(self, snapshot: AuthorSnapshot):\n"
        "        return await asyncio.to_thread(len, snapshot.persona_id)\n"
    )

    assert _flagged_bare(package) == {
        ("Screen.recheck", "capture"),
        ("Screen.recheck_authority", "capture_authority"),
        ("Screen.publish", "publish_candidate"),
    }


def test_census_reads_a_forwarder_through_a_copied_context(tmp_path):
    """Review r2 R2-2 (Console delete): ``run_durable_off_loop(database, call,
    ...)`` offloads ``partial(copy_context().run, call)``. A context's ``run``
    is transparent: the forwarder's callers are judged by what they hand it,
    and ``partial(copy_context().run, run_finite_local_worker, call)`` (or
    ``loop.run_in_executor(None, context.run, run_finite_local_worker, f)``)
    is wrapped.
    """
    package = tmp_path / "tldw_chatbook"
    package.mkdir()
    (package / "off.py").write_text(
        "import asyncio, contextvars, functools\n"
        "from typing import Any\n"
        "from .participants import run_finite_local_worker\n"
        "async def run_off(database: Any, call, settle):\n"
        "    loop = asyncio.get_running_loop()\n"
        "    work = loop.run_in_executor(\n"
        "        None, functools.partial(contextvars.copy_context().run, call)\n"
        "    )\n"
        "    return settle(await work, None)\n"
        "async def run_off_context(call):\n"
        "    context = contextvars.copy_context()\n"
        "    loop = asyncio.get_running_loop()\n"
        "    return await loop.run_in_executor(None, context.run, call)\n"
        "async def run_off_wrapped(call):\n"
        "    loop = asyncio.get_running_loop()\n"
        "    return await loop.run_in_executor(\n"
        "        None,\n"
        "        functools.partial(\n"
        "            contextvars.copy_context().run, run_finite_local_worker, call\n"
        "        ),\n"
        "    )\n"
        "async def run_off_context_wrapped(call):\n"
        "    context = contextvars.copy_context()\n"
        "    loop = asyncio.get_running_loop()\n"
        "    return await loop.run_in_executor(\n"
        "        None, context.run, run_finite_local_worker, call\n"
        "    )\n"
    )
    (package / "delete.py").write_text(
        "import functools\n"
        "from .off import run_off, run_off_context, run_off_wrapped, run_off_context_wrapped\n"
        "from .participants import run_finite_local_worker\n"
        "async def delete(app, message_id, settle):\n"
        "    database = getattr(app, 'chachanotes_db', None)\n"
        "    def durable():\n"
        "        return database.soft_delete_message_subtree(message_id)\n"
        "    await run_off(database, durable, settle)\n"
        "async def undo(app, message_id):\n"
        "    database = getattr(app, 'chachanotes_db', None)\n"
        "    def durable():\n"
        "        return database.restore_message_subtree(message_id)\n"
        "    await run_off_context(durable)\n"
        "async def delete_wrapped_at_the_call(app, message_id, settle):\n"
        "    database = getattr(app, 'chachanotes_db', None)\n"
        "    def durable():\n"
        "        return database.soft_delete_message_subtree(message_id)\n"
        "    await run_off(database, functools.partial(run_finite_local_worker, durable), settle)\n"
        "async def delete_wrapped_inside(app, message_id):\n"
        "    database = getattr(app, 'chachanotes_db', None)\n"
        "    def durable():\n"
        "        return database.soft_delete_message_subtree(message_id)\n"
        "    await run_off_wrapped(durable)\n"
        "    await run_off_context_wrapped(durable)\n"
    )
    (package / "participants.py").write_text(
        "def run_finite_local_worker(function, /, *args, **kwargs):\n"
        "    return function(*args, **kwargs)\n"
    )

    sites = scan_package(package)
    flagged = {
        (s.qualname, s.callable)
        for s in sites
        if s.markers and not s.wrapped and not s.forwards
    }
    assert flagged == {("delete", "durable"), ("undo", "durable")}
    assert {(s.qualname, s.callable) for s in sites if s.forwards} == {
        ("run_off", "functools.partial(contextvars.copy_context().run, call)"),
        ("run_off_context", "call"),
    }
    wrapped = {s.qualname for s in sites if s.wrapped}
    assert {"run_off_wrapped", "run_off_context_wrapped"} <= wrapped


def test_census_reads_a_controller_service_repository_chain(tmp_path):
    """Review r2 R2-3 (Library character repair) and R2-4 (Buddy review).

    The dialog offloads ``self.controller.load_refresh``; the controller holds
    a Protocol-typed service; the app builds that service, a repository over
    ChaChaNotes inside it, from ``chachanotes_db``. ``repair_candidates`` and
    ``is_current`` are each defined more than once, so no single definition
    names the store: the chain of constructor arguments does. A Buddy review
    holds a snapshot a reader built from a repository over the store.
    """
    package = tmp_path / "tldw_chatbook"
    package.mkdir()
    (package / "repo.py").write_text(
        "from typing import Protocol\n"
        "class SearchRepository:\n"
        "    def __init__(self, database):\n"
        "        self._database = database\n"
        "    def repair_candidates(self, key):\n"
        "        with self._database.transaction() as connection:\n"
        "            return connection.execute('x', (key,)).fetchall()\n"
        "class NavigationService:\n"
        "    def __init__(self, database):\n"
        "        self._repository = SearchRepository(database)\n"
        "    def repair_candidates(self, key):\n"
        "        return self._repository.repair_candidates(key)\n"
        "class RepairService(Protocol):\n"
        "    def repair_candidates(self, key): ...\n"
        "class Snapshot:\n"
        "    def __init__(self, current):\n"
        "        self._current = current\n"
        "    def is_current(self):\n"
        "        return self._current()\n"
        "class Archive:\n"
        "    def is_current(self):\n"
        "        return True\n"
        "def read_saved(repository, persona_id):\n"
        "    return Snapshot(lambda: repository.repair_candidates(persona_id))\n"
    )
    (package / "dialog.py").write_text(
        "import asyncio\n"
        "from typing import Any\n"
        "from .repo import RepairService\n"
        "class RepairController:\n"
        "    def __init__(self, *, service: RepairService):\n"
        "        self._service = service\n"
        "    def load_refresh(self, context):\n"
        "        return self._service.repair_candidates(context)\n"
        "class RepairDialog:\n"
        "    def __init__(self, controller: RepairController, context):\n"
        "        self.controller = controller\n"
        "        self.context = context\n"
        "    async def refresh(self):\n"
        "        return await asyncio.to_thread(self.controller.load_refresh, self.context)\n"
        "    async def title(self):\n"
        "        return await asyncio.to_thread(str, self.context)\n"
        "class ReviewDialog:\n"
        "    def __init__(self, snapshot: Any, *, label: str):\n"
        "        self.snapshot = snapshot\n"
        "        self.label = label\n"
        "    async def source_current(self):\n"
        "        return await asyncio.to_thread(self.snapshot.is_current)\n"
        "    async def shout(self):\n"
        "        return await asyncio.to_thread(self.label.upper)\n"
    )
    (package / "nav.py").write_text(
        "import asyncio\n"
        "from .dialog import RepairController, RepairDialog, ReviewDialog\n"
        "from .repo import NavigationService, SearchRepository, read_saved\n"
        "from .participants import run_finite_local_worker\n"
        "def present(screen, context):\n"
        "    database = getattr(screen.app_instance, 'chachanotes_db', None)\n"
        "    service = NavigationService(database)\n"
        "    controller = RepairController(service=service)\n"
        "    screen.app.push_screen(RepairDialog(controller, context))\n"
        "async def review(app):\n"
        "    db = getattr(app, 'chachanotes_db', None)\n"
        "    snapshot = await asyncio.to_thread(\n"
        "        run_finite_local_worker, read_saved, SearchRepository(db), 'p'\n"
        "    )\n"
        "    app.push_screen(ReviewDialog(snapshot, label='Buddy'))\n"
    )
    (package / "participants.py").write_text(
        "def run_finite_local_worker(function, /, *args, **kwargs):\n"
        "    return function(*args, **kwargs)\n"
    )

    assert _flagged_bare(package) == {
        ("RepairDialog.refresh", "self.controller.load_refresh"),
        ("ReviewDialog.source_current", "self.snapshot.is_current"),
    }


def test_buddy_persona_and_source_reads_share_one_convention():
    """Code review of r2: one wrapping convention for the same read.

    Buddy management wrapped ``self._persona_label`` for a saved binding but
    not for a live session, and Petdex review wrapped ``source.is_current``
    while Buddy's Petdex review did not. Every offload of a Persona read or a
    Petdex source guard here now runs through ``run_finite_local_worker``:
    the reads are opaque service and guard calls, and the wrapper retires
    only what a call opened.
    """
    reads = {
        "self._persona_choices",
        "self._persona_label",
        "self._workspace_persona_label",
        "result.source.is_current",
    }
    offloads = {"to_thread", "drain_thread"}
    found: list[tuple[str, int, bool]] = []
    for relative in ("UI/Navigation/buddy_management.py", "Petdex/review.py"):
        tree = ast.parse((PACKAGE / relative).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and _name_of(node.func) in offloads):
                continue
            texts = [ast.unparse(argument) for argument in node.args[:2]]
            if texts and texts[0] in reads:
                found.append((relative, node.lineno, False))
            elif texts[:1] == ["run_finite_local_worker"] and texts[1:] and texts[1] in reads:
                found.append((relative, node.lineno, True))
    assert len(found) >= 7, found
    assert [site for site in found if not site[2]] == []


def test_a_wrapped_textual_worker_keeps_a_name(census):
    """Code review of r2: ``partial(run_finite_local_worker, f)`` has no ``__name__``.

    Textual names a worker ``name or work.__name__``, and the app records a
    failed worker's name as its ``worker_failed`` diagnostic operation. The
    wrap turned Library rechunk's ``_run`` and the speaker renames into
    unnamed workers, so a ``run_worker`` that hands the wrapper a partial
    passes ``name=``. Checked only where an inline ``partial(...)`` is
    ``run_worker``'s first argument; a partial bound to a name first, or
    passed as ``work=``, is not seen.
    """
    unnamed = []
    for path in sorted({site.path for site in census if site.wrapped}):
        tree = ast.parse((PACKAGE.parent / path).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in _RUN_WORKER_NAMES
                and node.args
            ):
                continue
            work = node.args[0]
            if (
                isinstance(work, ast.Call)
                and _name_of(work.func) == "partial"
                and work.args
                and _name_of(work.args[0]) == "run_finite_local_worker"
                and not any(keyword.arg == "name" for keyword in node.keywords)
            ):
                unnamed.append(f"{path}:{node.lineno}")
    assert unnamed == []


def test_module_level_thread_worker_keeps_its_name():
    """Code review of r2: ``.lstrip("<module>.")`` strips a character set.

    A module-level ``@work(thread=True)`` def ``load_stats`` was keyed
    ``ad_stats`` (``l``, ``o`` and ``.`` are all in ``"<module>."``), so its
    allowlist key named no def. A method keeps its class prefix.
    """
    source = (
        "from textual import work\n"
        "@work(thread=True)\n"
        "def load_stats(chachanotes_db):\n"
        "    return chachanotes_db.get_stats()\n"
        "class Screen:\n"
        "    @work(thread=True)\n"
        "    def load_more(self):\n"
        "        return self.app_instance.chachanotes_db.get_stats()\n"
    )

    sites = scan_source(source, "tldw_chatbook/stats.py")

    assert sorted(site.qualname for site in sites) == ["Screen.load_more", "load_stats"]


def test_census_reads_profile_storage_fields(tmp_path):
    """Code review of r2: ADR-250's ``services.storage.chachanotes`` spelling.

    Console ``/doctor`` handed ``services.storage.chachanotes`` to a worker; no
    marker names that spelling, and ``check_integrity`` is defined on more than
    one class. A field annotated with a store class (``ProfileStorage
    .chachanotes: CharactersRAGDB | None``) names the store when read through
    the attribute its holder keeps it under (``ApplicationServices.storage:
    ProfileStorage``), however the holder was reached. Another field of the
    same holder is no store.
    """
    package = tmp_path / "tldw_chatbook"
    package.mkdir()
    (package / "stores.py").write_text(
        "class CharactersRAGDB:\n"
        "    def check_integrity(self):\n        return True\n"
        "class MediaDatabase:\n"
        "    def get_media_by_id(self, media_id):\n        return None\n"
        "class Other:\n"
        "    def check_integrity(self):\n        return True\n"
    )
    (package / "services.py").write_text(
        "from dataclasses import dataclass\n"
        "from .stores import CharactersRAGDB, MediaDatabase\n"
        "@dataclass(frozen=True, slots=True, kw_only=True)\n"
        "class ProfileStorage:\n"
        "    chachanotes: CharactersRAGDB | None = None\n"
        "    media: MediaDatabase | None = None\n"
        "    label: str = ''\n"
        "@dataclass(frozen=True, slots=True, kw_only=True)\n"
        "class ApplicationServices:\n"
        "    storage: ProfileStorage\n"
    )
    (package / "doctor.py").write_text(
        "def run_doctor(*, integrity_fn):\n    return integrity_fn()\n"
        "def integrity_fn(db):\n"
        "    def run():\n        return db.check_integrity()\n"
        "    return run\n"
    )
    (package / "screen.py").write_text(
        "import asyncio\n"
        "from .doctor import integrity_fn, run_doctor\n"
        "class Screen:\n"
        "    async def doctor(self):\n"
        "        return await asyncio.to_thread(\n"
        "            run_doctor,\n"
        "            integrity_fn=integrity_fn(self.app_instance.services.storage.chachanotes),\n"
        "        )\n"
        "    async def media(self):\n"
        "        storage = self.app_instance.services.storage\n"
        "        return await asyncio.to_thread(storage.media.get_media_by_id, 1)\n"
        "    async def label(self):\n"
        "        return await asyncio.to_thread(str, self.app_instance.services.storage.label)\n"
    )

    assert _flagged_bare(package) == {
        ("Screen.doctor", "run_doctor"),
        ("Screen.media", "storage.media.get_media_by_id"),
    }


# Research's WorkspaceDB offloads (review r1 g24-TE-3). WorkspaceDB is a
# finite-worker store too (DB/Workspace_DB.py), but the census above names
# ChaChaNotes and Media only, so a reverted Research wrap passed every test but
# one. Nearly every offload in these two modules reaches WorkspaceDB, so each
# must be wrapped unless it is listed here with its reason.
RESEARCH_MODULES: tuple[str, ...] = (
    "Research_Workspace/local_adapter.py",
    "UI/Screens/research_workspace_screen.py",
)
# Every offload in Research_Workspace/local_adapter.py goes through call_local
# (runtime_producer_lifetime.call_research_local), which wraps it itself.
RESEARCH_EXEMPT: dict[tuple[str, str, str], str] = {
    ("UI/Screens/research_workspace_screen.py", "ResearchWorkspaceScreen._apply_catalog_state", "self.overlay_store.load"):
        "the presentation overlay is a file store (Research_Workspace/overlay_store.py)",
    ("UI/Screens/research_workspace_screen.py", "ResearchWorkspaceScreen._reload_overlay_after_conflict", "store.load"):
        "the presentation overlay is a file store (Research_Workspace/overlay_store.py)",
    ("UI/Screens/research_workspace_screen.py", "ResearchWorkspaceScreen._save_overlay_preferences", "store.save"):
        "the presentation overlay is a file store (Research_Workspace/overlay_store.py)",
    ("UI/Screens/research_workspace_screen.py", "ResearchWorkspaceScreen._download_quick_note", "Path(target).write_text"):
        "writes the exported note file",
    ("UI/Screens/research_workspace_screen.py", "ResearchWorkspaceScreen._submit_intake_request", "staging_store.stage"):
        "paste staging is a file store (Research_Workspace/paste_staging.py)",
    ("UI/Screens/research_workspace_screen.py", "ResearchWorkspaceScreen._submit_intake_request", "self.paste_staging_store.delete"):
        "paste staging is a file store (Research_Workspace/paste_staging.py)",
    ("UI/Screens/research_workspace_screen.py", "ResearchWorkspaceScreen.retry_source_stage.retry", "self.paste_staging_store.delete"):
        "paste staging is a file store (Research_Workspace/paste_staging.py)",
}


def test_research_workspace_offloads_are_wrapped():
    """Every Research offload that is not a file-store call or an owned read retires."""
    sites = [
        site
        for relative in RESEARCH_MODULES
        for site in scan_source(
            (PACKAGE / relative).read_text(encoding="utf-8"), f"tldw_chatbook/{relative}"
        )
    ]
    bare = {_key(site): site for site in sites if not site.wrapped and not site.forwards}
    unlisted = sorted(
        f"{site.path}:{site.lineno} {site.qualname}: {site.callable}"
        for key, site in bare.items()
        if key not in RESEARCH_EXEMPT
    )
    assert unlisted == [], (
        "bare Research offloads keep a WorkspaceDB lease a backup's local pause "
        "cannot drain (TASK-34100.16.1.5):\n" + "\n".join(unlisted)
    )
    assert sorted(set(RESEARCH_EXEMPT) - set(bare)) == [], "stale Research exemptions"
