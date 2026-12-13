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
<executor>, f, ...)``, ``run_worker(f, thread=True)``, a ``@work(thread=True)``
method, or a forwarding helper in ``FORWARDING_HELPERS``. A site is a store
offload when its callable, resolved through the code (a lambda body, a nested
or module-level def, a ``self.``/``cls.`` method, ``functools.partial``'s
arguments, a local binding, a receiver's binding, the offload's own
arguments), or its enclosing function names a marker in ``STORE_MARKERS``.
A store offload must be wrapped (see ``is_finite_wrapped``) or allowlisted in
``ALLOWLIST`` with one of the reasons in ``REASONS``. An allowlist entry that
matches no site fails too, so the list cannot go stale.
"""

from __future__ import annotations

import ast
import re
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
)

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


def _markers_in(text: str, store_methods: frozenset[str] = frozenset()) -> set[str]:
    found: set[str] = set()
    for token in set(_IDENTIFIER.findall(text)):
        if token.endswith(_NOT_A_HANDLE):
            continue
        found.update(marker for marker in STORE_MARKERS if marker in token)
        if token in store_methods:
            found.add(STORE_METHOD)
    return found


# Helpers that forward their first argument to an executor thread. Their own
# body is an offload site too (allowlisted below as a forwarder).
FORWARDING_HELPERS: frozenset[str] = frozenset({"drain_thread", "_drain_to_thread"})

# The finite wrapper. TASK-34100.16.1.5.1 (OPT-96) may add an app-owned
# executor; it extends ``is_finite_wrapped`` and nothing else.
FINITE_WRAPPERS: frozenset[str] = frozenset({"run_finite_local_worker"})

# How far the resolver follows a callable into the code it calls.
RESOLVE_DEPTH = 3


def _name_of(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def is_finite_wrapped(callable_node: ast.AST) -> bool:
    """True when the offloaded callable is the finite wrapper.

    ``run_finite_local_worker`` as a Name or an Attribute, or
    ``functools.partial(run_finite_local_worker, ...)``.
    """
    if _name_of(callable_node) in FINITE_WRAPPERS:
        return True
    return (
        isinstance(callable_node, ast.Call)
        and _name_of(callable_node.func) == "partial"
        and bool(callable_node.args)
        and _name_of(callable_node.args[0]) in FINITE_WRAPPERS
    )


def _body_runs_through_finite_wrapper(function: ast.AST) -> bool:
    """A ``@work(thread=True)`` body that hands its work to the wrapper."""
    for statement in getattr(function, "body", ()):
        value = getattr(statement, "value", None)
        if isinstance(value, ast.Call) and _name_of(value.func) in FINITE_WRAPPERS:
            return True
    return False




@dataclass(frozen=True)
class OffloadSite:
    path: str
    qualname: str
    callable: str
    lineno: int
    wrapped: bool
    markers: tuple[str, ...]

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.path, self.qualname, self.callable)


_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_NAMED_SCOPES = (*_FUNCTIONS, ast.ClassDef)
_SCOPES = (*_NAMED_SCOPES, ast.Lambda)
# Cheap pre-filter: a module whose text names none of these has no site.
_OFFLOAD_TEXT = ("to_thread", "run_in_executor", "run_worker", "thread=True", *FORWARDING_HELPERS)


def _is_thread_true(call: ast.Call) -> bool:
    return any(
        keyword.arg == "thread"
        and isinstance(keyword.value, ast.Constant)
        and keyword.value.value is True
        for keyword in call.keywords
    )


def _offload_callable(node: ast.Call) -> ast.AST | None:
    """The callable an offload call hands to a thread, or None if not one."""
    func = node.func
    name = _name_of(func)
    if name == "to_thread" and isinstance(func, ast.Attribute):
        return node.args[0] if node.args else None
    if name == "run_in_executor" and isinstance(func, ast.Attribute):
        return node.args[1] if len(node.args) > 1 else None
    if name == "run_worker" and _is_thread_true(node):
        return node.args[0] if node.args else None
    if name in FORWARDING_HELPERS:
        return node.args[0] if node.args else None
    return None


def _thread_work_decorator(function: ast.AST) -> ast.Call | None:
    for decorator in getattr(function, "decorator_list", ()):
        if (
            isinstance(decorator, ast.Call)
            and _name_of(decorator.func) == "work"
            and _is_thread_true(decorator)
        ):
            return decorator
    return None


def _binds(target: ast.AST, name: str) -> bool:
    return any(
        isinstance(node, ast.Name) and node.id == name for node in ast.walk(target)
    )


def _bound_names(target: ast.AST):
    for node in ast.walk(target):
        if isinstance(node, ast.Name):
            yield node.id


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
        self.store_methods = package.store_methods if package else frozenset()
        self.source = source.encode("utf-8")
        self.tree = tree if tree is not None else ast.parse(source, filename=path)
        self.line_starts = [0]
        for line in self.source.splitlines(keepends=True):
            self.line_starts.append(self.line_starts[-1] + len(line))
        # The innermost scope (def, class, lambda or module) holding each node.
        self.scope_of: dict[int, ast.AST] = {}
        self.parent_scope: dict[int, ast.AST | None] = {id(self.tree): None}
        stack: list[tuple[ast.AST, ast.AST]] = [
            (child, self.tree) for child in ast.iter_child_nodes(self.tree)
        ]
        while stack:
            node, scope = stack.pop()
            self.scope_of[id(node)] = scope
            inner = scope
            if isinstance(node, _SCOPES):
                self.parent_scope[id(node)] = scope
                inner = node
            stack.extend((child, inner) for child in ast.iter_child_nodes(node))
        self._bindings: dict[int, dict[str, list[ast.AST]]] = {}
        self._members: dict[int, dict[str, list[ast.AST]]] = {}
        self._reached: dict[tuple[int, int], frozenset[str]] = {}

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
        stack = list(ast.iter_child_nodes(scope))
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
            stack.extend(ast.iter_child_nodes(node))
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
                for node in ast.walk(item):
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
                for child in ast.walk(target.body if isinstance(target, ast.Lambda) else target)
                if isinstance(child, ast.Name)
                and isinstance(child.ctx, ast.Load)
                and child.id not in {"self", "cls"}
                and self._free_in(child, target)
            )
        while True:
            if isinstance(target, ast.Call):
                if _name_of(target.func) in {"partial", "getattr"} and target.args:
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
                for child in ast.iter_child_nodes(target)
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
            # never the annotated class's body.
            annotation = node.annotation
            return frozenset(
                _markers_in(self.text(annotation), self.store_methods) if annotation else ()
            )
        self._reached[key] = frozenset()  # a cycle contributes nothing
        markers = _markers_in(self.text(node), self.store_methods)
        if depth > 0:
            for child in ast.walk(node):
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


class _Package:
    """Every parsed module, its classes and defs, and the store methods."""

    def __init__(self, sources: dict[str, str], trees: dict[str, ast.Module]) -> None:
        self.sources = sources
        self.trees = trees
        self._modules: dict[str, _Module] = {}
        self.defs: dict[str, list[tuple[str, ast.AST]]] = {}
        classes: dict[str, list[ast.ClassDef]] = {}
        for path, tree in trees.items():
            for node in ast.walk(tree):
                if isinstance(node, _FUNCTIONS):
                    self.defs.setdefault(node.name, []).append((path, node))
                elif isinstance(node, ast.ClassDef):
                    classes.setdefault(node.name, []).append(node)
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


_REPORTED = (*STORE_MARKERS, STORE_METHOD)


def scan_source(
    source: str, path: str, package: _Package | None = None
) -> list[OffloadSite]:
    """Every offload site in one module, with its wrap state and store markers.

    Raises SyntaxError when this interpreter cannot parse the module.
    """
    if not any(text in source for text in _OFFLOAD_TEXT):
        ast.parse(source, filename=path)  # never skip a module this cannot parse
        return []
    module = package.module(path) if package is not None else _Module(source, path)
    sites: list[OffloadSite] = []
    for node in ast.walk(module.tree):
        if isinstance(node, ast.Call):
            target = _offload_callable(node)
            if target is None:
                continue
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
                markers |= module.reached(enclosing, 0)
            sites.append(
                OffloadSite(
                    path=path,
                    qualname=module.qualname(node),
                    callable=ast.unparse(target),
                    lineno=node.lineno,
                    wrapped=is_finite_wrapped(target),
                    markers=tuple(m for m in _REPORTED if m in markers),
                )
            )
        elif isinstance(node, _FUNCTIONS):
            decorator = _thread_work_decorator(node)
            if decorator is None:
                continue
            markers = module.reached(node, RESOLVE_DEPTH)
            sites.append(
                OffloadSite(
                    path=path,
                    qualname=f"{module.qualname(node)}.{node.name}".lstrip("<module>."),
                    callable="@" + ast.unparse(decorator),
                    lineno=node.lineno,
                    wrapped=_body_runs_through_finite_wrapper(node),
                    markers=tuple(m for m in _REPORTED if m in markers),
                )
            )
    return sites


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
    sites: list[OffloadSite] = []
    for relative, source in sources.items():
        if any(text in source for text in _OFFLOAD_TEXT):
            sites.extend(scan_source(source, relative, package))
    return sites


# AC#3 permits exactly two reasons to leave a store offload bare. The third kind
# keeps a census false positive visible as "not a bare store offload".
RETIRES_OWN_HANDLE = "retires-own-handle"
NOT_USER_REACHABLE = "not-user-reachable"
NO_STORE_HANDLE = "no-store-handle"
REASONS = frozenset({RETIRES_OWN_HANDLE, NOT_USER_REACHABLE, NO_STORE_HANDLE})

# Keyed by (path under tldw_chatbook/, enclosing qualname, unparsed callable),
# never by line number. Every entry carries its reason and a pointer.
ALLOWLIST: dict[tuple[str, str, str], tuple[str, str]] = {
    # The callable retires its own handle (the mechanism is named).
    ("Backup_Recovery/profile_open.py", "acknowledge_mounted", "_check_local_content"): (
        RETIRES_OWN_HANDLE, "worker_databases() closes each Library source DB handle this read opened (Backup_Recovery/local_content_lifetime.py worker_databases)"),
    ("Chat/chat_conversation_scope_service.py", "ChatConversationScopeService.list_conversations", "list_and_close"): (
        RETIRES_OWN_HANDLE, "list_and_close closes the conversation DB's connection in its finally (Chat/chat_conversation_scope_service.py list_and_close)"),
    ("Chat/console_conversation_hydration.py", "prepare_console_session_data", "read"): (
        RETIRES_OWN_HANDLE, "the hydration read closes every database it read in its finally (Chat/console_conversation_hydration.py prepare_console_session_data.read)"),
    ("Chat/console_library_policy_coordinator.py", "ConsoleLibraryPolicyCoordinator._run_repository_call", "owned_call"): (
        RETIRES_OWN_HANDLE, "owned_call runs the callback under operation_owned_connection (DB/base_db.py operation_owned_connection)"),
    ("Chat/console_native_commit.py", "_run_owned_native_call", "context.run"): (
        RETIRES_OWN_HANDLE, "invoke runs under operation_owned_connection (DB/base_db.py operation_owned_connection)"),
    ("DB/base_db.py", "run_owned_db_call", "invoke"): (
        RETIRES_OWN_HANDLE, "run_owned_db_call's own invoke owns and closes its operation connection (DB/base_db.py run_owned_db_call)"),
    ("Dreams/cycle_service.py", "_guardian_snapshot_authorized", "_guardian_snapshot_authorized_sync"): (
        RETIRES_OWN_HANDLE, "the Guardian snapshot reads under operation_owned_connection (Dreams/cycle_service.py _guardian_snapshot_authorized_sync)"),
    ("Notes/notes_scope_service.py", "NotesScopeService.count_notes", "count_in_worker"): (
        RETIRES_OWN_HANDLE, "count_in_worker closes the notes DB connection in its finally (Notes/notes_scope_service.py count_notes.count_in_worker)"),
    ("RAG_Search/simplified/rag_service.py", "RAGService._chacha_keyword_sublegs", "self._chacha_fts_rows"): (
        RETIRES_OWN_HANDLE, "opens a private read-only connection from the DB path and closes it (closing(conn)); never the app's store object (RAG_Search/simplified/rag_service.py _chacha_fts_rows)"),
    ("RAG_Search/simplified/rag_service.py", "RAGService._prompts_keyword_subleg", "self._prompts_fts_rows"): (
        RETIRES_OWN_HANDLE, "opens a private read-only connection from the DB path and closes it (closing(conn)); never the app's store object (RAG_Search/simplified/rag_service.py _prompts_fts_rows)"),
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
    ("app_lifecycle.py", "LifecycleMixin._close_main_databases", "db.close_idle_connections"): (
        NOT_USER_REACHABLE, "quit path: _close_main_databases runs while the app shuts down (app_lifecycle.py _close_main_databases)"),
    ("app_lifecycle.py", "LifecycleMixin.on_unmount", "monitor.close"): (
        NOT_USER_REACHABLE, "quit path: on_unmount closes the monitor while the app shuts down (app_lifecycle.py on_unmount)"),
    ("app_lifecycle.py", "LifecycleMixin.on_unmount", "stop_all_server_processes"): (
        NOT_USER_REACHABLE, "quit path: on_unmount stops server processes while the app shuts down (app_lifecycle.py on_unmount)"),
    # No ChaChaNotes or Media handle: census false positives, kept visible.
    ("Dreams/cycle_service.py", "_refresh_profile_signals", "_pc_distillate_cache_path"): (
        NO_STORE_HANDLE, "computes a cache path (Dreams/cycle_service.py _pc_distillate_cache_path)"),
    ("Dreams/cycle_service.py", "run_cycle", "interest_profile.snapshot"): (
        NO_STORE_HANDLE, "reads the Dreams DB (Dreams/cycle_service.py run_cycle)"),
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
    ("RAG_Search/recovery.py", "rebuild_projection", "native_worker(service, service.vector_store.delete_document)"): (
        NO_STORE_HANDLE, "vector store delete (RAG_Search/recovery.py rebuild_projection)"),
    ("RAG_Search/recovery.py", "rebuild_projection", "service.vector_store.recovery_snapshot"): (
        NO_STORE_HANDLE, "vector store snapshot (RAG_Search/recovery.py rebuild_projection)"),
    ("RAG_Search/simplified/rag_service.py", "RAGService._media_keyword_subleg", "self._perform_fts5_search"): (
        NO_STORE_HANDLE, "not the app's MediaDatabase and not the default executor: the RAG FTS pool's own one-thread executor owns its private MediaDatabase connection by design and closes it in release_pools (TASK-38714); wrapping it would close that connection after every search (RAG_Search/simplified/db_connection_pool.py pool_executor, _retire_pool)"),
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
        NO_STORE_HANDLE, "reads the Subscriptions DB's briefing_scripts (UI/Screens/watchlists_collections_screen.py _cast_script)"),
    ("UI/Screens/watchlists_collections_screen.py", "WatchlistsCollectionsScreen._load_briefings", "self._read_watchlist_briefing_state"): (
        NO_STORE_HANDLE, "reads the Subscriptions DB (UI/Screens/watchlists_collections_screen.py _read_watchlist_briefing_state)"),
    ("Utils/db_status_manager.py", "DBStatusManager.update_db_sizes", "self._collect_db_sizes"): (
        NO_STORE_HANDLE, "stats the DB files on disk; opens no connection (Utils/db_status_manager.py _collect_db_sizes)"),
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
    run_finite_local_worker, fn, ...), thread=True)``, or a ``@work(thread=True)``
    body that runs ``run_finite_local_worker(self._x_sync, ...)``. Allowlist
    only a callable that retires its own handle or a quit path, with its reason.
    """
    unlisted = [
        f"{site.path}:{site.lineno} {site.qualname}: {site.callable} "
        f"(names {', '.join(site.markers)})"
        for site in census
        if site.markers and not site.wrapped and _key(site) not in ALLOWLIST
    ]
    assert unlisted == [], (
        "bare executor offloads of the app's ChaChaNotes/Media store leave a "
        "pool-thread lease that a backup's local pause cannot drain "
        "(TASK-34100.16.1.5):\n" + "\n".join(unlisted)
    )


def test_every_allowlist_entry_matches_a_bare_store_offload(census):
    """A stale entry fails: wrapped, renamed or removed sites leave the list."""
    bare = {_key(site) for site in census if site.markers and not site.wrapped}
    stale = sorted(set(ALLOWLIST) - bare)
    assert stale == [], f"allowlist entries that match no bare store offload: {stale}"


def test_every_allowlist_entry_names_a_permitted_reason():
    bad = {
        key: value
        for key, value in ALLOWLIST.items()
        if value[0] not in REASONS or len(value[1].strip()) < 10
    }
    assert bad == {}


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
    assert len(sites) == 6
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
