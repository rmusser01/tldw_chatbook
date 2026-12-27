from __future__ import annotations

import ast
import sys
import warnings
from collections import Counter
from collections.abc import Iterable
from dataclasses import FrozenInstanceError, dataclass
from pathlib import Path

import pytest

from tldw_chatbook.DB.private_sqlite import (
    SQLITE_OWNER_REGISTRY,
    SQLiteOwnerPolicy,
    SQLiteTargetKind,
)

PROJECT_ROOT = Path(__file__).parents[2]
PRODUCTION_ROOT = PROJECT_ROOT / "tldw_chatbook"
INVENTORY_PATH = PROJECT_ROOT / "backlog/docs/sqlite-private-owner-inventory.md"

ALLOWED_CLASSIFICATIONS = {kind.value for kind in SQLiteTargetKind}
ALLOWED_PARENT_DISPOSITIONS = {
    "centralize_backup",
    "justified_exclusion",
    "remove_custom_creation",
    "remove_obsolete_creation",
    "secure_default",
}

EXPECTED_PARENT_CREATORS = {
    (
        "tldw_chatbook/config",
        "get_user_data_dir",
        "user_dir.mkdir(parents=True, exist_ok=True)",
    ),
    (
        "tldw_chatbook/config",
        "load_settings",
        "main_db_file_path_server.parent.mkdir(parents=True, exist_ok=True)",
    ),
    (
        "tldw_chatbook/config",
        "load_settings",
        "user_data_base_dir_server.mkdir(parents=True, exist_ok=True)",
    ),
    (
        "tldw_chatbook/DB/base_db",
        "BaseDB.__init__",
        "self.db_path.parent.mkdir(parents=True, exist_ok=True)",
    ),
    (
        "tldw_chatbook/DB/ChaChaNotes_DB",
        "CharactersRAGDB.__init__",
        "self.db_path.parent.mkdir(parents=True, exist_ok=True)",
    ),
    (
        "tldw_chatbook/DB/ChaChaNotes_DB",
        "CharactersRAGDB.backup_database",
        "backup_db_path_obj.parent.mkdir(parents=True, exist_ok=True)",
    ),
    (
        "tldw_chatbook/DB/Client_Media_DB_v2",
        "MediaDatabase.__init__",
        "self.db_path.parent.mkdir(parents=True, exist_ok=True)",
    ),
    (
        "tldw_chatbook/DB/Client_Media_DB_v2",
        "MediaDatabase.backup_database",
        "backup_db_path.parent.mkdir(parents=True, exist_ok=True)",
    ),
    (
        "tldw_chatbook/DB/Prompts_DB",
        "PromptsDatabase.__init__",
        "self.db_path.parent.mkdir(parents=True, exist_ok=True)",
    ),
    (
        "tldw_chatbook/DB/Prompts_DB",
        "PromptsDatabase.backup_database",
        "backup_db_path_obj.parent.mkdir(parents=True, exist_ok=True)",
    ),
    (
        "tldw_chatbook/DB/RAG_Indexing_DB",
        "RAGIndexingDB.__init__",
        "self.db_path.parent.mkdir(parents=True, exist_ok=True)",
    ),
    (
        "tldw_chatbook/DB/Evals_DB",
        "EvalsDB.__init__",
        "self.db_path.parent.mkdir(parents=True, exist_ok=True)",
    ),
    (
        "tldw_chatbook/Kanban_Interop/local_kanban_db",
        "open_connection",
        "Path(db_path).expanduser().parent.mkdir(parents=True, exist_ok=True)",
    ),
    (
        "tldw_chatbook/Research_Interop/local_research_service",
        "LocalResearchService.__init__",
        "self.db_path.parent.mkdir(parents=True, exist_ok=True)",
    ),
    (
        "tldw_chatbook/Writing_Interop/local_writing_service",
        "LocalWritingService.__init__",
        "self.db_path.parent.mkdir(parents=True, exist_ok=True)",
    ),
    (
        "tldw_chatbook/Widgets/Tamagotchi/tamagotchi_storage",
        "SQLiteStorage.__init__",
        "self.db_path.parent.mkdir(parents=True, exist_ok=True)",
    ),
    (
        "tldw_chatbook/Evals/eval_orchestrator",
        "EvaluationOrchestrator._initialize_database",
        "Path(db_path).parent.mkdir(parents=True, exist_ok=True)",
    ),
    (
        "tldw_chatbook/app",
        "TldwCli._init_prompts_service",
        "prompts_db_path.parent.mkdir(parents=True, exist_ok=True)",
    ),
    (
        "tldw_chatbook/Notes/Notes_Library",
        "NotesInteropService.__init__",
        "self.base_db_directory.mkdir(parents=True, exist_ok=True)",
    ),
    (
        "tldw_chatbook/runtime_policy/server_parity_state",
        "build_server_parity_state_repositories",
        "resolved_data_dir.mkdir(parents=True, exist_ok=True)",
    ),
}


def _inventory_rows(prefix: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for line in INVENTORY_PATH.read_text(encoding="utf-8").splitlines():
        if not line.startswith(f"| {prefix}"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if prefix == "C":
            columns = (
                "id",
                "module",
                "symbol",
                "owner_id",
                "classification",
                "intent",
                "disposition",
            )
        elif prefix == "B":
            columns = (
                "id",
                "module",
                "symbol",
                "owner_id",
                "classification",
                "operation",
                "disposition",
            )
        elif prefix == "P":
            columns = (
                "id",
                "module",
                "symbol",
                "creator_call",
                "state",
                "owner_id",
                "disposition",
                "rationale",
            )
        elif prefix == "X":
            columns = (
                "id",
                "module",
                "symbol",
                "exclusion",
            )
        else:
            raise AssertionError(f"Unsupported inventory prefix: {prefix}")
        assert len(cells) == len(columns), line
        rows.append(dict(zip(columns, cells, strict=True)))
    return rows


def _is_sqlite3_connect(call: ast.Call) -> bool:
    return (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "connect"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "sqlite3"
    )


class _QualifiedCallVisitor(ast.NodeVisitor):
    def __init__(self, predicate) -> None:
        self.predicate = predicate
        self.symbol_stack: list[str] = []
        self.calls: Counter[str] = Counter()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.symbol_stack.append(node.name)
        self.generic_visit(node)
        self.symbol_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.symbol_stack.append(node.name)
        self.generic_visit(node)
        self.symbol_stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Call(self, node: ast.Call) -> None:
        if self.predicate(node):
            symbol = ".".join(self.symbol_stack) if self.symbol_stack else "<module>"
            self.calls[symbol] += 1
        self.generic_visit(node)


class _QualifiedCallNodeVisitor(ast.NodeVisitor):
    def __init__(self, predicate) -> None:
        self.predicate = predicate
        self.symbol_stack: list[str] = []
        self.calls: list[tuple[str, ast.Call]] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.symbol_stack.append(node.name)
        self.generic_visit(node)
        self.symbol_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.symbol_stack.append(node.name)
        self.generic_visit(node)
        self.symbol_stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Call(self, node: ast.Call) -> None:
        if self.predicate(node):
            symbol = ".".join(self.symbol_stack) if self.symbol_stack else "<module>"
            self.calls.append((symbol, node))
        self.generic_visit(node)


def _qualified_calls(source_path: Path, predicate) -> Counter[str]:
    visitor = _QualifiedCallVisitor(predicate)
    visitor.visit(_parse_source(source_path))
    return visitor.calls


def _qualified_sqlite_connect_calls(
    source_path: Path,
    *,
    tree: ast.Module | None = None,
    nodes: tuple[ast.AST, ...] | None = None,
) -> Counter[str]:
    if tree is None:
        tree = _parse_source(source_path)
    if nodes is None:
        nodes = tuple(ast.walk(tree))
    module_aliases: set[str] = set()
    callable_aliases: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in {"sqlite3", "sqlite3.dbapi2"}:
                    module_aliases.add(alias.asname or alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module in {
            "sqlite3",
            "sqlite3.dbapi2",
        }:
            for alias in node.names:
                if alias.name in {"connect", "Connection"}:
                    callable_aliases.add(alias.asname or alias.name)
                elif alias.name == "dbapi2":
                    module_aliases.add(alias.asname or alias.name)
                elif alias.name == "*":
                    callable_aliases.update({"connect", "Connection"})

    # Rebindings can only extend aliases found in the imports above.
    if not module_aliases and not callable_aliases:
        return Counter()

    def is_raw_callable(expression: ast.expr) -> bool:
        if isinstance(expression, ast.Name):
            return expression.id in callable_aliases
        if not isinstance(expression, ast.Attribute) or expression.attr not in {
            "connect",
            "Connection",
        }:
            return False
        root = expression.value
        while isinstance(root, ast.Attribute):
            root = root.value
        return isinstance(root, ast.Name) and root.id in module_aliases

    def is_raw_module(expression: ast.expr) -> bool:
        if isinstance(expression, ast.Name):
            return expression.id in module_aliases
        if not isinstance(expression, ast.Attribute):
            return False
        root = expression
        while isinstance(root, ast.Attribute):
            if root.attr != "dbapi2":
                return False
            root = root.value
        return isinstance(root, ast.Name) and root.id in module_aliases

    rebound_aliases: list[tuple[str, ast.expr]] = []
    for node in nodes:
        if isinstance(node, ast.Assign):
            rebound_aliases.extend(
                (target.id, node.value)
                for target in node.targets
                if isinstance(target, ast.Name)
            )
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.value is not None:
                rebound_aliases.append((node.target.id, node.value))

    changed = True
    while changed:
        changed = False
        for alias, expression in rebound_aliases:
            if alias not in module_aliases and is_raw_module(expression):
                module_aliases.add(alias)
                changed = True
            if alias not in callable_aliases and is_raw_callable(expression):
                callable_aliases.add(alias)
                changed = True

    def is_raw_connect(call: ast.Call) -> bool:
        return is_raw_callable(call.func)

    visitor = _QualifiedCallVisitor(is_raw_connect)
    visitor.visit(tree)
    return visitor.calls


def _dotted_name(expression: ast.expr) -> str | None:
    parts: list[str] = []
    current = expression
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return None
    parts.append(current.id)
    return ".".join(reversed(parts))


_PUBLIC_PRIVATE_SQLITE_SEAMS = {
    "backup_connection_to_private",
    "backup_open_connections_to_private",
    "backup_profile_migration_boundary",
    "close_profile_migration_destination",
    "connect_private_sqlite",
    "copy_private_sqlite",
    "discard_profile_migration_destination",
    "migrate_profile_store_to_candidate",
    "open_canonical_profile_migration_destination",
    "open_recovery_validation",
    "restore_private_sqlite",
}


def _qualified_private_sqlite_calls(
    source_path: Path,
    *,
    validation_transport: bool = False,
    tree: ast.Module | None = None,
    nodes: tuple[ast.AST, ...] | None = None,
) -> list[tuple[str, str, ast.Call]]:
    if tree is None:
        tree = _parse_source(source_path)
    if nodes is None:
        nodes = tuple(ast.walk(tree))
    seam_names = (
        {
            "_connect_registered_sqlite",
            "_connect_recovery_candidate",
            "connect_private_sqlite_descriptor",
            "_open_recovery_validation",
        }
        if validation_transport
        else _PUBLIC_PRIVATE_SQLITE_SEAMS
    )
    module_aliases: set[str] = set()
    callable_aliases: dict[str, str] = {}
    local_seams: set[str] = set()
    for node in nodes:
        if (
            validation_transport
            and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in seam_names
        ):
            local_seams.add(node.name)
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "tldw_chatbook.DB.private_sqlite" or (
                    validation_transport
                    and alias.name == "tldw_chatbook.Backup_Recovery.sqlite_validation"
                ):
                    module_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom):
            imported_module = node.module or ""
            if imported_module.endswith("private_sqlite") or (
                validation_transport and imported_module.endswith("sqlite_validation")
            ):
                for alias in node.names:
                    if alias.name in seam_names:
                        callable_aliases[alias.asname or alias.name] = alias.name
                    elif alias.name == "*":
                        callable_aliases.update(
                            {seam_name: seam_name for seam_name in seam_names}
                        )
            elif (
                imported_module.endswith("DB")
                or (
                    validation_transport and imported_module.endswith("Backup_Recovery")
                )
                or (node.level > 0 and not imported_module)
            ):
                for alias in node.names:
                    if alias.name == "private_sqlite" or (
                        validation_transport and alias.name == "sqlite_validation"
                    ):
                        module_aliases.add(alias.asname or alias.name)

    # Imports took precedence over locally declared names before the scans
    # were combined. No alias resolution can add a name without either seed.
    for name in local_seams:
        callable_aliases.setdefault(name, name)
    if not module_aliases and not callable_aliases:
        return []

    def seam_callable_name(expression: ast.expr) -> str | None:
        if isinstance(expression, ast.Name):
            return callable_aliases.get(expression.id)
        dotted = _dotted_name(expression)
        if dotted is None:
            return None
        module_name, separator, callable_name = dotted.rpartition(".")
        if separator and module_name in module_aliases and callable_name in seam_names:
            return callable_name
        return None

    def is_seam_module(expression: ast.expr) -> bool:
        dotted = _dotted_name(expression)
        return dotted in module_aliases if dotted is not None else False

    rebound_aliases: list[tuple[str, ast.expr]] = []
    for node in nodes:
        if isinstance(node, ast.Assign):
            rebound_aliases.extend(
                (target.id, node.value)
                for target in node.targets
                if isinstance(target, ast.Name)
            )
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.value is not None:
                rebound_aliases.append((node.target.id, node.value))

    changed = True
    while changed:
        changed = False
        for alias, expression in rebound_aliases:
            if alias not in module_aliases and is_seam_module(expression):
                module_aliases.add(alias)
                changed = True
            rebound_name = seam_callable_name(expression)
            if alias not in callable_aliases and rebound_name is not None:
                callable_aliases[alias] = rebound_name
                changed = True

    visitor = _QualifiedCallNodeVisitor(
        lambda call: seam_callable_name(call.func) is not None,
    )
    visitor.visit(tree)
    return [
        (symbol, seam_callable_name(call.func) or "", call)
        for symbol, call in visitor.calls
    ]


def _literal_string_argument(
    call: ast.Call,
    position: int,
    keyword_name: str,
) -> str | None:
    owner_expression: ast.expr | None = (
        call.args[position] if len(call.args) > position else None
    )
    if owner_expression is None:
        owner_expression = next(
            (keyword.value for keyword in call.keywords if keyword.arg == keyword_name),
            None,
        )
    if isinstance(owner_expression, ast.Constant) and isinstance(
        owner_expression.value, str
    ):
        return owner_expression.value
    return None


_CORE_RECOVERY_OWNERS = frozenset({
    "db.chachanotes.primary", "db.media.primary", "db.prompts.primary",
    "db.library_collections", "db.library_ingest_jobs",
})


def _qualified_core_recovery_dispatch(source_path, symbol, call):
    """Review only the frozen installed five-owner dispatch, never arbitrary IDs."""
    if symbol not in {
        "_CoreAdapter.capture", "_CoreAdapter.validate",
        "_CoreAdapter.validate_dependencies", "_CoreAdapter.discover",
        "_CoreAdapter.temporary_video_references",
    }:
        return False
    expression = call.args[0] if call.args else None
    if expression is None or ast.unparse(expression) not in {
        "self.backup_owner_id", "adapters[owner].backup_owner_id",
    }:
        return False
    tree = _parse_source(source_path)
    factory = next((node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "core_adapters"), None)
    if factory is None:
        return False
    returns = [node.value for node in ast.walk(factory) if isinstance(node, ast.Return)]
    if len(returns) != 1 or not isinstance(returns[0], ast.Tuple):
        return False
    declarations = returns[0].elts
    if len(declarations) != 5 or any(
        not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name)
        or node.func.id != "_CoreAdapter" or not node.args
        or not isinstance(node.args[0], ast.Constant) for node in declarations
    ):
        return False
    if {node.args[0].value for node in declarations} != _CORE_RECOVERY_OWNERS:
        return False
    adapter = next((node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "_CoreAdapter"), None)
    if adapter is None:
        return False
    owner_property = next((node for node in adapter.body if isinstance(node, ast.FunctionDef) and node.name == "backup_owner_id"), None)
    expected = ast.parse('"recovery.core." + self.owner_id.removeprefix("db.").removesuffix(".primary")', mode="eval").body
    return owner_property is not None and len(owner_property.body) == 1 and isinstance(owner_property.body[0], ast.Return) and ast.dump(owner_property.body[0].value) == ast.dump(expected)


def _qualified_completion_read(source_path, symbol):
    """One fixed live role retains actual accounting, close and lease proof."""
    if symbol != "_open_completion_read":
        return False
    expected = ast.parse("""
@contextmanager
def _open_completion_read(path):
    from tldw_chatbook.DB.private_sqlite import connect_private_sqlite
    from .mobile_preview_budget import _current_completion, path_cost
    scope = _current_completion()
    scope.read_budget.reserve(1024 + path_cost(path))
    connection = connect_private_sqlite(
        "recovery.mobile.completion.read", path, read_only=True, must_exist=True,
        immutable=False, isolation_level=None, cached_statements=0)
    try:
        scope.bind(connection, path)
        yield connection
    finally:
        try:
            connection.close()
        except BaseException:
            scope.uncertain(connection)
            raise
        else:
            scope.retired(connection)
""").body[0]
    actual = next(
        (
            node
            for node in _parse_source(source_path).body
            if isinstance(node, ast.FunctionDef) and node.name == symbol
        ),
        None,
    )
    if actual is None:
        return False
    if ast.get_docstring(actual):
        actual.body.pop(0)
    return ast.dump(actual) == ast.dump(expected)


def _assert_detached_normalization_source(source: str, module: str) -> None:
    """Freeze the qualified detached copy, restricted checks and output transport."""
    import hashlib

    expected = {
        "detached_layout": {
            "_normalize_sqlite": "eff395f259323b2638e538ee166142c727c6256368c53e8d9230fe99c0496d61",
            "_owner_items": "9bdf4557311cf16b49703ceb794cf2f5fb83cea5b229a4356d7c911e69c77578",
            "produce_detached_archive": "13b2fa24977beb8ba1388b807d9ce7b576fa75c01523cd4b5fc1624edb3dd454",
        },
        "sqlite_validation": {
            "normalize_detached_candidate": "0958fde34420ac25689ef1b9162c3dc1e3e3401ad71b2b3a4de924c8a0d3093b",
            "_validate_candidate": "f55e9722dd48335841f6ba5a831a74409f311c3f9c6a302bb10514df6004784a",
            "_write_normalized_candidate": "29ee683bec2883fa9d4bb1b962819308b9630efb6c0c5b880373bda3a6bd3ed6",
        },
        "private_sqlite": {
            "_connect_recovery_candidate": "a6bf7a6a4471bf2911f5041f841222a200e72392e9e500b9fbcc66af9ea6cf0e",
            "_backup_pages": "68aa7cf83555891c5c7025bb707e8bdef05bcdd204853de9efa5e568ef3f40a7",
        },
    }[module]
    dump_options = {"show_empty": True} if sys.version_info >= (3, 13) else {}
    tree = ast.parse(source)
    for name, digest in expected.items():
        functions = [
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name
        ]
        assert len(functions) == 1
        assert (
            hashlib.sha256(
                ast.dump(functions[0], include_attributes=False, **dump_options).encode()
            ).hexdigest()
            == digest
        )
    if module != "detached_layout":
        return
    calls = _QualifiedCallNodeVisitor(
        lambda call: (
            isinstance(call.func, ast.Name) and call.func.id == "_normalize_sqlite"
        )
    )
    calls.visit(tree)
    assert [(name, ast.unparse(call)) for name, call in calls.calls] == [
        ("_owner_items", "_normalize_sqlite(owners[owner_id], path, target, cancel)")
    ]


def _qualified_fixed_validation_dispatch(source_path, production_module, symbol, call):
    """Admit the six reviewed restore sites only with their fixed declarations."""
    if production_module == "tldw_chatbook/DB/recovery_response_rules":
        if symbol != "prepare_imported_candidate" or ast.unparse(call) != (
            "open_recovery_validation(owner.owner_id, candidate, writable=True, "
            "with_restrictions=True, cancel=cancel)"
        ):
            return False
        tree = _parse_source(source_path)
        function = next((node for node in tree.body if isinstance(node, ast.FunctionDef)
                         and node.name == symbol), None)
        if function is None:
            return False
        expected_owner = ast.parse(
            'owner = next(a for a in core_adapters() if a.owner_id == "db.chachanotes.primary")'
        ).body[0]
        expected_validation = ast.parse(
            'issues = validate_candidate(owner, candidate, cancel, migrate=False)'
        ).body[0]
        expected_guard = ast.parse("if issues:\n    raise ValueError(issues[0])").body[
            0
        ]
        statements = [
            node
            for node in function.body
            if not isinstance(node, (ast.Import, ast.ImportFrom))
            and not (
                isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
            )
        ]
        return (
            len(statements) == 4
            and ast.dump(statements[0]) == ast.dump(expected_owner)
            and ast.dump(statements[1]) == ast.dump(expected_validation)
            and ast.dump(statements[2]) == ast.dump(expected_guard)
            and isinstance(statements[3], ast.With)
            and len(statements[3].items) == 1
            and ast.dump(statements[3].items[0].context_expr) == ast.dump(call)
        )
    if production_module == "tldw_chatbook/Personal_Context/recovery":
        # TASK-40135/40136: the staged repository copy's key reference only;
        # the literal owner names the installed Personal Context declaration.
        tree = _parse_source(source_path)
        owner = next(
            (node.value.value for node in tree.body if isinstance(node, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "OWNER" for t in node.targets)
             and isinstance(node.value, ast.Constant)),
            None,
        )
        return (
            symbol == "stamp_restored_key"
            and owner == "personal_context.repository"
            and ast.unparse(call)
            == "open_recovery_validation(OWNER, candidate, writable=True, with_restrictions=True)"
        )
    if (
        production_module == "tldw_chatbook/Backup_Recovery/sqlite_validation"
        and symbol == "_open_installed_candidate"
    ):
        expected = ast.parse("""
@contextmanager
def _open_installed_candidate(owner_id, path, *, cancel=None, _custody=None):
    from tldw_chatbook.DB.private_sqlite import open_recovery_validation
    installed = _installed_owner(owner_id)
    with open_recovery_validation(installed.owner_id, path, writable=False,
                                  with_restrictions=True, cancel=cancel, _custody=_custody) as (connection, restrictions):
        yield connection, restrictions, installed
""").body[0]
        actual = next(
            node
            for node in _parse_source(source_path).body
            if isinstance(node, ast.FunctionDef) and node.name == symbol
        )
        if ast.get_docstring(actual):
            actual.body.pop(0)
        return ast.dump(actual) == ast.dump(expected)
    declarations = {
        "tldw_chatbook/Backup_Recovery/sqlite_adapters": (
            "_SubscriptionsAdapter",
            "db.subscriptions",
        ),
        "tldw_chatbook/Backup_Recovery/recovered_media": (
            "_RecoveredAdapter",
            "recovered.media",
        ),
        "tldw_chatbook/Plugins/backup": ("_Plugins", "plugins"),  # TASK-40132
    }
    if production_module not in declarations or not call.args:
        return False
    class_name, owner_id = declarations[production_module]
    if symbol not in {
        f"{class_name}.validate_restore",
        f"{class_name}.relocate_restore",
        f"{class_name}.validate_restore_dependencies",
    } or ast.unparse(call.args[0]) != "self.owner_id":
        return False
    tree = _parse_source(source_path)
    if class_name in {"_SubscriptionsAdapter", "_Plugins"}:
        constructors = [node for node in ast.walk(tree)
                        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                        and node.func.id == class_name]
        return len(constructors) == 1 and _literal_string_argument(
            constructors[0], 0, "owner_id"
        ) == owner_id
    adapter = next((node for node in tree.body
                    if isinstance(node, ast.ClassDef) and node.name == class_name), None)
    if adapter is None:
        return False
    assignments = [node for node in adapter.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "owner_id"
                           for target in node.targets)]
    return len(assignments) == 1 and isinstance(assignments[0].value, ast.Constant) and assignments[0].value.value == owner_id


def _qualified_file_notes_core_read(source_path, symbol, call):
    if symbol != "_FileNotesAdapter.discover" or not call.args or ast.unparse(call.args[0]) != "core.backup_owner_id":
        return False
    tree = _parse_source(source_path)
    expected = ast.parse('core = next(a for a in core_adapters() if a.owner_id == "db.chachanotes.primary")').body[0]
    return any(isinstance(node, ast.Assign) and ast.dump(node) == ast.dump(expected)
               for node in ast.walk(tree))



def _qualified_store_kernel_dispatch(source_path, symbol, call):
    """Admit the store kernel's per-subclass owner dispatch (ADR-353).

    The ONE qualified connect lives in SQLiteStoreKernel._get_connection;
    each subclass declares a class-level _kernel_sqlite_owner that
    _init_store_kernel validates non-empty and that must resolve to a
    registered, documented owner policy at connect time (registry<->doc
    parity). The allowance is tied to that validation being present.
    """
    if symbol not in {
        "SQLiteStoreKernel._get_connection",
        "SQLiteStoreKernel._open_connection",
    } or not call.args:
        return False
    if ast.unparse(call.args[0]) != "self._kernel_sqlite_owner":
        return False
    tree = _parse_source(source_path)
    qualified = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == "connect_private_sqlite" and node.args
        and not isinstance(node.args[0], ast.Constant)
    ]
    if len(qualified) != 1:
        return False
    return "if not self._kernel_sqlite_owner:" in source_path.read_text()

# CalDAV credential recovery reads one fixed owner, always read-only. Per
# function: every reviewed open, then every statement that binds a name those
# opens rely on. An extra open, a changed one or another local binding is
# rejected. Statement order, import sources, attribute writes and module-level
# rebinding are not checked.
_CALDAV_VALIDATION_OPENS = {
    ("tldw_chatbook/Backup_Recovery/credentials", "_rewrite_caldav_db_refs"): (
        [
            "open_recovery_validation(installed.owner_id, source_path, "
            "writable=False, with_restrictions=True)"
        ],
        [
            "installed = _installed_owner(CALENDAR_CALDAV_OWNER)",
            "source_path = _staged_path(staging, source_path)",
        ],
    ),
    (
        "tldw_chatbook/Backup_Recovery/rollback_credentials",
        "_verify_caldav_archive_identity",
    ): (
        [
            "open_recovery_validation('calendar.local', archive_db, writable=False)",
            "open_recovery_validation('calendar.local', leaf, writable=False)",
        ],
        [],
    ),
}
_CALDAV_VALIDATION_NAMES = {
    "CALENDAR_CALDAV_OWNER",
    "_installed_owner",
    "_staged_path",
    "archive_db",
    "installed",
    "leaf",
    "open_recovery_validation",
    "source_path",
}


def _qualified_caldav_validation(
    source_path: Path, production_module: str, symbol: str, call: ast.Call
) -> bool:
    if (production_module, symbol) not in _CALDAV_VALIDATION_OPENS:
        return False
    opens, bindings = _CALDAV_VALIDATION_OPENS[production_module, symbol]
    # The caller resolves aliases, so an open under another name fails here.
    if ast.unparse(call) not in opens:
        return False
    functions = [
        node
        for node in ast.walk(_parse_source(source_path))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == symbol
    ]
    if len(functions) != 1:
        return False
    nodes = list(ast.walk(functions[0]))
    # Assignments store a Name; renamed imports, nested definitions, except
    # handlers and match captures carry the name they bind as a plain string.
    stored = [
        node.id
        for node in nodes
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load)
    ]
    stored += [node.asname for node in nodes if isinstance(node, ast.alias)]
    stored += [
        node.name
        for node in nodes
        if isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.ExceptHandler,
                ast.MatchAs,
                ast.MatchStar,
            ),
        )
    ]
    stored = [name for name in stored if name in _CALDAV_VALIDATION_NAMES]
    statements = [ast.unparse(node) for node in nodes if isinstance(node, ast.Assign)]
    return (
        sorted(
            ast.unparse(node)
            for node in nodes
            if isinstance(node, ast.Call)
            and ast.unparse(node.func) == "open_recovery_validation"
        )
        == opens
        and len(stored) == len(bindings)
        and all(statements.count(binding) == 1 for binding in bindings)
    )


def _private_sqlite_seam_violations(
    source_path: Path,
    production_module: str,
    *,
    tree: ast.Module | None = None,
    nodes: tuple[ast.AST, ...] | None = None,
) -> tuple[list[tuple[str, str, ast.Call]], list[str]]:
    calls = _qualified_private_sqlite_calls(source_path, tree=tree, nodes=nodes)
    violations: list[str] = []
    for symbol, seam_name, call in calls:
        if seam_name == "open_recovery_validation":
            if _qualified_fixed_validation_dispatch(source_path, production_module, symbol, call):
                continue
            if _qualified_caldav_validation(source_path, production_module, symbol, call):
                continue
            if (
                (production_module, symbol) in {
                    ("tldw_chatbook/Backup_Recovery/sqlite_validation", "_validate_candidate"),
                    ("tldw_chatbook/Backup_Recovery/credentials", "_rewrite_database"),
                    ("tldw_chatbook/Backup_Recovery/credentials", "_material"),
                }
                and call.args
                and ast.unparse(call.args[0]) == "installed.owner_id"
                and (
                    "installed = _installed_owner(owner.owner_id)" in source_path.read_text()
                    or (symbol == "_rewrite_database" and "installed = _installed_owner(owner_id)" in source_path.read_text())
                    or (symbol == "_material" and "installed = _installed_owner(CITATION_OWNER)" in source_path.read_text())
                )
            ):
                continue
            violations.append(f"{production_module}:{symbol}: unqualified recovery validation")
            continue
        if seam_name in {
            "backup_profile_migration_boundary",
            "close_profile_migration_destination",
            "discard_profile_migration_destination",
            "migrate_profile_store_to_candidate",
            "open_canonical_profile_migration_destination",
        }:
            continue
        owner_arguments = [(0, "owner_id")]
        if seam_name == "restore_private_sqlite":
            owner_arguments.append((1, "pre_restore_owner_id"))
        for position, keyword_name in owner_arguments:
            owner_id = _literal_string_argument(
                call,
                position,
                keyword_name,
            )
            if owner_id is None:
                if (
                    production_module == "tldw_chatbook/Backup_Recovery/core_adapters"
                    and _qualified_core_recovery_dispatch(source_path, symbol, call)
                ):
                    continue
                if production_module == "tldw_chatbook/Notes/recovery" and _qualified_file_notes_core_read(source_path, symbol, call):
                    continue
                if production_module == "tldw_chatbook/DB/store_kernel" and _qualified_store_kernel_dispatch(source_path, symbol, call):
                    continue
                violations.append(
                    f"{production_module}:{symbol}: non-literal {keyword_name}"
                )
                continue
            if (
                owner_id == "recovery.mobile.completion.read"
                and not _qualified_completion_read(source_path, symbol)
            ):
                violations.append(
                    f"{production_module}:{symbol}: unqualified ordinary completion read"
                )
                continue
            policy = SQLITE_OWNER_REGISTRY.get(owner_id)
            if policy is None:
                violations.append(
                    f"{production_module}:{symbol}: unknown owner {owner_id!r}"
                )
                continue
            if policy.production_module != production_module:
                violations.append(
                    f"{production_module}:{symbol}: owner {owner_id!r} belongs to "
                    f"{policy.production_module}"
                )
    return calls, violations


def _parse_source(source_path: Path) -> ast.Module:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(source_path.read_text(encoding="utf-8"))


def _is_named_call(call: ast.Call, owner: str, method: str) -> bool:
    return (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == method
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == owner
    )


def _classifications(row: dict[str, str]) -> set[str]:
    return {value.strip() for value in row["classification"].split(",")}


def _assert_raw_connection_census(
    documented_legacy: Counter[tuple[str, str]],
    current: Counter[tuple[str, str]],
    *,
    seam_exists: bool,
) -> None:
    seam_site = ("tldw_chatbook/DB/private_sqlite", "_connect_registered_sqlite")
    runtime_probe_site = (
        "tldw_chatbook/TTS/profile_sqlite_policy",
        "require_native_close_policy_support",
    )
    child_proof_site = ("tldw_chatbook/TTS/profile_sqlite_proof", "TTSProof.initialize")
    if not seam_exists:
        assert sum(current.values()) == 31
        assert current == documented_legacy
        return

    # The seam owns a prepared file open, a filesystem-free memory open, and
    # separate POSIX and Windows descriptor views. The ordinary file open keeps sqlite3's
    # factory seam; only descriptor views use the captured original callable.
    assert current[seam_site] == 4
    # The TTS runtime probe is a separate, fixed, argument-free capability
    # check. Its one raw call is admitted only by the strict source guard below.
    assert current[runtime_probe_site] == 1
    assert current == Counter(
        {
            seam_site: 4,
            runtime_probe_site: 1,
            child_proof_site: 1,
        }
    )


def _assert_runtime_probe_is_literal_memory_only(source_path: Path) -> None:
    tree = _parse_source(source_path)
    functions = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "require_native_close_policy_support"
    ]
    assert len(functions) == 1
    function = functions[0]
    arguments = function.args
    assert arguments.posonlyargs == []
    assert arguments.args == []
    assert arguments.kwonlyargs == []
    assert arguments.vararg is None
    assert arguments.kwarg is None

    visitor = _QualifiedCallNodeVisitor(_is_sqlite3_connect)
    visitor.visit(tree)
    calls = [
        call
        for symbol, call in visitor.calls
        if symbol == "require_native_close_policy_support"
    ]
    assert len(calls) == 1
    call = calls[0]
    assert len(call.args) == 1
    assert isinstance(call.args[0], ast.Constant)
    assert call.args[0].value == ":memory:"
    assert call.keywords == []


def test_inventory_has_stable_unique_connection_and_backup_ids() -> None:
    connection_rows = _inventory_rows("C")
    backup_rows = _inventory_rows("B")

    assert [row["id"] for row in connection_rows] == [
        # Extending this range is the deliberate step the inventory exists to
        # force -- a new connection site must be documented and
        # owner-registered, not merely written. C36 is the File Notes recovery
        # replica, which stores exact private note bytes. C37 is candidate
        # validation's brief read-write reopen of its own disposable snapshot
        # to run the in-place schema upgrade before immutable revalidation.
        # C38 is the lease orchestration's read-only schema-version peek used
        # to route a needed upgrade to the exclusive-lease path first. C39 is
        # the RAG hybrid keyword leg's read-only read of the live ChaChaNotes
        # database for its notes/conversation sub-legs (TASK-3996). C40 is
        # the retained exact-v2 TTS migration source/backup boundary. C41 is
        # the keyword leg's read-only read of the live Prompts database for
        # its prompts sub-leg (TASK-15020/B2). C42 is the isolated TTS
        # migration-boundary memory snapshot and opaque private destination.
        # C43 is immutable validation of exact migration-publication
        # candidates, rollback identities, active state, and backups. C44
        # is immutable validation of journal-classified startup recovery
        # authority before any profile-store open. C45/C46 are descriptor-bound
        # publisher/recovery validation through the centralized SQLite seam;
        # C47 is the exact admitted restore source retained during canonical
        # candidate preparation. C48 retains native Windows exact-current
        # proof; POSIX proof lives in the separately guarded child. C49 is the external
        # Watchlists agent's non-mutating view of existing subscription data.
        # C50 is the device-private Notes import receipt and future lasting-sync
        # state owner. C51 is the pre-boot "upgrading database..." notice's
        # read-only schema-version probe (task-21100). (task-15481 retired
        # the dead db.search_history owner, formerly C16; C52 is the encrypted
        # Personal Context repository's private local database. C53 is the
        # encrypted local-only Personal Context interview draft database.
        # C54 is the dedicated profile-local Chunking Lab recovery owner.
        # C55 is the existing private-file trace maintenance connection.
        # C56 is schema-independent, read-only legacy Collections recovery.
        # C57 discovers native fleet results at launch without migration (ADR-135).
        # C92 owns local workflow definitions and recoverable authoring drafts.
        # C93/C94 own plugin registry and in-memory schema validation.
        # C95 validates the installed Guardian v1/v2 recovery catalogs.
        # C97 was the SQLiteStoreKernel contract-test owner (TASK-33132); the
        # test registers it itself since TASK-39053, so C97 is retired.
        # Every id from C16
        # on is one lower than it would otherwise be.)
        f"C{number:02d}"
        # C89 validates recovered-media restore edges against staged catalog
        # rows and archive-relative payload topology under the existing owner.
        # C90 checks only disposable Chroma candidate metadata, retaining WAL visibility.
        # C99/B41 read and copy the plugin registry for backup (TASK-40132).
        # C100/B42 validate and copy the Personal Context repository (TASK-40134).
        # C101/C102 read an archived Personal Context image and check the
        # published copy's key after a restore (TASK-40135); C103 reads a live
        # copy's restore marker when no secure keyring exists (TASK-40136).
        # C104 is the light-surface upgrade's read-only agent-use detection
        # (TASK-34100.5.3.2; it was C100 until dev minted C100-C103 above).
        # C08/C09 were the legacy settings window's VACUUM and integrity
        # workers; they left with the window (TASK-33244).
        for number in range(1, 116)
        if number not in {8, 9, 10, 75, 97}
    ]
    assert [row["id"] for row in backup_rows] == [
        # B04-B09 were that window's six-owner bulk backup loop (TASK-33244).
        f"B{number:02d}"
        for number in range(1, 44)
        if number not in {4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 34}
    ]


def test_raw_connection_census_is_qualified_and_transition_aware(
    production_sqlite_census: _ProductionSqliteCensus,
) -> None:
    documented_legacy = Counter(
        (row["module"], row["symbol"]) for row in _inventory_rows("C")
    )
    current = production_sqlite_census.raw_connections
    seam_module = "tldw_chatbook/DB/private_sqlite"
    seam_tree = _parse_source(PROJECT_ROOT / f"{seam_module}.py")
    seam_exists = any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "connect_private_sqlite"
        for node in seam_tree.body
    )

    if not seam_exists:
        assert len({module for module, _symbol in current}) == 18
    for module, path in (
        ("detached_layout", "Backup_Recovery/detached_layout.py"),
        ("sqlite_validation", "Backup_Recovery/sqlite_validation.py"),
        ("private_sqlite", "DB/private_sqlite.py"),
    ):
        _assert_detached_normalization_source(
            (PRODUCTION_ROOT / path).read_text(), module
        )
    _assert_raw_connection_census(
        documented_legacy,
        current,
        seam_exists=seam_exists,
    )


def test_transition_census_rejects_unapproved_or_duplicate_raw_calls() -> None:
    legacy_site = ("tldw_chatbook/DB/legacy", "Owner.connect")
    seam_site = ("tldw_chatbook/DB/private_sqlite", "_connect_registered_sqlite")
    runtime_probe_site = (
        "tldw_chatbook/TTS/profile_sqlite_policy",
        "require_native_close_policy_support",
    )
    child_proof_site = ("tldw_chatbook/TTS/profile_sqlite_proof", "TTSProof.initialize")
    documented = Counter({legacy_site: 31})

    _assert_raw_connection_census(
        documented,
        Counter({legacy_site: 31}),
        seam_exists=False,
    )
    with pytest.raises(AssertionError):
        _assert_raw_connection_census(
            documented,
            Counter({legacy_site: 30}),
            seam_exists=False,
        )

    _assert_raw_connection_census(
        documented,
        Counter(
            {
                seam_site: 4,
                runtime_probe_site: 1,
                child_proof_site: 1,
            }
        ),
        seam_exists=True,
    )
    with pytest.raises(AssertionError):
        _assert_raw_connection_census(
            documented,
            Counter({seam_site: 5, runtime_probe_site: 1, child_proof_site: 1}),
            seam_exists=True,
        )
    with pytest.raises(AssertionError):
        _assert_raw_connection_census(
            documented,
            Counter(
                {
                    legacy_site: 7,
                    seam_site: 4,
                    runtime_probe_site: 1,
                    child_proof_site: 1,
                }
            ),
            seam_exists=True,
        )
    with pytest.raises(AssertionError):
        _assert_raw_connection_census(
            documented,
            Counter(
                {
                    legacy_site: 7,
                    seam_site: 1,
                    runtime_probe_site: 1,
                    child_proof_site: 1,
                    ("tldw_chatbook/new_owner", "open_database"): 1,
                }
            ),
            seam_exists=True,
        )
    with pytest.raises(AssertionError):
        _assert_raw_connection_census(
            documented,
            Counter({seam_site: 4, runtime_probe_site: 2, child_proof_site: 1}),
            seam_exists=True,
        )
    for child_count in (0, 2):
        with pytest.raises(AssertionError):
            _assert_raw_connection_census(
                documented,
                Counter(
                    {seam_site: 4, runtime_probe_site: 1, child_proof_site: child_count}
                ),
                seam_exists=True,
            )


def test_runtime_capability_probe_is_one_literal_memory_only_raw_call() -> None:
    _assert_runtime_probe_is_literal_memory_only(
        PROJECT_ROOT / "tldw_chatbook/TTS/profile_sqlite_policy.py"
    )


def _assert_child_proof_call_is_fixed(source: str) -> None:
    tree = ast.parse(source)
    visitor = _QualifiedCallNodeVisitor(_is_sqlite3_connect)
    visitor.visit(tree)
    assert len(visitor.calls) == 1
    symbol, call = visitor.calls[0]
    assert symbol == "TTSProof.initialize"
    expected = ast.parse(
        'sqlite3.connect(f"file:/dev/fd/{self.file_fd}?mode=ro&immutable=1", uri=True, isolation_level=None)',
        mode="eval",
    ).body
    assert ast.dump(call, include_attributes=False) == ast.dump(
        expected, include_attributes=False
    )


def test_child_proof_raw_call_is_exact_pinned_immutable_view() -> None:
    source = (PROJECT_ROOT / "tldw_chatbook/TTS/profile_sqlite_proof.py").read_text()
    _assert_child_proof_call_is_fixed(source)
    for replacement in ("self.parent_fd", "self.selected", "caller_fd"):
        with pytest.raises(AssertionError):
            _assert_child_proof_call_is_fixed(
                source.replace("{self.file_fd}", "{" + replacement + "}")
            )
    with pytest.raises(AssertionError):
        _assert_child_proof_call_is_fixed(
            source.replace("mode=ro&immutable=1", "mode=rw")
        )
    with pytest.raises(AssertionError):
        _assert_child_proof_call_is_fixed(
            source + '\ndef bypass():\n    return sqlite3.connect(":memory:")\n'
        )


@pytest.mark.parametrize(
    "body",
    (
        'return sqlite3.connect("profiles.sqlite3")',
        'return sqlite3.connect("file:profiles.sqlite3", uri=True)',
        "return sqlite3.connect(target)",
        'first = sqlite3.connect(":memory:")\n    return sqlite3.connect(":memory:")',
    ),
    ids=("file", "uri", "variable-target", "duplicate-call"),
)
def test_runtime_capability_probe_guard_rejects_nonliteral_or_duplicate_calls(
    tmp_path: Path,
    body: str,
) -> None:
    source_path = tmp_path / "profile_sqlite_policy.py"
    source_path.write_text(
        f"import sqlite3\n\ndef require_native_close_policy_support():\n    {body}\n",
        encoding="utf-8",
    )

    with pytest.raises(AssertionError):
        _assert_runtime_probe_is_literal_memory_only(source_path)


def test_runtime_capability_probe_guard_accepts_argument_free_literal_memory(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "profile_sqlite_policy.py"
    source_path.write_text(
        "import sqlite3\n\n"
        "def require_native_close_policy_support():\n"
        '    return sqlite3.connect(":memory:")\n',
        encoding="utf-8",
    )

    _assert_runtime_probe_is_literal_memory_only(source_path)


def test_runtime_capability_probe_guard_rejects_forwarded_input(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "profile_sqlite_policy.py"
    source_path.write_text(
        "import sqlite3\n\n"
        "def require_native_close_policy_support(target):\n"
        '    return sqlite3.connect(":memory:")\n',
        encoding="utf-8",
    )

    with pytest.raises(AssertionError):
        _assert_runtime_probe_is_literal_memory_only(source_path)


def test_private_sqlite_seam_calls_use_literal_module_owned_ids(
    production_sqlite_census: _ProductionSqliteCensus,
) -> None:
    assert production_sqlite_census.public_calls > 0
    assert production_sqlite_census.violations == []


def test_private_sqlite_seam_guard_detects_aliases_and_owner_bypasses(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "seam_bypasses.py"
    source_path.write_text(
        "\n".join(
            (
                "import tldw_chatbook.DB.private_sqlite as private_db",
                "from tldw_chatbook.DB.private_sqlite import "
                "connect_private_sqlite as checked_connect",
                "from tldw_chatbook.DB.private_sqlite import "
                "copy_private_sqlite as checked_copy",
                "from tldw_chatbook.DB.private_sqlite import *",
                "from . import private_sqlite as relative_private_db",
                "",
                "rebound_connect = checked_connect",
                "rebound_copy = checked_copy",
                "rebound_module = private_db",
                "",
                "def valid_alias():",
                "    return checked_connect('writing.local', ':memory:')",
                "",
                "def valid_module_alias():",
                "    return private_db.connect_private_sqlite("
                "'writing.local', ':memory:')",
                "",
                "def star_import_owner():",
                "    return connect_private_sqlite('research.local', ':memory:')",
                "",
                "def dynamic_owner(owner_id):",
                "    return rebound_connect(owner_id, ':memory:')",
                "",
                "def rebound_module_owner(owner_id):",
                "    return rebound_module.connect_private_sqlite("
                "owner_id, ':memory:')",
                "",
                "def relative_module_owner(owner_id):",
                "    return relative_private_db.connect_private_sqlite("
                "owner_id, ':memory:')",
                "",
                "def dynamic_copy_owner(owner_id):",
                "    return rebound_copy(owner_id, 'a.db', 'b.db')",
                "",
                "def mismatched_copy_owner():",
                "    return private_db.copy_private_sqlite("
                "'settings.bulk_backup', 'a.db', 'b.db')",
                "",
                "def dynamic_restore_owners(owner_id, pre_owner_id):",
                "    return restore_private_sqlite("
                "owner_id, pre_owner_id, 'a.db', 'b.db', 'c.db')",
                "",
                "def unknown_owner():",
                "    return checked_connect('unknown.owner', ':memory:')",
                "",
                "def mismatched_owner():",
                "    return checked_connect('research.local', ':memory:')",
            )
        ),
        encoding="utf-8",
    )

    calls, violations = _private_sqlite_seam_violations(
        source_path,
        "tldw_chatbook/Writing_Interop/local_writing_service",
    )

    assert [symbol for symbol, _seam_name, _call in calls] == [
        "valid_alias",
        "valid_module_alias",
        "star_import_owner",
        "dynamic_owner",
        "rebound_module_owner",
        "relative_module_owner",
        "dynamic_copy_owner",
        "mismatched_copy_owner",
        "dynamic_restore_owners",
        "unknown_owner",
        "mismatched_owner",
    ]
    assert len(violations) == 10
    assert any("non-literal owner" in violation for violation in violations)
    assert any(
        "non-literal pre_restore_owner_id" in violation for violation in violations
    )
    assert any("unknown owner 'unknown.owner'" in violation for violation in violations)
    assert any(
        "owner 'research.local' belongs to" in violation for violation in violations
    )


def test_raw_connection_census_detects_sqlite_import_aliases(tmp_path: Path) -> None:
    source_path = tmp_path / "aliased_sqlite.py"
    source_path.write_text(
        "\n".join(
            (
                "import sqlite3 as sql",
                "import sqlite3.dbapi2 as dbapi",
                "from sqlite3 import connect as direct_connect",
                "",
                "def first():",
                "    return sql.connect(':memory:')",
                "",
                "class Owner:",
                "    def second(self):",
                "        return direct_connect(':memory:')",
                "",
                "def third():",
                "    return dbapi.connect(':memory:')",
                "",
                "def fourth():",
                "    from sqlite3 import connect as local_connect",
                "    return local_connect(':memory:')",
            )
        ),
        encoding="utf-8",
    )

    assert _qualified_sqlite_connect_calls(source_path) == Counter(
        {"first": 1, "Owner.second": 1, "third": 1, "fourth": 1}
    )


def test_raw_connection_census_detects_constructor_and_rebound_bypasses(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "sqlite_bypasses.py"
    source_path.write_text(
        "\n".join(
            (
                "import sqlite3",
                "import sqlite3 as sql",
                "import sqlite3.dbapi2 as dbapi",
                "from sqlite3 import Connection as ImportedConnection",
                "from sqlite3 import dbapi2 as imported_dbapi",
                "from sqlite3 import *",
                "",
                "raw_connect = sqlite3.connect",
                "raw_connection = sql.Connection",
                "",
                "def module_constructor():",
                "    return sqlite3.Connection(':memory:')",
                "",
                "def nested_dbapi_constructor():",
                "    return sqlite3.dbapi2.Connection(':memory:')",
                "",
                "def nested_dbapi_connect():",
                "    return sqlite3.dbapi2.connect(':memory:')",
                "",
                "def aliased_module_constructor():",
                "    return dbapi.Connection(':memory:')",
                "",
                "def imported_constructor():",
                "    return ImportedConnection(':memory:')",
                "",
                "def imported_dbapi_constructor():",
                "    return imported_dbapi.Connection(':memory:')",
                "",
                "def rebound_connect():",
                "    return raw_connect(':memory:')",
                "",
                "def rebound_constructor():",
                "    return raw_connection(':memory:')",
                "",
                "def star_connect():",
                "    return connect(':memory:')",
                "",
                "def star_constructor():",
                "    return Connection(':memory:')",
            )
        ),
        encoding="utf-8",
    )

    assert _qualified_sqlite_connect_calls(source_path) == Counter(
        {
            "module_constructor": 1,
            "nested_dbapi_constructor": 1,
            "nested_dbapi_connect": 1,
            "aliased_module_constructor": 1,
            "imported_constructor": 1,
            "imported_dbapi_constructor": 1,
            "rebound_connect": 1,
            "rebound_constructor": 1,
            "star_connect": 1,
            "star_constructor": 1,
        }
    )


def test_raw_connection_census_detects_rebound_module_aliases(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "rebound_sqlite_modules.py"
    source_path.write_text(
        "\n".join(
            (
                "import sqlite3 as sql",
                "from sqlite3 import dbapi2 as dbapi",
                "",
                "raw_module = sql",
                "second_module = raw_module",
                "rebound_dbapi = dbapi",
                "",
                "def direct_rebound():",
                "    return raw_module.connect(':memory:')",
                "",
                "def chained_rebound():",
                "    return second_module.Connection(':memory:')",
                "",
                "def dbapi_rebound():",
                "    return rebound_dbapi.connect(':memory:')",
            )
        ),
        encoding="utf-8",
    )

    assert _qualified_sqlite_connect_calls(source_path) == Counter(
        {
            "direct_rebound": 1,
            "chained_rebound": 1,
            "dbapi_rebound": 1,
        }
    )


def test_every_connection_and_backup_row_links_to_a_matching_policy() -> None:
    for row in [*_inventory_rows("C"), *_inventory_rows("B")]:
        policy = SQLITE_OWNER_REGISTRY[row["owner_id"]]
        assert policy.production_module == row["module"]
        assert _classifications(row) <= {
            kind.value for kind in policy.allowed_target_kinds
        }
        assert _classifications(row) <= ALLOWED_CLASSIFICATIONS
        assert row["disposition"].strip()


def test_restricted_validation_authorities_are_exact_and_not_backup_sources():
    policies = {
        key: policy for key, policy in SQLITE_OWNER_REGISTRY.items()
        if key.startswith("recovery.validation")
    }
    assert set(policies) == {"recovery.validation", "recovery.validation_schema"}
    assert policies["recovery.validation"].allowed_target_kinds == frozenset({
        SQLiteTargetKind.PRIVATE_FILE, SQLiteTargetKind.READ_ONLY_URI,
    })
    assert policies["recovery.validation_schema"].allowed_target_kinds == frozenset({SQLiteTargetKind.MEMORY})
    assert all(not policy.centralized_backup_allowed and not policy.recovery_capture_allowed for policy in policies.values())
    assert not set(policies) & {row["owner_id"] for row in _inventory_rows("B")}


def test_validation_guard_rejects_unqualified_candidate_open(tmp_path):
    source = tmp_path / "unqualified.py"
    source.write_text(
        "from tldw_chatbook.DB.private_sqlite import open_recovery_validation as open_candidate\n"
        "def validate_candidate(owner, path):\n"
        "    return open_candidate(owner.owner_id, path, writable=True)\n"
    )
    _, violations = _private_sqlite_seam_violations(
        source, "tldw_chatbook/Backup_Recovery/sqlite_validation"
    )
    assert len(violations) == 1 and "unqualified recovery validation" in violations[0]


_CALDAV_OPEN = "installed.owner_id, source_path, writable=False, with_restrictions=True"
_CALDAV_OWNER = "    installed = _installed_owner(CALENDAR_CALDAV_OWNER)\n    row_ids"
_CALDAV_QUERY = '    query = (\n        "SELECT id, provider, server_url, username, secret_ref "\n'
_CALDAV_STAGED = "        source_path = _staged_path(staging, source_path)\n"


@pytest.mark.parametrize(
    "name,before,after",
    [
        ("credentials", _CALDAV_OPEN, _CALDAV_OPEN.replace("installed.owner_id", "owner")),
        ("credentials", _CALDAV_OPEN, _CALDAV_OPEN.replace("writable=False", "writable=True")),
        ("credentials", _CALDAV_OPEN, _CALDAV_OPEN.replace(", with_restrictions=True", "")),
        ("credentials", _CALDAV_OWNER, _CALDAV_OWNER.replace("CALENDAR_CALDAV_OWNER", "owner")),
        ("credentials", _CALDAV_OWNER, "    (installed := owner)\n" + _CALDAV_OWNER),
        ("credentials", _CALDAV_OWNER, "    _installed_owner = owner\n" + _CALDAV_OWNER),
        ("credentials", _CALDAV_OWNER, "    from .x import evil as _installed_owner\n" + _CALDAV_OWNER),
        ("credentials", _CALDAV_OWNER, "    def _installed_owner(owner): return owner\n" + _CALDAV_OWNER),
        ("credentials", _CALDAV_OWNER, "    try: pass\n    except ValueError as installed: pass\n" + _CALDAV_OWNER),
        ("credentials", _CALDAV_STAGED, "        source_path = Path(source_path)\n"),
        ("credentials", _CALDAV_STAGED, _CALDAV_STAGED + "        source_path, _ = staging, 0\n"),
        ("credentials", "def _apply_caldav_remap(", "def _rewrite_caldav_db_refs(): pass\n\n\ndef _apply_caldav_remap("),
        ("rollback_credentials", '"calendar.local", archive_db, writable=False', "owner, archive_db, writable=False"),
        ("rollback_credentials", '"calendar.local", leaf, writable=False', '"calendar.local", leaf, writable=True'),
        ("rollback_credentials", '"calendar.local", leaf, writable=False', '"calendar.local", archive_db, writable=False'),
        ("rollback_credentials", _CALDAV_QUERY, "    o = open_recovery_validation\n    o(secret_ref, leaf, writable=True)\n" + _CALDAV_QUERY),
        (
            "rollback_credentials",
            _CALDAV_QUERY,
            "    from tldw_chatbook.DB.private_sqlite import open_recovery_validation as o\n"
            "    o(secret_ref, leaf, writable=True)\n" + _CALDAV_QUERY,
        ),
        (
            "rollback_credentials",
            _CALDAV_QUERY,
            "    from tldw_chatbook.DB import private_sqlite\n"
            "    private_sqlite.open_recovery_validation(secret_ref, leaf, writable=True)\n"
            + _CALDAV_QUERY,
        ),
    ],
)
def test_caldav_validation_opens_reject_changed_authority(tmp_path, name, before, after):
    module = f"tldw_chatbook/Backup_Recovery/{name}"
    path = PROJECT_ROOT / f"{module}.py"
    assert _private_sqlite_seam_violations(path, module)[1] == []
    source = path.read_text()
    assert source.count(before) == 1
    candidate = tmp_path / path.name
    candidate.write_text(source.replace(before, after))
    _, violations = _private_sqlite_seam_violations(candidate, module)
    assert violations
    assert all("unqualified recovery validation" in item for item in violations)


def test_notes_sync_state_inventory_row_is_exact_and_backup_excluded() -> None:
    # Selected by id, not by position: this row was the newest when the test
    # was written, but the inventory keeps growing (C51, task-21100) and the
    # subject here is C50's exact content, not its place in the table.
    row = next(r for r in _inventory_rows("C") if r["id"] == "C50")

    assert row == {
        "id": "C50",
        "module": "tldw_chatbook/Notes/notes_device_state_store",
        "symbol": "NotesDeviceStateStore._connect",
        "owner_id": "notes.sync_state",
        "classification": "private_file, read_only_uri",
        "intent": "device-private import receipts and lasting-sync state",
        "disposition": (
            "Migrated via `connect_private_sqlite`. The profile-local owner stores "
            "private import receipts plus bounded roots, bindings, cursors, journals, "
            "recovery, migration, and settings; public projections omit paths, "
            "content, hashes, recovery bytes, cursors, and exception text, read-only "
            "planning cannot create or migrate the owner, and it is excluded from "
            "portable export and centralized backup."
        ),
    }
    policy = SQLITE_OWNER_REGISTRY["notes.sync_state"]
    assert {kind.value for kind in policy.allowed_target_kinds} == {
        "private_file",
        "read_only_uri",
    }
    assert policy.centralized_backup_allowed is False
    assert policy.preserve_read_only_source_mode is False
    assert "notes.sync_state" not in {
        backup_row["owner_id"] for backup_row in _inventory_rows("B")
    }


def test_chunking_lab_recovery_is_a_private_non_backup_owner() -> None:
    row = next(row for row in _inventory_rows("C") if row["id"] == "C54")
    assert row["owner_id"] == "db.chunking_lab"
    policy = SQLITE_OWNER_REGISTRY[row["owner_id"]]
    assert policy.allowed_target_kinds == frozenset({SQLiteTargetKind.PRIVATE_FILE})
    assert policy.centralized_backup_allowed is False


def test_connection_and_backup_rows_record_completed_helper_migrations() -> None:
    connection_rows = _inventory_rows("C")
    backup_rows = _inventory_rows("B")

    assert (
        "Status: migrated and behaviorally verified for TASK-489"
        in INVENTORY_PATH.read_text(encoding="utf-8")
    )
    for row in connection_rows:
        helper = (
            "backup_connection_to_private"
            if row["id"] in {"C13", "C17", "C20"}
            else (
                "open_profile_migration_boundary_destination"
                if row["id"] == "C42"
                else (
                    "connect_private_sqlite_descriptor"
                    if row["id"] in {"C45", "C46", "C48"}
                    else "connect_private_sqlite"
                )
            )
        )
        if row["id"] == "C86":
            helper = "open_recovery_validation"
        assert row["disposition"].startswith(f"Migrated via `{helper}`.")
    for row in backup_rows:
        assert row["disposition"].startswith(f"Migrated via `{row['operation']}`.")


def test_parent_rows_and_explicit_exclusions_are_fully_reconciled() -> None:
    parent_rows = _inventory_rows("P")
    exclusion_rows = _inventory_rows("X")

    # TASK-32807.6 deleted P04's unreachable creator (get_project_databases_dir),
    # moving it to state=migrated like P05; no parent row remains "current".
    assert {row["id"] for row in parent_rows if row["state"] == "current"} == set()
    assert all(
        row["disposition"] == "justified_exclusion"
        for row in parent_rows
        if row["state"] == "current"
    )
    assert [row["id"] for row in exclusion_rows] == [
        "X01",
        "X02",
        "X03",
        "X04",
    ]
    assert all(row["exclusion"].strip() for row in exclusion_rows)


def test_registry_is_immutable_complete_and_points_to_production_modules() -> None:
    rows = [
        *_inventory_rows("C"),
        *_inventory_rows("B"),
        *_inventory_rows("P"),
    ]
    documented_owner_ids = {row["owner_id"] for row in rows}

    assert set(SQLITE_OWNER_REGISTRY) == documented_owner_ids
    assert SQLiteOwnerPolicy.__dataclass_params__.frozen
    for owner_id, policy in SQLITE_OWNER_REGISTRY.items():
        assert owner_id.strip() == owner_id
        assert owner_id
        assert policy.reason.strip()
        assert policy.allowed_target_kinds
        assert policy.allowed_target_kinds <= set(SQLiteTargetKind)
        assert (PROJECT_ROOT / f"{policy.production_module}.py").is_file()
        with pytest.raises(FrozenInstanceError):
            policy.reason = "mutated"  # type: ignore[misc]


def test_subscriptions_agent_reader_is_read_only_and_preserves_source_mode() -> None:
    policy = SQLITE_OWNER_REGISTRY["db.subscriptions.agent_read"]

    assert policy.production_module == "tldw_chatbook/DB/Subscriptions_DB"
    assert policy.allowed_target_kinds == frozenset({SQLiteTargetKind.READ_ONLY_URI})
    assert policy.preserve_read_only_source_mode is True


def test_backup_and_restore_rows_explicitly_opt_into_centralized_backup() -> None:
    backup_rows = _inventory_rows("B")

    assert Counter(row["operation"] for row in backup_rows) == Counter(
        {
            "backup_connection_to_private": 3,
            "backup_open_connections_to_private": 2,
            "backup_profile_migration_boundary": 1,
            "copy_private_sqlite": 25,
            "migrate_profile_store_to_candidate": 1,
        }
    )
    assert all(
        SQLITE_OWNER_REGISTRY[row["owner_id"]].centralized_backup_allowed
        for row in backup_rows
    )


def _direct_backup_sites(
    module: str,
    tree: ast.Module,
    nodes: Iterable[ast.AST],
) -> Iterable[tuple[str, str, str]]:
    if not any(
        isinstance(node, ast.Attribute) and node.attr == "backup" for node in nodes
    ):
        return
    visitor = _QualifiedCallNodeVisitor(
        lambda call: (
            isinstance(call.func, ast.Attribute) and call.func.attr == "backup"
        )
    )
    visitor.visit(tree)
    for symbol, call in visitor.calls:
        yield module, symbol, ast.unparse(call.func.value)


def _assert_direct_backup_census(
    sources: Iterable[tuple[str, ast.Module]],
) -> None:
    calls = Counter(
        site
        for module, tree in sources
        for site in _direct_backup_sites(module, tree, ast.walk(tree))
    )
    _assert_direct_backup_sites(calls)


def _assert_direct_backup_sites(calls: Counter[tuple[str, str, str]]) -> None:
    # Detached normalization uses the restricted candidate helper, which
    # reaches _backup_pages. The wrapper only reserves its source.
    assert calls == Counter(
        {
            ("tldw_chatbook/DB/private_sqlite", "_backup_pages", "source"): 1,
            (
                "tldw_chatbook/DB/base_db",
                "_QuiescentSQLiteConnection.backup",
                "super()",
            ): 1,
        }
    )


@pytest.mark.parametrize(
    "mutation",
    ["extra", "duplicate", "moved", "receiver", "other_module", "detached_direct"],
)
def test_direct_backup_census_rejects_unreviewed_calls(mutation: str) -> None:
    sources = {
        "tldw_chatbook/Backup_Recovery/detached_layout": (
            "def _normalize_sqlite(owner, main, destination, cancel):\n"
            "    return normalize_detached_candidate(owner, main, destination, cancel)\n"
        ),
        "tldw_chatbook/DB/private_sqlite": (
            "def _backup_pages(source, target):\n    source.backup(target)\n"
        ),
        "tldw_chatbook/DB/base_db": (
            "class _QuiescentSQLiteConnection:\n"
            "    def backup(self, target):\n"
            "        super().backup(target)\n"
        ),
    }
    _assert_direct_backup_census(
        (module, ast.parse(code)) for module, code in sources.items()
    )
    module = "tldw_chatbook/DB/base_db"
    if mutation == "extra":
        sources[module] += (
            "def unregistered(source, target):\n    source.backup(target)\n"
        )
    elif mutation == "duplicate":
        sources[module] += "        super().backup(target)\n"
    elif mutation == "moved":
        sources[module] = sources[module].replace("def backup(", "def other(")
    elif mutation == "receiver":
        sources[module] = sources[module].replace(
            "super().backup", "self.source.backup"
        )
    elif mutation == "detached_direct":
        detached = "tldw_chatbook/Backup_Recovery/detached_layout"
        sources[detached] = sources[detached].replace(
            "return normalize_detached_candidate(owner, main, destination, cancel)",
            "connection.backup(destination, pages=64, progress=progress, sleep=0)",
        )
    else:
        sources["tldw_chatbook/DB/unregistered"] = sources.pop(module)
    with pytest.raises(AssertionError):
        _assert_direct_backup_census(
            (module, ast.parse(code)) for module, code in sources.items()
        )


def test_backup_inventory_matches_current_sqlite_and_settings_operations(
    production_sqlite_census: _ProductionSqliteCensus,
) -> None:
    _assert_direct_backup_sites(production_sqlite_census.direct_backups)

    expected_calls = Counter(
        {
            (
                "tldw_chatbook/Backup_Recovery/recovered_media",
                "_RecoveredAdapter.capture",
                "copy_private_sqlite",
            ): 1,
            (
                "tldw_chatbook/Backup_Recovery/core_adapters",
                "_CoreAdapter.capture",
                "copy_private_sqlite",
            ): 1,
            (
                "tldw_chatbook/Plugins/backup",
                "_Plugins.capture",
                "copy_private_sqlite",
            ): 1,
            (
                "tldw_chatbook/TTS/recovery",
                "_Profiles.capture",
                "copy_private_sqlite",
            ): 1,
            (
                "tldw_chatbook/Research_Interop/recovery",
                "_Adapter.capture",
                "copy_private_sqlite",
            ): 1,
            (
                "tldw_chatbook/Writing_Interop/recovery",
                "_Adapter.capture",
                "copy_private_sqlite",
            ): 1,
            (
                "tldw_chatbook/Evals/recovery",
                "_Adapter.capture",
                "copy_private_sqlite",
            ): 1,
            (
                "tldw_chatbook/DB/ChaChaNotes_DB",
                "CharactersRAGDB.backup_database",
                "backup_connection_to_private",
            ): 1,
            (
                "tldw_chatbook/DB/Client_Media_DB_v2",
                "MediaDatabase.backup_database",
                "backup_connection_to_private",
            ): 1,
            (
                "tldw_chatbook/DB/Prompts_DB",
                "PromptsDatabase.backup_database",
                "backup_connection_to_private",
            ): 1,
            (
                "tldw_chatbook/TTS/profile_repository",
                "TTSProfileRepository._worker_online_backup",
                "backup_open_connections_to_private",
            ): 1,
            (
                "tldw_chatbook/TTS/profile_repository",
                "TTSProfileRepository._worker_publish_migrated_store",
                "migrate_profile_store_to_candidate",
            ): 1,
            (
                "tldw_chatbook/TTS/profile_repository",
                "TTSProfileRepository._worker_create_recovery_backup",
                "backup_open_connections_to_private",
            ): 1,
            (
                "tldw_chatbook/TTS/profile_migration_candidate",
                "ProfileMigrationBoundarySnapshot.backup_to",
                "backup_profile_migration_boundary",
            ): 1,
        }
    )
    expected_calls.update(
        {
            ("tldw_chatbook/Calendar_Interop/recovery", "_CalendarAdapter.capture", "copy_private_sqlite"): 1,
            (
                "tldw_chatbook/DB/recovery_dreams_guardian",
                "_GuardianAdapter.capture",
                "copy_private_sqlite",
            ): 1,
            (
                "tldw_chatbook/DB/recovery_dreams_guardian",
                "_DreamsAdapter.capture",
                "copy_private_sqlite",
            ): 1,
            (
                "tldw_chatbook/Scheduling/recovery",
                "_ScheduledTasksAdapter.capture",
                "copy_private_sqlite",
            ): 1,
            (
                "tldw_chatbook/Sync_Interop/recovery",
                "_SyncAdapter.capture",
                "copy_private_sqlite",
            ): 1,
            (
                "tldw_chatbook/Notes/recovery",
                "_FileNotesAdapter.capture",
                "copy_private_sqlite",
            ): 1,
            (
                "tldw_chatbook/Backup_Recovery/rag_indexing",
                "_Indexing.capture",
                "copy_private_sqlite",
            ): 1,
            (
                "tldw_chatbook/Kanban_Interop/recovery",
                "_KanbanAdapter.capture",
                "copy_private_sqlite",
            ): 1,
            (
                "tldw_chatbook/Backup_Recovery/sqlite_adapters",
                "_WorkspacesAdapter.capture",
                "copy_private_sqlite",
            ): 1,
            (
                "tldw_chatbook/Backup_Recovery/sqlite_adapters",
                "_AgentRunsAdapter.capture",
                "copy_private_sqlite",
            ): 1,
            (
                "tldw_chatbook/Backup_Recovery/sqlite_adapters",
                "_SubscriptionsAdapter.capture",
                "copy_private_sqlite",
            ): 1,
            (
                "tldw_chatbook/Notifications/recovery",
                "_NotificationsAdapter.capture",
                "copy_private_sqlite",
            ): 1,
            (
                "tldw_chatbook/Notifications/recovery",
                "_EventsAdapter.capture",
                "copy_private_sqlite",
            ): 1,
            (
                "tldw_chatbook/Personal_Context/recovery",
                "_capture_repository",
                "copy_private_sqlite",
            ): 1,  # TASK-40134
        }
    )
    assert production_sqlite_census.qualified_backups == expected_calls


def test_parent_creator_inventory_is_checked_and_has_a_disposition() -> None:
    parent_rows = _inventory_rows("P")

    assert {
        (row["module"], row["symbol"], row["creator_call"])
        for row in parent_rows
        if row["id"] not in {"P04", "P05"}
    } == (EXPECTED_PARENT_CREATORS)
    assert len({row["id"] for row in parent_rows}) == len(parent_rows)
    assert all(row["disposition"] in ALLOWED_PARENT_DISPOSITIONS for row in parent_rows)
    assert all(row["state"] in {"current", "migrated"} for row in parent_rows)
    assert all(row["rationale"].strip() for row in parent_rows)
    for row in parent_rows:
        policy = SQLITE_OWNER_REGISTRY[row["owner_id"]]
        assert policy.production_module == row["module"]

    for module, creator_call in {
        (row["module"], row["creator_call"]) for row in parent_rows
    }:
        source_path = PROJECT_ROOT / f"{module}.py"
        creator_calls = _qualified_calls(
            source_path,
            lambda call, expected=creator_call: ast.unparse(call) == expected,
        )
        expected_calls = Counter(
            row["symbol"]
            for row in parent_rows
            if row["module"] == module
            and row["creator_call"] == creator_call
            and row["state"] == "current"
        )
        assert creator_calls == expected_calls


def test_task_three_parent_creators_are_recorded_as_migrated() -> None:
    parent_rows = {row["id"]: row for row in _inventory_rows("P")}

    assert {
        parent_id: parent_rows[parent_id]["state"]
        for parent_id in (
            "P01",
            "P02",
            "P03",
            "P23",
            "P25",
            "P26",
            "P28",
        )
    } == {
        "P01": "migrated",
        "P02": "migrated",
        "P03": "migrated",
        "P23": "migrated",
        "P25": "migrated",
        "P26": "migrated",
        "P28": "migrated",
    }


def test_task_four_parent_creators_are_recorded_as_migrated() -> None:
    parent_rows = {row["id"]: row for row in _inventory_rows("P")}

    assert {
        parent_id: parent_rows[parent_id]["state"]
        for parent_id in (
            "P06",
            "P07",
            "P08",
            "P09",
            "P10",
            "P11",
            "P12",
            "P13",
            "P14",
        )
    } == {
        "P06": "migrated",
        "P07": "migrated",
        "P08": "migrated",
        "P09": "migrated",
        "P10": "migrated",
        "P11": "migrated",
        "P12": "migrated",
        "P13": "migrated",
        "P14": "migrated",
    }


def test_task_five_parent_creators_are_recorded_as_migrated() -> None:
    parent_rows = {row["id"]: row for row in _inventory_rows("P")}

    assert {
        parent_id: parent_rows[parent_id]["state"]
        for parent_id in ("P16", "P17", "P18", "P19")
    } == {
        "P16": "migrated",
        "P17": "migrated",
        "P18": "migrated",
        "P19": "migrated",
    }


def test_parent_creator_discovery_boundary_is_explicit() -> None:
    inventory = INVENTORY_PATH.read_text(encoding="utf-8")
    normalized_inventory = " ".join(inventory.split())

    assert (
        "arbitrary `mkdir` calls do not reveal whether a directory will own SQLite data"
        in normalized_inventory
    )
    assert (
        "A new non-direct database-parent owner must add a checked `P` row"
        in normalized_inventory
    )


def test_legacy_memory_and_parent_semantics_are_preserved_explicitly() -> None:
    connection_rows = {row["id"]: row for row in _inventory_rows("C")}
    parent_rows = {row["id"]: row for row in _inventory_rows("P")}

    for connection_id in ("C01", "C02", "C23", "C24", "C25", "C26", "C27", "C28"):
        assert "memory" in _classifications(connection_rows[connection_id])
        owner_id = connection_rows[connection_id]["owner_id"]
        assert SQLiteTargetKind.MEMORY in (
            SQLITE_OWNER_REGISTRY[owner_id].allowed_target_kinds
        )

    assert parent_rows["P02"]["disposition"] == "remove_obsolete_creation"
    assert parent_rows["P03"]["disposition"] == "remove_obsolete_creation"
    assert parent_rows["P05"]["disposition"] == "remove_obsolete_creation"
    assert parent_rows["P28"]["disposition"] == "secure_default"
    assert SQLITE_OWNER_REGISTRY[
        "runtime.server_parity_parent"
    ].allowed_target_kinds == frozenset({SQLiteTargetKind.PRIVATE_FILE})


def test_explicit_exclusions_and_absence_of_async_owner_are_documented() -> None:
    inventory = INVENTORY_PATH.read_text(encoding="utf-8")

    assert "JSONStorage._create_backup" in inventory
    assert "create_incremental_backup" in inventory
    assert "create_automated_backup" in inventory
    assert "No production `aiosqlite.connect` owner exists." in inventory
    assert not any(
        "aiosqlite.connect" in source_path.read_text(encoding="utf-8")
        for source_path in PRODUCTION_ROOT.rglob("*.py")
    )

    media_tree = _parse_source(PROJECT_ROOT / "tldw_chatbook/DB/Client_Media_DB_v2.py")
    media_placeholders = {
        node.name: node
        for node in media_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in {"create_incremental_backup", "create_automated_backup"}
    }
    assert set(media_placeholders) == {
        "create_incremental_backup",
        "create_automated_backup",
    }
    for function in media_placeholders.values():
        calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)]
        assert len(calls) == 1
        assert isinstance(calls[0].func, ast.Attribute)
        assert calls[0].func.attr == "warning"
        assert isinstance(function.body[-1], ast.Pass)

    tamagotchi_tree = _parse_source(
        PROJECT_ROOT / "tldw_chatbook/Widgets/Tamagotchi/tamagotchi_storage.py"
    )
    json_storage = next(
        node
        for node in tamagotchi_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "JSONStorage"
    )
    json_backup = next(
        node
        for node in json_storage.body
        if isinstance(node, ast.FunctionDef) and node.name == "_create_backup"
    )
    assert all(
        any(
            isinstance(node, ast.Call) and _is_named_call(node, "raw", method)
            for node in ast.walk(json_backup)
        )
        for method in ("file", "replace")
    )
    assert not any(
        isinstance(node, ast.Call) and _is_sqlite3_connect(node)
        for node in ast.walk(json_backup)
    )


@pytest.mark.parametrize("damage", ["expression", "site", "factory"])
def test_core_recovery_dispatch_exception_does_not_broaden(tmp_path, damage):
    source = (
        PROJECT_ROOT / "tldw_chatbook/Backup_Recovery/core_adapters.py"
    ).read_text()
    if damage == "expression":
        source = source.replace("copy_private_sqlite(self.backup_owner_id,", "copy_private_sqlite(requested_owner,")
        # Formatting may split the argument onto its own line.
        source = source.replace("self.backup_owner_id, item.path", "requested_owner, item.path")
        source = source.replace("self.backup_owner_id,\n", "requested_owner,\n")
    elif damage == "site":
        source += '\nfrom tldw_chatbook.DB.private_sqlite import copy_private_sqlite\ndef unreviewed(self, source, target):\n    copy_private_sqlite(self.backup_owner_id, source, target)\n'
    else:
        source = source.replace('"db.media.primary", "media_db_path"', '"db.unreviewed", "media_db_path"')
    candidate = tmp_path / "recovery_core.py"
    candidate.write_text(source)
    _, violations = _private_sqlite_seam_violations(
        candidate, "tldw_chatbook/Backup_Recovery/core_adapters"
    )
    assert any("non-literal owner_id" in violation for violation in violations)


def test_core_recovery_factory_exactly_matches_registered_backup_authority():
    from tldw_chatbook.DB.recovery_core import core_adapters
    adapters = core_adapters()
    assert {a.owner_id for a in adapters} == _CORE_RECOVERY_OWNERS
    assert all(a.__dataclass_params__.frozen for a in adapters)
    installed_domain_authority = {
        "recovery.domain.research", "recovery.domain.writing",
        "recovery.domain.evals", "recovery.domain.study",
        "recovery.mobile.preview",
    }
    installed_domain_authority |= {
        'recovery.operations.guardian',
        'recovery.operations.dreams',
        'recovery.operations.workspaces',
        'recovery.operations.agent_runs',
        'recovery.operations.subscriptions',
        'recovery.operations.scheduled_tasks',
        'recovery.operations.notifications',
        'recovery.operations.events',
        'recovery.operations.sync',
        'recovery.operations.file_notes',
        'recovery.operations.agent_logs',
        'recovery.operations.calendar',
        'recovery.operations.kanban',
        'recovery.operations.note_bindings',
        'recovery.files.persona',
        'recovery.files.tts',
        'recovery.recovered_media',
        'recovery.rag_indexing',
        'recovery.plugins.registry',  # TASK-40132
        'recovery.personal_context.repository',  # TASK-40134
    }
    assert {a.backup_owner_id for a in adapters} | installed_domain_authority == {
        name for name, policy in SQLITE_OWNER_REGISTRY.items() if policy.recovery_capture_allowed
    }
    from tldw_chatbook.Research_Interop.recovery import recovery_adapters as research
    from tldw_chatbook.Writing_Interop.recovery import recovery_adapters as writing
    from tldw_chatbook.Evals.recovery import recovery_adapters as evals
    from tldw_chatbook.Study_Interop.recovery import recovery_adapters as study
    assert {a.owner_id for factory in (research, writing, evals, study) for a in factory()} == {
        "research.local", "writing.local", "db.evals", "eval.definitions", "study.local", "quiz.local",
    }
    assert all(a.__dataclass_params__.frozen for factory in (research, writing, evals, study) for a in factory())


def test_rag_candidate_authority_is_read_only_and_backup_excluded(tmp_path):
    from tldw_chatbook.DB.private_sqlite import connect_private_sqlite

    policy = SQLITE_OWNER_REGISTRY["recovery.rag_projection_validation"]
    assert policy.allowed_target_kinds == frozenset({SQLiteTargetKind.READ_ONLY_URI})
    assert not policy.centralized_backup_allowed and not policy.recovery_capture_allowed
    assert not policy.foreign_read_only_source
    assert not any(row["owner_id"] == "recovery.rag_projection_validation" for row in _inventory_rows("B"))
    with pytest.raises(ValueError):
        connect_private_sqlite("recovery.rag_projection_validation", tmp_path / "must-not-create.db")
    assert not (tmp_path / "must-not-create.db").exists()


@pytest.mark.parametrize(
    "module,class_name,owner_id",
    [
        (
            "tldw_chatbook/Backup_Recovery/sqlite_adapters",
            "_SubscriptionsAdapter",
            "db.subscriptions",
        ),
        (
            "tldw_chatbook/Backup_Recovery/recovered_media",
            "_RecoveredAdapter",
            "recovered.media",
        ),
    ],
)
@pytest.mark.parametrize("damage", ["expression", "site", "declaration"])
def test_fixed_restore_dispatch_rejects_changed_authority(
    tmp_path, module, class_name, owner_id, damage
):
    source = (PROJECT_ROOT / f"{module}.py").read_text()
    if damage == "expression":
        source = source.replace("self.owner_id, candidate, writable=", "requested_owner, candidate, writable=")
    elif damage == "site":
        source = source.replace("def validate_restore(", "def unreviewed_restore(")
    else:
        source = source.replace(f'"{owner_id}"', '"unreviewed.owner"')
    candidate = tmp_path / "changed.py"
    candidate.write_text(source)
    _, violations = _private_sqlite_seam_violations(candidate, module)
    assert any("unqualified recovery validation" in value for value in violations)


@pytest.mark.parametrize("damage", ["expression", "site", "selection"])
def test_file_notes_core_read_requires_exact_selected_authority(tmp_path, damage):
    source = (PROJECT_ROOT / "tldw_chatbook/Notes/recovery.py").read_text()
    if damage == "expression":
        source = source.replace("core.backup_owner_id", "requested_owner")
    elif damage == "site":
        source = source.replace("def discover(self, config):", "def unreviewed(self, config):")
    else:
        source = source.replace('a.owner_id == "db.chachanotes.primary"', 'a.owner_id == requested_owner')
    candidate = tmp_path / "changed.py"
    candidate.write_text(source)
    _, violations = _private_sqlite_seam_violations(candidate, "tldw_chatbook/Notes/recovery")
    assert any("non-literal owner_id" in value for value in violations)


def test_plugins_registry_is_private_readonly_and_memory_without_backup() -> None:
    policy = SQLITE_OWNER_REGISTRY["plugins.registry"]
    assert policy.production_module == "tldw_chatbook/Plugins/registry"
    assert policy.allowed_target_kinds == frozenset(
        {
            SQLiteTargetKind.PRIVATE_FILE,
            SQLiteTargetKind.MEMORY,
            SQLiteTargetKind.READ_ONLY_URI,
        }
    )
    assert not policy.centralized_backup_allowed
    assert not policy.preserve_read_only_source_mode
    rows = [
        row for row in _inventory_rows("C") if row["owner_id"] == "plugins.registry"
    ]
    assert {row["symbol"] for row in rows} == {
        "PluginRegistry.__init__",
        "PluginRegistry._reference_schema",
    }


@pytest.mark.parametrize("damage", ["owner", "path", "namespace", "validation", "guard", "reassign", "order"])
def test_response_rule_import_dispatch_is_exact_and_validated(tmp_path, damage):
    path = PROJECT_ROOT / "tldw_chatbook/DB/recovery_response_rules.py"
    source = path.read_text()
    module = "tldw_chatbook/DB/recovery_response_rules"
    _, clean = _private_sqlite_seam_violations(path, module)
    assert clean == []
    if damage == "owner":
        source = source.replace('a.owner_id == "db.chachanotes.primary"', 'a.owner_id == "db.media.primary"')
    elif damage == "path":
        source = source.replace("owner.owner_id, candidate, writable=True", "owner.owner_id, alternate, writable=True")
    elif damage == "namespace":
        module += "_unreviewed"
    elif damage == "validation":
        source = source.replace("issues = validate_candidate(owner, candidate, cancel, migrate=False)", "issues = ()")
    elif damage == "guard":
        source = source.replace("raise ValueError(issues[0])", "pass")
    elif damage == "reassign":
        source = source.replace("    with open_recovery_validation(", '    owner = requested_owner\n    with open_recovery_validation(')
    else:
        line = '    issues = validate_candidate(owner, candidate, cancel, migrate=False)\n'
        source = source.replace(line, "") + line
    candidate = tmp_path / "recovery.py"
    candidate.write_text(source)
    _, violations = _private_sqlite_seam_violations(candidate, module)
    assert any("unqualified recovery validation" in violation for violation in violations)


@pytest.mark.parametrize(
    "before,after",
    [
        ("installed = _installed_owner(owner_id)", "installed = owner_id"),
        ("installed.owner_id, path", "owner_id, path"),
        ("writable=False", "writable=True"),
        ("with_restrictions=True", "with_restrictions=False"),
        ("cancel=cancel", "cancel=None"),
        ("_custody=_custody", "_custody=None"),
    ],
)
def test_installed_candidate_opener_qualification_rejects_changed_authority(
    tmp_path, before, after
):
    path = PRODUCTION_ROOT / "Backup_Recovery/sqlite_validation.py"
    tree = _parse_source(path)
    helper = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_open_installed_candidate"
    )
    source = ast.unparse(helper)
    assert before in source
    candidate = tmp_path / "sqlite_validation.py"
    candidate.write_text(source.replace(before, after))
    _calls, violations = _private_sqlite_seam_violations(
        candidate, "tldw_chatbook/Backup_Recovery/sqlite_validation"
    )
    assert violations == [
        "tldw_chatbook/Backup_Recovery/sqlite_validation:_open_installed_candidate: unqualified recovery validation"
    ]


@pytest.mark.parametrize(
    "before,after",
    [
        ("read_only=True", "read_only=False"),
        ("must_exist=True", "must_exist=False"),
        ("immutable=False", "immutable=True"),
        ("isolation_level=None", "isolation_level='DEFERRED'"),
        ("cached_statements=0", "cached_statements=128"),
        ("scope.bind(connection, path)", "scope.bind(connection, alternate)"),
        ("connection.close()", "sqlite3.Connection.close(connection)"),
        ("scope.uncertain(connection)", "pass"),
        ("scope.retired(connection)", "pass"),
    ],
)
def test_completion_read_qualification_rejects_changed_native_lifetime(
    tmp_path, before, after
):
    tree = _parse_source(
        PRODUCTION_ROOT / "Backup_Recovery/mobile_consolidation_recovery.py"
    )
    helper = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_open_completion_read"
    )
    source = ast.unparse(helper)
    assert before in source
    candidate = tmp_path / "completion.py"
    candidate.write_text(source.replace(before, after))
    _, violations = _private_sqlite_seam_violations(
        candidate, "tldw_chatbook/Backup_Recovery/mobile_consolidation_recovery"
    )
    assert violations == [
        "tldw_chatbook/Backup_Recovery/mobile_consolidation_recovery:_open_completion_read: unqualified ordinary completion read"
    ]


@pytest.mark.parametrize(
    "path,old,new",
    [
        (
            "Backup_Recovery/detached_layout.py",
            "target_parent = normal /",
            "target_parent = source /",
        ),
        (
            "Backup_Recovery/detached_layout.py",
            "def _normalize_sqlite(",
            "def unchecked_normalize(",
        ),
        (
            "Backup_Recovery/detached_layout.py",
            "normalize_detached_candidate(owner, main, destination, cancel)",
            "normalize_detached_candidate(owner, source, destination, cancel)",
        ),
        (
            "Backup_Recovery/sqlite_validation.py",
            "_connect_recovery_candidate(destination, writable=True)",
            "_connect_recovery_candidate(source, writable=True)",
        ),
        (
            "Backup_Recovery/sqlite_validation.py",
            "installed = _installed_owner(owner.owner_id)\n    issues, _",
            "installed = owner\n    issues, _",
        ),
        (
            "Backup_Recovery/sqlite_validation.py",
            "writable=migrate or normalize_to is not None,\n            with_restrictions=True,",
            "writable=migrate or normalize_to is not None,\n            with_restrictions=False,",
        ),
        (
            "Backup_Recovery/sqlite_validation.py",
            "installed, source, cancel, migrate=False, normalize_to=destination",
            "installed, source, None, migrate=False, normalize_to=destination",
        ),
        (
            "Backup_Recovery/sqlite_validation.py",
            "if issues:\n        raise ValueError(issues[0])\n    return validated_schema_version",
            "if False:\n        raise ValueError(issues[0])\n    return validated_schema_version",
        ),
        (
            "Backup_Recovery/sqlite_validation.py",
            "with create_private_file(destination):",
            "with _regular(destination):",
        ),
        (
            "Backup_Recovery/sqlite_validation.py",
            "connection, output, restore=False",
            "output, connection, restore=False",
        ),
        (
            "Backup_Recovery/sqlite_validation.py",
            "pages=64",
            "pages=-1",
        ),
        (
            "Backup_Recovery/sqlite_validation.py",
            "progress_guard=progress_guard",
            "progress_guard=None",
        ),
        (
            "Backup_Recovery/sqlite_validation.py",
            "output.enable_load_extension(False)",
            "output.enable_load_extension(True)",
        ),
        (
            "Backup_Recovery/sqlite_validation.py",
            "return validated_schema_version(installed, destination, cancel)",
            "return _version(connection, installed.owner_id)",
        ),
        (
            "Backup_Recovery/sqlite_validation.py",
            "output.enable_load_extension(False)",
            "sqlite3.connect(destination)\n        output.enable_load_extension(False)",
        ),
        (
            "DB/private_sqlite.py",
            "        pages=pages,\n        progress=abort_busy,",
            "        pages=-1,\n        progress=abort_busy,",
        ),
        (
            "DB/private_sqlite.py",
            "        immutable=not writable,\n        isolation_level=None,",
            "        immutable=False,\n        isolation_level=None,",
        ),
    ],
)
def test_detached_normalization_census_refuses_semantic_or_caller_drift(path, old, new):
    source = (PRODUCTION_ROOT / path).read_text()
    module = Path(path).stem
    _assert_detached_normalization_source(source, module)
    assert old in source
    with pytest.raises(AssertionError):
        _assert_detached_normalization_source(source.replace(old, new, 1), module)


# Exact source qualification travels with the complete restricted operation.
_RECOVERY_VALIDATION_COORDINATOR_SOURCE = '''
@contextmanager
def _open_recovery_validation(owner_id: 'str', candidate: 'Path', *, writable: 'bool', with_restrictions: 'bool'=False, cancel=None, _custody=None) -> 'Iterator[sqlite3.Connection | tuple[sqlite3.Connection, Any]]':
    """Open a disposable candidate with restrictions before any imported query.

    The caller owns staging and must never pass a live destination. This authority
    deliberately does not enroll the candidate as an ordinary profile resource.
    Internal validators may request the original restriction budget alongside
    the connection so catalog inspection and later checks share one deadline.
    """
    from tldw_chatbook.Backup_Recovery.sqlite_validation import _installed_owner, _recovery_restriction_scope, _restrict_connection
    from tldw_chatbook.DB import private_sqlite as _sqlite
    _installed_owner(owner_id)
    if writable:
        _refuse_sidecar(candidate, '-journal')
    with _sqlite.contextlib.ExitStack() as resources:
        if _custody is None:
            connection = resources.enter_context(_sqlite.contextlib.closing(_sqlite._connect_registered_sqlite('recovery.validation', candidate, read_only=not writable, must_exist=True, immutable=not writable, isolation_level=None, cached_statements=0, timeout=0)))
        else:
            if writable:
                raise ValueError('captured_validation_is_read_only')
            from tldw_chatbook.Backup_Recovery.archive_reader import _regular
            from tldw_chatbook.Backup_Recovery.storage_admission import _CaptureLease
            stream = resources.enter_context(_regular(candidate, _custody=_custody))
            lease = _CaptureLease(_custody.scope)
            lease.descriptor_outcome = _sqlite._SQLiteDescriptorOutcome()
            resources.callback(lease.retire)
            connection = _sqlite.connect_private_sqlite_descriptor('recovery.validation', stream.fileno(), _native_outcome=lease.descriptor_outcome, isolation_level=None, cached_statements=0, timeout=0)
            lease.attach(connection)
        restrictions = _restrict_connection(connection, cancel)
        restrictions.capture_scope = None if _custody is None else _custody.scope
        restrictions.capture_stream = None if _custody is None else stream
        with _recovery_restriction_scope(connection, restrictions):
            yield ((connection, restrictions) if with_restrictions else connection)
'''

_RECOVERY_VALIDATION_WRAPPER_SOURCE = '''
@contextlib.contextmanager
def open_recovery_validation(owner_id: str, candidate: Path, *, writable: bool, with_restrictions: bool=False, cancel=None, _custody=None) -> Iterator[sqlite3.Connection | tuple[sqlite3.Connection, Any]]:
    """Open a disposable candidate with restrictions before any imported query.

    The caller owns staging and must never pass a live destination. This authority
    deliberately does not enroll the candidate as an ordinary profile resource.
    Internal validators may request the original restriction budget alongside
    the connection so catalog inspection and later checks share one deadline.
    """
    from tldw_chatbook.Backup_Recovery.sqlite_validation import _open_recovery_validation
    with _open_recovery_validation(owner_id, candidate, writable=writable, with_restrictions=with_restrictions, cancel=cancel, _custody=_custody) as opened:
        yield opened
'''

_RECOVERY_VALIDATION_TRANSPORT_SITES = Counter(
    {
        (
            "tldw_chatbook/Backup_Recovery/sqlite_validation",
            "_open_recovery_validation",
            "_connect_registered_sqlite",
        ): 1,
        (
            "tldw_chatbook/Backup_Recovery/sqlite_validation",
            "_open_recovery_validation",
            "connect_private_sqlite_descriptor",
        ): 1,
        (
            "tldw_chatbook/Backup_Recovery/sqlite_validation",
            "_write_normalized_candidate",
            "_connect_recovery_candidate",
        ): 1,
        (
            "tldw_chatbook/DB/private_sqlite",
            "_connect_recovery_candidate",
            "_connect_registered_sqlite",
        ): 1,
        (
            "tldw_chatbook/DB/private_sqlite",
            "_snapshot_connection_to_memory",
            "_connect_registered_sqlite",
        ): 1,
        (
            "tldw_chatbook/DB/private_sqlite",
            "_validate_closed_profile_migration_destination",
            "_connect_registered_sqlite",
        ): 1,
        (
            "tldw_chatbook/DB/private_sqlite",
            "backup_connection_to_private",
            "_connect_registered_sqlite",
        ): 1,
        (
            "tldw_chatbook/DB/private_sqlite",
            "connect_private_sqlite",
            "_connect_registered_sqlite",
        ): 1,
        (
            "tldw_chatbook/DB/private_sqlite",
            "connect_private_sqlite_descriptor",
            "_connect_registered_sqlite",
        ): 1,
        (
            "tldw_chatbook/DB/private_sqlite",
            "copy_private_sqlite",
            "_connect_registered_sqlite",
        ): 2,
        (
            "tldw_chatbook/DB/private_sqlite",
            "migrate_profile_store_to_candidate",
            "connect_private_sqlite_descriptor",
        ): 1,
        (
            "tldw_chatbook/DB/private_sqlite",
            "open_canonical_profile_migration_destination",
            "_connect_registered_sqlite",
        ): 1,
        (
            "tldw_chatbook/DB/private_sqlite",
            "open_profile_migration_boundary_destination",
            "_connect_registered_sqlite",
        ): 1,
        (
            "tldw_chatbook/DB/private_sqlite",
            "open_recovery_validation",
            "_open_recovery_validation",
        ): 1,
        (
            "tldw_chatbook/DB/private_sqlite",
            "restore_private_sqlite",
            "_connect_registered_sqlite",
        ): 3,
        (
            "tldw_chatbook/TTS/profile_migration_publication",
            "_immutable_validate",
            "connect_private_sqlite_descriptor",
        ): 1,
        (
            "tldw_chatbook/TTS/profile_migration_recovery",
            "_validate_authoritative_targets",
            "connect_private_sqlite_descriptor",
        ): 1,
        (
            "tldw_chatbook/TTS/profile_schema",
            "_open_helper_exact_current_profile_store",
            "_connect_registered_sqlite",
        ): 1,
        (
            "tldw_chatbook/TTS/profile_schema",
            "_open_native_exact_current_profile_store",
            "connect_private_sqlite_descriptor",
        ): 1,
    }
)


def _assert_validation_operation_source(source_path: Path, *, wrapper: bool) -> None:
    expected = ast.parse(
        _RECOVERY_VALIDATION_WRAPPER_SOURCE
        if wrapper
        else _RECOVERY_VALIDATION_COORDINATOR_SOURCE
    ).body[0]
    tree = _parse_source(source_path)
    functions = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == expected.name
    ]
    assert len(functions) == 1
    assert functions[0] in tree.body
    assert ast.dump(functions[0]) == ast.dump(expected)


def _validation_transport_sites(
    source_path: Path,
    module: str,
    *,
    tree: ast.Module | None = None,
    nodes: tuple[ast.AST, ...] | None = None,
) -> Counter:
    return Counter(
        (module, symbol, seam)
        for symbol, seam, _call in _qualified_private_sqlite_calls(
            source_path, validation_transport=True, tree=tree, nodes=nodes
        )
    )


def _assert_validation_transport_census(current: Counter) -> None:
    assert current == _RECOVERY_VALIDATION_TRANSPORT_SITES


@dataclass
class _ProductionSqliteCensus:
    raw_connections: Counter[tuple[str, str]]
    direct_backups: Counter[tuple[str, str, str]]
    qualified_backups: Counter[tuple[str, str, str]]
    validation: Counter[tuple[str, str, str]]
    public_calls: int
    violations: list[str]


@pytest.fixture(scope="module")
def production_sqlite_census() -> _ProductionSqliteCensus:
    # The four production checks examine the same checkout. Keep only their
    # findings between tests, and discard each parsed file after projecting it.
    census = _ProductionSqliteCensus(Counter(), Counter(), Counter(), Counter(), 0, [])
    for source_path in PRODUCTION_ROOT.rglob("*.py"):
        module = source_path.relative_to(PROJECT_ROOT).with_suffix("").as_posix()
        tree = _parse_source(source_path)
        nodes = tuple(ast.walk(tree))
        for symbol, count in _qualified_sqlite_connect_calls(
            source_path, tree=tree, nodes=nodes
        ).items():
            census.raw_connections[(module, symbol)] += count
        census.direct_backups.update(_direct_backup_sites(module, tree, nodes))
        calls, violations = _private_sqlite_seam_violations(
            source_path, module, tree=tree, nodes=nodes
        )
        census.public_calls += len(calls)
        census.violations.extend(violations)
        census.qualified_backups.update(
            (module, symbol, seam)
            for symbol, seam, _ in calls
            if seam in {
                "backup_connection_to_private",
                "backup_open_connections_to_private",
                "backup_profile_migration_boundary",
                "copy_private_sqlite",
                "migrate_profile_store_to_candidate",
                "restore_private_sqlite",
            }
        )
        census.validation.update(
            _validation_transport_sites(source_path, module, tree=tree, nodes=nodes)
        )
        del calls, tree, nodes
    return census


def test_recovery_validation_operation_and_compatibility_are_exact(
    production_sqlite_census: _ProductionSqliteCensus,
) -> None:
    _assert_validation_operation_source(
        PRODUCTION_ROOT / "Backup_Recovery/sqlite_validation.py", wrapper=False
    )
    _assert_validation_operation_source(
        PRODUCTION_ROOT / "DB/private_sqlite.py", wrapper=True
    )
    _assert_validation_transport_census(production_sqlite_census.validation)


@pytest.mark.parametrize(
    "before,after",
    [
        ("_installed_owner(owner_id)", "pass"),
        ("'recovery.validation'", "'recovery.credentials'"),
        ("read_only=not writable", "read_only=False"),
        ("must_exist=True", "must_exist=False"),
        ("immutable=not writable", "immutable=False"),
        ("isolation_level=None", "isolation_level='DEFERRED'"),
        ("cached_statements=0", "cached_statements=128"),
        ("timeout=0", "timeout=5"),
        ("if writable:", "if False:"),
        ("_custody=_custody", "_custody=None"),
        ("_CaptureLease(_custody.scope)", "_CaptureLease(None)"),
        ("_sqlite._SQLiteDescriptorOutcome()", "None"),
        ("resources.callback(lease.retire)", "pass"),
        ("_native_outcome=lease.descriptor_outcome", "_native_outcome=None"),
        ("lease.attach(connection)", "pass"),
        (
            "_restrict_connection(connection, cancel)",
            "_restrict_connection(connection, None)",
        ),
        (
            "restrictions.capture_scope = None if _custody is None else _custody.scope",
            "restrictions.capture_scope = None",
        ),
        (
            "restrictions.capture_stream = None if _custody is None else stream",
            "restrictions.capture_stream = None",
        ),
        (
            "_recovery_restriction_scope(connection, restrictions)",
            "_recovery_restriction_scope(connection, _restrict_connection(connection, cancel))",
        ),
        ("_sqlite._connect_registered_sqlite(", "_sqlite.connect_private_sqlite("),
        ("_sqlite.connect_private_sqlite_descriptor(", "unrestricted_descriptor("),
        (
            "with _sqlite.contextlib.ExitStack() as resources:",
            "with replacement_stack() as resources:",
        ),
    ],
)
def test_recovery_validation_operation_rejects_changed_authority(
    tmp_path, before, after
):
    assert before in _RECOVERY_VALIDATION_COORDINATOR_SOURCE
    source = tmp_path / "sqlite_validation.py"
    source.write_text(_RECOVERY_VALIDATION_COORDINATOR_SOURCE.replace(before, after))
    with pytest.raises(AssertionError):
        _assert_validation_operation_source(source, wrapper=False)


@pytest.mark.parametrize(
    "before,after",
    [
        ("owner_id, candidate", "candidate, owner_id"),
        ("writable=writable", "writable=True"),
        ("with_restrictions=with_restrictions", "with_restrictions=False"),
        ("cancel=cancel", "cancel=None"),
        ("_custody=_custody", "_custody=None"),
        ("yield opened", "yield None"),
    ],
)
def test_recovery_validation_wrapper_rejects_changed_forwarding(
    tmp_path, before, after
):
    assert before in _RECOVERY_VALIDATION_WRAPPER_SOURCE
    source = tmp_path / "private_sqlite.py"
    source.write_text(_RECOVERY_VALIDATION_WRAPPER_SOURCE.replace(before, after))
    with pytest.raises(AssertionError):
        _assert_validation_operation_source(source, wrapper=True)


@pytest.mark.parametrize("wrapper", [False, True])
def test_recovery_validation_source_rejects_duplicate_operation(tmp_path, wrapper):
    body = (
        _RECOVERY_VALIDATION_WRAPPER_SOURCE
        if wrapper
        else _RECOVERY_VALIDATION_COORDINATOR_SOURCE
    )
    source = tmp_path / "duplicate.py"
    source.write_text(body + "\n" + body)
    with pytest.raises(AssertionError):
        _assert_validation_operation_source(source, wrapper=wrapper)


@pytest.mark.parametrize(
    "statement,call,seam",
    [
        (
            "from tldw_chatbook.DB.private_sqlite import _connect_registered_sqlite as original\nalias = original",
            "alias",
            "_connect_registered_sqlite",
        ),
        (
            "from tldw_chatbook.DB import private_sqlite as original\nalias = original",
            "alias.connect_private_sqlite_descriptor",
            "connect_private_sqlite_descriptor",
        ),
        (
            "import tldw_chatbook.Backup_Recovery.sqlite_validation as original\nalias = original._open_recovery_validation",
            "alias",
            "_open_recovery_validation",
        ),
        (
            "from tldw_chatbook.Backup_Recovery.sqlite_validation import _open_recovery_validation as original\nalias = original",
            "alias",
            "_open_recovery_validation",
        ),
    ],
)
def test_recovery_validation_transport_counts_aliased_foreign_calls(
    tmp_path, statement, call, seam
):
    source = tmp_path / "foreign.py"
    source.write_text(
        statement
        + f"\ndef forged():\n    return {call}('recovery.validation', candidate)\n"
    )
    added = _validation_transport_sites(source, "tldw_chatbook/forged")
    assert added == Counter({("tldw_chatbook/forged", "forged", seam): 1})
    with pytest.raises(AssertionError):
        _assert_validation_transport_census(
            _RECOVERY_VALIDATION_TRANSPORT_SITES + added
        )


def test_recovery_validation_transport_counts_forged_duplicate_and_missing_site(
    tmp_path,
):
    source = tmp_path / "duplicate.py"
    source.write_text(_RECOVERY_VALIDATION_COORDINATOR_SOURCE)
    foreign = _validation_transport_sites(source, "tldw_chatbook/forged")
    assert foreign == Counter(
        {
            (
                "tldw_chatbook/forged",
                "_open_recovery_validation",
                "_connect_registered_sqlite",
            ): 1,
            (
                "tldw_chatbook/forged",
                "_open_recovery_validation",
                "connect_private_sqlite_descriptor",
            ): 1,
        }
    )
    with pytest.raises(AssertionError):
        _assert_validation_transport_census(
            _RECOVERY_VALIDATION_TRANSPORT_SITES + foreign
        )
    actual = _validation_transport_sites(
        source, "tldw_chatbook/Backup_Recovery/sqlite_validation"
    )
    assert actual.total() == 2
    missing = _RECOVERY_VALIDATION_TRANSPORT_SITES - actual
    with pytest.raises(AssertionError):
        _assert_validation_transport_census(missing)


def test_recovery_validation_operation_rejects_late_retirement_registration(tmp_path):
    source = _RECOVERY_VALIDATION_COORDINATOR_SOURCE
    callback = "            resources.callback(lease.retire)\n"
    attachment = "            lease.attach(connection)\n"
    assert source.count(callback) == source.count(attachment) == 1
    changed = source.replace(callback, "").replace(attachment, callback + attachment)
    assert ast.dump(ast.parse(changed)) != ast.dump(ast.parse(source))
    path = tmp_path / "sqlite_validation.py"
    path.write_text(changed)
    with pytest.raises(AssertionError):
        _assert_validation_operation_source(path, wrapper=False)
