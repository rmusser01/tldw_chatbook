"""TASK-25704: statically visible ``DEPENDENCIES_AVAILABLE`` reads outside its owner are reviewed.

``optional_deps.DEPENDENCIES_AVAILABLE`` is seeded with every key ``False``
and, under the default lazy mode, a key only turns ``True`` once something runs
its checker -- nothing does that automatically. So a raw ``False`` means
"nobody checked" as often as "not installed", and a reader that renders it as
"unavailable" lies on a machine where the extra is installed (TASK-24704: the
Console Inspect rail showed "RAG: Unavailable" with the extras present).

Readers should call a probe instead. On a render path use a cheap one:
``embeddings_rag_deps_installed``, ``Library.ingest_capabilities._is_installed``
or a ``find_spec`` check (no import, no registry write).
``lazy_embeddings_rag_available`` is NOT one of them: on a False it runs
``check_embeddings_rag_deps``, which imports torch, transformers and chromadb,
so keep it for a genuine first use, not for drawing a status.

The few sites that still touch the registry directly are listed below with the
reason each is safe. The scanner sees the name, attribute access, aliased
imports and ``getattr`` with the literal name; it cannot see names computed at
run time. A new site fails this test until it is either rewritten to probe or
added here with its reason; a row whose site is gone fails too, so the list
cannot go stale.
"""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "tldw_chatbook"
_REGISTRY = "DEPENDENCIES_AVAILABLE"
_OWNER = "Utils/optional_deps.py"

#: (path under tldw_chatbook, enclosing function) -> why the direct read is safe.
REVIEWED_SITES: dict[tuple[str, str], str] = {
    ("Library/ingest_capabilities.py", "_is_installed"): (
        "trusts only a True; anything else falls through to a memoised find_spec probe"
    ),
    ("Web_Server/serve.py", "check_web_server_available"): (
        "trusts only a True; otherwise runs check_web_server_deps, and writes "
        "False only after that probe raised"
    ),
    ("Utils/doctor.py", "check_optional_dependencies"): (
        "runs initialize_dependency_checks before reading the registry"
    ),
    ("Utils/widget_helpers.py", "show_feature_alert"): (
        "a True only suppresses an alert the caller already decided to show; "
        "a pristine False never produces an 'unavailable' on its own"
    ),
}


def _is_getattr_of_registry(node: ast.AST) -> bool:
    """``getattr(module, "DEPENDENCIES_AVAILABLE"[, default])``."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value == _REGISTRY
    )


def _registry_sites(tree: ast.AST) -> set[str]:
    """Return the enclosing function name of every reference to the registry.

    Matched: the bare name, an attribute (``optional_deps.DEPENDENCIES_AVAILABLE``),
    a name bound by ``from ... import DEPENDENCIES_AVAILABLE as alias`` anywhere
    in the module, and ``getattr`` with the literal name. Not matched: names
    computed at run time (``getattr`` with a variable, ``importlib`` lookups).
    """
    names = {_REGISTRY} | {
        alias.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.name == _REGISTRY and alias.asname
    }
    sites: set[str] = set()

    def visit(node: ast.AST, scope: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = node.name
        if (
            (isinstance(node, ast.Name) and node.id in names)
            or (isinstance(node, ast.Attribute) and node.attr == _REGISTRY)
            or _is_getattr_of_registry(node)
        ):
            sites.add(scope)
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree, "<module>")
    return sites


def _all_sites() -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        relative = path.relative_to(PACKAGE_ROOT).as_posix()
        if relative == _OWNER:
            continue
        source = path.read_text(encoding="utf-8")
        if _REGISTRY not in source:
            continue
        tree = ast.parse(source, filename=str(path))
        found.update((relative, scope) for scope in _registry_sites(tree))
    return found


def test_no_unreviewed_dependency_registry_reads() -> None:
    unreviewed = sorted(_all_sites() - REVIEWED_SITES.keys())
    assert not unreviewed, (
        "These read optional_deps.DEPENDENCIES_AVAILABLE directly. Its keys "
        "start False and stay False until a checker runs, so a raw read reports "
        "installed extras as missing. Call a probe instead (see this module's "
        "docstring), or add the site to REVIEWED_SITES with the reason it is "
        f"safe: {unreviewed}"
    )


def test_reviewed_sites_still_exist() -> None:
    stale = sorted(REVIEWED_SITES.keys() - _all_sites())
    assert not stale, f"Remove these rows; the reads are gone: {stale}"


def test_scanner_finds_reads_in_every_form() -> None:
    """Negative control: every matched form is seen; prose and imports are not."""
    source = (
        "from tldw_chatbook.Utils.optional_deps import DEPENDENCIES_AVAILABLE as deps\n"
        "def a():\n"
        "    return DEPENDENCIES_AVAILABLE['x']\n"
        "def b():\n"
        "    return DEPENDENCIES_AVAILABLE.get('x', False)\n"
        "def c():\n"
        "    return optional_deps.DEPENDENCIES_AVAILABLE.get('x')\n"
        "def d():\n"
        "    '''Mentions DEPENDENCIES_AVAILABLE only in prose.'''\n"
        "def e():\n"
        "    return deps.get('x', False)\n"
        "def f():\n"
        "    return getattr(optional_deps, 'DEPENDENCIES_AVAILABLE')['x']\n"
        "def g():\n"
        "    from tldw_chatbook.Utils.optional_deps import DEPENDENCIES_AVAILABLE as reg\n"
        "    return reg['x']\n"
    )
    assert _registry_sites(ast.parse(source)) == {"a", "b", "c", "e", "f", "g"}
