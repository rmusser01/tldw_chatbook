"""TASK-25704: every direct ``DEPENDENCIES_AVAILABLE`` read outside its owner is reviewed.

``optional_deps.DEPENDENCIES_AVAILABLE`` is seeded with every key ``False``
and, under the default lazy mode, a key only turns ``True`` once something runs
its checker -- nothing does that automatically. So a raw ``False`` means
"nobody checked" as often as "not installed", and a reader that renders it as
"unavailable" lies on a machine where the extra is installed (TASK-24704: the
Console Inspect rail showed "RAG: Unavailable" with the extras present).

Readers should call a probe instead (``embeddings_rag_deps_installed``,
``lazy_embeddings_rag_available``, ``Library.ingest_capabilities._is_installed``
or a ``find_spec`` check). The few sites that still touch the registry directly
are listed below with the reason each is safe. A new site fails this test until
it is either rewritten to probe or added here with its reason; a row whose site
is gone fails too, so the list cannot go stale.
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


def _registry_sites(tree: ast.AST) -> set[str]:
    """Return the enclosing function name of every reference to the registry."""
    sites: set[str] = set()

    def visit(node: ast.AST, scope: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = node.name
        if (isinstance(node, ast.Name) and node.id == _REGISTRY) or (
            isinstance(node, ast.Attribute) and node.attr == _REGISTRY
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
    """Negative control: subscript, ``.get`` and attribute forms are all seen."""
    source = (
        "def a():\n"
        "    return DEPENDENCIES_AVAILABLE['x']\n"
        "def b():\n"
        "    return DEPENDENCIES_AVAILABLE.get('x', False)\n"
        "def c():\n"
        "    return optional_deps.DEPENDENCIES_AVAILABLE.get('x')\n"
        "def d():\n"
        "    '''Mentions DEPENDENCIES_AVAILABLE only in prose.'''\n"
    )
    assert _registry_sites(ast.parse(source)) == {"a", "b", "c"}
