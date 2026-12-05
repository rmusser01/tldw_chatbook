"""Keep the independently exercised Console, MCP and Notes scenarios collectable."""
import ast
from pathlib import Path

import pytest


@pytest.mark.parametrize("path", [
    "UI/test_console_internals_decomposition.py",
    "UI/test_mcp_workbench.py",
    "tldw_api/test_notes_workspace_client.py",
])
def test_test_names_are_unique_in_each_suite_scope(path):
    source = Path(__file__).resolve().parents[1] / path
    module = ast.parse(source.read_bytes(), filename=str(source))
    for scope in (module, *(node for node in ast.walk(module) if isinstance(node, ast.ClassDef))):
        names = {}
        for node in scope.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                assert node.name not in names, f"{path}:{node.lineno} replaces line {names.get(node.name)}"
                names[node.name] = node.lineno
