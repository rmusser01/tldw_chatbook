"""Which gates may answer from a look up to a second old, and which must look now.

On Windows ``generation_witnesses._witnesses`` may answer from a look up to a
second old (TASK-40608, owner decision O3). The owner accepted that for the
gates a Console turn runs hundreds of times, by name: MCP and rollback, and
later the next item of an admitted response stream. The code had given the
window to nine more gate families the owner was never asked about (recovery
service, recovered media, Notes, Personal Context, Plugins, Skills, Sync, RAG
activation, RAG model recovery). None of them runs in a Console turn, so they
read with no window again (``_witnesses_now``), which also keeps their
before/after pairs of reads able to see a change made between the two.

The first test is the list: a module that reads the witnesses with the window
must be named here, so a new gate looks now unless someone decides otherwise.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.Backup_Recovery import bootstrap, config_participants, profile_paths
from tldw_chatbook.Backup_Recovery import raw_participants as raw
from tldw_chatbook.Backup_Recovery import storage_admission as storage

PACKAGE = Path(storage.__file__).resolve().parents[1]
WITNESSES = "tldw_chatbook.Backup_Recovery.generation_witnesses"

#: The only modules that may import ``_witnesses`` itself (the read that may
#: use the window), and why.
MAY_USE_THE_WINDOW = {
    "MCP/activation.py": "MCP gate (owner decision O3, 2026-11-22)",
    "MCP/recovery_activation.py": "MCP gate (owner decision O3, 2026-11-22)",
    "Backup_Recovery/later_rollback.py": "rollback gate (owner decision O3, 2026-11-22)",
    "LLM_Calls/recovery_review.py": "chooses per call: only the next stream item uses the window",
    "Backup_Recovery/generation_witnesses.py": "defines both reads",
}
#: The gate families that read with no window.
LOOK_NOW = {
    "Backup_Recovery/recovery_service.py",
    "Backup_Recovery/recovered_media_messages.py",
    "Notes/recovery_review.py",
    "Personal_Context/recovery.py",
    "Plugins/backup.py",
    "Skills_Interop/recovery_activation.py",
    "Sync_Interop/recovery.py",
    "RAG_Search/generation.py",
}


def _witness_imports() -> dict[str, set[tuple[str, str | None]]]:
    """Every ``from ...generation_witnesses import`` in the package, by module."""
    found: dict[str, set[tuple[str, str | None]]] = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        relative = path.relative_to(PACKAGE).as_posix()
        if relative == "Tools/remote_worker_bundle.py":
            continue  # generated text of other modules
        source = path.read_text(encoding="utf-8")
        if "generation_witnesses" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            module = node.module
            if node.level:
                parents = ("tldw_chatbook", *path.relative_to(PACKAGE).parts[:-1])
                base = ".".join(parents[: len(parents) - node.level + 1])
                module = f"{base}.{module}"
            if module != WITNESSES:
                continue
            for alias in node.names:
                found.setdefault(relative, set()).add((alias.name, alias.asname))
    return found


def test_only_the_named_gates_read_the_witnesses_with_the_window():
    imports = _witness_imports()
    windowed = {
        module
        for module, names in imports.items()
        if any(name == "_witnesses" for name, _ in names)
    }
    assert windowed <= set(MAY_USE_THE_WINDOW), (
        "a module reads the witnesses with the one-second window without being "
        f"named in MAY_USE_THE_WINDOW: {sorted(windowed - set(MAY_USE_THE_WINDOW))}"
    )
    for module in sorted(LOOK_NOW):
        assert imports.get(module) == {("_witnesses_now", "_witnesses")}, (
            f"{module} must read the witnesses with no window: {imports.get(module)}"
        )
    assert not LOOK_NOW & set(MAY_USE_THE_WINDOW)


def test_every_reader_of_the_witnesses_is_on_one_of_the_two_lists():
    """A new gate cannot appear without being placed."""
    readers = {
        module
        for module, names in _witness_imports().items()
        if any(name in {"_witnesses", "_witnesses_now"} for name, _ in names)
    }
    assert readers == (set(MAY_USE_THE_WINDOW) - {"Backup_Recovery/generation_witnesses.py"}) | LOOK_NOW


# --- a reader reached another way (review, pass 2) ---------------------------------
# The two tests above see ``from ...generation_witnesses import``. A gate can
# also call ``generation_witnesses._witnesses(...)`` through the module, or
# import the name from a module that is allowed to hold it.

WITNESS_FILE = "Backup_Recovery/generation_witnesses.py"
READERS = {"_witnesses": "window", "_witnesses_now": "now"}
#: Modules that take the no-window read from a module on ``LOOK_NOW``.
THROUGH_A_LOOK_NOW_MODULE = {
    "RAG_Search/activation.py": "RAG_Search/generation.py",
    "RAG_Search/model_recovery.py": "RAG_Search/generation.py",
}


def _package_sources() -> dict[str, str]:
    sources = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        relative = path.relative_to(PACKAGE).as_posix()
        if relative == "Tools/remote_worker_bundle.py":
            continue  # generated text of other modules
        source = path.read_text(encoding="utf-8")
        if "_witnesses" in source:
            sources[relative] = source
    return sources


def _module_name(relative: str) -> str:
    parts = ["tldw_chatbook", *relative[: -len(".py")].split("/")]
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _reader_kinds(sources: dict[str, str]) -> dict[str, set[str]]:
    """Which read ("window" or "now") each module can reach by the reader's name.

    A name imported from another module of the package is what that module
    bound it to (every kind, when it binds one name to both). A reader taken
    as an attribute (``module._witnesses``) is counted by its name.

    What this does not follow: a call to another module's function that reads
    the witnesses itself (``MCP.recovery_activation.observed``,
    ``LLM_Calls.recovery_review._history``), and a reader given another name
    by assignment. A gate that reaches the window that way is not placed by
    these tests.
    """
    by_name = {_module_name(relative): relative for relative in sources}
    bound: dict[str, dict[str, set[str]]] = {
        WITNESS_FILE: {name: {kind} for name, kind in READERS.items()}
    }
    imports: list[tuple[str, str, str, str]] = []
    kinds: dict[str, set[str]] = {}
    for relative, source in sources.items():
        if relative == WITNESS_FILE:
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom) and node.module:
                module = node.module
                if node.level:
                    parents = ("tldw_chatbook", *relative.split("/")[:-1])
                    module = ".".join((*parents[: len(parents) - node.level + 1], module))
                origin = by_name.get(module)
                if origin is not None:
                    for alias in node.names:
                        imports.append((relative, origin, alias.name, alias.asname or alias.name))
            elif isinstance(node, ast.Attribute) and node.attr in READERS:
                kinds.setdefault(relative, set()).add(READERS[node.attr])
    changed = True
    while changed:
        changed = False
        for relative, origin, name, local in imports:
            found = bound.get(origin, {}).get(name)
            if not found:
                continue
            have = bound.setdefault(relative, {}).setdefault(local, set())
            if not found <= have:
                have |= found  # only ever grows, so the loop ends
                changed = True
    for relative, names in bound.items():
        if relative != WITNESS_FILE and names:
            kinds.setdefault(relative, set()).update(*names.values())
    return kinds


def test_the_scan_sees_a_reader_taken_through_the_module_or_from_another_module():
    origin = "from tldw_chatbook.Backup_Recovery.generation_witnesses import "
    kinds = _reader_kinds(
        {
            WITNESS_FILE: "def _witnesses(): ...\ndef _witnesses_now(): ...\n",
            "MCP/activation.py": origin + "_witnesses\n",
            "New/through_the_module.py": (
                "from tldw_chatbook.Backup_Recovery import generation_witnesses\n\n"
                "def gate():\n    return generation_witnesses._witnesses(1, 2)\n"
            ),
            "New/from_an_allowed_module.py": "from tldw_chatbook.MCP.activation import _witnesses\n",
            "New/renamed.py": "from ..MCP.activation import _witnesses as read\n",
            "New/twice_removed.py": "from .renamed import read as again\n",
            "New/now.py": origin + "_witnesses_now as _witnesses\n",
            "New/now_again.py": "from .now import _witnesses\n",
            "New/unrelated.py": "from tldw_chatbook.MCP.activation import something_else\n",
            # One local name bound to both readers in two functions: the scan
            # must end, and the module can reach both.
            "New/both.py": (
                "def one():\n    " + origin + "_witnesses\n"
                "def two():\n    " + origin + "_witnesses_now as _witnesses\n"
            ),
            "New/from_both.py": "from .both import _witnesses\n",
        }
    )
    assert kinds == {
        "MCP/activation.py": {"window"},
        "New/through_the_module.py": {"window"},
        "New/from_an_allowed_module.py": {"window"},
        "New/renamed.py": {"window"},
        "New/twice_removed.py": {"window"},
        "New/now.py": {"now"},
        "New/now_again.py": {"now"},
        "New/both.py": {"window", "now"},
        "New/from_both.py": {"window", "now"},
    }


def test_a_reader_reached_through_another_module_is_placed_too():
    kinds = _reader_kinds(_package_sources())
    windowed = {module for module, found in kinds.items() if "window" in found}
    assert windowed == set(MAY_USE_THE_WINDOW) - {WITNESS_FILE}, (
        "a module can reach the witness read that uses the one-second window without being "
        f"named in MAY_USE_THE_WINDOW: {sorted(windowed - set(MAY_USE_THE_WINDOW))}"
    )
    now_only = {module for module, found in kinds.items() if found == {"now"}}
    assert now_only == LOOK_NOW | set(THROUGH_A_LOOK_NOW_MODULE)
    assert set(THROUGH_A_LOOK_NOW_MODULE.values()) <= LOOK_NOW


# --- the default data-root selection ----------------------------------------------


@pytest.fixture
def window_on(monkeypatch):
    monkeypatch.setattr(storage, "_EVIDENCE_OBSERVATION_SECONDS", 30.0)
    monkeypatch.setattr(storage, "_EVIDENCE_REUSE", True)
    monkeypatch.setattr(profile_paths, "_SELECTED_DATA_DIR_SECONDS", 30.0)
    assert storage._pause is None


@pytest.mark.parametrize(
    ("reason", "attempts", "dropped"),
    [
        ("config_directory_selection_changed", 2, True),
        ("config_directory_selection_unavailable", 1, False),
        ("raw_source_selection_changed", 1, False),
        ("raw_source_not_supported", 1, False),
    ],
)
def test_only_a_changed_selection_is_decided_once_more(
    monkeypatch, tmp_path, reason, attempts, dropped
):
    """The kept default root can only cause the refusal that compares the directory.

    ``selection`` dropped the kept root and decided again after every
    refusal, which threw the kept answer away for all threads each time.
    """
    kept = (tmp_path, tmp_path, 0.0, profile_paths._window_generation)
    monkeypatch.setattr(profile_paths, "_selected_data_dir", kept)
    calls = []

    def refuse(source, route, target):
        calls.append(route)
        raise bootstrap.RecoveryRequired(reason)

    monkeypatch.setattr(config_participants, "_selection_now", refuse)
    with pytest.raises(bootstrap.RecoveryRequired, match=reason):
        config_participants.selection(object(), "config_data", tmp_path)
    assert len(calls) == attempts
    assert (profile_paths._selected_data_dir is None) is dropped


def test_a_changed_selection_with_nothing_kept_is_refused_at_once(monkeypatch, tmp_path):
    monkeypatch.setattr(profile_paths, "_selected_data_dir", None)
    calls = []

    def refuse(source, route, target):
        calls.append(route)
        raise bootstrap.RecoveryRequired("config_directory_selection_changed")

    monkeypatch.setattr(config_participants, "_selection_now", refuse)
    with pytest.raises(bootstrap.RecoveryRequired):
        config_participants.selection(object(), "config_data", tmp_path)
    assert len(calls) == 1


def _verified_directory_case(monkeypatch, tmp_path, answers):
    """Stand-ins for a bound config operation whose data directory is ``selected``."""
    selected = tmp_path / "data" / "default_user"
    # Owner-only, as the check requires. ``parents=True`` gives the mode to
    # the leaf only, and the usual POSIX umask would leave both at 0o755.
    selected.parent.mkdir(mode=0o700)
    selected.mkdir(mode=0o700)
    selector = tmp_path / "config.toml"
    source = SimpleNamespace(_CONFIG_CACHE_SOURCE=selector, _CONFIG_CACHE={"general": {}})
    state = SimpleNamespace(
        source=source,
        companion_guard=object(),
        selected=selector,
        companion_roots=(selected,),
    )
    windows = []

    def user_data_dir(config):
        windows.append(storage._observation_window())
        return answers(selected, len(windows))

    monkeypatch.setattr(raw._local, "operation", object(), raising=False)
    monkeypatch.setattr(raw, "check", lambda operation: state)
    monkeypatch.setattr(profile_paths, "user_data_dir", user_data_dir)
    return source, selected, windows


def test_both_edges_of_the_data_directory_check_read_the_selection_now(
    monkeypatch, tmp_path, window_on
):
    """The second read used to repeat the kept first one, so it saw no switch."""
    source, selected, windows = _verified_directory_case(
        monkeypatch, tmp_path, lambda selected, read: selected
    )
    assert config_participants.verified_user_data_directory(source) == selected
    assert windows == [0.0, 0.0]
    assert storage._observation_window() == 30.0


def test_a_selection_that_changes_between_the_edges_is_refused(
    monkeypatch, tmp_path, window_on
):
    source, _, windows = _verified_directory_case(
        monkeypatch,
        tmp_path,
        lambda selected, read: selected if read == 1 else selected.with_name("moved"),
    )
    with pytest.raises(bootstrap.RecoveryRequired, match="config_directory_selection_changed"):
        config_participants.verified_user_data_directory(source)
    assert windows == [0.0, 0.0]
