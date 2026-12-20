# Tests/Agents/test_run_log_resolve_existing.py
"""TASK-870: `resolve_existing_log_dir` -- the read-only counterpart to
`RunLogWriter.bind()` that the Console's "View full log" affordance uses to
check whether a PAST (possibly long-finished) run has a log at all, without
needing that run's own writer instance.
"""

from pathlib import Path

import pytest

from tldw_chatbook.Agents import run_log as run_log_module
from tldw_chatbook.Agents.run_log import RunLogWriter, resolve_existing_log_dir


@pytest.fixture
def root(tmp_path, monkeypatch):
    """Pin log-root resolution to a temp dir, mirroring test_run_log_writer.py."""
    monkeypatch.setattr(run_log_module, "resolve_log_root", lambda: tmp_path)
    return tmp_path


def test_returns_none_when_nothing_was_ever_written(root):
    assert resolve_existing_log_dir("run-never-existed") is None


def test_finds_a_real_writer_bound_run(root):
    # TASK-1270 (merged to origin/dev ahead of this branch's rebase): bind()
    # now dots the log directory UNCONDITIONALLY, not only under the
    # sandbox-fallback case this test originally covered -- so a freshly
    # bound run lands under ".agent-runs", not "agent-runs". See
    # DEFAULT_DIR_NAME's module-level comment for the full history.
    writer = RunLogWriter()
    writer.bind("run-abc")
    writer.append(run_id="run-abc", kind="primary", type="model", content="hello")

    found = resolve_existing_log_dir("run-abc")

    assert found == root / ".agent-runs" / "run-abc"
    assert found.is_dir()


def test_finds_the_dotted_sandbox_fallback_directory_name(root):
    # TASK-870: the writer dots the directory under the sandbox fallback
    # (bind()'s own "Final-review CRITICAL 2"). resolve_existing_log_dir
    # must find a log written under EITHER name without being told which
    # one applies -- simulate the dotted case directly, since this test
    # only cares about directory-name resolution, not root-fallback logic.
    run_dir = root / ".agent-runs" / "run-dotted"
    run_dir.mkdir(parents=True)
    (run_dir / "logs.0001.txt").write_bytes(
        b"#@# 000001 run=run-dotted kind=primary type=model ts=- bytes=1\nx"
    )

    found = resolve_existing_log_dir("run-dotted")

    assert found == run_dir


def test_returns_none_for_a_directory_with_no_segment_files(root):
    # A run directory can exist (e.g. mkdir raced ahead of the first
    # append) without holding any actual log content yet.
    (root / "agent-runs" / "run-empty").mkdir(parents=True)

    assert resolve_existing_log_dir("run-empty") is None


def test_returns_none_when_no_root_is_resolvable(tmp_path, monkeypatch):
    monkeypatch.setattr(run_log_module, "resolve_log_root", lambda: None)

    assert resolve_existing_log_dir("run-anything") is None


def test_a_different_runs_directory_is_never_matched(root):
    writer = RunLogWriter()
    writer.bind("run-abc")
    writer.append(run_id="run-abc", kind="primary", type="model", content="hello")

    assert resolve_existing_log_dir("run-xyz") is None


# -- Review finding F: `run_id` is caller-supplied and must be validated as
# a single, safe path component before being joined onto the resolved log
# root -- `RunLogWriter.bind()` already gets this for free via its own
# `is_within(run_dir, root)` containment check; this read-only counterpart
# had no such check at all before this fix. --


def test_rejects_a_run_id_containing_a_path_separator(root):
    assert resolve_existing_log_dir("sub/dir") is None
    assert resolve_existing_log_dir("sub\\dir") is None


def test_rejects_a_traversal_run_id(root):
    assert resolve_existing_log_dir("..") is None
    assert resolve_existing_log_dir(".") is None


def test_rejects_an_empty_or_whitespace_run_id(root):
    assert resolve_existing_log_dir("") is None
    assert resolve_existing_log_dir("   ") is None


def test_rejects_an_absolute_run_id_and_never_escapes_the_root(root):
    # Plant a real, matching "log directory" OUTSIDE root -- pathlib's `/`
    # operator replaces the whole left-hand path when the right-hand side
    # is absolute, so `root / dir_name / run_id` with an absolute `run_id`
    # would (pre-fix) resolve directly to this directory, escaping `root`
    # entirely despite `resolve_existing_log_dir` never being told about
    # it via `resolve_log_root`.
    evil_dir = root.parent / "evil-outside-root"
    evil_dir.mkdir()
    (evil_dir / "logs.0001.txt").write_bytes(
        b"#@# 000001 run=x kind=primary type=model ts=- bytes=1\nx"
    )

    assert resolve_existing_log_dir(str(evil_dir)) is None


# -- TASK-47900: logs written into a bound folder before the move ----------


def _plant_folder_log(folder: Path, run_id: str) -> Path:
    """Write a log the way bind() did before TASK-47900: under the folder."""
    writer = RunLogWriter(root=folder)
    writer.bind(run_id)
    writer.append(run_id=run_id, kind="primary", type="model", content="old")
    return folder / ".agent-runs" / run_id


def test_finds_a_log_left_in_a_bound_folder_before_the_move(root, tmp_path):
    folder = tmp_path / "project"
    folder.mkdir()
    old_dir = _plant_folder_log(folder, "run-old")

    # No form looks in a folder on its own...
    assert resolve_existing_log_dir("run-old") is None
    assert resolve_existing_log_dir("run-old", root=root) is None
    # ...a caller that admitted the folder passes it.
    assert (
        resolve_existing_log_dir("run-old", root=root, extra_roots=(folder,))
        == old_dir
    )
    assert old_dir.is_dir(), "reading must never move the user's old log"


def test_legacy_log_roots_are_only_this_chats_admitted_folders(
    tmp_path, monkeypatch
):
    """Review of TASK-47900: the old-folder lookup reads the chat's own
    Workspace through the chat's own registry (real SQLite here): never the
    app's active Workspace, never a folder this chat did not admit, and it
    retires the registry handle it opens so a backup pause drains
    (TASK-46524). A writer with no Console source gets no folders."""
    from types import SimpleNamespace

    import tldw_chatbook.Tools.workspace_file_roots as ws_roots
    from Tests.Tools.test_workspace_file_roots import _frozen_authority_for
    from tldw_chatbook.Agents.native_source_storage import NativeAgentSources
    from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
    from tldw_chatbook.Workspaces import LocalWorkspaceRegistryService

    registry = LocalWorkspaceRegistryService(
        WorkspaceDB(tmp_path / "ws.sqlite", client_id="t")
    )
    registry.ensure_default_workspace()
    registry.create_workspace(workspace_id="ws-a", name="A")
    registry.create_workspace(workspace_id="ws-b", name="B")
    admitted, unadmitted, other, scratch = (
        tmp_path / name for name in ("admitted", "unadmitted", "other", "scratch")
    )
    for folder in (admitted, unadmitted, other, scratch):
        folder.mkdir()
    binding = registry.add_folder_binding("ws-a", admitted)
    registry.add_folder_binding("ws-a", unadmitted)
    registry.add_folder_binding("ws-b", other)
    frozen = SimpleNamespace(
        **{
            **vars(_frozen_authority_for(admitted)),
            "binding_id": binding.binding_id,
            "allow_write": False,
        }
    )
    opened = []
    monkeypatch.setattr(ws_roots, "_registry_factory", lambda: opened.append(1))
    writer = RunLogWriter(root=scratch)
    source = object.__new__(NativeAgentSources)
    vars(source).update(
        registry=registry,
        databases=(None, None, registry.db),
        scratch=SimpleNamespace(root=scratch),
        root=scratch,
        writer=writer,
        configuration=SimpleNamespace(
            project_authority=SimpleNamespace(workspace_id="ws-a", options=(frozen,))
        ),
        # The same-source guards check app wiring this test does not build.
        check_memory=lambda: None,
        writer_root=lambda _writer: scratch,
    )
    writer._console_storage_source = source
    registry.db.close()  # the setup's handle; the lookup must retire its own

    legacy = run_log_module.legacy_log_roots(writer)

    assert legacy == (admitted,)
    assert getattr(registry.db._thread_local, "conn", None) is None
    assert not opened, "the app's registry was opened"
    old_dir = _plant_folder_log(admitted, "run-old")
    assert (
        resolve_existing_log_dir("run-old", root=scratch, extra_roots=legacy)
        == old_dir
    )
    assert run_log_module.legacy_log_roots(RunLogWriter(root=scratch)) == ()


def test_search_takes_a_console_writers_root_from_its_source(tmp_path):
    """Review of TASK-47900: conversation search takes a Console writer's
    root from its original source (``console_writer_source``, with the real
    ``bind_writer`` and writer checks). A writer whose source no longer
    matches fails closed instead of falling back to its own root."""
    from tldw_chatbook.Agents.activation import OriginalSourceChanged
    from tldw_chatbook.Agents.agent_run_tools import _writer_log_root
    from tldw_chatbook.Agents.native_source_storage import NativeAgentSources

    scratch, elsewhere = tmp_path / "scratch", tmp_path / "elsewhere"
    scratch.mkdir()
    elsewhere.mkdir()
    source = object.__new__(NativeAgentSources)
    vars(source).update(
        writer=None,
        bound=None,
        root=scratch,
        # Only the app-wiring guard is stubbed: no Console app is built here.
        _check_original_sources=lambda: None,
    )
    writer = RunLogWriter(root=scratch)
    source.bind_writer(writer)

    assert _writer_log_root(writer) == scratch
    stray = RunLogWriter(root=elsewhere)
    stray._console_storage_source = source
    with pytest.raises(OriginalSourceChanged):
        _writer_log_root(stray)
