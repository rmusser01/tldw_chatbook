"""Explicit references retain their original roots, worker and native custody."""

import asyncio
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from Tests.Chat.test_console_skill_substitution import _RecordingGateway
from Tests.console_provider_doubles import persisted_console_store
from tldw_chatbook.Agents.execution_capacity import current_execution_owner
from tldw_chatbook.Chat import console_references as refs
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
from tldw_chatbook.DB.Workspace_DB import WorkspaceDB
from tldw_chatbook.Tools import workspace_file_roots as roots_api
from tldw_chatbook.Workspaces.registry_service import LocalWorkspaceRegistryService
from Tests.Chat.console_controller_factory import bind_runtime_app

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]


@pytest.fixture(autouse=True)
def _no_host_system_git_config(monkeypatch):
    # The bootstrap profile isolates user Git config. GitHub's runners also
    # install Git LFS filters in the SYSTEM config, which native change
    # review refuses ("configured filters"); keep them out of these fixtures.
    from tldw_chatbook.Workspaces import native_git

    original = native_git.scrubbed_git_environment
    monkeypatch.setattr(
        native_git,
        "scrubbed_git_environment",
        lambda: {**original(), "GIT_CONFIG_NOSYSTEM": "1"},
    )


async def until(probe):
    # A hang guard, not a speed check: a healthy cold turn that uses 3 s of CPU
    # took 9 s on a machine at load 100.
    async with asyncio.timeout(60):
        while not probe():
            await asyncio.sleep(0.005)


def _record_executions(monkeypatch):
    """Record every execution owner begun and every tool operation reserved."""
    from tldw_chatbook.Agents.execution_capacity import ExecutionOwner, RuntimeCapacity

    owners, tools = [], []
    begin, reserve = RuntimeCapacity.begin_execution, ExecutionOwner.reserve_tool

    def recorded_begin(self, *args, **kwargs):
        owners.append(begin(self, *args, **kwargs))
        return owners[-1]

    def recorded_reserve(self):
        tools.append(self)
        return reserve(self)

    monkeypatch.setattr(RuntimeCapacity, "begin_execution", recorded_begin)
    monkeypatch.setattr(ExecutionOwner, "reserve_tool", recorded_reserve)
    return owners, tools


@pytest.fixture
async def reference_host(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    (root / "visible.txt").write_text("VISIBLE-REFERENCE\n")
    private = root / "private"
    private.mkdir()
    (private / "hidden.txt").write_text("EXCLUDED-CONTENT\n")
    registry = LocalWorkspaceRegistryService(WorkspaceDB(tmp_path / "workspace.db"))
    registry.ensure_default_workspace()
    registry.create_workspace(workspace_id="references", name="References")
    binding = registry.add_folder_binding("references", root)
    registry.add_binding_exclusion("references", binding.binding_id, "private")
    registry.set_active_workspace("references")
    monkeypatch.setattr(roots_api, "_registry_factory", lambda: registry)
    monkeypatch.setattr(roots_api, "_LAUNCH_CWD", str(root))
    store = persisted_console_store(
        db_path=tmp_path / "chat.db", workspace_registry=registry
    )
    session = store.create_session(workspace_id="references")
    gateway = _RecordingGateway()
    controller = ConsoleChatController(
        store=store, provider_gateway=gateway, provider="llama_cpp", model="m"
    )
    app = SimpleNamespace(
        workspace_registry_service=registry,
        app_config={},
        chachanotes_db=store.persistence.db,
    )
    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService

    app.local_chat_conversation_service = ChatConversationService(store.persistence.db)
    runtime = app.console_runtime = ConsoleRuntime(app)
    runtime.set_chat_store(store)
    bind_runtime_app(controller, runtime)
    runtime.set_chat_controller(controller)
    tasks = []
    host = SimpleNamespace(**locals())
    try:
        with roots_api.run_file_sandbox(root):
            yield host
    finally:
        await asyncio.gather(*tasks, return_exceptions=True)
        await runtime.dispose()
        store.persistence.db.close_connection()
        registry.db.close()


async def test_real_expansion_worker_is_native_before_file_read(
    reference_host, monkeypatch
):
    h = reference_host
    entered, release = threading.Event(), threading.Event()
    observed = []
    original = refs._expand_path

    def held(*args, **kwargs):
        observed.append(current_execution_owner())
        entered.set()
        assert release.wait(15)
        return original(*args, **kwargs)

    monkeypatch.setattr(refs, "_expand_path", held)
    task = asyncio.create_task(
        h.controller.submit_draft("read @visible.txt", session_id=h.session.id)
    )
    h.tasks.append(task)
    try:
        await until(lambda: entered.is_set() or task.done())
        assert entered.is_set(), task.result() if task.done() else "no worker"
        assert observed[0] is not None, "file body worker has no native owner"
        snapshot = h.runtime.execution_capacity.snapshot()
        assert snapshot.tool_workers == 1
        assert snapshot.model_lifelines == snapshot.child_executions == 0
    finally:
        release.set()
    assert (await task).accepted
    assert h.runtime.execution_capacity.snapshot().executions == ()


@pytest.mark.parametrize("refuse", [False, True])
async def test_custom_parser_reads_only_under_original_opaque_custody(
    reference_host, monkeypatch, refuse
):
    from tldw_chatbook.Utils.filesystem_identity import capture_directory_chain
    from tldw_chatbook.Workspaces.worktree_activity import (
        WorktreeFootprint,
        WorktreeScope,
    )

    h = reference_host
    original = refs.find_reference_candidates
    other = h.tmp_path / "unrelated"
    other.mkdir()
    scope = WorktreeScope(other, True, capture_directory_chain(other))
    observations = []

    def custom_parser(text):
        body = (h.root / "visible.txt").read_text()
        with h.runtime.worktree_activity.prelaunch(
            footprint=WorktreeFootprint(reads=(scope,))
        ) as claim:
            observations.append(
                (
                    current_execution_owner() is not None,
                    threading.current_thread() is not threading.main_thread(),
                    bool(h.runtime._preparation_reads),
                    h.runtime.execution_capacity.snapshot().tool_workers,
                    claim is None,
                    body.strip(),
                )
            )
        if refuse:
            raise RuntimeError("parser refused after its read")
        return original(text)

    monkeypatch.setattr(refs, "find_reference_candidates", custom_parser)
    try:
        result = await h.controller.submit_draft(
            "read @visible.txt", session_id=h.session.id
        )
    except RuntimeError as error:
        result = error
    assert observations == [(True, True, True, 1, True, "VISIBLE-REFERENCE")]
    assert result.accepted
    assert ("VISIBLE-REFERENCE" in str(h.gateway.payloads)) is not refuse
    if refuse:
        assert h.gateway.payloads[-1][-1]["content"] == "read @visible.txt"
        assert any(
            "refused" in row.content.lower()
            for row in h.store.messages_for_session(h.session.id)
        )
    assert h.runtime.execution_capacity.snapshot().executions == ()
    assert not h.runtime._preparation_reads


@pytest.mark.parametrize("blocked", ["no-roots", "activity"])
async def test_unadmitted_reference_never_calls_custom_parser(
    reference_host, monkeypatch, blocked
):
    from contextlib import ExitStack

    from tldw_chatbook.Tools import file_operation_tools
    from tldw_chatbook.Workspaces.worktree_activity import WorktreeFootprint

    h = reference_host
    original = refs.find_reference_candidates
    reads = []

    def custom_parser(text):
        reads.append((h.root / "visible.txt").read_text())
        return original(text)

    monkeypatch.setattr(refs, "find_reference_candidates", custom_parser)
    owners, tools = _record_executions(monkeypatch)
    with ExitStack() as stack:
        if blocked == "no-roots":
            missing = h.tmp_path / "missing-reference-sandbox"
            monkeypatch.setattr(
                file_operation_tools, "_sandbox_config_path", lambda settings: missing
            )
            stack.enter_context(roots_api.run_workspace("workspace-default"))
            stack.enter_context(roots_api.run_file_sandbox(None))
        else:
            claim = stack.enter_context(
                h.runtime.worktree_activity.prelaunch(
                    footprint=WorktreeFootprint(opaque=True)
                )
            )
            assert claim is not None
        result = await h.controller.submit_draft(
            "read @visible.txt", session_id=h.session.id
        )
    assert reads == [], "failed admission still invoked the effectful parser"
    assert tools == [], "an unadmitted reference reserved a native operation"
    assert h.runtime.execution_capacity.snapshot().executions == ()
    assert not h.runtime._preparation_reads
    if blocked == "activity":
        # Owner decision 2026-11-18 (TASK-41655): while another workspace
        # activity holds the worktree, the whole Send is refused at ordinary
        # turn admission, before any reference parsing, execution owner,
        # provider call or persisted row.
        assert not result.accepted and not result.should_clear_draft
        assert (
            result.visible_copy
            == "Workspace activity is busy; retry after it finishes."
        )
        assert owners == [] and not result.provider_started
        assert h.gateway.payloads == []
        assert not h.store.messages_for_session(h.session.id)
        return
    assert result.accepted
    assert h.gateway.payloads[-1][-1]["content"] == "read @visible.txt"
    assert any(
        "refused" in row.content.lower()
        for row in h.store.messages_for_session(h.session.id)
    )


@pytest.mark.parametrize("draft", ["plain text", "mail bob@example.com", "literal @."])
async def test_native_no_candidate_preflight_never_calls_custom_parser(
    reference_host, monkeypatch, draft
):
    h = reference_host
    original = refs.find_reference_candidates
    reads = []

    def custom_parser(text):
        reads.append((h.root / "visible.txt").read_text())
        return original(text)

    monkeypatch.setattr(refs, "find_reference_candidates", custom_parser)
    result = await h.controller.submit_draft(draft, session_id=h.session.id)
    assert reads == [], "literal/email text invoked the effectful parser"
    assert result.accepted
    assert h.gateway.payloads[-1][-1]["content"] == draft
    assert not h.runtime._preparation_reads


async def test_folder_excluded_child_name_is_not_exposed(reference_host):
    h = reference_host
    result = refs.build_console_reference_resolver()(str(h.root))
    assert result[0] == "folder"
    assert "visible.txt" in result[1]
    assert "private" not in result[1], "folder enumeration leaked excluded child name"


async def test_git_repo_above_readable_root_is_refused(reference_host, monkeypatch):
    h = reference_host
    git(h.root, "init", "-q")
    nested = h.root / "nested"
    nested.mkdir()
    git(h.root, "add", "visible.txt")
    monkeypatch.setattr(roots_api, "_LAUNCH_CWD", str(nested))
    with pytest.raises(RuntimeError, match="outside"):
        refs.run_git_reference("staged", roots=(nested,))


async def test_stock_read_claim_allows_unrelated_root_work(reference_host):
    from Tests.Chat.test_console_received_native_preparation import _HeldOriginal
    from tldw_chatbook.Utils.filesystem_identity import capture_directory_chain
    from tldw_chatbook.Workspaces.worktree_activity import (
        WorktreeFootprint,
        WorktreeScope,
    )

    h = reference_host
    other = h.tmp_path / "unrelated"
    other.mkdir()
    chain = capture_directory_chain(other)
    held = _HeldOriginal(refs._expand_path)
    with held.installed():
        task = asyncio.create_task(
            h.controller.submit_draft("read @visible.txt", session_id=h.session.id)
        )
        h.tasks.append(task)
        await until(lambda: held.entered.is_set() or task.done())
        assert held.entered.is_set()
        with h.runtime.worktree_activity.prelaunch(
            footprint=WorktreeFootprint(writes=(WorktreeScope(other, True, chain),))
        ) as claim:
            assert claim is not None, "stock file references were classified opaque"
        root_chain = capture_directory_chain(h.root)
        with h.runtime.worktree_activity.prelaunch(
            footprint=WorktreeFootprint(
                writes=(WorktreeScope(h.root, True, root_chain),)
            )
        ) as claim:
            assert claim is None
        held.release.set()
        assert (await task).accepted


@pytest.mark.parametrize("close", [False, True])
async def test_repeated_cancellation_retains_actual_worker(reference_host, close):
    from Tests.Chat.test_console_received_native_preparation import _HeldOriginal

    h = reference_host
    held = _HeldOriginal(refs._expand_path)
    with held.installed():
        task = asyncio.create_task(
            h.controller.submit_draft("read @visible.txt", session_id=h.session.id)
        )
        h.tasks.append(task)
        await until(lambda: held.entered.is_set() or task.done())
        assert held.entered.is_set()
        closing = asyncio.create_task(h.runtime.dispose()) if close else task
        if close:
            h.tasks.append(closing)
            await until(lambda: h.runtime._disposed)
        for _ in range(2):
            closing.cancel()
            await asyncio.sleep(0.03)
            assert not task.done()
            assert h.runtime.execution_capacity.snapshot().tool_workers == 1
            assert h.runtime._preparation_reads
        held.release.set()
        await asyncio.gather(task, closing, return_exceptions=True)
    assert not h.gateway.payloads
    assert not h.runtime._preparation_reads
    assert h.runtime.execution_capacity.snapshot().executions == ()


@pytest.mark.parametrize(
    "change",
    ["workspace", "cwd", "root", "session", "registry", "runtime", "exclusion"],
)
async def test_changed_original_source_discards_read_body(
    reference_host, monkeypatch, change
):
    from Tests.Chat.test_console_received_native_preparation import _HeldOriginal

    h = reference_host
    held = _HeldOriginal(refs._expand_path)
    with held.installed():
        task = asyncio.create_task(
            h.controller.submit_draft("read @visible.txt", session_id=h.session.id)
        )
        h.tasks.append(task)
        await until(lambda: held.entered.is_set() or task.done())
        assert held.entered.is_set()
        if change == "workspace":
            h.registry.create_workspace(workspace_id="other", name="Other")
            h.registry.set_active_workspace("other")
        elif change == "cwd":
            monkeypatch.setattr(roots_api, "_LAUNCH_CWD", str(h.tmp_path))
        elif change == "root":
            h.root.rename(h.tmp_path / "original")
            h.root.mkdir()
            (h.root / "visible.txt").write_text("REPLACEMENT-CONTENT")
        elif change == "session":
            h.session.settings_revision += 1
        elif change == "registry":
            monkeypatch.setattr(h.app, "workspace_registry_service", object())
        elif change == "runtime":
            monkeypatch.setattr(h.app, "console_runtime", object())
        else:
            h.registry.add_binding_exclusion(
                "references", h.binding.binding_id, "visible.txt"
            )
        held.release.set()
        await task
    assert all(
        "VISIBLE-REFERENCE" not in str(p) and "REPLACEMENT-CONTENT" not in str(p)
        for p in h.gateway.payloads
    )
    rows = h.store.messages_for_session(h.session.id)
    assert any("reference source unavailable" in row.content for row in rows)
    assert h.runtime.execution_capacity.snapshot().executions == ()


@pytest.mark.parametrize(
    ("section", "key", "value", "kept"),
    [
        ("console.rail_state", "k", {"right_open": True}, True),
        ("tools", "calculator_enabled", False, False),
    ],
    ids=["rail", "tool-gate"],
)
async def test_a_setting_saved_while_a_reference_is_read(
    reference_host, section, key, value, kept
):
    """View state is no source of a reference; any other setting still is."""
    from Tests.Chat.test_console_received_native_preparation import _HeldOriginal
    from tldw_chatbook.config import save_setting_to_cli_config

    h = reference_host
    held = _HeldOriginal(refs._expand_path)
    with held.installed():
        task = asyncio.create_task(
            h.controller.submit_draft("read @visible.txt", session_id=h.session.id)
        )
        h.tasks.append(task)
        await until(lambda: held.entered.is_set() or task.done())
        assert held.entered.is_set()
        assert await asyncio.to_thread(save_setting_to_cli_config, section, key, value)
        held.release.set()
        await task
    assert ("VISIBLE-REFERENCE" in str(h.gateway.payloads)) is kept
    rows = h.store.messages_for_session(h.session.id)
    refused = any("reference source unavailable" in row.content for row in rows)
    assert refused is not kept


async def test_exclusion_removal_does_not_widen_frozen_resolver(reference_host):
    h = reference_host
    resolve = refs.build_console_reference_resolver()
    h.registry.remove_binding_exclusion("references", h.binding.binding_id, "private")
    assert resolve(str(h.root / "private" / "hidden.txt"))[0] == "refused"
    assert "private" not in resolve(str(h.root))[1]


async def test_missing_sandbox_is_not_created_and_bound_roots_remain(
    reference_host, monkeypatch
):
    from tldw_chatbook.Tools import file_operation_tools

    h = reference_host
    missing = h.tmp_path / "missing" / "sandbox"
    monkeypatch.setattr(
        file_operation_tools, "_sandbox_config_path", lambda settings: missing
    )
    with roots_api.run_file_sandbox(None):
        resolver = refs.build_console_reference_resolver()
        assert resolver(str(h.root / "visible.txt"))[1] == "VISIBLE-REFERENCE\n"
        assert not missing.exists() and not missing.parent.exists()


async def test_zero_roots_has_no_native_operation_or_git_launch(
    reference_host, monkeypatch
):
    from tldw_chatbook.Tools import file_operation_tools

    h = reference_host
    missing = h.tmp_path / "missing-sandbox"
    monkeypatch.setattr(
        file_operation_tools, "_sandbox_config_path", lambda settings: missing
    )
    owners, tools = _record_executions(monkeypatch)
    launches = []
    monkeypatch.setattr(
        refs, "run_git_reference", lambda *a, **k: launches.append((a, k))
    )
    with roots_api.run_workspace("workspace-default"), roots_api.run_file_sandbox(None):
        assert (
            await h.controller.submit_draft(
                "read @diff @/unavailable", session_id=h.session.id
            )
        ).accepted
    # Owner decision 2026-11-18 (TASK-41655): every ordinary turn takes its one
    # execution owner (the design TASK-40715 built on). With zero roots, the
    # references are refused without a native operation or a git launch.
    assert len(owners) == 1, "only the ordinary turn may begin an execution"
    assert tools == [], "a reference reserved a native operation without roots"
    assert launches == [] and "git-diff" not in str(h.gateway.payloads)
    assert not missing.exists()
    rows = [row.content for row in h.store.messages_for_session(h.session.id)]
    assert any(
        "@diff: REFUSED" in row and "@/unavailable: REFUSED" in row for row in rows
    ), rows
    assert h.runtime.execution_capacity.snapshot().executions == ()


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    ).stdout


async def test_whole_repo_git_exclusions_magic_paths_and_no_mutation(reference_host):
    h = reference_host
    git(h.root, "init", "-q")
    (h.root / "safe*.txt").write_text("SAFE-MAGIC-BODY\n")
    excluded = h.root / "private[1].txt"
    excluded.write_text("EXCLUDED-MAGIC-BODY\n")
    h.registry.add_binding_exclusion("references", h.binding.binding_id, excluded.name)
    git(h.root, "add", ".")
    config = (h.root / ".git" / "config").read_bytes()
    index = (h.root / ".git" / "index").read_bytes()
    head = (h.root / ".git" / "HEAD").read_bytes()
    nested = h.root / "nested"
    nested.mkdir()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(roots_api, "_LAUNCH_CWD", str(nested))
        assert (
            await h.controller.submit_draft("read @staged", session_id=h.session.id)
        ).accepted
    payload = str(h.gateway.payloads)
    assert "VISIBLE-REFERENCE" in payload and "SAFE-MAGIC-BODY" in payload
    assert "EXCLUDED-CONTENT" not in payload and "EXCLUDED-MAGIC-BODY" not in payload
    assert (h.root / ".git" / "config").read_bytes() == config
    assert (h.root / ".git" / "index").read_bytes() == index
    assert (h.root / ".git" / "HEAD").read_bytes() == head


@pytest.mark.parametrize(
    "key,value",
    [
        ("filter.fixture.clean", "never-start-this"),
        ("filter.fixture.process", "never-start-this"),
        ("filter.fixture.smudge", "never-start-this"),
        ("filter.My.Drv.clean", "never-start-this"),
        ("remote.origin.promisor", "true"),
        ("extensions.partialclone", "origin"),
    ],
)
async def test_git_helpers_refuse_without_body(reference_host, key, value):
    h = reference_host
    git(h.root, "init", "-q")
    git(h.root, "add", "visible.txt")
    # A filter refuses only when a path selects it (TASK-42101); driver names
    # keep their case and may contain dots.
    driver = key[len("filter.") : key.rindex(".")] if key.startswith("filter.") else "x"
    (h.root / ".gitattributes").write_text(f"visible.txt filter={driver}\n")
    git(h.root, "config", key, value)
    config = (h.root / ".git" / "config").read_bytes()
    assert (
        await h.controller.submit_draft("read @staged", session_id=h.session.id)
    ).accepted
    assert "VISIBLE-REFERENCE" not in str(h.gateway.payloads)
    assert (h.root / ".git" / "config").read_bytes() == config
    assert any(
        "configured" in row.content
        for row in h.store.messages_for_session(h.session.id)
    )


async def test_a_configured_filter_no_path_selects_still_reads_the_diff(
    reference_host,
):
    """TASK-42101: a filter no path selects (Git LFS installed) does not refuse.

    `@diff` is the reference that compares the work tree, so it is the one
    that could run a filter; the configured driver still never runs.
    """
    h = reference_host
    git(h.root, "init", "-q")
    git(h.root, "add", "visible.txt")
    sentinel = h.tmp_path / "lfs-entered"
    helper = h.tmp_path / "lfs-helper"
    helper.write_text(f"#!/bin/sh\nprintf entered > '{sentinel}'\ncat\n")
    helper.chmod(0o700)
    for part in ("clean", "process", "smudge"):
        git(h.root, "config", f"filter.lfs.{part}", str(helper))
    (h.root / ".gitattributes").write_text("*.bin filter=other\n")
    (h.root / "visible.txt").write_text("VISIBLE-REFERENCE\nDIFF-CHANGED\n")
    config = (h.root / ".git" / "config").read_bytes()
    assert (
        await h.controller.submit_draft("read @diff", session_id=h.session.id)
    ).accepted
    await until(lambda: "DIFF-CHANGED" in str(h.gateway.payloads))
    assert not sentinel.exists()
    assert (h.root / ".git" / "config").read_bytes() == config


async def test_diff_never_enters_a_filter_configured_only_in_a_submodule(
    reference_host,
):
    """TASK-42101 review: `@diff` must not run `git status` in a submodule.

    A dirty-submodule check runs the submodule's own filter, configured where
    the superproject's qualification never looks. `--ignore-submodules=dirty`
    keeps Git out of the submodule.
    """
    import os
    import time

    h = reference_host
    git(h.root, "init", "-q")
    git(h.root, "add", "visible.txt")
    sub = h.root / "sub"
    sub.mkdir()
    git(sub, "init", "-q")
    (sub / "a.bin").write_text("inside\n")
    (sub / ".gitattributes").write_text("*.bin filter=subonly\n")
    git(sub, "add", "a.bin", ".gitattributes")
    git(sub, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "s")
    git(h.root, "add", "sub")  # an embedded repository: a gitlink entry
    sentinel = h.tmp_path / "submodule-filter-entered"
    helper = h.tmp_path / "submodule-filter"
    helper.write_text(f"#!/bin/sh\nprintf entered > '{sentinel}'\ncat\n")
    helper.chmod(0o700)
    git(sub, "config", "filter.subonly.clean", str(helper))
    later = time.time() + 5
    os.utime(sub / "a.bin", (later, later))  # stat-dirty inside the submodule
    (h.root / "visible.txt").write_text("VISIBLE-REFERENCE\nDIFF-CHANGED\n")
    assert (
        await h.controller.submit_draft("read @diff", session_id=h.session.id)
    ).accepted
    await until(lambda: "DIFF-CHANGED" in str(h.gateway.payloads))
    assert not sentinel.exists()


async def test_diff_never_starts_a_submodule_child_diff(reference_host):
    """TASK-42101 review: a moved submodule must not start Git inside it.

    With `diff.submodule=diff`, Git diffs a moved submodule with a child
    `git diff` that drops --no-ext-diff/--no-textconv, so the submodule's own
    external diff program would run. `--submodule=short` keeps Git out.
    """
    h = reference_host
    git(h.root, "init", "-q")
    git(h.root, "add", "visible.txt")
    sub = h.root / "sub"
    sub.mkdir()
    git(sub, "init", "-q")
    identity = ("-c", "user.name=t", "-c", "user.email=t@t")
    (sub / "a.txt").write_text("one\n")
    git(sub, "add", "a.txt")
    git(sub, *identity, "commit", "-qm", "one")
    git(h.root, "add", "sub")
    (sub / "a.txt").write_text("two\n")
    git(sub, *identity, "commit", "-qam", "two")  # the submodule HEAD moves
    sentinel = h.tmp_path / "external-diff-entered"
    helper = h.tmp_path / "external-diff"
    helper.write_text(f"#!/bin/sh\nprintf entered > '{sentinel}'\n")
    helper.chmod(0o700)
    git(sub, "config", "diff.external", str(helper))
    git(h.root, "config", "diff.submodule", "diff")
    (h.root / "visible.txt").write_text("VISIBLE-REFERENCE\nDIFF-CHANGED\n")
    assert (
        await h.controller.submit_draft("read @diff", session_id=h.session.id)
    ).accepted
    await until(lambda: "DIFF-CHANGED" in str(h.gateway.payloads))
    assert not sentinel.exists()


async def test_a_non_utf8_driver_name_is_still_found_and_refused(
    reference_host, monkeypatch
):
    """TASK-42101 review: the config query must see every driver name.

    Under a UTF-8 locale, Git's `--get-regexp` matches no name holding
    invalid UTF-8, so such a driver passed unrefused and unpinned.
    """
    h = reference_host
    git(h.root, "init", "-q")
    git(h.root, "add", "visible.txt")
    sentinel = h.tmp_path / "odd-filter-entered"
    helper = h.tmp_path / "odd-filter"
    helper.write_text(f"#!/bin/sh\nprintf entered > '{sentinel}'\ncat\n")
    helper.chmod(0o700)
    with (h.root / ".git" / "config").open("ab") as config:
        config.write(b'[filter "\xff\xfeodd"]\n\tclean = ' + bytes(helper) + b"\n")
    (h.root / ".gitattributes").write_bytes(b"visible.txt filter=\xff\xfeodd\n")
    (h.root / "visible.txt").write_text("VISIBLE-REFERENCE\nDIFF-CHANGED\n")
    monkeypatch.setenv("LC_ALL", "en_US.UTF-8")
    assert (
        await h.controller.submit_draft("read @diff", session_id=h.session.id)
    ).accepted
    await until(
        lambda: any(
            "configured" in row.content
            for row in h.store.messages_for_session(h.session.id)
        )
    )
    assert "DIFF-CHANGED" not in str(h.gateway.payloads)
    assert not sentinel.exists()


@pytest.fixture
async def reference_git_child(reference_host, monkeypatch, request):
    import os
    import shutil
    import sys

    h = reference_host
    git(h.root, "init", "-q")
    git(h.root, "add", "visible.txt")
    real_git = shutil.which("git")
    wrapper_dir = h.tmp_path / "git-wrapper"
    wrapper_dir.mkdir()
    entered, release, returned = (
        wrapper_dir / n for n in ("entered", "release", "returned")
    )
    selected = request.param
    child = wrapper_dir / "child.py"
    child.write_text(
        "import os,time\nfrom pathlib import Path\n"
        # Publish pid files atomically: an exists() poll must never read them empty.
        f"Path({str(entered)!r} + '.tmp').write_text(str(os.getpid()))\n"
        f"os.replace({str(entered)!r} + '.tmp', {str(entered)!r})\n"
        f"while not Path({str(release)!r}).exists(): time.sleep(.01)\n"
    )
    wrapper = wrapper_dir / "git"
    wrapper.write_text(
        f"#!{sys.executable}\n"
        "import os,subprocess,sys\nfrom pathlib import Path\nargs=sys.argv[1:]\n"
        f"selected=({selected!r} == 'version' and args == ['--version']) or "
        f"({selected!r} == 'config' and '--name-only' in args) or "
        f"({selected!r} == 'diff' and 'diff' in args)\n"
        f"armed=Path({str(wrapper_dir / 'once')!r})\nheld=False\n"
        "if selected:\n try:\n  armed.mkdir()\n  held=True\n except FileExistsError: pass\n"
        "if held:\n"
        f" subprocess.Popen([{sys.executable!r},{str(child)!r}],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)\n"
        f" while not Path({str(entered)!r}).exists(): pass\n"
        f"result=subprocess.run([{real_git!r},*args],capture_output=True)\n"
        "sys.stdout.buffer.write(result.stdout)\nsys.stderr.buffer.write(result.stderr)\n"
        "if held:\n"
        f" Path({str(returned)!r} + '.tmp').write_text(str(os.getpid()))\n"
        f" os.replace({str(returned)!r} + '.tmp', {str(returned)!r})\n"
        "sys.exit(result.returncode)\n"
    )
    wrapper.chmod(0o700)
    monkeypatch.setenv("PATH", str(wrapper_dir) + os.pathsep + os.environ["PATH"])
    state = SimpleNamespace(**locals())
    try:
        yield state
    finally:
        release.touch()


@pytest.mark.parametrize(
    "reference_git_child", ["version", "config", "diff"], indirect=True
)
async def test_real_managed_git_child_keeps_original_operation(reference_git_child):
    from tldw_chatbook.Workspaces.worktree_activity import WorktreeFootprint

    w = reference_git_child
    h = w.h
    task = asyncio.create_task(
        h.controller.submit_draft("read @staged", session_id=h.session.id)
    )
    h.tasks.append(task)
    try:
        await until(lambda: w.returned.exists() or task.done())
        assert w.entered.exists() and w.returned.exists()
        await asyncio.sleep(0.15)
        assert not task.done(), "direct Git exit abandoned its managed descendant"
        assert h.runtime.execution_capacity.snapshot().tool_workers == 1
        with h.runtime.worktree_activity.prelaunch(
            footprint=WorktreeFootprint(opaque=True)
        ) as claim:
            assert claim is None
        task.cancel()
        await asyncio.sleep(0.03)
        assert not task.done()
        assert h.runtime._preparation_reads
    finally:
        w.release.touch()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not h.gateway.payloads
    assert h.runtime.execution_capacity.snapshot().executions == ()


async def test_original_finish_return_precedes_root_and_read_retirement(
    reference_host, monkeypatch
):
    from tldw_chatbook.Agents.execution_capacity import OwnedOperation

    h = reference_host
    entered, release = threading.Event(), threading.Event()
    original = OwnedOperation.finish
    owners = []

    def held_finish(operation):
        owner = current_execution_owner()
        result = original(operation)
        if owner is not None and owner.capacity is h.runtime._execution_capacity:
            owners.append(owner)
            entered.set()
            assert release.wait(15)
        return result

    monkeypatch.setattr(OwnedOperation, "finish", held_finish)
    task = asyncio.create_task(
        h.controller.submit_draft("read @visible.txt", session_id=h.session.id)
    )
    h.tasks.append(task)
    try:
        await until(lambda: entered.is_set() or task.done())
        assert entered.is_set()
        assert owners[0].is_admitted
        assert h.runtime._preparation_reads and not task.done()
        task.cancel()
        await asyncio.sleep(0.03)
        assert not task.done() and owners[0].is_admitted
    finally:
        release.set()
    await asyncio.gather(task, return_exceptions=True)
    assert not owners[0].is_admitted
    assert h.runtime.execution_capacity.snapshot().executions == ()


async def test_actual_controller_result_assignment_retains_operation(
    reference_host, monkeypatch
):
    h = reference_host
    original = refs.ReferenceExpansion.__getattribute__
    observed = []

    def observe(expansion, key):
        if (
            key == "expanded_text"
            and threading.current_thread() is threading.main_thread()
        ):
            observed.append(
                (
                    h.runtime.execution_capacity.snapshot().tool_workers,
                    bool(h.runtime._preparation_reads),
                )
            )
        return original(expansion, key)

    monkeypatch.setattr(refs.ReferenceExpansion, "__getattribute__", observe)
    assert (
        await h.controller.submit_draft("read @visible.txt", session_id=h.session.id)
    ).accepted
    assert observed == [(1, True)]
    assert "VISIBLE-REFERENCE" in str(h.gateway.payloads)
    rows = h.store.messages_for_session(h.session.id)
    assert [r.content for r in rows if r.role.value == "user"] == ["read @visible.txt"]


@pytest.mark.parametrize("route", ["received", "voice"])
async def test_original_received_and_voice_consumers_expand_once(reference_host, route):
    from dataclasses import replace

    from Tests.Chat.test_console_received_intent_custody import _intent
    from Tests.Chat.test_console_voice_effect_barrier import _context
    from tldw_chatbook.Chat.console_turn_context import ConsoleTurnCustodyRequest

    h = reference_host
    draft = "read @visible.txt"
    configuration = h.controller.resolve_turn_configuration_snapshot(h.session.id)
    h.store.set_session_draft(h.session.id, draft)
    if route == "voice":
        context = replace(_context(), configuration=configuration)
        turn = h.controller.submit_accepted_voice_turn(draft, context)
    else:
        request = ConsoleTurnCustodyRequest(
            turn_id="reference-received",
            session_id=h.session.id,
            draft=draft,
            configuration=configuration,
        )
        intent = _intent((h.runtime, h.store, h.session, request))
        turn = h.runtime.accept_received_intent(intent)
    task = h.runtime._turn_custody[turn].task
    h.tasks.append(task)
    result = await task
    assert result.accepted
    assert str(h.gateway.payloads).count("VISIBLE-REFERENCE") == 1
    assert [
        r.content
        for r in h.store.messages_for_session(h.session.id)
        if r.role.value == "user"
    ] == [draft]
    assert not h.runtime._preparation_reads


async def test_actual_queued_head_expands_with_original_text(reference_host):
    from Tests.Chat.test_console_prompt_queue_coordinator import (
        SequencedGateway,
        _queue,
    )

    h = reference_host
    gateway = SequencedGateway()
    h.controller.provider_gateway = gateway
    task = asyncio.create_task(
        h.controller.run_prompt_chain("first", session_id=h.session.id)
    )
    h.tasks.append(task)
    try:
        await until(lambda: gateway.started[0].is_set() or task.done())
        assert gateway.started[0].is_set()
        await _queue(h.controller, h.session.id, "next @visible.txt")
        gateway.release[0].set()
        await until(lambda: gateway.started[1].is_set() or task.done())
        assert gateway.started[1].is_set(), (
            task.result() if task.done() else "queued worker missing"
        )
        gateway.release[1].set()
        assert (await task).accepted
    finally:
        for event in gateway.release:
            event.set()
    assert gateway.user_turns[0] == "first"
    assert gateway.user_turns[1].count("VISIBLE-REFERENCE") == 1
    assert h.controller.prompt_queue_registry.snapshot(h.session.id).total_count == 0
    assert [
        r.content
        for r in h.store.messages_for_session(h.session.id)
        if r.role.value == "user"
    ] == ["first", "next @visible.txt"]


@pytest.mark.parametrize("reference_git_child", ["diff"], indirect=True)
async def test_reference_timeout_retains_same_worker_for_late_tree_proof(
    reference_git_child, monkeypatch
):
    from tldw_chatbook.Notes.git_process_containment import ProcessTreeController

    w = reference_git_child
    h = w.h
    entered = threading.Event()
    original_run, original_wait = refs.run_git_reference, ProcessTreeController.wait

    def short_run(*args, **kwargs):
        return original_run(*args, **{**kwargs, "timeout": 1.0})

    def stop_unavailable(controller, tree):
        raise OSError("controlled stop unavailable")

    async def wait(controller, tree, *, timeout):
        if timeout == float("inf"):
            entered.set()
        return await original_wait(controller, tree, timeout=timeout)

    monkeypatch.setattr(refs, "run_git_reference", short_run)
    monkeypatch.setattr(ProcessTreeController, "terminate", stop_unavailable)
    monkeypatch.setattr(ProcessTreeController, "kill", stop_unavailable)
    monkeypatch.setattr(ProcessTreeController, "wait", wait)
    task = asyncio.create_task(
        h.controller.submit_draft("read @staged", session_id=h.session.id)
    )
    h.tasks.append(task)
    try:
        await until(lambda: entered.is_set() or task.done())
        assert entered.is_set()
        assert not task.done() and h.runtime._preparation_reads
        assert h.runtime.execution_capacity.snapshot().tool_workers == 1
        task.cancel()
        await asyncio.sleep(0.03)
        assert not task.done()
    finally:
        w.release.touch()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert h.runtime.execution_capacity.snapshot().executions == ()


@pytest.mark.parametrize("reference_git_child", ["diff"], indirect=True)
async def test_unproven_reference_git_cleanup_holds_a_daemon_worker_not_the_send(
    reference_git_child, monkeypatch
):
    """TASK-40716: the @git custody holds a daemon worker; the Send settles."""
    from tldw_chatbook.Agents.execution_capacity import holds_unproven_custody
    from tldw_chatbook.Notes.git_process_containment import ProcessTreeController
    from tldw_chatbook.Workspaces.worktree_activity import WorktreeFootprint

    w = reference_git_child
    h = w.h
    original_run = refs.run_git_reference

    def short_run(*args, **kwargs):
        return original_run(*args, **{**kwargs, "timeout": 1.0})

    def stop_unavailable(controller, tree):
        raise OSError("controlled stop unavailable")

    async def proof_unavailable(controller, tree, *, timeout):  # noqa: ASYNC109
        raise OSError("controlled observation unavailable")

    monkeypatch.setattr(refs, "run_git_reference", short_run)
    monkeypatch.setattr(ProcessTreeController, "terminate", stop_unavailable)
    monkeypatch.setattr(ProcessTreeController, "kill", stop_unavailable)
    monkeypatch.setattr(ProcessTreeController, "wait", proof_unavailable)
    capacity = h.runtime.execution_capacity
    retention = None
    custody = []
    try:
        task = asyncio.create_task(
            h.controller.submit_draft("read @staged", session_id=h.session.id)
        )
        h.tasks.append(task)
        await asyncio.wait({task}, timeout=20)
        assert task.done(), "the Send waited on the retained Git custody"
        (retention,) = capacity.retained()
        assert retention.label == "native Git"
        custody = [t for t in threading.enumerate() if holds_unproven_custody(t)]
        assert len(custody) == 1 and custody[0].daemon
        await until(lambda: not h.runtime._preparation_reads)
        # The slot and the opaque claim stay held; nothing reuses them.
        assert capacity.snapshot().tool_workers == 1
        with h.runtime.worktree_activity.prelaunch(
            footprint=WorktreeFootprint(opaque=True)
        ) as claim:
            assert claim is None
        # The reference is refused (raw text, no Git body), as for any
        # unavailable reference source.
        assert h.gateway.payloads == [[{"content": "read @staged", "role": "user"}]]
        # TASK-41307: no run owns it, so the held-slots list releases it,
        # read from the runtime although no agent turn ever ran here.
        from tldw_chatbook.Chat.console_unproven_cleanup import (
            held_tool_slots,
            release_held_tool_slot,
        )

        key = retention.operation.owner.execution_id
        assert held_tool_slots(h.controller) == {key: ("native Git", False)}
        assert release_held_tool_slot(h.controller, key)
        # ADR-134: Release frees only the tool-worker slot. The worker still
        # holds the custody, the claim stays held and the record stays listed.
        assert capacity.snapshot().tool_workers == 0
        with h.runtime.worktree_activity.prelaunch(
            footprint=WorktreeFootprint(opaque=True)
        ) as claim:
            assert claim is None
        assert custody[0].is_alive() and capacity.retained() == (retention,)
        assert held_tool_slots(h.controller) == {key: ("native Git", True)}
        assert retention.operation.owner.drain_state() == "unproven"
        # A late proof lets the custody worker retire the operation, so the
        # turn's owner drains (TASK-40716).
        retention.prove()
        custody[0].join(5)
        assert not custody[0].is_alive()
        await until(lambda: not capacity.snapshot().executions)
    finally:
        w.release.touch()
        if retention is not None:
            retention.prove()
        for worker in custody:
            worker.join(5)


@pytest.fixture(params=["windows", "windows-held", "posix"])
def desktop_platform(request, monkeypatch):
    """Native process groups and Console handle holding as each desktop has them.

    Only POSIX has native process groups. A Windows desktop also keeps an owned
    call's Console handle open in its thread's cache (TASK-40608 D1), which
    ``_holding()`` turns off under pytest and on POSIX; "windows" is a Windows
    app with ``TLDW_HOLD_DB_CONNECTIONS=0``.
    """
    from tldw_chatbook.Backup_Recovery import held_connections
    from tldw_chatbook.Utils import platform_files

    posix = request.param == "posix"
    monkeypatch.setattr(platform_files, "supports_native_process_groups", lambda: posix)
    monkeypatch.setattr(
        held_connections,
        "_HOLD_OPERATION_CONNECTIONS",
        request.param == "windows-held",
    )
    return request.param


def _drain_blockers():
    """Everything ``_LocalPause.drain`` waits on, as (kind, object) pairs."""
    from tldw_chatbook.Backup_Recovery import storage_admission as storage

    with storage._lock:
        startups = set(storage._startups.values())
        return {
            *(("lease", lease) for lease in storage._live_leases - startups),
            *(("keyless startup", lease) for lease in startups if lease._key is None),
            *(("operation", item) for item in storage._operations),
            *(("raw operation", item) for item in storage._raw_operations),
            *(("pending acquisition", item) for item in storage._pending_acquisitions),
            *(("retiring hold", item) for item in storage._retiring_holds),
        }


def _named(blocker):
    kind, item = blocker
    if kind == "lease":
        thread = getattr(item.resource_thread, "name", "-")
        return kind, thread, str(item.resource_path)
    return kind, type(item).__name__, ""


async def _what_a_pause_leaves(before, seconds=5.0):
    """Run ``monitor_app``'s retire/drain loop over this process's storage.

    Returns:
        ``[]`` once the local pause drains. At the deadline, every drain
        blocker (lease, operation, raw operation, pending acquisition,
        retiring hold, keyless startup) not in ``before``: an earlier test's
        leftover keeps the drain from passing, but is not this test's to report.
    """
    from tldw_chatbook.Backup_Recovery import storage_admission as storage
    from tldw_chatbook.Backup_Recovery.participants import (
        retire_current_thread_caches,
    )

    pause = storage._begin_local_pause()
    try:
        retire_current_thread_caches(pause)
        deadline = time.monotonic() + seconds
        while not pause.drain(time.monotonic()):
            if time.monotonic() >= deadline:
                return sorted(_named(item) for item in _drain_blockers() - before)
            await asyncio.sleep(0.01)
            retire_current_thread_caches(pause)
        return []
    finally:
        pause.resume()


@contextmanager
def _default_registry_builds():
    """Record the thread of each call that builds the default registry.

    Observed in place with ``sys.monitoring``: replacing the factory, its lock
    or ``config.get_workspaces_db_path`` would fail the stock run-log probe
    source checks (``_RUN_LOG_PROBE_SOURCE``) and change the route under test.
    """
    monitoring = sys.monitoring
    # Unreserved ids first, so a coverage tool or profiler starting later is not blocked.
    tool = next((i for i in (3, 4, 1, 2, 5) if monitoring.get_tool(i) is None), None)
    assert tool is not None, "no free sys.monitoring tool id"
    code = roots_api._default_registry_factory.__code__
    threads = []

    def started(started_code, offset):
        if started_code is code and roots_api._default_registry_instance is None:
            threads.append(threading.current_thread())

    monitoring.use_tool_id(tool, "TASK-46524 registry builds")
    try:
        monitoring.register_callback(tool, monitoring.events.PY_START, started)
        monitoring.set_local_events(tool, code, monitoring.events.PY_START)
        yield threads
    finally:
        monitoring.set_local_events(tool, code, 0)
        monitoring.register_callback(tool, monitoring.events.PY_START, None)
        monitoring.free_tool_id(tool)


async def test_a_pause_drains_after_a_reference_builds_the_default_registry(
    desktop_platform, reference_host, monkeypatch
):
    """TASK-46524: the first @-reference may build the process-wide workspace
    registry on an executor thread; a backup's local pause must still drain."""
    from tldw_chatbook.Backup_Recovery.held_connections import (
        retire_held_connections,
    )

    h = reference_host
    # The real factory, unbuilt, over the bootstrap profile's workspaces file:
    # the agent sources name that file while the instance does not exist yet.
    monkeypatch.setattr(
        roots_api, "_registry_factory", roots_api._default_registry_factory
    )
    monkeypatch.setattr(roots_api, "_default_registry_instance", None)
    before = _drain_blockers()
    try:
        with _default_registry_builds() as builders:
            result = await h.controller.submit_draft(
                "explain @visible.txt", session_id=h.session.id
            )
        assert result.accepted
        assert "VISIBLE-REFERENCE" in str(h.gateway.payloads), [
            r.content for r in h.store.messages_for_session(h.session.id)
        ]
        # Built by a preparation worker, not on the loop's own thread.
        assert builders and threading.current_thread() not in builders, builders
        assert await _what_a_pause_leaves(before) == []
    finally:
        built = roots_api._default_registry_instance
        closed = built is None or built.db.close_idle_connections()
        # Handles held again after the pause resumed.
        retired = retire_held_connections()
    assert closed and retired
