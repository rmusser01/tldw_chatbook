"""TASK-1974: revert engine — restore-to-B with guards, against real git."""

from __future__ import annotations

import pytest

from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB
from tldw_chatbook.Workspaces.change_revert import (
    RevertRefusedError,
    preflight_revert,
    revert_paths,
)
from tldw_chatbook.Workspaces.change_tracking import ShadowRepoService
from tldw_chatbook.Workspaces.change_turn_tracker import ChangeTurnTracker


@pytest.fixture()
def turn(tmp_path):
    """One real tracked turn covering create/modify/delete/rename."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "edit.txt").write_text("before\n")
    (root / "gone.txt").write_text("delete me\n")
    (root / "old_name.txt").write_text("stable rename content\n" * 5)
    (root / "sub").mkdir()
    (root / "sub" / "nested.txt").write_text("nested\n")

    service = ShadowRepoService(data_dir=tmp_path / "appdata")
    tracker = ChangeTurnTracker(service=service)
    db = AgentRunsDB(tmp_path / "runs.db", client_id="t")
    run = db.create_run(conversation_id="c", agent_kind="primary")

    handle = tracker.begin_turn([root])
    handle.await_baseline()
    (root / "new.txt").write_text("created\n")
    (root / "edit.txt").write_text("after\n")
    (root / "gone.txt").unlink()
    (root / "old_name.txt").rename(root / "new_name.txt")
    (root / "sub" / "nested.txt").unlink()
    records = tracker.end_turn(handle)
    assert len(records) == 1
    rec = records[0]
    db.record_change_snapshot(
        run_id=run,
        root=rec.root,
        baseline_sha=rec.baseline_sha,
        end_sha=rec.end_sha,
        files_changed=rec.files_changed,
        adds=rec.adds,
        dels=rec.dels,
    )
    row = db.change_snapshots_for_run(run)[0]
    return service, db, root, row


def test_each_change_kind_round_trips_back_to_baseline(turn):
    service, db, root, row = turn
    repo = service.repo_for_root(root)
    changed = repo.changed_files(row["baseline_sha"], row["end_sha"])

    outcomes = revert_paths(
        service, db, row, [c.path for c in changed], run_active=lambda: False
    )

    assert all(o.ok for o in outcomes), outcomes
    assert (root / "edit.txt").read_text() == "before\n"
    assert (root / "gone.txt").read_text() == "delete me\n"
    assert (root / "old_name.txt").exists()
    assert not (root / "new_name.txt").exists()
    assert not (root / "new.txt").exists(), "un-create did not remove the file"


def test_uncreate_is_a_guarded_delete_not_a_checkout(turn):
    """`checkout B -- path` errors on a B-absent path; un-create must be an
    explicit delete that only fires when the path is genuinely absent at B."""
    service, db, root, row = turn
    outcomes = revert_paths(service, db, row, ["new.txt"], run_active=lambda: False)
    assert outcomes[0].ok and not (root / "new.txt").exists()


def test_preflight_names_files_the_user_edited_after_the_turn(turn):
    service, db, root, row = turn
    (root / "edit.txt").write_text("USER EDIT after the turn\n")

    report = preflight_revert(service, row, ["edit.txt", "new.txt"])

    assert report.edited_since == ["edit.txt"], (
        "the confirm dialog cannot name what it does not know"
    )
    assert report.disk_state["edit.txt"].startswith("sha256:")
    assert report.disk_state["new.txt"].startswith("sha256:")


def test_preflight_names_the_old_path_of_a_rename(turn):
    """Reverting a rename ALSO restores old_path from B; if the user put a
    new file at the old name after the turn, the confirm dialog must name
    it — the requested (new) path alone is not the full overwrite set."""
    service, db, root, row = turn
    (root / "old_name.txt").write_text("USER'S NEW FILE at the old name\n")

    report = preflight_revert(service, row, ["new_name.txt"])

    assert "old_name.txt" in report.edited_since, (
        "rename revert will overwrite old_name.txt unwarned"
    )


def test_preflight_rename_old_path_untouched_is_not_flagged(turn):
    """Disk state at old_path matches E (absent) — nothing to warn about."""
    service, db, root, row = turn
    report = preflight_revert(service, row, ["new_name.txt"])
    assert report.edited_since == []


def test_uncreate_reports_failure_when_a_nonempty_dir_squats_the_path(turn):
    """A created-then-reverted path now holding a non-empty directory must
    surface as a per-path FAILURE — not silent success with the directory
    left in place (and never an rmtree of the user's data)."""
    service, db, root, row = turn
    (root / "new.txt").unlink()
    (root / "new.txt").mkdir()
    (root / "new.txt" / "keep.md").write_text("user data\n")

    outcomes = revert_paths(service, db, row, ["new.txt"], run_active=lambda: False)

    assert not outcomes[0].ok and outcomes[0].error, (
        "silent false success: dir left in place but ok=True"
    )
    assert (root / "new.txt" / "keep.md").exists(), "user data must survive"


def test_uncreate_removes_an_empty_dir_squatter(turn):
    service, db, root, row = turn
    (root / "new.txt").unlink()
    (root / "new.txt").mkdir()

    outcomes = revert_paths(service, db, row, ["new.txt"], run_active=lambda: False)

    assert outcomes[0].ok and not (root / "new.txt").exists()


def test_traversal_paths_are_refused_lexically(turn):
    """Defense-in-depth: git-relative paths never contain '..' or start
    absolute, so any such request is refused before ANY disk operation —
    in revert (per-path failure) and in preflight (skipped, since a path
    that will not be reverted cannot overwrite anything)."""
    service, db, root, row = turn
    outside = root.parent / "outside.txt"
    outside.write_text("do not touch\n")

    outcomes = revert_paths(
        service,
        db,
        row,
        ["../outside.txt", str(outside)],
        run_active=lambda: False,
    )
    assert all(not o.ok for o in outcomes)
    assert all("refused" in o.error for o in outcomes)
    assert outside.read_text() == "do not touch\n"

    report = preflight_revert(service, row, ["../outside.txt"])
    assert "../outside.txt" not in report.edited_since


def test_revert_refuses_while_a_run_is_active(turn):
    service, db, root, row = turn
    with pytest.raises(RevertRefusedError) as raised:
        revert_paths(service, db, row, ["edit.txt"], run_active=lambda: True)
    # TASK-42137: the run-active check is per root folder, so it says so.
    assert str(raised.value) == (
        "a run is active in this folder — finish or stop the run first"
    )
    assert (root / "edit.txt").read_text() == "after\n", (
        "the refusal must happen BEFORE any file is touched"
    )


def test_revert_takes_a_fresh_snapshot_and_updates_the_row(turn):
    service, db, root, row = turn
    repo = service.repo_for_root(root)
    tip_before = repo.tip()

    revert_paths(service, db, row, ["edit.txt"], run_active=lambda: False)

    assert repo.tip() != tip_before, "history must stay true after a revert"
    fresh = db.change_snapshots_for_run(row["run_id"])[0]
    assert "edit.txt" in fresh["reverted"]


def test_one_failing_path_reports_itself_and_the_rest_complete(turn):
    """BOTH failure shapes: the no-exception branch (unknown path) AND a
    real EXCEPTION mid-loop -- a directory squatting where the restore must
    write makes checkout raise. The first version only exercised the
    former, and a first-failure-aborts sabotage survived it.
    """
    service, db, root, row = turn
    # sub/nested.txt was deleted in the turn; a READ-ONLY parent dir makes
    # the restore raise. Structural squatters do NOT work: git force-
    # clobbers a non-empty directory at a file path AND tunnels through a
    # file at a directory path (both verified empirically while writing
    # this) -- permissions are the one wall it cannot pass as non-root.
    # Ordered FIRST so a raise-through would strand edit.txt.
    import os as _os

    if _os.name == "nt":
        pytest.skip("POSIX permission injection")
    _os.chmod(root / "sub", 0o500)
    request_cleanup = lambda: _os.chmod(root / "sub", 0o755)  # noqa: E731

    outcomes = revert_paths(
        service,
        db,
        row,
        ["sub/nested.txt", "not-in-this-turn.txt", "edit.txt"],
        run_active=lambda: False,
    )
    request_cleanup()
    by_path = {o.path: o for o in outcomes}
    assert not by_path["sub/nested.txt"].ok and by_path["sub/nested.txt"].error
    assert not by_path["not-in-this-turn.txt"].ok
    assert by_path["edit.txt"].ok, "an earlier exception stranded later paths"
    assert (root / "edit.txt").read_text() == "before\n"


@pytest.mark.parametrize(
    ("gitignore", "target"),
    [
        (".env\n", ".env"),
        # Change review's own forced excludes, no .gitignore involved.
        ("", "node_modules/pkg/index.js"),
        # A leading ':' must not be read as git pathspec magic.
        (":env\n", ":env"),
    ],
)
def test_undo_all_keeps_a_pre_existing_ignored_file_an_agent_wrote(
    tmp_path, gitignore, target
):
    """TASK-47905: an ignored file that existed before the turn is absent
    from B (ignore rules kept it out) and force-added only at E, so the turn
    diff calls it Added. Undo All must not delete it: the user's original
    content survives, the path is refused with a plain reason, and a
    genuinely new tracked file in the same turn is still un-created.
    """
    from tldw_chatbook.UI.Console_Modules.review_selection import (
        apply_console_turn_undo,
        prepare_console_turn_undo,
    )
    from tldw_chatbook.Workspaces.change_review_provider import (
        AgentRunsChangeReviewProvider,
    )

    root = tmp_path / "root"
    root.mkdir()
    if gitignore:
        (root / ".gitignore").write_text(gitignore)
    secret = root / target
    secret.parent.mkdir(parents=True, exist_ok=True)
    user_env = "API_KEY=users-own-secret\nDB_URL=postgres://localhost/app\n"
    secret.write_text(user_env)

    service = ShadowRepoService(data_dir=tmp_path / "appdata")
    tracker = ChangeTurnTracker(service=service)
    db = AgentRunsDB(tmp_path / "runs.db", client_id="t")
    run = db.create_run(conversation_id="c", agent_kind="primary")

    handle = tracker.begin_turn([root])
    handle.await_baseline()
    # The agent's write_file: read the file, add one key, write it back --
    # plus one ordinary new file the same turn created.
    secret.write_text(user_env + "AGENT_ADDED=1\n")
    (root / "new.txt").write_text("created\n")
    steps = [
        {"tool_name": "write_file", "args": {"file_path": str(secret)}},
        {"tool_name": "write_file", "args": {"file_path": str(root / "new.txt")}},
    ]
    records = tracker.end_turn(
        handle, touched_paths=ChangeTurnTracker.tool_touched_paths(steps)
    )
    assert len(records) == 1
    rec = records[0]
    db.record_change_snapshot(
        run_id=run,
        root=rec.root,
        baseline_sha=rec.baseline_sha,
        end_sha=rec.end_sha,
        files_changed=rec.files_changed,
        adds=rec.adds,
        dels=rec.dels,
    )
    changed = {
        c.path: c.status
        for c in service.repo_for_root(root).changed_files(
            rec.baseline_sha, rec.end_sha
        )
    }
    assert changed == {target: "A", "new.txt": "A"}, changed

    provider = AgentRunsChangeReviewProvider(
        db=db, service=service, conversation_id="c"
    )
    outcomes = apply_console_turn_undo(
        provider, prepare_console_turn_undo(provider, run)
    )

    by_path = {o.path: o for o in outcomes}
    assert secret.is_file(), f"Undo All deleted the user's {target}"
    assert secret.read_text().startswith(user_env), (
        f"the user's original {target} content did not survive Undo All"
    )
    assert not by_path[target].ok
    assert "ignored" in by_path[target].error, by_path[target].error
    assert by_path["new.txt"].ok and not (root / "new.txt").exists(), (
        "a genuinely new tracked file must still be un-created"
    )


def _tracked_turn(tmp_path, before, during, touched=()):
    """Run one real tracked turn and record its row; return the pieces."""
    root = tmp_path / "root"
    root.mkdir()
    before(root)
    service = ShadowRepoService(data_dir=tmp_path / "appdata")
    tracker = ChangeTurnTracker(service=service)
    db = AgentRunsDB(tmp_path / "runs.db", client_id="t")
    run = db.create_run(conversation_id="c", agent_kind="primary")
    handle = tracker.begin_turn([root])
    handle.await_baseline()
    during(root)
    steps = [
        {"tool_name": "write_file", "args": {"file_path": str(root / rel)}}
        for rel in touched
    ]
    (rec,) = tracker.end_turn(
        handle, touched_paths=ChangeTurnTracker.tool_touched_paths(steps)
    )
    db.record_change_snapshot(
        run_id=run,
        root=rec.root,
        baseline_sha=rec.baseline_sha,
        end_sha=rec.end_sha,
        files_changed=rec.files_changed,
        adds=rec.adds,
        dels=rec.dels,
    )
    row = db.change_snapshots_for_run(run)[0]
    changed = {
        c.path: c.status
        for c in service.repo_for_root(root).changed_files(
            row["baseline_sha"], row["end_sha"]
        )
    }
    return service, db, root, row, changed


_USER_TEXT = "API_KEY=users-own-secret\n"


@pytest.mark.parametrize(
    ("rules_file", "target"),
    [(".gitignore", ".env"), ("sub/.gitignore", "sub/secret.txt")],
)
def test_undo_keeps_a_file_whose_ignore_rule_the_turn_removed(
    tmp_path, rules_file, target
):
    """TASK-47905: the turn deletes the ignore rule that hid a pre-existing
    file, then writes the file. B never had it, and at Undo it reads as not
    ignored -- but the rules it is judged by are not B's. While the turn's
    ignore rules still differ from B, no un-create may run.
    """
    name = target.rsplit("/", 1)[-1]

    def before(root):
        (root / target).parent.mkdir(parents=True, exist_ok=True)
        (root / rules_file).write_text(f"{name}\n")
        (root / target).write_text(_USER_TEXT)

    def during(root):
        (root / rules_file).write_text("# rule removed by the agent\n")
        (root / target).write_text(_USER_TEXT + "AGENT_ADDED=1\n")

    service, db, root, row, changed = _tracked_turn(
        tmp_path, before, during, touched=(target,)
    )
    assert changed == {rules_file: "M", target: "A"}, changed

    (outcome,) = revert_paths(service, db, row, [target], run_active=lambda: False)

    assert (root / target).read_text().startswith(_USER_TEXT), (
        f"Undo deleted the user's {target} after the turn un-ignored it"
    )
    assert not outcome.ok and "ignore rules" in outcome.error, outcome


def test_undo_all_restores_edited_ignore_rules_before_any_uncreate(tmp_path):
    """Undo All reverts the turn's .gitignore edit first, so the rules are
    B's again and a genuinely new file the same turn made is still removed,
    while the un-ignored pre-existing file is kept. The new file sorts
    BEFORE .gitignore, so this fails unless rule files are reverted first."""

    def before(root):
        (root / ".gitignore").write_text(".env\n")
        (root / ".env").write_text(_USER_TEXT)

    def during(root):
        (root / ".gitignore").write_text("# rule removed by the agent\n")
        (root / ".env").write_text(_USER_TEXT + "AGENT_ADDED=1\n")
        (root / ".editorconfig").write_text("root = true\n")

    service, db, root, row, changed = _tracked_turn(
        tmp_path, before, during, touched=(".env",)
    )

    outcomes = revert_paths(service, db, row, sorted(changed), run_active=lambda: False)

    by_path = {o.path: o for o in outcomes}
    assert [o.path for o in outcomes] == sorted(changed), "outcome order changed"
    assert (root / ".gitignore").read_text() == ".env\n"
    assert (root / ".env").read_text().startswith(_USER_TEXT)
    assert not by_path[".env"].ok
    assert by_path[".editorconfig"].ok, by_path[".editorconfig"]
    assert not (root / ".editorconfig").exists()


def test_undo_keeps_a_pre_existing_oversize_file_the_turn_shrank(tmp_path):
    """A file over the size cap is left out of B. Shrunk under the cap by
    the turn, it is captured at E and reads as Added; Undo must keep it."""
    from tldw_chatbook.Workspaces.change_bounds import DEFAULT_MAX_FILE_BYTES

    def before(root):
        with open(root / "big.bin", "wb") as fh:
            fh.truncate(DEFAULT_MAX_FILE_BYTES + 1)
        (root / "keep.txt").write_text("tracked\n")

    def during(root):
        (root / "big.bin").write_bytes(b"agent shrank this\n")
        (root / "new.txt").write_text("created\n")

    service, db, root, row, changed = _tracked_turn(
        tmp_path, before, during, touched=("big.bin",)
    )
    assert changed == {"big.bin": "A", "new.txt": "A"}, changed

    outcomes = revert_paths(service, db, row, sorted(changed), run_active=lambda: False)

    by_path = {o.path: o for o in outcomes}
    assert (root / "big.bin").is_file(), "Undo deleted the pre-existing big file"
    assert not by_path["big.bin"].ok and "skipped" in by_path["big.bin"].error
    assert by_path["new.txt"].ok and not (root / "new.txt").exists(), (
        "a genuinely new tracked file, ignore rules untouched, must still go"
    )


def test_undo_keeps_files_of_a_nested_repo_the_turn_dissolved(tmp_path):
    """B leaves a nested repo's files out. A turn that removes its .git makes
    them read as Added; Undo must keep them."""
    import subprocess

    def before(root):
        (root / "child").mkdir()
        (root / "child" / "notes.txt").write_text(_USER_TEXT)
        subprocess.run(
            ["git", "init", "-q", str(root / "child")],
            check=True,
            env={"PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"},
        )

    def during(root):
        import shutil

        shutil.rmtree(root / "child" / ".git")

    service, db, root, row, changed = _tracked_turn(tmp_path, before, during)
    assert changed == {"child/notes.txt": "A"}, changed

    (outcome,) = revert_paths(
        service, db, row, ["child/notes.txt"], run_active=lambda: False
    )

    assert (root / "child" / "notes.txt").read_text() == _USER_TEXT
    assert not outcome.ok and "skipped" in outcome.error, outcome


def test_undo_refuses_an_uncreate_when_the_baseline_has_no_skip_record(turn):
    """No record of what B skipped means nothing proves the file is new."""
    import shutil

    service, db, root, row = turn
    repo = service.repo_for_root(root)
    shutil.rmtree(repo.git_dir / "tldw-baseline-skips", ignore_errors=True)

    (outcome,) = revert_paths(service, db, row, ["new.txt"], run_active=lambda: False)

    assert (root / "new.txt").exists()
    assert not outcome.ok and "no record" in outcome.error, outcome
