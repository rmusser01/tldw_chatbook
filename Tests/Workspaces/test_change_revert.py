"""TASK-1974: revert engine — restore-to-B with guards, against real git."""

from __future__ import annotations

import os
import sys
import unicodedata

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


def _tracked_turn(tmp_path, before, during, touched=(), setup=None):
    """Run one real tracked turn and record its row; return the pieces.

    ``setup`` gets the initialized shadow repo before the baseline.
    """
    root = tmp_path / "root"
    root.mkdir()
    before(root)
    service = ShadowRepoService(data_dir=tmp_path / "appdata")
    if setup is not None:
        repo = service.repo_for_root(root)
        repo.ensure_initialized()
        setup(repo)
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
    ignored -- but today's rules are not B's. B's own record of what it left
    out still names the file, so Undo keeps it.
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
    assert outcome.kept_reason, outcome


def test_undo_all_after_a_gitignore_edit_keeps_only_what_existed(tmp_path):
    """Undo All after a .gitignore edit keeps the un-ignored pre-existing
    file and still removes a genuinely new one, whatever order the paths
    come in: each is judged by the rules when the turn started."""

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


def _filesystem_folds(tmp_path, stored, variant):
    """Whether this filesystem opens ``stored`` when asked for ``variant``."""
    probe = tmp_path / "fold-probe"
    probe.mkdir(exist_ok=True)
    (probe / stored).write_text("x")
    return (probe / variant).exists()


_NFC_NAME = unicodedata.normalize("NFC", "café.txt")
_SPELLINGS = [
    pytest.param("Config.json", "config.json", id="case"),
    pytest.param(_NFC_NAME, unicodedata.normalize("NFD", _NFC_NAME), id="nfd"),
]


@pytest.mark.parametrize(
    ("stored", "variant", "row"),
    [
        *((*p.values, p.values[0]) for p in _SPELLINGS),
        # A name stored decomposed on disk: Git on macOS indexes it composed.
        pytest.param(
            unicodedata.normalize("NFD", _NFC_NAME),
            unicodedata.normalize("NFD", _NFC_NAME),
            _NFC_NAME,
            id="nfd-on-disk",
            marks=pytest.mark.skipif(
                sys.platform != "darwin", reason="Git precomposes names on macOS"
            ),
        ),
    ],
)
def test_write_tool_paths_take_the_spelling_already_stored(
    tmp_path, stored, variant, row
):
    """On a case- or accent-insensitive filesystem the agent's ``config.json``
    opens the user's ``Config.json``. Staging the request's spelling added a
    second index entry that diffed as Added; the turn must show one modified
    file under the name already on disk, or already in the index."""
    if not _filesystem_folds(tmp_path, stored, variant):
        pytest.skip("this filesystem keeps the two spellings apart")

    def before(root):
        (root / stored).write_text(_USER_TEXT)

    def during(root):
        (root / variant).write_text("agent edit\n")

    *_, changed = _tracked_turn(tmp_path, before, during, touched=(variant,))

    assert changed == {row: "M"}, changed


@pytest.mark.parametrize("undo_all", [False, True], ids=["one-row", "undo-all"])
@pytest.mark.parametrize(("stored", "variant"), _SPELLINGS)
def test_undo_keeps_a_file_whose_added_row_differs_only_in_spelling(
    tmp_path, monkeypatch, stored, variant, undo_all
):
    """Whatever stages a second spelling of an existing file (a case-only
    rename does too; here the snapshot's spelling map is switched off), its
    Added row names the user's file: deleting ``config.json`` on such a
    filesystem unlinks ``Config.json``."""
    from tldw_chatbook.Workspaces import change_tracking

    if not _filesystem_folds(tmp_path, stored, variant):
        pytest.skip("this filesystem keeps the two spellings apart")
    monkeypatch.setattr(change_tracking, "fold_name", str)

    def before(root):
        (root / stored).write_text(_USER_TEXT)

    def during(root):
        (root / variant).write_text(_USER_TEXT + "AGENT_ADDED=1\n")

    service, db, root, row, changed = _tracked_turn(
        tmp_path, before, during, touched=(variant,)
    )
    assert changed.get(variant) == "A", changed

    paths = sorted(changed) if undo_all else [variant]
    outcomes = revert_paths(service, db, row, paths, run_active=lambda: False)

    by_path = {o.path: o for o in outcomes}
    assert (root / stored).read_text().startswith(_USER_TEXT), (
        "Undo deleted the user's file through another spelling of its name"
    )
    # Git itself may resolve the accented spelling and restore from B (it
    # precomposes on macOS); otherwise the row must be kept, never deleted.
    outcome = by_path[variant]
    assert outcome.ok or "letter case" in outcome.error, outcome


@pytest.mark.parametrize("rule_source", ["self-ignored", "global"])
def test_undo_judges_a_file_by_the_rules_when_the_turn_started(
    tmp_path, monkeypatch, rule_source
):
    """``.env`` was ignored when the turn started -- by a .gitignore that also
    ignores itself (so no snapshot holds the rule), or by the global excludes
    file. The rule is then dropped; Undo must still keep ``.env``."""
    home = tmp_path / "home"
    global_ignore = home / ".config" / "git" / "ignore"
    global_ignore.parent.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))

    def before(root):
        if rule_source == "global":
            global_ignore.write_text(".env\n")
        else:
            (root / ".gitignore").write_text(".gitignore\n.env\n")
        (root / ".env").write_text(_USER_TEXT)

    def during(root):
        if rule_source == "self-ignored":
            (root / ".gitignore").write_text(".gitignore\n")
        (root / ".env").write_text(_USER_TEXT + "AGENT_ADDED=1\n")

    service, db, root, row, changed = _tracked_turn(
        tmp_path, before, during, touched=(".env",)
    )
    assert changed == {".env": "A"}, changed
    global_ignore.write_text("")  # the user edits the global excludes first

    (outcome,) = revert_paths(service, db, row, [".env"], run_active=lambda: False)

    assert (root / ".env").read_text().startswith(_USER_TEXT), (
        "Undo deleted .env once the rule that hid it was gone"
    )
    assert outcome.kept_reason, outcome


def test_undo_removes_ignored_files_the_turn_created(tmp_path, monkeypatch):
    """Judged by the turn's own starting record, an ignored file that did not
    exist then is the turn's to remove -- also inside a folder that held only
    ignored files. The record is read once per revert."""
    from tldw_chatbook.Workspaces.change_tracking import ShadowRepo

    def before(root):
        (root / ".gitignore").write_text("*.log\n")
        (root / "logs").mkdir()
        (root / "logs" / "old.log").write_text("the user's log\n")

    def during(root):
        (root / "logs" / "debug.log").write_text("agent log\n")
        (root / "logs" / "notes.md").write_text("agent notes\n")

    service, db, root, row, changed = _tracked_turn(
        tmp_path, before, during, touched=("logs/debug.log",)
    )
    assert changed == {"logs/debug.log": "A", "logs/notes.md": "A"}, changed
    reads = []
    real_read = ShadowRepo.skipped_at
    monkeypatch.setattr(
        ShadowRepo,
        "skipped_at",
        lambda self, sha: reads.append(sha) or real_read(self, sha),
    )

    outcomes = revert_paths(service, db, row, sorted(changed), run_active=lambda: False)

    assert all(o.ok for o in outcomes), outcomes
    assert not (root / "logs" / "debug.log").exists()
    assert not (root / "logs" / "notes.md").exists()
    assert (root / "logs" / "old.log").read_text() == "the user's log\n"
    assert reads.count(row["baseline_sha"]) == 1, reads


@pytest.mark.parametrize("rules_file", ["crlf", "symlink"])
def test_rule_files_git_reads_unlike_their_bytes_do_not_block_undo(
    tmp_path, monkeypatch, rules_file
):
    """A .gitignore saved with CRLF under core.autocrlf, or one that is a
    symlink, never byte-matched its stored copy: every turn then claimed the
    ignore rules changed and Undo kept every new file."""
    import os

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    if rules_file == "crlf":
        (home / ".gitconfig").write_text("[core]\n\tautocrlf = true\n")

    def before(root):
        if rules_file == "crlf":
            (root / ".gitignore").write_bytes(b"*.log\r\n")
        else:
            (tmp_path / "dotfiles_gitignore").write_text("*.log\n")
            os.symlink(tmp_path / "dotfiles_gitignore", root / ".gitignore")
        (root / "a.txt").write_text("x\n")

    def during(root):
        (root / "new.py").write_text("print(1)\n")

    service, db, root, row, changed = _tracked_turn(tmp_path, before, during)
    assert changed == {"new.py": "A"}, changed

    (outcome,) = revert_paths(service, db, row, ["new.py"], run_active=lambda: False)

    assert outcome.ok, outcome
    assert not (root / "new.py").exists()


def test_undo_keeps_a_file_whose_folder_is_now_a_link(tmp_path):
    """B had ``link -> real/``; the turn made ``link/`` a folder holding
    ``x.txt``. Restoring ``link`` puts the symlink back, so deleting
    ``link/x.txt`` would unlink the user's ``real/x.txt``."""
    import os

    def before(root):
        (root / "real").mkdir()
        (root / "real" / "x.txt").write_text(_USER_TEXT)
        os.symlink("real", root / "link")

    def during(root):
        os.unlink(root / "link")
        (root / "link").mkdir()
        (root / "link" / "x.txt").write_text("agent\n")

    service, db, root, row, changed = _tracked_turn(tmp_path, before, during)
    assert changed == {"link": "D", "link/x.txt": "A"}, changed

    outcomes = revert_paths(service, db, row, sorted(changed), run_active=lambda: False)

    by_path = {o.path: o for o in outcomes}
    assert (root / "link").is_symlink()
    assert (root / "real" / "x.txt").read_text() == _USER_TEXT
    assert by_path["link/x.txt"].kept_reason, by_path["link/x.txt"]
    assert "link" in by_path["link/x.txt"].error


@pytest.mark.parametrize("damage", ["empty", "truncated", "pointer"])
def test_a_damaged_skip_record_reads_as_missing(tmp_path, damage):
    """A record cut short (a crash mid-write) must not read as "nothing was
    skipped": Undo then keeps every file it cannot prove new."""

    def before(root):
        (root / ".gitignore").write_text(".env\n")
        (root / ".env").write_text(_USER_TEXT)

    def during(root):
        (root / "new.txt").write_text("created\n")

    service, db, root, row, changed = _tracked_turn(tmp_path, before, during)
    assert changed == {"new.txt": "A"}, changed
    records = service.repo_for_root(root).git_dir / "tldw-baseline-skips"
    pointer = records / row["baseline_sha"]
    if damage == "pointer":
        pointer.write_text("0" * 63)
    else:
        record = records / "by-hash" / pointer.read_text()
        raw = record.read_bytes()
        record.write_bytes(b"" if damage == "empty" else raw[:-1])

    (outcome,) = revert_paths(service, db, row, ["new.txt"], run_active=lambda: False)

    assert (root / "new.txt").exists()
    assert not outcome.ok and "no record" in outcome.error, outcome


@pytest.mark.parametrize("failure", ["git-fails", "git-missing"])
def test_a_git_failure_during_undo_keeps_the_file(turn, monkeypatch, failure):
    """Every read the guard makes must fail closed: no answer is no proof."""
    import subprocess

    from tldw_chatbook.Workspaces.change_tracking import ShadowRepo

    service, db, root, row = turn
    real = ShadowRepo._run_process

    def broken(self, cmd, env, **kwargs):
        if not {"show", "ls-tree", "check-ignore", "ls-files"} & set(cmd):
            return real(self, cmd, env, **kwargs)
        if failure == "git-missing":
            raise FileNotFoundError(cmd[0])
        empty = b"" if kwargs.get("binary") else ""
        return subprocess.CompletedProcess(cmd, 128, empty, empty)

    monkeypatch.setattr(ShadowRepo, "_run_process", broken)

    (outcome,) = revert_paths(service, db, row, ["new.txt"], run_active=lambda: False)

    assert (root / "new.txt").exists()
    assert not outcome.ok, outcome


def test_revert_notice_groups_kept_files_by_reason():
    """One sentence per reason, not one per file; a warning, not an error,
    when every file Undo did not keep was reverted."""
    from tldw_chatbook.Workspaces.change_revert import (
        KEPT_LINK,
        KEPT_SKIPPED,
        RevertOutcome,
        revert_notice,
    )

    outcomes = [
        RevertOutcome(path="a.txt", ok=True),
        RevertOutcome(path=".env", ok=False, error="kept", kept_reason=KEPT_SKIPPED),
        RevertOutcome(path=".npmrc", ok=False, error="kept", kept_reason=KEPT_SKIPPED),
        RevertOutcome(path="link/x", ok=False, error="kept", kept_reason=KEPT_LINK),
    ]

    message, severity = revert_notice(outcomes)

    assert severity == "warning"
    assert message.startswith("1 file(s) reverted. Kept .env, .npmrc: "), message
    assert message.count(KEPT_SKIPPED.format(it="them")) == 1, message
    assert f"Kept link/x: {KEPT_LINK.format(it='it')}" in message, message

    failed = [*outcomes, RevertOutcome(path="b.txt", ok=False, error="disk full")]
    message, severity = revert_notice(failed)

    assert severity == "error"
    assert "1 file(s) not reverted: b.txt (disk full)" in message, message


def test_identical_skip_records_are_stored_once(tmp_path):
    """Most snapshots skip the same paths; each distinct record is written
    once and every snapshot points at it by content hash."""

    def before(root):
        (root / ".gitignore").write_text(".env\n")
        (root / ".env").write_text(_USER_TEXT)

    def during(root):
        (root / "new.txt").write_text("created\n")

    service, db, root, row, changed = _tracked_turn(tmp_path, before, during)
    repo = service.repo_for_root(root)
    records = repo.git_dir / "tldw-baseline-skips"

    assert row["baseline_sha"] != row["end_sha"]
    assert len(list((records / "by-hash").iterdir())) == 1
    pointers = {p.name for p in records.iterdir() if p.is_file()}
    assert {row["baseline_sha"], row["end_sha"]} <= pointers
    assert repo.skipped_at(row["end_sha"]) == {".env"}


@pytest.mark.skipif(
    sys.platform == "win32" or getattr(os, "geteuid", lambda: 0)() == 0,
    reason="needs POSIX folder permissions that bind this user",
)
@pytest.mark.parametrize("source", ["walk", "git-warning"])
def test_undo_keeps_files_of_a_folder_unreadable_when_the_turn_started(
    tmp_path, monkeypatch, source
):
    """Git and the size scan skip a folder they cannot open, so its files were
    in no snapshot. Once the turn opened it they read as Added and Undo
    deleted them. Either source alone must record the folder as skipped."""
    from dataclasses import replace

    from tldw_chatbook.Workspaces import change_bounds, change_tracking
    from tldw_chatbook.Workspaces.change_revert import KEPT_SKIPPED

    if source == "walk":
        monkeypatch.setattr(change_tracking, "_unreadable_folders", lambda err: [])
    else:
        scan = change_bounds.scan_root
        monkeypatch.setattr(
            change_bounds,
            "scan_root",
            lambda *a, **k: replace(scan(*a, **k), unreadable=()),
        )
    priv = tmp_path / "root" / "priv"

    def before(root):
        priv.mkdir()
        (priv / "data.txt").write_text(_USER_TEXT)
        priv.chmod(0)

    def during(root):
        priv.chmod(0o755)

    try:
        service, db, root, row, changed = _tracked_turn(tmp_path, before, during)
        assert changed == {"priv/data.txt": "A"}, changed
        (outcome,) = revert_paths(
            service, db, row, ["priv/data.txt"], run_active=lambda: False
        )
    finally:
        if priv.exists():
            priv.chmod(0o755)

    assert (priv / "data.txt").read_text() == _USER_TEXT
    assert outcome.kept_reason == KEPT_SKIPPED, outcome


@pytest.mark.parametrize("layout", ["file", "folder"])
def test_undo_removes_a_decomposed_name_the_turn_created(tmp_path, layout):
    """Git on macOS reports a decomposed (NFD) name composed, so the row never
    matched the folder listing and Undo kept the file "for its spelling"
    forever. A name that differs only in Unicode form and opens the same
    entry is the file the row names."""
    nfd = unicodedata.normalize("NFD", "café")
    rel = f"{nfd}.txt" if layout == "file" else f"{nfd}/new.txt"

    def during(root):
        (root / rel).parent.mkdir(exist_ok=True)
        (root / rel).write_text("created\n")

    service, db, root, row, changed = _tracked_turn(tmp_path, lambda root: None, during)
    (path,) = changed

    (outcome,) = revert_paths(service, db, row, [path], run_active=lambda: False)

    assert outcome.ok, outcome
    assert not (root / rel).exists()


def test_undo_removes_a_new_file_beside_a_name_differing_only_in_case(tmp_path):
    """On a case-sensitive volume a new ``A.txt`` beside the user's ``a.txt``
    is a second file; Undo kept it as a possible twin of ``a.txt``."""
    if _filesystem_folds(tmp_path, "a.txt", "A.txt"):
        pytest.skip("this filesystem folds case: the two names are one file")

    def before(root):
        (root / "a.txt").write_text(_USER_TEXT)

    def during(root):
        (root / "A.txt").write_text("created\n")

    service, db, root, row, changed = _tracked_turn(
        tmp_path, before, during, touched=("A.txt",)
    )
    assert changed == {"A.txt": "A"}, changed

    (outcome,) = revert_paths(service, db, row, ["A.txt"], run_active=lambda: False)

    assert outcome.ok, outcome
    assert sorted(os.listdir(root)) == ["a.txt"]
    assert (root / "a.txt").read_text() == _USER_TEXT


def test_a_case_only_rename_never_costs_the_users_file(tmp_path, monkeypatch):
    """Undo must not trust ``core.ignorecase``: Git sets it by probing the
    shadow repo's volume, not the folder's. Forced false here (and the
    snapshot's spelling map off, as in the test above), a case-only rename
    on a case-insensitive volume reads as a new ``A.txt`` while ``a.txt``
    still opens -- the same file. Undo keeps it there, and reverts the
    rename cleanly where the two names are two files."""
    from tldw_chatbook.Workspaces import change_tracking
    from tldw_chatbook.Workspaces.change_revert import KEPT_SPELLING

    monkeypatch.setattr(change_tracking, "fold_name", str)

    def before(root):
        (root / "a.txt").write_text(_USER_TEXT)

    def during(root):
        (root / "a.txt").rename(root / "A.txt")

    service, db, root, row, changed = _tracked_turn(
        tmp_path,
        before,
        during,
        setup=lambda repo: repo._run("config", "core.ignorecase", "false"),
    )
    assert "A.txt" in changed, changed

    outcomes = revert_paths(service, db, row, sorted(changed), run_active=lambda: False)

    assert (root / "a.txt").read_text() == _USER_TEXT
    if _filesystem_folds(tmp_path, "a.txt", "A.txt"):
        kept = [o.kept_reason for o in outcomes if o.path == "A.txt"]
        assert kept == [KEPT_SPELLING], outcomes
    else:
        assert all(o.ok for o in outcomes), outcomes
        assert sorted(os.listdir(root)) == ["a.txt"]


def test_undo_keeps_a_file_whose_folder_is_now_a_junction(tmp_path, monkeypatch):
    """A Windows junction redirects like a link, but ``is_symlink`` says no;
    the folder check must ask about junctions too."""
    from pathlib import Path

    from tldw_chatbook.Workspaces.change_revert import KEPT_LINK

    def during(root):
        (root / "sub").mkdir()
        (root / "sub" / "new.txt").write_text("created\n")

    service, db, root, row, changed = _tracked_turn(tmp_path, lambda root: None, during)
    assert changed == {"sub/new.txt": "A"}, changed
    real = os.path.isjunction
    monkeypatch.setattr(
        os.path, "isjunction", lambda p: Path(p) == root / "sub" or real(p)
    )

    (outcome,) = revert_paths(
        service, db, row, ["sub/new.txt"], run_active=lambda: False
    )

    assert (root / "sub" / "new.txt").exists()
    assert outcome.kept_reason == KEPT_LINK, outcome


def test_undo_records_the_files_it_kept_on_the_row(tmp_path):
    """Kept files are settled: the row records them, so a reloaded card and
    a second Undo All see the turn as done instead of starting over, and a
    card on another screen learns that a revert happened."""
    from tldw_chatbook.Workspaces.change_revert import settled_paths, settled_revision

    def before(root):
        (root / ".gitignore").write_text(".env\n")
        (root / ".env").write_text(_USER_TEXT)
        (root / "a.txt").write_text("before\n")

    def during(root):
        (root / "a.txt").write_text("after\n")
        (root / ".env").write_text(_USER_TEXT + "AGENT=1\n")

    service, db, root, row, changed = _tracked_turn(
        tmp_path, before, during, touched=(".env",)
    )
    assert changed == {".env": "A", "a.txt": "M"}, changed

    before = settled_revision(row["run_id"])
    revert_paths(service, db, row, sorted(changed), run_active=lambda: False)

    (fresh,) = db.change_snapshots_for_run(row["run_id"])
    assert settled_paths(fresh["reverted"]) == ({"a.txt"}, {".env"})
    assert settled_revision(row["run_id"]) == before + 1
    assert settled_revision("another-run") == 0


def _retry_after(tmp_path, during, rel, upset, mend):
    """Undo ``rel`` while ``upset`` holds, then again after ``mend``.

    Returns:
        The first outcome, the row's settled paths in between, and the
        second outcome.
    """
    from tldw_chatbook.Workspaces.change_revert import settled_paths

    service, db, root, row, changed = _tracked_turn(tmp_path, lambda root: None, during)
    assert changed == {rel: "A"}, changed
    upset(root, service.repo_for_root(root))
    (first,) = revert_paths(service, db, row, [rel], run_active=lambda: False)
    assert (root / rel).exists()
    (fresh,) = db.change_snapshots_for_run(row["run_id"])
    mend(root)
    (second,) = revert_paths(service, db, fresh, [rel], run_active=lambda: False)
    assert not (root / rel).exists(), second
    return first, settled_paths(fresh["reverted"]), second


def test_undo_tries_again_once_an_unreadable_skip_record_reads(tmp_path, monkeypatch):
    """KEPT_NO_RECORD can come from a passing read error, not a fact about
    the turn's start: the row must not settle the file, so the next Undo,
    once the record reads, deletes the file the turn created."""
    from pathlib import Path

    from tldw_chatbook.Workspaces.change_revert import KEPT_NO_RECORD

    def during(root):
        (root / "new.txt").write_text("created\n")

    real = Path.read_text
    pointers = []

    def busy(self, *args, **kwargs):
        if self in pointers:
            raise PermissionError(13, "busy", str(self))
        return real(self, *args, **kwargs)

    def upset(root, repo):
        pointers.extend((repo.git_dir / "tldw-baseline-skips").iterdir())
        monkeypatch.setattr(Path, "read_text", busy)

    first, settled, second = _retry_after(
        tmp_path, during, "new.txt", upset, lambda root: monkeypatch.undo()
    )

    assert first.kept_reason == KEPT_NO_RECORD, first
    assert settled == (set(), set())
    assert second.ok, second


def test_undo_tries_again_once_a_linked_folder_is_put_back(tmp_path):
    """A folder that became a link is disk state the user can put back, so
    Undo keeps the file this time only and the next Undo removes it."""
    from tldw_chatbook.Workspaces.change_revert import KEPT_LINK

    def during(root):
        (root / "sub").mkdir()
        (root / "sub" / "new.txt").write_text("created\n")

    moved = tmp_path / "moved"

    def upset(root, _repo):
        (root / "sub").rename(moved)
        os.symlink(moved, root / "sub")

    def mend(root):
        os.unlink(root / "sub")
        moved.rename(root / "sub")

    first, settled, second = _retry_after(tmp_path, during, "sub/new.txt", upset, mend)

    assert first.kept_reason == KEPT_LINK, first
    assert settled == (set(), set())
    assert second.ok, second
