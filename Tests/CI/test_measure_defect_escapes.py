#!/usr/bin/env python3
"""Unit tests for scripts/measure_defect_escapes.py on synthetic git histories (TASK-45707)."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_module():
    path = REPO_ROOT / "scripts" / "measure_defect_escapes.py"
    spec = importlib.util.spec_from_file_location("measure_defect_escapes", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_MOD = _load_module()


def _git(repo: Path, *args: str, date: str | None = None) -> str:
    # Isolate from inherited GIT_* repository vars (TASK-45912) and global git config.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_AUTHOR_NAME"] = "Test Author"
    env["GIT_AUTHOR_EMAIL"] = "test@example.com"
    env["GIT_COMMITTER_NAME"] = "Test Author"
    env["GIT_COMMITTER_EMAIL"] = "test@example.com"
    if date is not None:
        env["GIT_AUTHOR_DATE"] = date
        env["GIT_COMMITTER_DATE"] = date
    proc = subprocess.run(
        ["git", "-c", "commit.gpgsign=false", *args],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(repo: Path) -> None:
    _git(repo, "init", "-b", "dev")
    _git(repo, "config", "user.name", "Test Author")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "commit", "--allow-empty", "-m", "chore: init repo", date="2026-01-01T00:00:00Z")


def _write_and_commit(
    repo: Path,
    files: dict[str, str],
    message: str,
    date: str,
) -> str:
    for rel, content in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(repo, "add", *files.keys())
    _git(repo, "commit", "-m", message, date=date)
    return _git(repo, "rev-parse", "HEAD")


def _merge_branch(
    repo: Path,
    branch: str,
    files: dict[str, str],
    commit_msg: str,
    merge_msg: str,
    date: str,
) -> str:
    _git(repo, "checkout", "-b", branch)
    _write_and_commit(repo, files, commit_msg, date=date)
    _git(repo, "checkout", "dev")
    _git(repo, "merge", "--no-ff", branch, "-m", merge_msg, date=date)
    return _git(repo, "rev-parse", "HEAD")


class TestMeasureDefectEscapes(unittest.TestCase):
    def test_subsystem_mapping_and_non_product_filtering(self) -> None:
        m = _MOD

        self.assertEqual(m.subsystem_for_path("tldw_chatbook/Chat/controller.py"), "Chat")
        self.assertEqual(m.subsystem_for_path("tldw_chatbook/DB/base_db.py"), "DB")
        self.assertEqual(m.subsystem_for_path("tldw_chatbook/config.py"), "<root>")
        self.assertIsNone(m.subsystem_for_path("Tests/Chat/test_x.py"))
        self.assertIsNone(m.subsystem_for_path("Docs/Architecture/console.md"))
        self.assertIsNone(m.subsystem_for_path("backlog/tasks/task-1.md"))

    def test_revert_and_per_subsystem_short_window_fixup_attribution(self) -> None:
        m = _MOD

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _init_repo(repo)
            # Day 1: initial feature PR touching Chat and DB.
            _merge_branch(
                repo,
                "feat/initial",
                {
                    "tldw_chatbook/Chat/engine.py": "v = 1\n",
                    "tldw_chatbook/DB/store.py": "s = 1\n",
                    "Docs/readme.md": "doc\n",
                },
                commit_msg="feat(chat): initial engine",
                merge_msg="Merge pull request #1 from org/feat/initial\n\nfeat(chat): initial engine",
                date="2026-11-01T10:00:00Z",
            )
            # Day 3 (+2d, inside 7d window): fix PR touching Chat/engine.py AND brand-new DB/other.py.
            # Chat must get short_window_fixup=1, while DB must NOT (DB/other.py was not recently touched).
            _merge_branch(
                repo,
                "codex/chat-stream-retry",
                {
                    "tldw_chatbook/Chat/engine.py": "v = 2\n",
                    "tldw_chatbook/DB/other.py": "o = 1\n",
                },
                commit_msg="fix(chat): retry stream",
                merge_msg="Merge pull request #2 from org/codex/chat-stream-retry\n\nfix(chat): retry stream",
                date="2026-11-03T10:00:00Z",
            )
            # Day 4: revert PR touching UI/screen.py (even with no prior touch, reverts count as escapes).
            _merge_branch(
                repo,
                "revert-3-ui-screen",
                {"tldw_chatbook/UI/screen.py": "u = 0\n"},
                commit_msg='Revert "feat(ui): new screen"\n\nThis reverts commit deadbeef.',
                merge_msg='Merge pull request #3 from org/revert-3-ui-screen\n\nRevert "feat(ui): new screen"',
                date="2026-11-04T10:00:00Z",
            )
            # Day 20 (+17d after last Chat touch, outside 7d window): old bug fix in Chat.
            # Counts as fix, NOT short_window_fixup and NOT escape.
            _merge_branch(
                repo,
                "fix/old-chat-bug",
                {"tldw_chatbook/Chat/engine.py": "v = 3\n"},
                commit_msg="fix(chat): old edge case",
                merge_msg="Merge pull request #4 from org/fix/old-chat-bug\n\nfix(chat): old edge case",
                date="2026-11-20T10:00:00Z",
            )
            # Day 21: docs-only commit should not count toward product subsystem denominators.
            _write_and_commit(
                repo,
                {"Docs/notes.md": "more docs\n"},
                "docs: update notes",
                date="2026-11-21T10:00:00Z",
            )

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = m.main(
                    [
                        "--repo-root",
                        str(repo),
                        "--ref",
                        "dev",
                        "--followup-days",
                        "7",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["schema_version"], 1)
            self.assertEqual(payload["window"]["followup_days"], 7)
            self.assertEqual(payload["totals"]["commits_scanned"], 6)
            self.assertEqual(payload["totals"]["product_commits"], 4)
            self.assertEqual(payload["totals"]["reverts"], 1)
            self.assertEqual(payload["totals"]["fixes"], 2)
            self.assertEqual(payload["totals"]["short_window_fixups"], 1)
            self.assertEqual(payload["totals"]["escapes"], 2)

            by_sub = {row["subsystem"]: row for row in payload["subsystems"]}
            self.assertEqual(set(by_sub), {"Chat", "DB", "UI"})
            self.assertEqual(by_sub["UI"]["landed"], 1)
            self.assertEqual(by_sub["UI"]["reverts"], 1)
            self.assertEqual(by_sub["UI"]["escapes"], 1)
            self.assertAlmostEqual(by_sub["UI"]["escape_rate"], 1.0)

            self.assertEqual(by_sub["Chat"]["landed"], 3)
            self.assertEqual(by_sub["Chat"]["fixes"], 2)
            self.assertEqual(by_sub["Chat"]["short_window_fixups"], 1)
            self.assertEqual(by_sub["Chat"]["escapes"], 1)
            self.assertAlmostEqual(by_sub["Chat"]["escape_rate"], 1 / 3, places=4)

            self.assertEqual(by_sub["DB"]["landed"], 2)
            self.assertEqual(by_sub["DB"]["short_window_fixups"], 0)
            self.assertEqual(by_sub["DB"]["escapes"], 0)

            # Ranking order: UI (1.0) > Chat (0.3333) > DB (0.0).
            self.assertEqual(
                [row["subsystem"] for row in payload["subsystems"]],
                ["UI", "Chat", "DB"],
            )

    def test_since_lookback_catches_fixup_near_window_start(self) -> None:
        m = _MOD

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _init_repo(repo)
            # Commit 2 days BEFORE --since touches Utils/a.py.
            _write_and_commit(
                repo,
                {"tldw_chatbook/Utils/a.py": "x = 1\n"},
                "feat(utils): add helper",
                date="2026-10-30T10:00:00Z",
            )
            # Commit 1 day AFTER --since fixes Utils/a.py (3 days apart -> within 7d window).
            _write_and_commit(
                repo,
                {"tldw_chatbook/Utils/a.py": "x = 2\n"},
                "fix(utils): handle empty input",
                date="2026-11-02T10:00:00Z",
            )

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = m.main(
                    [
                        "--repo-root",
                        str(repo),
                        "--ref",
                        "dev",
                        "--since",
                        "2026-11-01",
                        "--followup-days",
                        "7",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["totals"]["product_commits"], 1)
            self.assertEqual(payload["totals"]["short_window_fixups"], 1)
            self.assertEqual(payload["subsystems"][0]["subsystem"], "Utils")
            self.assertEqual(payload["subsystems"][0]["escapes"], 1)
            self.assertAlmostEqual(payload["subsystems"][0]["escape_rate"], 1.0)

    def test_empty_window_and_table_output(self) -> None:
        m = _MOD

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _init_repo(repo)
            _write_and_commit(
                repo,
                {"tldw_chatbook/Agents/loop.py": "a = 1\n"},
                "feat(agents): add loop",
                date="2026-01-01T00:00:00Z",
            )

            buf_json = io.StringIO()
            with redirect_stdout(buf_json):
                rc = m.main(
                    [
                        "--repo-root",
                        str(repo),
                        "--ref",
                        "dev",
                        "--since",
                        "2026-12-01",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf_json.getvalue())
            self.assertEqual(payload["totals"]["product_commits"], 0)
            self.assertEqual(payload["totals"]["escape_rate"], 0.0)
            self.assertEqual(payload["subsystems"], [])

            buf_table = io.StringIO()
            with redirect_stdout(buf_table):
                rc_t = m.main(
                    [
                        "--repo-root",
                        str(repo),
                        "--ref",
                        "dev",
                        "--format",
                        "table",
                    ]
                )
            self.assertEqual(rc_t, 0)
            out = buf_table.getvalue()
            self.assertIn("Agents", out)
            self.assertIn("Subsystem", out)

    def test_invalid_arguments_rejected(self) -> None:
        m = _MOD

        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            m.main(["--followup-days", "0"])
        self.assertEqual(ctx.exception.code, 2)

        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx2:
            m.main(["--limit", "0"])
        self.assertEqual(ctx2.exception.code, 2)

    def test_prose_revert_not_misclassified_and_dotfile_path_safe(self) -> None:
        m = _MOD
        self.assertEqual(
            m.classify_message('fix(notes): allow user to revert "archived" draft', ""),
            (False, True),
        )
        self.assertEqual(
            m.classify_message('feat(theme): add button to revert "Try" preview', ""),
            (False, False),
        )
        self.assertEqual(
            m.classify_message('Revert "feat(ui): new screen"', ""),
            (True, False),
        )
        self.assertEqual(
            m.classify_message("revert(ui): undo broken banner", ""),
            (True, False),
        )
        self.assertIsNone(m.subsystem_for_path(".tldw_chatbook/Chat/a.py"))
        self.assertEqual(m.subsystem_for_path("./tldw_chatbook/Chat/a.py"), "Chat")

    def test_range_until_since_limit_non_ascii_short_revert_and_errors(self) -> None:
        m = _MOD

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _init_repo(repo)
            base_sha = _write_and_commit(
                repo,
                {"tldw_chatbook/Notes/sync.py": "v = 1\n"},
                "feat(notes): initial sync — baseline",
                date="2026-10-30T10:00:00Z",
            )
            # Inside Nov 1..Nov 3 window: short-window revert (must NOT double-count escapes).
            _write_and_commit(
                repo,
                {"tldw_chatbook/Notes/sync.py": "v = 0\n"},
                'Revert "feat(notes): initial sync — baseline"\n\nThis reverts commit abc1234.',
                date="2026-11-01T12:00:00Z",
            )
            # Inside Nov 1..Nov 3 window: short-window fixup on same file.
            end_sha = _write_and_commit(
                repo,
                {"tldw_chatbook/Notes/sync.py": "v = 2\n"},
                "fix(notes): handle em-dash — UTF-8 message",
                date="2026-11-02T22:00:00Z",
            )
            # Outside --until 2026-11-02 (Nov 3 UTC).
            _write_and_commit(
                repo,
                {"tldw_chatbook/Notes/sync.py": "v = 3\n"},
                "feat(notes): later feature",
                date="2026-11-03T01:00:00Z",
            )

            # 1) --range A..B sets window.ref to None and deduplicates short-window revert.
            buf_range = io.StringIO()
            with redirect_stdout(buf_range):
                rc = m.main(
                    [
                        "--repo-root",
                        str(repo),
                        "--range",
                        f"{base_sha}..{end_sha}",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc, 0)
            p_range = json.loads(buf_range.getvalue())
            self.assertIsNone(p_range["window"]["ref"])
            self.assertEqual(p_range["window"]["range"], f"{base_sha}..{end_sha}")
            self.assertEqual(p_range["totals"]["product_commits"], 2)
            self.assertEqual(p_range["totals"]["reverts"], 1)
            self.assertEqual(p_range["totals"]["escapes"], 2)

            # 2) --since + --limit retains pre-window lookback & --until is UTC end-of-day.
            buf_sl = io.StringIO()
            with redirect_stdout(buf_sl):
                rc = m.main(
                    [
                        "--repo-root",
                        str(repo),
                        "--ref",
                        "dev",
                        "--since",
                        "2026-11-01",
                        "--until",
                        "2026-11-02",
                        "--limit",
                        "1",
                        "--followup-days",
                        "7",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc, 0)
            p_sl = json.loads(buf_sl.getvalue())
            # Newest 1 in-window commit (2026-11-02 fix) still sees earlier touches -> fixup=1!
            self.assertEqual(p_sl["totals"]["product_commits"], 1)
            self.assertEqual(p_sl["totals"]["short_window_fixups"], 1)
            self.assertEqual(p_sl["totals"]["escapes"], 1)

            # 3) Short-window revert alone yields escapes == 1 (union, never 2).
            buf_rev = io.StringIO()
            with redirect_stdout(buf_rev):
                rc = m.main(
                    [
                        "--repo-root",
                        str(repo),
                        "--ref",
                        "dev",
                        "--since",
                        "2026-11-01",
                        "--until",
                        "2026-11-01",
                        "--followup-days",
                        "7",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc, 0)
            p_rev = json.loads(buf_rev.getvalue())
            self.assertEqual(p_rev["totals"]["reverts"], 1)
            self.assertEqual(p_rev["totals"]["short_window_fixups"], 1)
            self.assertEqual(p_rev["totals"]["escapes"], 1)

            # 4) Bad ref and missing --repo-root exit cleanly with code 1.
            err_bad_ref = io.StringIO()
            with redirect_stderr(err_bad_ref):
                rc_bad = m.main(["--repo-root", str(repo), "--ref", "no-such-ref"])
            self.assertEqual(rc_bad, 1)
            self.assertIn("ERROR:", err_bad_ref.getvalue())

            err_missing = io.StringIO()
            with redirect_stderr(err_missing):
                rc_missing = m.main(["--repo-root", str(repo / "does-not-exist")])
            self.assertEqual(rc_missing, 1)
            self.assertIn("ERROR:", err_missing.getvalue())

            err_dash = io.StringIO()
            with redirect_stderr(err_dash):
                rc_dash = m.main(["--repo-root", str(repo), "--ref=--all"])
            self.assertEqual(rc_dash, 1)
            self.assertIn("ERROR:", err_dash.getvalue())


if __name__ == "__main__":
    unittest.main()
