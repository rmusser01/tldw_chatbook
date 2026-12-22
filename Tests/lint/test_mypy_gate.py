#!/usr/bin/env python3
"""Stdlib unit tests for Tests/lint/mypy_gate.py (TASK-45706, ADR-429)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _has_mypy() -> bool:
    try:
        from Tests.lint import mypy_gate
    except ImportError:
        return False
    return mypy_gate.find_mypy(REPO_ROOT) is not None


class TestMypyGate(unittest.TestCase):
    def test_load_target_files_reads_pyproject(self) -> None:
        from Tests.lint import mypy_gate

        targets = mypy_gate.load_target_files(REPO_ROOT / "pyproject.toml")
        for required in (
            "tldw_chatbook/app_services.py",
            "tldw_chatbook/Utils",
            "tldw_chatbook/DB",
            "tldw_chatbook/Agents",
        ):
            self.assertIn(required, targets)

    def test_normalize_mypy_version_strips_compiled_suffix(self) -> None:
        from Tests.lint import mypy_gate

        self.assertEqual(
            mypy_gate.normalize_mypy_version("mypy 2.3.0 (compiled: yes)"),
            "mypy 2.3.0",
        )
        self.assertEqual(
            mypy_gate.normalize_mypy_version("mypy 2.3.0 (compiled: no)\n"),
            "mypy 2.3.0",
        )
        with self.assertRaises(ValueError):
            mypy_gate.normalize_mypy_version("not-a-version")

    def test_per_file_ratchet_fails_when_other_file_adds_same_code(self) -> None:
        from Tests.lint import mypy_gate

        baseline = {("tldw_chatbook/a.py", "attr-defined"): 1}
        current = {("tldw_chatbook/b.py", "attr-defined"): 1}
        hard_errors, exceeded, improved = mypy_gate.evaluate_ratchet(
            current, baseline, {("tldw_chatbook/b.py", "attr-defined"): [42]}
        )
        self.assertEqual(hard_errors, [])
        self.assertEqual(len(exceeded), 1)
        self.assertIn("tldw_chatbook/b.py", exceeded[0])
        self.assertIn("attr-defined", exceeded[0])
        self.assertIn("42", exceeded[0])
        self.assertEqual(len(improved), 1)
        self.assertIn("tldw_chatbook/a.py", improved[0])

    def test_hard_zero_codes_fail_and_cannot_be_baselined(self) -> None:
        from Tests.lint import mypy_gate

        hard_errors, exceeded, _ = mypy_gate.evaluate_ratchet(
            {("tldw_chatbook/a.py", "syntax"): 1, ("tldw_chatbook/b.py", "uncoded"): 1},
            {},
            {("tldw_chatbook/a.py", "syntax"): [7], ("tldw_chatbook/b.py", "uncoded"): [9]},
        )
        self.assertEqual(len(hard_errors), 2)
        self.assertEqual(exceeded, [])

        with tempfile.TemporaryDirectory() as tmp:
            for code in ("syntax", "uncoded"):
                bad = Path(tmp) / f"bad_{code}.tsv"
                bad.write_text(
                    f"# generated with: mypy 2.3.0\ntldw_chatbook/a.py\t{code}\t1\n",
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError):
                    mypy_gate.load_baseline(bad)

    def test_load_baseline_rejects_malformed_and_duplicate_rows(self) -> None:
        from Tests.lint import mypy_gate

        with tempfile.TemporaryDirectory() as tmp:
            bad_cols = Path(tmp) / "bad_cols.tsv"
            bad_cols.write_text("tldw_chatbook/a.py\tattr-defined\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                mypy_gate.load_baseline(bad_cols)

            dup = Path(tmp) / "dup.tsv"
            dup.write_text(
                "tldw_chatbook/a.py\tattr-defined\t1\n"
                "tldw_chatbook/a.py\tattr-defined\t2\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                mypy_gate.load_baseline(dup)

            abs_path = Path(tmp) / "abs_path.tsv"
            abs_path.write_text("/tldw_chatbook/a.py\tattr-defined\t1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                mypy_gate.load_baseline(abs_path)

            for bad_code in ("", "   ", " attr-defined "):
                empty_code = Path(tmp) / "bad_code.tsv"
                empty_code.write_text(
                    f"tldw_chatbook/a.py\t{bad_code}\t1\n", encoding="utf-8"
                )
                with self.assertRaises(ValueError):
                    mypy_gate.load_baseline(empty_code)

    def test_normalize_rel_path_handles_windows_separators(self) -> None:
        from Tests.lint import mypy_gate

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            self.assertEqual(
                mypy_gate.normalize_rel_path(r"tldw_chatbook\Utils\a.py", root),
                "tldw_chatbook/Utils/a.py",
            )

    def test_parse_ndjson_handles_notes_uncoded_and_malformed_lines(self) -> None:
        from Tests.lint import mypy_gate

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            stdout = "\n".join(
                [
                    '{"file": "pkg/a.py", "line": 3, "severity": "note", "code": "note"}',
                    '{"file": "pkg/a.py", "line": 10, "severity": "error", "code": null}',
                    '{"file": "pkg/a.py", "line": 5, "severity": "error", "code": "assignment"}',
                ]
            )
            counts, locations = mypy_gate._parse_ndjson(stdout, root)
            self.assertEqual(
                counts,
                {("pkg/a.py", "uncoded"): 1, ("pkg/a.py", "assignment"): 1},
            )
            self.assertEqual(
                locations,
                {("pkg/a.py", "uncoded"): [10], ("pkg/a.py", "assignment"): [5]},
            )
            with self.assertRaises(ValueError):
                mypy_gate._parse_ndjson('["not-an-object"]\n', root)

    def test_run_mypy_fails_closed_on_empty_rc1_and_non_hard_zero_rc2(self) -> None:
        from Tests.lint import mypy_gate

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pyproject = root / "pyproject.toml"
            pyproject.write_text("[tool.mypy]\nfiles = ['pkg']\n", encoding="utf-8")

            for rc, stdout in (
                (1, ""),
                (2, '{"file": "pkg/a.py", "line": 1, "severity": "error", "code": "misc"}\n'),
            ):
                fake = mock.Mock(returncode=rc, stdout=stdout, stderr="boom")
                with (
                    mock.patch.object(mypy_gate.subprocess, "run", return_value=fake),
                    self.assertRaises(SystemExit) as ctx,
                ):
                    mypy_gate.run_mypy(
                        mypy_bin="/usr/bin/mypy",
                        repo_root=root,
                        targets=["pkg"],
                        config_path=pyproject,
                        no_incremental=True,
                    )
                self.assertEqual(ctx.exception.code, 1)

    def test_shrink_passes_and_reports_improvement(self) -> None:
        from Tests.lint import mypy_gate

        baseline = {("tldw_chatbook/a.py", "union-attr"): 4}
        current = {("tldw_chatbook/a.py", "union-attr"): 1}
        hard_errors, exceeded, improved = mypy_gate.evaluate_ratchet(current, baseline)
        self.assertEqual(hard_errors, [])
        self.assertEqual(exceeded, [])
        self.assertEqual(len(improved), 1)
        self.assertIn("-3", improved[0])

    def test_main_handles_missing_config_and_version_mismatch(self) -> None:
        from Tests.lint import mypy_gate

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            rc_missing = mypy_gate.main(
                [
                    "--repo-root",
                    str(root),
                    "--config",
                    str(root / "missing.toml"),
                    "--baseline",
                    str(root / "mypy_baseline.tsv"),
                ]
            )
            self.assertEqual(rc_missing, 1)

            pyproject = root / "pyproject.toml"
            pyproject.write_text(
                '[tool.mypy]\npython_version = "3.12"\nfiles = ["pkg"]\n',
                encoding="utf-8",
            )
            baseline = root / "mypy_baseline.tsv"
            baseline.write_text("# generated with: mypy 2.3.0\n", encoding="utf-8")
            with (
                mock.patch.object(mypy_gate, "resolve_mypy", return_value="/usr/bin/mypy"),
                mock.patch.object(mypy_gate, "get_mypy_version", return_value="mypy 9.9.9"),
                mock.patch.object(mypy_gate, "run_mypy", return_value=({}, {})),
            ):
                rc_ver = mypy_gate.main(
                    [
                        "--update-baseline",
                        "--repo-root",
                        str(root),
                        "--config",
                        str(pyproject),
                        "--baseline",
                        str(baseline),
                    ]
                )
                self.assertEqual(rc_ver, 1)

                rc_allow = mypy_gate.main(
                    [
                        "--update-baseline",
                        "--allow-version-change",
                        "--repo-root",
                        str(root),
                        "--config",
                        str(pyproject),
                        "--baseline",
                        str(baseline),
                    ]
                )
                self.assertEqual(rc_allow, 0)

    @unittest.skipUnless(_has_mypy(), "mypy binary not installed in this environment")
    def test_end_to_end_real_mypy_per_file_ratchet(self) -> None:
        from Tests.lint import mypy_gate

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pkg = root / "pkg"
            pkg.mkdir()
            (pkg / "a.py").write_text(
                "def greet(x: int) -> str:\n    return str(x)\n"
                'bad_a: int = greet(1)\n',
                encoding="utf-8",
            )
            (pkg / "b.py").write_text(
                "from a import greet\nval: str = greet(2)\n",
                encoding="utf-8",
            )
            pyproject = root / "pyproject.toml"
            pyproject.write_text(
                '[tool.mypy]\n'
                'python_version = "3.12"\n'
                'platform = "linux"\n'
                'no_site_packages = true\n'
                'ignore_missing_imports = true\n'
                'follow_imports = "skip"\n'
                'files = ["pkg"]\n',
                encoding="utf-8",
            )
            baseline = root / "mypy_baseline.tsv"
            common = [
                "--repo-root",
                str(root),
                "--config",
                str(pyproject),
                "--baseline",
                str(baseline),
                "--no-incremental",
            ]
            # Seed baseline cleanly.
            self.assertEqual(mypy_gate.main(["--update-baseline", *common]), 0)
            self.assertEqual(mypy_gate.main(common), 0)

            # Moving the assignment error from a.py to b.py must FAIL even though repo total stays 1.
            (pkg / "a.py").write_text(
                "def greet(x: int) -> str:\n    return str(x)\n",
                encoding="utf-8",
            )
            (pkg / "b.py").write_text(
                "from a import greet\nval: int = greet(2)\n",
                encoding="utf-8",
            )
            self.assertEqual(mypy_gate.main(common), 1)

            # Fixing b.py (shrinking to 0) must PASS.
            (pkg / "b.py").write_text(
                "from a import greet\nval: str = greet(2)\n",
                encoding="utf-8",
            )
            self.assertEqual(mypy_gate.main(common), 0)

            # Syntax error must FAIL both check and --update-baseline.
            (pkg / "b.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
            self.assertEqual(mypy_gate.main(common), 1)
            self.assertEqual(mypy_gate.main(["--update-baseline", *common]), 1)


if __name__ == "__main__":
    unittest.main()
