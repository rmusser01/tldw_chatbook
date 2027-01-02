#!/usr/bin/env python3
"""Stdlib unit tests for Tests/lint gates and layer-direction CLI (TASK-45705)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Tests.lint import ruff_gate


def _has_ruff() -> bool:
    try:
        ruff_gate.resolve_ruff(REPO_ROOT)
    except SystemExit:
        return False
    return True


class TestRuffGate(unittest.TestCase):
    def test_load_select_rules_reads_pyproject(self) -> None:
        rules = ruff_gate.load_select_rules(REPO_ROOT / "pyproject.toml")
        for required in ("F", "B", "ASYNC", "PLE", "BLE001", "RUF100"):
            self.assertIn(required, rules)

    def test_per_file_ratchet_fails_when_other_file_adds_same_rule(self) -> None:
        baseline = {("tldw_chatbook/a.py", "B904"): 1}
        current = {("tldw_chatbook/b.py", "B904"): 1}
        f_errors, exceeded, improved = ruff_gate.evaluate_ratchet(
            current, baseline, {("tldw_chatbook/b.py", "B904"): [12]}
        )
        self.assertEqual(f_errors, [])
        self.assertEqual(len(exceeded), 1)
        self.assertIn("tldw_chatbook/b.py", exceeded[0])
        self.assertIn("B904", exceeded[0])
        self.assertIn("12", exceeded[0])
        self.assertEqual(len(improved), 1)
        self.assertIn("tldw_chatbook/a.py", improved[0])

    def test_zero_f_rule_fails_even_if_present_in_counts(self) -> None:
        f_errors, exceeded, _ = ruff_gate.evaluate_ratchet(
            {("tldw_chatbook/a.py", "F401"): 1},
            {},
            {("tldw_chatbook/a.py", "F401"): [3]},
        )
        self.assertEqual(len(f_errors), 1)
        self.assertIn("F401", f_errors[0])
        self.assertEqual(exceeded, [])

    def test_load_baseline_rejects_f_rule_and_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_f = Path(tmp) / "bad_f.tsv"
            bad_f.write_text(
                "# generated with: ruff 0.16.6\ntldw_chatbook/a.py\tF401\t1\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                ruff_gate.load_baseline(bad_f)

            dup = Path(tmp) / "dup.tsv"
            dup.write_text(
                "# generated with: ruff 0.16.6\n"
                "tldw_chatbook/a.py\tB904\t1\n"
                "tldw_chatbook/a.py\tB904\t2\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                ruff_gate.load_baseline(dup)

    def test_shrink_passes_and_reports_improvement(self) -> None:
        baseline = {("tldw_chatbook/a.py", "BLE001"): 3}
        current = {("tldw_chatbook/a.py", "BLE001"): 1}
        f_errors, exceeded, improved = ruff_gate.evaluate_ratchet(current, baseline)
        self.assertEqual(f_errors, [])
        self.assertEqual(exceeded, [])
        self.assertEqual(len(improved), 1)
        self.assertIn("-2", improved[0])

    def test_normalize_rel_path_handles_windows_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            sub = root / "tldw_chatbook" / "sub"
            sub.mkdir(parents=True)
            target = sub / "mod.py"
            target.write_text("x = 1\n", encoding="utf-8")
            self.assertEqual(
                ruff_gate.normalize_rel_path(str(target), root),
                "tldw_chatbook/sub/mod.py",
            )

    def test_update_baseline_refuses_version_mismatch_without_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            baseline = root / "ruff_baseline.tsv"
            baseline.write_text(
                "# generated with: ruff 0.16.6\n", encoding="utf-8"
            )
            pyproject = root / "pyproject.toml"
            pyproject.write_text(
                '[tool.ruff]\ntarget-version = "py312"\n'
                '[tool.ruff.lint]\nselect = ["F", "BLE001"]\n',
                encoding="utf-8",
            )
            target = root / "pkg"
            target.mkdir()
            with (
                mock.patch.object(ruff_gate, "resolve_ruff", return_value="ruff"),
                mock.patch.object(ruff_gate, "get_ruff_version", return_value="ruff 0.99.0"),
                mock.patch.object(ruff_gate, "run_ruff", return_value=({}, {})),
            ):
                rc = ruff_gate.main(
                    [
                        "--update-baseline",
                        "--repo-root",
                        str(root),
                        "--target",
                        "pkg",
                        "--baseline",
                        str(baseline),
                        "--config",
                        str(pyproject),
                    ]
                )
            self.assertEqual(rc, 1)

    @unittest.skipUnless(_has_ruff(), "ruff binary not installed in this environment")
    def test_end_to_end_real_ruff_per_file_ratchet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pkg = root / "pkg"
            pkg.mkdir()
            (pkg / "a.py").write_text(
                "def f():\n    try:\n        return 1\n    except Exception:\n        return 0\n",
                encoding="utf-8",
            )
            (pkg / "b.py").write_text("def g():\n    return 2\n", encoding="utf-8")
            pyproject = root / "pyproject.toml"
            pyproject.write_text(
                '[tool.ruff]\ntarget-version = "py312"\n'
                '[tool.ruff.lint]\nselect = ["F", "BLE001", "RUF100"]\n',
                encoding="utf-8",
            )
            baseline = root / "ruff_baseline.tsv"
            common = [
                "--repo-root",
                str(root),
                "--target",
                "pkg",
                "--baseline",
                str(baseline),
                "--config",
                str(pyproject),
                "--no-cache",
            ]
            # Seed baseline cleanly.
            self.assertEqual(ruff_gate.main(["--update-baseline", *common]), 0)
            self.assertEqual(ruff_gate.main(common), 0)

            # Moving the same BLE001 from a.py to b.py must FAIL even though repo total stays 1.
            (pkg / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")
            (pkg / "b.py").write_text(
                "def g():\n    try:\n        return 2\n    except Exception:\n        return 0\n",
                encoding="utf-8",
            )
            self.assertEqual(ruff_gate.main(common), 1)

            # Removing BLE001 in b.py (shrinking total to 0) must PASS.
            (pkg / "b.py").write_text("def g():\n    return 2\n", encoding="utf-8")
            self.assertEqual(ruff_gate.main(common), 0)

            # Adding an F401 must fail both check and --update-baseline.
            (pkg / "b.py").write_text("import os\n", encoding="utf-8")
            self.assertEqual(ruff_gate.main(common), 1)
            self.assertEqual(ruff_gate.main(["--update-baseline", *common]), 1)


class TestSuppressionGate(unittest.TestCase):
    def test_scan_tree_counts_buckets_and_ignores_strings(self) -> None:
        from Tests.lint import suppression_gate

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pkg = root / "pkg"
            pkg.mkdir()
            (pkg / "sample.py").write_text(
                "# ruff: noqa: N999\n"
                'DOC = "# noqa: BLE001 # type: ignore # pragma: no cover # ruff: noqa"\n'
                "x = 1  # type: ignore[arg-type] # noqa: F401\n"
                "y = 2  # pyright: ignore[reportGeneralTypeIssues]\n"
                "z = 3  # ty: ignore[invalid-assignment]\n"
                "if False:  # pragma: no cover\n"
                "    pass\n",
                encoding="utf-8",
            )
            counts, locations, bare = suppression_gate.scan_tree(pkg, root)
            self.assertEqual(bare, [])
            self.assertEqual(counts[("pkg/sample.py", "file_noqa")], 1)
            self.assertEqual(counts[("pkg/sample.py", "noqa")], 1)
            self.assertEqual(counts[("pkg/sample.py", "type_ignore")], 3)
            self.assertEqual(counts[("pkg/sample.py", "pragma_no_cover")], 1)
            self.assertEqual(locations[("pkg/sample.py", "noqa")], [3])

    def test_bare_line_noqa_is_rejected_unconditionally(self) -> None:
        from Tests.lint import suppression_gate

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pkg = root / "pkg"
            pkg.mkdir()
            (pkg / "bad.py").write_text("x = 1  # noqa\n", encoding="utf-8")
            baseline = root / "suppression_baseline.tsv"
            baseline.write_text("pkg/bad.py\tnoqa\t5\n", encoding="utf-8")
            rc = suppression_gate.main(
                [
                    "--repo-root",
                    str(root),
                    "--target",
                    "pkg",
                    "--baseline",
                    str(baseline),
                ]
            )
            self.assertEqual(rc, 1)
            rc_update = suppression_gate.main(
                [
                    "--update-baseline",
                    "--repo-root",
                    str(root),
                    "--target",
                    "pkg",
                    "--baseline",
                    str(baseline),
                ]
            )
            self.assertEqual(rc_update, 1)

    def test_swapping_line_noqa_for_file_noqa_fails(self) -> None:
        from Tests.lint import suppression_gate

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pkg = root / "pkg"
            pkg.mkdir()
            (pkg / "mod.py").write_text("# ruff: noqa\nx = 1\n", encoding="utf-8")
            baseline = root / "suppression_baseline.tsv"
            baseline.write_text("pkg/mod.py\tnoqa\t1\n", encoding="utf-8")
            rc = suppression_gate.main(
                [
                    "--repo-root",
                    str(root),
                    "--target",
                    "pkg",
                    "--baseline",
                    str(baseline),
                ]
            )
            self.assertEqual(rc, 1)

    def test_shrink_passes_and_growth_fails(self) -> None:
        from Tests.lint import suppression_gate

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pkg = root / "pkg"
            pkg.mkdir()
            (pkg / "mod.py").write_text(
                "x = 1  # noqa: BLE001\ny = 2  # noqa: BLE001\n", encoding="utf-8"
            )
            baseline = root / "suppression_baseline.tsv"
            common = [
                "--repo-root",
                str(root),
                "--target",
                "pkg",
                "--baseline",
                str(baseline),
            ]
            self.assertEqual(suppression_gate.main(["--update-baseline", *common]), 0)
            self.assertEqual(suppression_gate.main(common), 0)

            # Shrink passes.
            (pkg / "mod.py").write_text("x = 1  # noqa: BLE001\n", encoding="utf-8")
            self.assertEqual(suppression_gate.main(common), 0)

            # Growth fails.
            (pkg / "mod.py").write_text(
                "x = 1  # noqa: BLE001\ny = 2  # noqa: BLE001\nz = 3  # noqa: BLE001\n",
                encoding="utf-8",
            )
            self.assertEqual(suppression_gate.main(common), 1)

    def test_ruff_disable_range_suppression_is_counted_and_blocked(self) -> None:
        from Tests.lint import suppression_gate

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pkg = root / "pkg"
            pkg.mkdir()
            (pkg / "mod.py").write_text(
                "# ruff: disable[F401]\nimport os\n# ruff: enable[F401]\n",
                encoding="utf-8",
            )
            counts, _locs, bare = suppression_gate.scan_tree(pkg, root)
            self.assertEqual(bare, [])
            self.assertEqual(counts, {("pkg/mod.py", "file_noqa"): 1})
            baseline = root / "suppression_baseline.tsv"
            baseline.write_text("", encoding="utf-8")
            rc = suppression_gate.main(
                [
                    "--repo-root",
                    str(root),
                    "--target",
                    "pkg",
                    "--baseline",
                    str(baseline),
                ]
            )
            self.assertEqual(rc, 1)

    def test_ruff_gate_rejects_invalid_syntax_in_baseline_and_ratchet(self) -> None:
        from Tests.lint import ruff_gate

        with tempfile.TemporaryDirectory() as tmp:
            baseline = Path(tmp) / "ruff_baseline.tsv"
            baseline.write_text("pkg/mod.py\tinvalid-syntax\t1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                ruff_gate.load_baseline(baseline)
        f_errors, exceeded, _improved = ruff_gate.evaluate_ratchet(
            {("pkg/mod.py", "invalid-syntax"): 1}, {}
        )
        self.assertEqual(len(f_errors), 1)
        self.assertEqual(exceeded, [])

    def test_reasoned_ble001_is_sanctioned_while_unexplained_or_mixed_fails(self) -> None:
        from Tests.lint import suppression_gate

        for allowed in (
            "# noqa: BLE001 - best-effort cleanup on shutdown",
            "# noqa: BLE001 -- UI boundary maps failure to toast",
            "# noqa: BLE001, S110 - optional probe fallback",
            "# noqa: BLE001,S112  # skip malformed entry",
        ):
            self.assertTrue(
                suppression_gate.is_sanctioned_broad_except_noqa(allowed), allowed
            )

        for rejected in (
            "# noqa",
            "# noqa: BLE001",
            "# noqa: BLE001 - ok",
            "# noqa: BLE001, S110",
            "# noqa: BLE001, F401 - sneaky mixed suppression",
            "# noqa: BLE001 F401 - space-separated mixed suppression",
            "# noqa: BLE001 - reason # noqa: F401",
            "# ruff: noqa: BLE001 - file-level disable is never exempt",
            "# noqa: S110 - without BLE001",
        ):
            self.assertFalse(
                suppression_gate.is_sanctioned_broad_except_noqa(rejected), rejected
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pkg = root / "pkg"
            pkg.mkdir()
            (pkg / "mod.py").write_text(
                "try:\n"
                "    work()\n"
                "except Exception:  # noqa: BLE001, S110 - teardown boundary\n"
                "    pass\n",
                encoding="utf-8",
            )
            baseline = root / "suppression_baseline.tsv"
            baseline.write_text("", encoding="utf-8")
            rc_ok = suppression_gate.main(
                [
                    "--repo-root",
                    str(root),
                    "--target",
                    "pkg",
                    "--baseline",
                    str(baseline),
                ]
            )
            self.assertEqual(rc_ok, 0)

            (pkg / "mod.py").write_text(
                "try:\n"
                "    work()\n"
                "except Exception:  # noqa: BLE001\n"
                "    pass\n",
                encoding="utf-8",
            )
            rc_fail = suppression_gate.main(
                [
                    "--repo-root",
                    str(root),
                    "--target",
                    "pkg",
                    "--baseline",
                    str(baseline),
                ]
            )
            self.assertEqual(rc_fail, 1)

    def test_ruff_external_codes_prevent_ruf100_on_s110(self) -> None:
        from Tests.lint import ruff_gate

        ruff_bin = ruff_gate.find_ruff(REPO_ROOT)
        if ruff_bin is None:
            self.skipTest("ruff binary not installed in this environment")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pkg = root / "pkg"
            pkg.mkdir()
            (pkg / "mod.py").write_text(
                "def f() -> None:\n"
                "    try:\n"
                "        int('1')\n"
                "    except Exception:  # noqa: BLE001, S110 - intentional boundary\n"
                "        pass\n",
                encoding="utf-8",
            )
            pyproject = root / "pyproject.toml"
            pyproject.write_text(
                '[tool.ruff]\ntarget-version = "py312"\n'
                '[tool.ruff.lint]\n'
                'select = ["F", "B", "ASYNC", "PLE", "BLE001", "RUF100"]\n'
                'external = ["S110", "S112"]\n',
                encoding="utf-8",
            )
            counts, _locs = ruff_gate.run_ruff(
                ruff_bin=ruff_bin,
                repo_root=root,
                target="pkg",
                select_rules=ruff_gate.load_select_rules(pyproject),
                config_path=pyproject,
            )
            self.assertEqual(counts, {})


class TestLayerDirectionCli(unittest.TestCase):
    def test_main_returns_zero_when_checks_pass_and_one_on_failure(self) -> None:
        from Tests.Architecture import test_layer_direction

        def _ok() -> None:
            return None

        def _boom() -> None:
            raise AssertionError("synthetic upward import")

        with mock.patch.object(
            test_layer_direction, "STATIC_CHECKS", (_ok, _ok)
        ):
            self.assertEqual(test_layer_direction.main(), 0)

        with mock.patch.object(
            test_layer_direction, "STATIC_CHECKS", (_ok, _boom)
        ):
            self.assertEqual(test_layer_direction.main(), 1)


if __name__ == "__main__":
    unittest.main()
