"""Behavioral and wiring checks for the opt-in dev/nightly/release policy."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import random
import shlex
from pathlib import Path, PureWindowsPath
import subprocess

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "tier_policy", ROOT / "scripts/ci/tier_policy.py"
)
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)
# Contracts every product module's plan runs: the Ctrl+S binding contract
# (TASK-34000.40.1) and the bare store-offload census (TASK-34100.16.1.5).
_PRODUCT_CONTRACTS = {policy.CTRL_S_BINDING_CONTRACT, policy.BARE_STORE_OFFLOAD_CENSUS}


def workflow(name):
    return yaml.safe_load((ROOT / ".github/workflows" / name).read_text())


@pytest.fixture(autouse=True)
def _no_job_summary(monkeypatch):
    """`main()` appends to $GITHUB_STEP_SUMMARY, which under CI is the job's own
    summary: a test that wants one sets its own file. TASK-47841: likewise the
    smoke shard, which the dev-light step sets for the run_light.py running
    these tests; a test that wants one sets its own."""
    for name in ("GITHUB_STEP_SUMMARY", "LIGHT_SHARD", "LIGHT_SHARDS"):
        monkeypatch.delenv(name, raising=False)


def test_explicit_sources_select_their_tests_and_unconditional_smoke():
    for source, tests in policy.SUBSYSTEM_TESTS.items():
        # TASK-51637: a key may be one module; its UI-gate importers run too.
        module = (ROOT / source).is_file()
        assert module or (source.endswith("/") and (ROOT / source).is_dir()), source
        path = source if module else source + "ordinary.py"
        plan = policy.select_changes(
            [("M", path), ("A", "backlog/tasks/task-1.md")], ROOT
        )
        assert not plan["full"]
        assert set(policy.BASE_TESTS + tests) <= set(plan["targets"]), source
        assert module or set(plan["targets"]) == set(policy.BASE_TESTS + tests)


@pytest.mark.parametrize(
    "path",
    [
        "pyproject.toml",
        "requirements.txt",
        ".github/workflows/derived-artifacts.yml",
        "requirements-dev.txt",
        "setup.py",
        "Tests/conftest.py",
        "Tests/UI/conftest.py",
        "Tests/private_profile.py",
        "Tests/real_profile_guard.py",
        "scripts/ci/tier_policy.py",
        "tldw_chatbook/DB/migrations/123.sql",
        # TASK-42521 review: schema outside DB/migrations, packages, pytest config,
        # guard data and the files no PR lane runs whole.
        "tldw_chatbook/Plugins/migrations/001.sql",
        "tldw_chatbook/Scheduling/db/migrations/v0_to_v1.py",
        "tldw_chatbook/DB/Client_Media_DB_v2.py",
        "packages/tldw_profile_core/src/tldw_profile_core/paths.py",
        "packages/tldw_profile_core/tests/test_paths.py",
        "Tests/UI/pytest.ini",
        "tox.ini",
        "Tests/Architecture/allowlist.tsv",
        "Tests/Performance/boot_budget_snapshots/console.txt",
        "Tests/UI/test_library_shell.py",
        "Tests/Backup_Recovery/test_response_rules_restore.py",
        # 2026-12-11, TASK-34000.30: 19:14 whole in dev-light (#4073), past
        # the job's 40-minute timeout; HEAVY_TEST_FILES on purpose.
        "Tests/UI/test_library_file_notes_workspace.py",
        # PR #4093: the light job has no playwright or Chromium.
        "Tests/Canvas/browser/test_canvas_served_flow.py",
    ],
)
def test_ci_build_schema_and_shared_test_inputs_are_noted_never_broad(path):
    """TASK-42521 listed what can break CI itself, or the schema. TASK-43230
    (owner decision 2026-11-29): a dev PR never runs broad for them; the plan
    notes each one and runs no file the light job cannot run."""
    plan = policy.select_changes([("M", path)], ROOT)
    assert _held(plan)
    assert set(policy.BASE_TESTS) <= set(plan["targets"])
    assert path not in plan["targets"]


@pytest.mark.parametrize(
    "path",
    [
        "tldw_chatbook/Utils/path_validation.py",
        "tldw_chatbook/MCP/permissions.py",
        "tldw_chatbook/Config_Files/default_config.toml",
        "Docs/QA/fixture.json",
        "Docs/User_Guide/console/agent-runs-and-tools.md",
        "backlog/docs/input.md",
        "scripts/ui_pr_gate_census.txt",
        "unknown.py",
    ],
)
def test_other_changes_run_sanity_checks_only(path):
    """TASK-42521: the nightly and release runs are the broad gates for these.
    TASK-45217: an application module may add UI-gate entries that import it."""
    plan = policy.select_changes([("M", path)], ROOT)
    assert not plan["full"]
    expected = set(policy.BASE_TESTS)
    if path.startswith("tldw_chatbook/") and Path(path).suffix in {".py", ".tcss"}:
        # TASK-34000.40.1 (owner 2026-12-03): every product module also runs
        # the Ctrl+S binding contract (the catch-all SUBSYSTEM_TESTS key), and
        # TASK-34100.16.1.5 the bare store-offload census; a non-Python
        # product file still runs the sanity set only.
        expected.update(_PRODUCT_CONTRACTS)
    assert expected <= set(plan["targets"])
    extra = set(plan["targets"]) - expected
    if path.startswith("tldw_chatbook/") and path.endswith(".py"):
        # TASK-45217: and the UI-gate (census) entries that import the module.
        census = {t for t, ids in policy._lanes(ROOT)[0].items() if "ui-census" in ids}
        assert extra <= census
    else:
        assert not extra


@pytest.mark.parametrize(
    "path",
    [
        "tldw_chatbook/Backup_Recovery/mobile_consolidation_recovery.py",
        "tldw_chatbook/Backup_Recovery/new.py",
        "tldw_chatbook/Chunking/new.py",
        "tldw_chatbook/DB/mobile_import_authority.py",
        "tldw_chatbook/DB/new.py",
        "tldw_chatbook/Notes/new.py",
    ],
)
def test_store_owner_packages_select_cold_owner_imports(path):
    """TASK-62387: store-owner packages always run the cold-import gate."""
    plan = policy.select_changes([("M", path)], ROOT)
    assert policy.COLD_OWNER_IMPORTS in plan["targets"]


@pytest.mark.parametrize(
    "module, tests",
    [
        ("Agents/new.py", [policy.SCRATCH_ADMISSION]),
        ("Chat/console_scratch_space.py", [policy.SCRATCH_ADMISSION, *policy.CHAT_TESTS]),
        ("Chat/console_launch_wake.py", [policy.MOVED_HISTORY_APP, *policy.CHAT_TESTS]),
        ("DB/mobile_import_authority.py", [policy.MOVED_HISTORY_APP]),
        (
            "Backup_Recovery/mobile_consolidation_recovery.py",
            [
                "Tests/Backup_Recovery/test_mobile_public_cutover.py::"
                f"test_fresh_service_resumes_import_before_terminal_publication[{end}]"
                for end in ("finish", "rollback")
            ],
        ),
    ],
)
def test_owners_of_the_moved_mobile_rules_select_their_tests(module, tests):
    """TASK-64853: a PR that changes an owner of a rule runs the test for it."""
    plan = policy.select_changes([("M", f"tldw_chatbook/{module}")], ROOT)
    assert set(tests) <= set(plan["targets"])


def test_every_product_key_lists_the_ctrl_s_contract_and_the_catch_all_is_last():
    """TASK-34000.40.1: the contract's own self-check runs only when a product
    module changes, so a PR that edits only tier_policy is pinned here."""
    keys = list(policy.SUBSYSTEM_TESTS)
    assert keys[-1] == "tldw_chatbook/", keys
    for key in keys:
        assert key.startswith("tldw_chatbook/"), key
        assert policy.CTRL_S_BINDING_CONTRACT in policy.SUBSYSTEM_TESTS[key], key
        # TASK-34100.16.1.5 review r2: the census runs on every product PR too.
        assert policy.BARE_STORE_OFFLOAD_CENSUS in policy.SUBSYSTEM_TESTS[key], key


def _tree(tmp_path, files):
    """A synthetic checkout: the smoke set, the subsystem smoke files and `files`."""
    for rel in [*policy.BASE_TESTS, *files]:
        path = tmp_path / rel.split("::", 1)[0]
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(files.get(rel, "") if isinstance(files, dict) else "")
    for tests in policy.SUBSYSTEM_TESTS.values():
        for target in tests:
            path = tmp_path / target.split("::", 1)[0]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    return tmp_path


def test_changed_test_files_run_in_the_light_tier(tmp_path):
    root = _tree(
        tmp_path,
        [
            "Tests/Agents/test_a.py",
            "Tests/Backup_Recovery/test_b.py",
            "Tests/CI/test_c.py",
        ],
    )
    plan = policy.select_changes(
        [
            ("M", "Tests/Agents/test_a.py"),
            ("A", "Tests/Backup_Recovery/test_b.py"),
            ("M", "Tests/CI/test_c.py"),
            ("D", "Tests/UI/test_retired.py"),
        ],
        root,
    )
    assert not plan["full"]
    # Tests/CI runs whole in the light job, and a deleted file has nothing to run.
    assert set(plan["targets"]) == set(policy.BASE_TESTS) | {
        "Tests/Agents/test_a.py",
        "Tests/Backup_Recovery/test_b.py",
    }


def test_a_changed_test_file_is_not_narrowed_to_its_own_smoke_nodes(tmp_path):
    """Review C1: pytest collapses `f f::node` to `f::node`, so the file must win."""
    nav = "Tests/UI/test_screen_navigation.py"
    plan = policy.select_changes(
        [("M", "tldw_chatbook/UI/screen.py"), ("M", nav)], _tree(tmp_path, [nav])
    )
    assert nav in plan["targets"]
    assert not [t for t in plan["targets"] if t.startswith(nav + "::")]


def _laned(root, *dirs):
    """A PR lane that runs these directories whole (lane directories)."""
    _lane_workflow(root, {"pr-fast-lane": ["pytest " + " ".join(dirs)]})
    return root


def _sampled(plan, *changed):
    """The test files a light plan runs beyond the smoke set and `changed`."""
    assert not plan["full"], plan["reason"]
    return set(plan["targets"]) - set(policy.BASE_TESTS) - set(changed)


def _held(plan):
    """TASK-43230: a dev PR plan is never broad. Whether it noted an input
    that once sent it broad."""
    assert not plan["full"], plan["reason"]
    return "broad input: " in plan["reason"]


def _noted(plan, reason):
    """The plan stays light and records `reason`, which once sent it broad."""
    assert _held(plan) and f"broad input: {reason};" in plan["reason"], plan["reason"]


def test_a_widely_imported_test_module_runs_a_capped_sample_not_broad(tmp_path):
    """TASK-42626: direct importers first, at most IMPORTER_CAP, deleted or not."""
    shared = "Tests/UI/test_shared.py"
    direct = [f"Tests/UI/test_user_{n}.py" for n in range(policy.IMPORTER_CAP)]
    files = {
        shared: "",
        **{f: "from Tests.UI.test_shared import harness\n" for f in direct},
    }
    # Sorts before every direct importer, but imports the module only through one.
    files["Tests/UI/test_a_caller.py"] = "from Tests.UI.test_user_0 import rig\n"
    root = _laned(_tree(tmp_path, files), "Tests/UI")
    plan = policy.select_changes([("M", shared)], root)
    assert _sampled(plan, shared) == set(direct)
    assert shared in plan["targets"]
    assert plan["reason"] == (
        f"Sanity checks; sampled {policy.IMPORTER_CAP} of {policy.IMPORTER_CAP + 1}+"
        " importers of Tests/UI/test_shared.py a PR lane runs;"
        " nightly and release runs are the broad gates"
    )
    (root / shared).unlink()
    assert _sampled(policy.select_changes([("D", shared)], root)) == set(direct)


def test_the_sample_is_the_same_whatever_order_the_tree_is_walked(
    tmp_path, monkeypatch
):
    """TASK-42626: same diff and tree, same targets, on every machine."""
    shared = "Tests/Chat/test_shared.py"
    users = [f"Tests/Chat/test_user_{n:02d}.py" for n in range(policy.IMPORTER_CAP + 3)]
    files = {shared: "", **{f: "from .test_shared import harness\n" for f in users}}
    root = _laned(_tree(tmp_path, files), "Tests/Chat")
    walk = Path.rglob
    plans = []
    for seed in range(6):
        order = random.Random(seed)

        def shuffled(self, pattern, order=order):
            found = list(walk(self, pattern))
            order.shuffle(found)
            return iter(found)

        monkeypatch.setattr(Path, "rglob", shuffled)
        plans.append(policy.select_changes([("M", shared)], root))
    assert all(plan == plans[0] for plan in plans)
    assert _sampled(plans[0], shared) == set(users[: policy.IMPORTER_CAP])


class _WindowsCheckout(type(Path())):
    """A checkout as Windows presents it, on any platform (TASK-42689).

    Its relative paths join their parts with a backslash, and a read that names
    no encoding gets cp1252. CI runs these contracts on Linux only, where
    neither default can differ from git's forward-slash paths and UTF-8 text,
    so a regression would stay green there without this.
    """

    def relative_to(self, *args, **kwargs):
        return PureWindowsPath(*super().relative_to(*args, **kwargs).parts)

    def read_text(self, encoding=None, *args, **kwargs):
        return super().read_text(encoding or "cp1252", *args, **kwargs)


def test_a_windows_checkout_finds_the_dependents_a_linux_one_does(
    tmp_path, monkeypatch
):
    """TASK-42689: keyed by `str(path)`, the tree had backslashes that no path
    from git has, so on Windows a change had no importers and no package files."""
    files = {
        "Tests/Pkg/__init__.py": "",
        "Tests/Pkg/test_in.py": "",
        "Tests/Other/test_out.py": "from Tests.Pkg import thing\n",
    }
    root = _WindowsCheckout(_tree(tmp_path, files))
    # The policy's own name logic, as Windows runs it.
    monkeypatch.setattr(policy, "Path", PureWindowsPath)
    plan = policy.select_changes([("M", "Tests/Pkg/__init__.py")], root)
    assert _sampled(plan) == {"Tests/Pkg/test_in.py", "Tests/Other/test_out.py"}


def test_a_windows_checkout_reads_the_tree_as_utf8(tmp_path):
    """TASK-42689: read as cp1252, the bytes of a left quotation mark end in a
    letter that joins the word after it, and an accented letter in a node id
    becomes two other characters. Each of the policy's four reads is pinned."""
    data = "Tests/UI/shortfall.tsv"
    by_census = "Tests/UI/test_census.py::test_a[caf\u00e9]"
    by_lane = "Tests/UI/test_lane.py::test_b[na\u00efve]"
    schema = "tldw_chatbook/Feature/store.py"
    changed = [by_census.split("::")[0], by_lane.split("::")[0]]
    root = _WindowsCheckout(_tree(tmp_path, [data, *changed]))
    texts = {
        "Tests/UI/test_reader.py": '"""Reads \u201cshortfall.tsv\u201d."""\n',
        "scripts/ui_pr_gate_census.txt": by_census + "\n",
        ".github/workflows/derived-artifacts.yml": (
            f"jobs:\n  ui-fast-lane:\n    steps:\n      - run: pytest '{by_lane}'\n"
            "  derived-artifacts:\n    needs: [preflight, ui-fast-lane]\n"
        ),
        schema: "# \u201cCREATE TABLE things\u201d\n",
    }
    for name, text in texts.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    plan = policy.select_changes([("M", path) for path in (data, *changed)], root)
    assert _sampled(plan, *changed) == {"Tests/UI/test_reader.py", by_census, by_lane}
    _noted(policy.select_changes([("M", schema)], root), f"Schema code: {schema}")


def test_a_windows_checkout_runs_a_test_below_a_changed_conftest(tmp_path, monkeypatch):
    """TASK-42689: no tracked path starts with a folder joined by a backslash, so
    on Windows a changed conftest.py found nothing selected or runnable below it."""
    files = {"Tests/Pl/conftest.py": "", "Tests/Pl/test_laned.py": ""}
    root = _WindowsCheckout(_tree(tmp_path, files))
    _lane_workflow(root, {"pr-fast-lane": ["pytest Tests/Pl/test_laned.py"]})
    # The policy's own name logic, as Windows runs it.
    monkeypatch.setattr(policy, "Path", PureWindowsPath)
    plan = policy.select_changes([("M", "Tests/Pl/conftest.py")], root)
    assert _sampled(plan) == {"Tests/Pl/test_laned.py"}, plan["reason"]


def test_the_file_cap_keeps_the_prs_own_changed_files_first(tmp_path):
    """TASK-42626: over LIGHT_FILE_CAP, the PR's own files stay and importers go."""
    own = [f"Tests/Zeta/test_f{n:02d}.py" for n in range(policy.LIGHT_FILE_CAP - 4)]
    shared = "Tests/Zeta/test_shared.py"
    users = [f"Tests/Alpha/test_user_{n}.py" for n in range(policy.IMPORTER_CAP)]
    files = {f: "" for f in [*own, shared]}
    files.update({f: "from Tests.Zeta.test_shared import x\n" for f in users})
    root = _tree(tmp_path, files)
    plan = policy.select_changes([("M", f) for f in [*own, shared]], root)
    assert _sampled(plan) == {*own, shared, *users[:3]}
    assert (
        "cut to 20 test files; sampled 3 of 8 importers of Tests/Zeta/test_shared.py"
        in (plan["reason"])
    )
    # The PR's own files alone over the cap: the first LIGHT_FILE_CAP by path.
    many = [f"Tests/UI/test_f{n:02d}.py" for n in range(policy.LIGHT_FILE_CAP + 1)]
    root = _tree(tmp_path, many)
    plan = policy.select_changes([("M", f) for f in reversed(many)], root)
    assert _sampled(plan) == set(many[:-1])
    assert (
        "cut to 20 test files, not running the PR's own Tests/UI/test_f20.py"
        in (plan["reason"])
    )


def test_an_importer_the_light_job_cannot_run_is_skipped_not_broad(tmp_path):
    """TASK-42626: helpers, heavy, deselected, split and push-only importers."""
    base = "Tests/UI/test_base.py"
    imports = "from Tests.UI.test_base import Shell\n"
    skipped = [
        "Tests/UI/harness.py",
        "Tests/UI/test_library_shell.py",
        "Tests/Chat/test_deselected.py",
        "Tests/Chat/test_split.py",
        "Tests/Backup_Recovery/test_slow.py",
    ]
    files = {base: "", "Tests/UI/test_ok.py": imports, **{f: imports for f in skipped}}
    files["Tests/UI/test_via_harness.py"] = "from Tests.UI.harness import rig\n"
    root = _tree(tmp_path, files)
    _lane_workflow(
        root,
        {
            "pr-fast-lane": [
                "pytest Tests/Chat/test_deselected.py "
                '"--deselect=Tests/Chat/test_deselected.py::test_known_red" '
                "Tests/Chat/test_split.py::test_a",
                "pytest Tests/Chat/test_split.py::test_b",
            ]
        },
        other="pytest Tests/Backup_Recovery/test_slow.py -n 4",
    )
    # Only the full run reaches the laned ones, and nothing laned runs instead:
    # noted, and the two runnable importers still run (TASK-43230).
    plan = policy.select_changes([("M", base)], root)
    _noted(
        plan,
        f"Only the full run reaches the laned dependents of {base}: "
        "Tests/Backup_Recovery/test_slow.py, Tests/Chat/test_deselected.py,"
        " Tests/Chat/test_split.py",
    )
    assert _sampled(plan, base) == {"Tests/UI/test_ok.py", "Tests/UI/test_via_harness.py"}
    workflow = root / ".github/workflows/derived-artifacts.yml"
    workflow.write_text(
        workflow.read_text().replace(
            "pytest Tests/Chat/test_split.py::test_b",
            "pytest Tests/Chat/test_split.py::test_b Tests/UI/test_ok.py",
        )
    )
    plan = policy.select_changes([("M", base)], root)
    assert _sampled(plan, base) == {
        "Tests/UI/test_ok.py",
        "Tests/UI/test_via_harness.py",
    }
    assert (
        "sampled 2 of 2 importers of Tests/UI/test_base.py,"
        " skipping 4 the light job cannot run" in plan["reason"]
    )
    # The same files changed by the PR itself are noted and not run here.
    for path, reason in zip(
        skipped[1:],
        [
            "Test file no PR lane runs whole",
            "Test file a PR lane runs with deselected nodes",
            "Test file split across PR lane steps",
            "Test file only push or nightly jobs run",
        ],
        strict=True,
    ):
        plan = policy.select_changes([("M", path)], root)
        _noted(plan, f"{reason}: {path}")
        assert path not in plan["targets"], path


def test_a_shared_helper_samples_its_importers(tmp_path):
    """TASK-42626: a non-test module under Tests/ is sampled like a test module."""
    rig = "Tests/Chat/hooks_rig.py"
    users = [f"Tests/Chat/test_hook_{n:02d}.py" for n in range(policy.IMPORTER_CAP + 2)]
    files = {rig: "", **{f: "from Tests.Chat.hooks_rig import rig\n" for f in users}}
    root = _laned(_tree(tmp_path, files), "Tests/Chat")
    for status in ("M", "D"):
        plan = policy.select_changes([(status, rig)], root)
        assert _sampled(plan) == set(users[: policy.IMPORTER_CAP]), status
        assert f"sampled 8 of 9+ importers of {rig} a PR lane runs" in plan["reason"]
    assert not policy.select_changes([("M", "Tests/Chat/hooks_v2_owned_rig.py")], ROOT)[
        "full"
    ]



def test_the_tests_tree_is_read_once_per_state_and_an_edit_is_seen(tmp_path):
    """Round 30: each plan re-read and re-indexed the whole Tests tree, which
    took this file from ~40 s to ~5.6 min in the PR Fast Lane. One read per
    tree state now; a changed file makes the next plan read it again."""
    rig = "Tests/Chat/hooks_rig.py"
    first_user, second_user = "Tests/Chat/test_hook_a.py", "Tests/Chat/test_hook_b.py"
    files = {rig: "", first_user: "from Tests.Chat.hooks_rig import rig\n", second_user: ""}
    root = _laned(_tree(tmp_path, files), "Tests/Chat")
    assert _sampled(policy.select_changes([("M", rig)], root)) == {first_user}
    read = policy._tree_cache(root)
    assert policy._tree_cache(root) is read
    (root / second_user).write_text("from Tests.Chat.hooks_rig import rig\n")
    assert _sampled(policy.select_changes([("M", rig)], root)) == {first_user, second_user}
    assert policy._tree_cache(root) is not read
    # Review round 1: a same-size rewrite whose mtime is set back (a coarse
    # timestamp tick looks the same) is still read again.
    path = root / second_user
    before = path.stat()
    path.write_text("from Tests.Chat.hooks_rog import rig\n")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert path.stat().st_size == before.st_size
    assert path.stat().st_mtime_ns == before.st_mtime_ns
    assert _sampled(policy.select_changes([("M", rig)], root)) == {first_user}


def test_where_ctime_hides_a_rewrite_the_files_are_read_again(tmp_path, monkeypatch):
    """TASK-42689: on Windows ctime is the creation time, so a quick same-size
    rewrite can leave every field of the cache stamp as it was."""
    name = "Tests/Chat/test_a.py"
    root = _tree(tmp_path, [name])
    monkeypatch.setattr(policy, "CTIME_SHOWS_REWRITES", False)
    read = policy._tree_cache(root)
    assert policy._tree_cache(root) is read  # the same text keeps the index
    # New text under an unchanged stamp, as such a rewrite presents it.
    monkeypatch.setattr(policy, "_read", lambda path: "import os\n")
    again = policy._tree_cache(root)
    assert again is not read and again["corpus"][name] == "import os\n"


_CONFTEST_TREE = {
    "Tests/conftest.py": (
        "from Tests import real_guard as _real_guard, net_guard  # noqa: F401\n"
        "from Tests import (\n    paren_one,\n    paren_two,\n)\n"
        "import Tests.chain.start\n"
        "from tldw_chatbook.Utils import other_rig\n"
        "\n\ndef pytest_configure(config):\n    from Tests.fixtures import doubles\n"
    ),
    "Tests/chain/start.py": "from Tests.chain.middle import step\n",
    "Tests/chain/middle.py": "import Tests.chain.end as end\n",
    "Tests/UI/deep/conftest.py": (
        "from Tests.UI.deep.rig import thing\n\n\ndef recorder():\n"
        "    from Tests.Chat.test_loaded import Recorder\n"
    ),
    "Tests/UI/test_other.py": "from Tests.UI.other_rig import x\n",
}


@pytest.mark.parametrize(
    "path",
    [
        "Tests/real_guard.py",  # `from Tests import a as b, c`
        "Tests/net_guard.py",
        "Tests/paren_two.py",  # a parenthesized list
        "Tests/chain/end.py",  # reached only through two other helpers
        "Tests/fixtures/doubles.py",  # an import indented inside a hook
        "Tests/UI/deep/rig.py",  # a nested conftest's helper
        "Tests/Chat/test_loaded.py",  # a test module a conftest imports
    ],
)
def test_anything_a_conftest_loads_is_noted(path, tmp_path):
    """Fix round 1: it starts every suite below the conftest, as the conftest does.
    TASK-43230: noted rather than broad; a changed test module of them still runs."""
    files = {**_CONFTEST_TREE, path: ""}
    files.update({f: "" for f in ("Tests/UI/other_rig.py", "Tests/chain/end.py")})
    root = _tree(tmp_path, files)
    for status in ("M", "D"):
        if status == "D":
            (root / path).unlink()
        plan = policy.select_changes([(status, path)], root)
        _noted(plan, f"Loaded by conftest.py: {path}")
        assert (path in plan["targets"]) is (
            status == "M" and Path(path).name.startswith("test_")
        )
    # A helper only tests import, named like a non-Tests import, has no note.
    assert not _held(policy.select_changes([("M", "Tests/UI/other_rig.py")], root))


def test_the_real_conftests_load_the_profile_harness_and_shared_doubles():
    """Fix round 1: replaces the hand list of the two profile-harness files."""
    plan = policy.select_changes([("M", "Tests/network_guard.py")], ROOT)
    _noted(plan, "Loaded by conftest.py: Tests/network_guard.py")
    corpus = {
        f.relative_to(ROOT).as_posix(): policy._read(f)
        for f in (ROOT / "Tests").rglob("*.py")
    }
    assert {
        "Tests/private_profile.py",
        "Tests/real_profile_guard.py",
        "Tests/textual_test_harness.py",
        "Tests/fixtures/required_doubles.py",
        "Tests/Backup_Recovery/config_test_support.py",
        "Tests/Chat/test_console_skill_substitution.py",
    } <= policy._conftest_loaded(corpus)
    assert "Tests/Chat/hooks_v2_owned_rig.py" not in policy._conftest_loaded(corpus)


def test_conftest_files_are_noted(tmp_path):
    for conftest in ("Tests/conftest.py", "Tests/Chat/deep/conftest.py"):
        plan = policy.select_changes([("M", conftest)], _tree(tmp_path, []))
        _noted(plan, f"CI, build or test configuration: {conftest}")


@pytest.mark.parametrize("status", ["D", "R100", "T", "U"])
def test_structural_changes_cannot_disappear(status):
    """TASK-43230: noted, and the subsystem's smoke runs, for a removal too."""
    widget = "tldw_chatbook/Widgets/detach_safe_text_area.py"
    plan = policy.select_changes([(status, widget)], ROOT)
    kind = "Removed application file" if status == "D" else "Structural change"
    _noted(plan, f"{kind}: {widget}")
    assert set(policy.SUBSYSTEM_TESTS["tldw_chatbook/Widgets/"]) <= set(plan["targets"])


def test_empty_diff_is_noted_and_missing_target_is_an_error(tmp_path):
    plan = policy.select_changes([], ROOT)
    _noted(plan, "No trustworthy change range")
    assert plan["targets"] == sorted(policy.BASE_TESTS)
    with pytest.raises(ValueError, match="does not exist"):
        policy.select_changes(
            [("M", "tldw_chatbook/Widgets/detach_safe_text_area.py")], tmp_path
        )


def test_diff_preserves_deletions_and_odd_filenames(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    git("init", "-q")
    git("config", "user.email", "ci@example.invalid")
    git("config", "user.name", "CI test")
    (tmp_path / "old.py").write_text("before")
    git("add", ".")
    git("commit", "-qm", "before")
    base = git("rev-parse", "HEAD")
    # The rename is committed as git objects, never made on disk: Windows has no
    # file name with a newline, and the diff reads commits, not the checkout.
    entry = f"100644 blob {git('rev-parse', 'HEAD:old.py')}\ta\nb.py\0"
    tree = subprocess.check_output(["git", "mktree", "-z"], input=entry.encode())
    head = git("commit-tree", tree.decode().strip(), "-p", base, "-m", "after")
    changes = policy.changed_paths(base, head)
    assert set(changes) == {("D", "old.py"), ("A", "a\nb.py")}
    with pytest.raises(ValueError):
        policy.changed_paths("--output=/tmp/no", base)


@pytest.mark.parametrize(
    "kind,ref,base,labels,enabled,light",
    [
        ("pull_request", "refs/pull/1/merge", "dev", [], "true", True),
        ("pull_request", "refs/pull/1/merge", "dev", [], "", False),
        ("pull_request", "refs/pull/1/merge", "main", [], "true", False),
        # TASK-60143: the label adds lanes to a tiered dev PR only.
        ("pull_request", "refs/pull/1/merge", "dev", ["ci:full"], "", False),
        ("pull_request", "refs/pull/1/merge", "main", ["ci:full"], "true", False),
        ("push", "refs/heads/dev", "", [], "true", True),
        ("push", "refs/heads/main", "", [], "true", False),
        ("workflow_dispatch", "refs/heads/dev", "", [], "true", False),
    ],
)
def test_event_policy_never_lightens_release_or_manual(
    kind, ref, base, labels, enabled, light, tmp_path, monkeypatch
):
    event = {"before": "a" * 40}
    if kind == "pull_request":
        event["pull_request"] = {
            "base": {"ref": base, "sha": "a" * 40},
            "labels": [{"name": name} for name in labels],
        }
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps(event))
    output = tmp_path / "output"
    for key, value in {
        "GITHUB_EVENT_PATH": str(event_path),
        "GITHUB_EVENT_NAME": kind,
        "GITHUB_REF": ref,
        "GITHUB_SHA": "b" * 40,
        "GITHUB_OUTPUT": str(output),
        "TIERED_ENABLED": enabled,
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(policy, "tested_base", lambda head: "a" * 40)
    monkeypatch.setattr(
        policy,
        "changed_paths",
        lambda *_: [("M", "tldw_chatbook/Widgets/detach_safe_text_area.py")],
    )
    policy.main()
    result = {
        k: json.loads(v)
        for k, v in (line.split("=", 1) for line in output.read_text().splitlines())
    }
    assert result["light"] is light
    assert result["full"] is not light
    assert result["light_shards"] == policy.light_shards(result["targets"])
    assert light or result["targets"] == policy.BASE_TESTS
    # TASK-43230: a Widgets change adds the UI lane to a light dev PR only; the
    # full tier runs it anyway, and a dev push never does.
    assert result["ui"] is (light and kind == "pull_request")


def test_release_and_publishing_share_full_tests_and_validated_package():
    release = workflow("release-qualification.yml")["jobs"]
    assert release["tests"]["uses"] == "./.github/workflows/test.yml"
    assert release["package"]["uses"] == "./.github/workflows/package-check.yml"
    assert release["verdict"]["needs"] == ["tests", "package"]
    assert release["verdict"]["if"] == "${{ always() }}"
    verdict = release["verdict"]["steps"][0]["run"]
    for test_result in ("success", "failure", "cancelled", "skipped", ""):
        for package_result in ("success", "failure", "cancelled", "skipped", ""):
            completed = subprocess.run(
                ["bash", "-c", verdict],
                env={"TESTS": test_result, "PACKAGE": package_result},
            )
            assert (completed.returncode == 0) == (
                test_result == package_result == "success"
            )
    publish = workflow("publish-pypi.yml")["jobs"]
    assert publish["qualify"]["uses"] == "./.github/workflows/test.yml"
    assert publish["build"]["uses"] == "./.github/workflows/package-check.yml"
    for name in ("publish-pypi", "publish-testpypi"):
        assert {"build", "qualify"} <= set(publish[name]["needs"])
    # Callers test their own immutable event SHA; no mutable ref checkout.
    for name in ("test.yml", "package-check.yml"):
        for job in workflow(name)["jobs"].values():
            for step in job.get("steps", []):
                if step.get("uses", "").startswith("actions/checkout@"):
                    assert "ref" not in step.get("with", {})


def test_safe_release_dispatch_qualifies_candidate_without_publishing():
    derived = workflow("derived-artifacts.yml")
    trigger = derived.get("on", derived.get(True))
    assert trigger["workflow_dispatch"]["inputs"]["release"]["type"] == "boolean"
    jobs = derived["jobs"]
    condition = jobs["release-qualification"]["if"]
    assert "github.event_name == 'workflow_dispatch'" in condition
    assert "inputs.release" in condition
    assert (
        jobs["release-qualification"]["uses"]
        == "./.github/workflows/release-qualification.yml"
    )
    verdict = next(
        step
        for step in jobs["derived-artifacts"]["steps"]
        if step.get("name") == "Require complete release qualification"
    )
    assert "inputs.release" in verdict["if"]
    for job in jobs.values():
        assert "publish" not in job.get("uses", "")
        for step in job.get("steps", []):
            assert "pypi-publish" not in step.get("uses", "")


def test_nightly_and_release_dispatch_have_own_concurrency_groups():
    group = workflow("derived-artifacts.yml")["concurrency"]["group"]
    assert group == (
        "${{ github.workflow }}-${{ github.event_name }}-${{ github.ref }}"
        "${{ inputs.nightly && '-nightly' || inputs.release && '-release' || '' }}"
    )


def test_light_gate_is_required_and_uses_hosted_runners():
    jobs = workflow("derived-artifacts.yml")["jobs"]
    assert {"dev-light", "release-qualification"} <= set(
        jobs["derived-artifacts"]["needs"]
    )
    assert jobs["dev-light"]["if"] == "needs.preflight.outputs.light == 'true'"
    assert jobs["dev-light"]["runs-on"] == "ubuntu-latest"
    assert jobs["dev-light"]["timeout-minutes"] < 45
    steps = {s.get("name"): s for s in jobs["derived-artifacts"]["steps"]}
    for name, lane in [
        ("Require selected dev smoke tests", "dev-light"),
        ("Require complete release qualification", "release-qualification"),
    ]:
        assert f"needs.{lane}.result != 'success'" in steps[name]["if"]
        assert "exit 1" in steps[name]["run"]


def test_missing_or_inconsistent_selection_cannot_produce_green_aggregate():
    job = workflow("derived-artifacts.yml")["jobs"]["derived-artifacts"]
    script = next(
        s["run"] for s in job["steps"] if s.get("name") == "Require valid tier decision"
    )
    for full in ("true", "false", "", "null"):
        for light in ("true", "false", "", "null"):
            # TASK-43230: `ui` may only add the UI lane to the light tier, and a
            # missing `ui` output is never read as "no UI lane".
            for ui in ("true", "false", "", "null"):
                result = subprocess.run(
                    ["bash", "-c", script],
                    env={"FULL": full, "LIGHT": light, "UI": ui},
                    capture_output=True,
                )
                assert (result.returncode == 0) == (
                    (full, light, ui)
                    in {
                        ("true", "false", "false"),
                        ("false", "true", "false"),
                        ("false", "true", "true"),
                        # The nightly, and a dev PR labelled ci:full
                        # (TASK-60143): the lanes and the light job must pass.
                        ("true", "true", "false"),
                    }
                ), (full, light, ui)


@pytest.mark.parametrize(
    "runs,dispatch",
    [
        ([], True),
        ([{"conclusion": "success", "status": "completed"}], False),
        ([{"conclusion": "failure", "status": "completed"}], True),
        ([{"conclusion": "cancelled", "status": "completed"}], True),
        ([{"conclusion": "skipped", "status": "completed"}], True),
        ([{"conclusion": None, "status": "queued"}], False),
        (
            [{"conclusion": "success", "status": "completed", "head_sha": "b" * 40}],
            True,
        ),
        (
            [
                {
                    "conclusion": "success",
                    "status": "completed",
                    "display_title": "Other run",
                }
            ],
            True,
        ),
    ],
)
def test_nightly_dispatches_changed_sha_and_retries_failed_coverage(runs, dispatch):
    source = workflow("regression-nightly.yml")["jobs"]["dispatch"]["steps"][0]["with"][
        "script"
    ]
    runs = [
        {"head_sha": "a" * 40, "display_title": "Nightly regression", **run}
        for run in runs
    ]
    harness = r"""
    const fs = require('fs');
    const {source, runs} = JSON.parse(fs.readFileSync(0, 'utf8'));
    const calls = [];
    const github = {
      rest: {
        git: {getRef: async args => {calls.push(['ref', args]); return {data: {object: {sha: 'a'.repeat(40)}}};}},
        actions: {
          listWorkflowRuns: 'list-runs',
          createWorkflowDispatch: async args => {calls.push(['dispatch', args]);}
        }
      },
      paginate: async (endpoint, args) => {calls.push(['list', args]); return runs;}
    };
    const run = new (Object.getPrototypeOf(async function(){}).constructor)('github', 'context', 'core', source);
    run(github, {repo: {owner: 'o', repo: 'r'}}, {info: () => {}})
      .then(() => process.stdout.write(JSON.stringify(calls)))
      .catch(err => {console.error(err); process.exit(1);});
    """
    result = subprocess.run(
        ["node", "-e", harness],
        input=json.dumps({"source": source, "runs": runs}),
        text=True,
        capture_output=True,
        check=True,
    )
    calls = json.loads(result.stdout)
    query = next(args for name, args in calls if name == "list")
    assert query["workflow_id"] == "derived-artifacts.yml"
    assert query["head_sha"] == "a" * 40
    assert query["event"] == "workflow_dispatch" and query["branch"] == "dev"
    dispatched = [args for name, args in calls if name == "dispatch"]
    assert bool(dispatched) is dispatch
    if dispatch:
        assert dispatched[0]["ref"] == "dev"
        assert dispatched[0]["inputs"] == {"nightly": "true"}


def test_reusable_suite_has_a_distinct_concurrency_group():
    assert workflow("test.yml")["concurrency"]["group"].startswith("comprehensive-")
    assert not workflow("derived-artifacts.yml")["concurrency"]["group"].startswith(
        "comprehensive-"
    )


@pytest.mark.parametrize(
    "path",
    [
        "tldw_chatbook/Chat/console_approval_service.py",
        "tldw_chatbook/Chat/console_project_instructions.py",
        "tldw_chatbook/UI/Screens/settings_screen.py",
        "tldw_chatbook/Notes/notes_sync_runtime.py",
        "tldw_chatbook/Widgets/credential_dialog.py",
    ],
)
def test_sensitive_names_get_their_subsystem_smoke_not_broad_ci(path):
    """TASK-42521 (owner): sensitive paths no longer force the broad run on the PR."""
    plan = policy.select_changes([("M", path)], ROOT)
    assert not plan["full"]
    subsystem = next(k for k in policy.SUBSYSTEM_TESTS if path.startswith(k))
    assert set(policy.SUBSYSTEM_TESTS[subsystem]) <= set(plan["targets"])


def test_a_shared_harness_change_runs_the_suites_no_lane_runs():
    """TASK-47790: a change to the native chat flow harness samples only laned
    importers, which never include its four unlaned suites, so it names them
    and the light runner gives each four workers; a change to one suite still
    runs only that suite."""
    for harness, suites in policy.HARNESS_SUITES.items():
        assert (ROOT / harness).is_file(), harness
        plan = policy.select_changes([("M", harness)], ROOT)
        assert not plan["full"]
        assert set(suites) <= set(plan["targets"])
        for suite in suites:
            assert (ROOT / suite).is_file(), suite
            # All four in one smoke job fit its budget only with workers.
            assert runner.PARALLEL_SUITES[suite] == runner.CONTRACT_WORKERS
            own = set(policy.select_changes([("M", suite)], ROOT)["targets"])
            assert suite in own
            assert not (set(suites) - {suite}) & own
        removed = policy.select_changes([("D", harness)], ROOT)
        assert not set(suites) & set(removed["targets"])


def test_new_modules_are_light_and_removed_application_files_are_noted():
    assert not _held(policy.select_changes([("A", "tldw_chatbook/Chat/new.py")], ROOT))
    assert not _held(policy.select_changes([("D", "backlog/tasks/task-1.md")], ROOT))
    plan = policy.select_changes([("D", "tldw_chatbook/Chat/old.py")], ROOT)
    _noted(plan, "Removed application file: tldw_chatbook/Chat/old.py")
    assert set(policy.SUBSYSTEM_TESTS["tldw_chatbook/Chat/"]) <= set(plan["targets"])


def test_nightly_qualifies_every_smoke_selection(tmp_path, monkeypatch):
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps({"inputs": {"nightly": "true"}}))
    output, summary = tmp_path / "output", tmp_path / "summary.md"
    for key, value in {
        "GITHUB_EVENT_PATH": str(event_path),
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_REF": "refs/heads/dev",
        "GITHUB_SHA": "a" * 40,
        "GITHUB_OUTPUT": str(output),
        "GITHUB_STEP_SUMMARY": str(summary),
        "TIERED_ENABLED": "",
    }.items():
        monkeypatch.setenv(key, value)
    policy.main()
    result = {
        k: json.loads(v)
        for k, v in (line.split("=", 1) for line in output.read_text().splitlines())
    }
    assert result["full"] is True
    assert result["light"] is True
    assert result["ui"] is False  # the full tier runs the UI lane itself
    assert set(result["targets"]) == set(policy.BASE_TESTS).union(
        *policy.SUBSYSTEM_TESTS.values()
    )
    assert summary.read_text().startswith(
        "## CI tier: full, plus every smoke selection (nightly)\n"
    )
    # The full lanes alone, as for a PR into main, keep the plain title.
    alone = {"full": True, "light": False, "reason": "", "ui": False, "ui_reason": ""}
    assert policy.tier_summary(alone).startswith("## CI tier: full\n")


def test_required_preflight_runs_the_same_pinned_lint_rules():
    steps = workflow("derived-artifacts.yml")["jobs"]["preflight"]["steps"]
    lint = workflow("lint.yml")["jobs"]
    install = next(s for s in steps if s.get("name") == "Install preflight test tools")
    assert "ruff==0.16.6" in install["run"]
    assert "mypy==2.3.0" in install["run"]
    for job in lint.values():
        commands = [
            s["run"]
            for s in job["steps"]
            if "run" in s and "pip install" not in s["run"]
        ]
        for command in commands:
            matched = [
                s
                for s in steps
                if shlex.split(s.get("run", ""), comments=True)
                == shlex.split(command, comments=True)
            ]
            assert len(matched) == 1
            assert matched[0]["if"] == "${{ !cancelled() }}"


def test_shallow_checkout_fetches_only_the_missing_immutable_base(
    tmp_path, monkeypatch
):
    repo = tmp_path / "source"
    repo.mkdir()

    def git(*args, cwd=repo):
        return subprocess.check_output(
            ["git", *args], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()

    git("init", "-q")
    git("config", "user.email", "ci@example.invalid")
    git("config", "user.name", "CI test")
    base = None
    for value in ("one", "two", "three"):
        (repo / "value.txt").write_text(value)
        git("add", ".")
        git("commit", "-qm", value)
        if base is None:
            base = git("rev-parse", "HEAD")
    shallow = tmp_path / "shallow"
    git("clone", "--depth=1", repo.as_uri(), str(shallow))
    head = git("rev-parse", "HEAD", cwd=shallow)
    assert (
        subprocess.run(
            ["git", "cat-file", "-e", base], cwd=shallow, capture_output=True
        ).returncode
        != 0
    )
    monkeypatch.chdir(shallow)
    assert policy.changed_paths(base, head) == [("M", "value.txt")]
    assert git("rev-parse", "--is-shallow-repository", cwd=shallow) == "true"


def _git(repo, *args):
    done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
    if done.returncode:  # name git's own error when a setup step fails
        raise AssertionError(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


_PUSH_ONLY = "Tests/Backup_Recovery/test_inventory.py"


def _tested_merge(tmp_path, pr_change, dev_change=None, drops_dev=False):
    """A repository as the preflight job finds it for a pull request.

    The branch leaves dev at `left`, the commit GitHub goes on recording as the
    PR's base. With `dev_change`, dev then moves on, so the PR is behind; with
    `drops_dev` the branch then merges dev in but keeps its own files, losing
    what dev changed. The checkout is GitHub's test merge of the PR head into
    dev's tip. A change maps a path to its new text, or to None to delete it.
    One test file is run only by a push-to-dev job, as
    `Tests/Backup_Recovery/test_inventory.py` is.

    Returns the repository, then `left`, dev's tip, the PR head and the merge.
    """
    start = {
        _PUSH_ONLY: "",
        "Tests/Chat/test_own.py": "",
        "tldw_chatbook/Chat/old.py": "",
        "Docs/guide.md": "",
    }
    repo = _tree(tmp_path / "repo", start)
    _lane_workflow(
        repo, {"pr-fast-lane": ["pytest Tests/Chat"]}, f"pytest {_PUSH_ONLY}"
    )

    def commit(change, message):
        for rel, text in change.items():
            path = repo / rel
            if text is None:
                path.unlink()
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", message)
        return _git(repo, "rev-parse", "HEAD")

    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "ci@example.invalid")
    _git(repo, "config", "user.name", "CI test")
    left = commit({}, "where the branch leaves dev")
    dev = commit(dev_change, "dev moves on") if dev_change else left
    _git(repo, "checkout", "-q", "--detach", left)
    head = commit(pr_change, "the pull request")
    if drops_dev:
        _git(repo, "merge", "-q", "-s", "ours", "-m", "Merge dev, keeping ours", dev)
        head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "--detach", dev)
    _git(repo, "merge", "-q", "--no-ff", "-m", f"Merge {head} into {dev}", head)
    return repo, left, dev, head, _git(repo, "rev-parse", "HEAD")


def _run_policy(tmp_path, monkeypatch, capsys, *, event, kind, ref, sha, cwd, env=None):
    """Run the policy as the preflight step does: its outputs and printed plan.
    `env` sets variables after the merge-queue ones are cleared."""
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps(event))
    output = tmp_path / "output"
    # main() appends: a second run must not pass on the first one's values.
    output.unlink(missing_ok=True)
    for key, value in {
        "GITHUB_EVENT_PATH": str(event_path),
        "GITHUB_EVENT_NAME": kind,
        "GITHUB_REF": ref,
        "GITHUB_SHA": sha,
        "GITHUB_OUTPUT": str(output),
        "TIERED_ENABLED": "true",
    }.items():
        monkeypatch.setenv(key, value)
    # Dev's behind-PR UI deferral (PR #3997) reads these; a developer shell
    # that sets them must not reach the compare API from a test.
    for key in ("MERGE_QUEUE", "GH_TOKEN", "GITHUB_REPOSITORY"):
        monkeypatch.delenv(key, raising=False)
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    monkeypatch.chdir(cwd)
    capsys.readouterr()
    policy.main()
    outputs = {
        k: json.loads(v)
        for k, v in (line.split("=", 1) for line in output.read_text().splitlines())
    }
    printed = capsys.readouterr().out
    # TASK-43230: a `::warning` line per broad input comes before the plan.
    plan = "\n".join(line for line in printed.splitlines() if not line.startswith("::"))
    return outputs, json.loads(plan)


def _dev_pr(recorded_base, head, labels=()):
    """A pull_request event into dev, with the base and head GitHub records."""
    return {
        "event": {
            "pull_request": {
                "base": {"ref": "dev", "sha": recorded_base},
                "head": {"sha": head},
                "labels": [{"name": name} for name in labels],
            }
        },
        "kind": "pull_request",
        "ref": "refs/pull/1/merge",
    }


@pytest.mark.parametrize("behind", [False, True])
def test_a_pull_request_is_planned_from_its_own_change_however_far_behind(
    behind, tmp_path, monkeypatch, capsys
):
    """TASK-42809: PR #3799 changed 4 files and was planned from 66. The base
    GitHub records for a PR does not follow dev, so a diff from it also held the
    54 commits dev had gained, and a test file only dev had changed chose the
    full run."""
    repo, left, dev, head, merge = _tested_merge(
        tmp_path,
        {"Tests/Chat/test_own.py": "def test_own(): pass", "Docs/note.md": "new"},
        {_PUSH_ONLY: "def test_devs_own(): pass"} if behind else None,
    )
    assert (dev != left) is behind

    outputs, plan = _run_policy(
        tmp_path, monkeypatch, capsys, **_dev_pr(left, head), sha=merge, cwd=repo
    )

    own = sorted([*policy.BASE_TESTS, "Tests/Chat/test_own.py"])
    assert outputs == {
        "full": False, "light": True, "ui": False, "targets": own, "light_shards": [1]
    }
    assert _PUSH_ONLY not in plan["reason"] and "broad input" not in plan["reason"]
    assert plan["range"] == f"{dev}..{merge}"
    # Control: the base GitHub records puts dev's own commit in the range too,
    # and a file this PR never touched is then a broad input (TASK-43230: the
    # full run before), with its warning on the PR.
    recorded = policy.select_changes(policy.changed_paths(left, merge), repo)
    assert not recorded["full"]
    assert (
        f"broad input: Test file only push or nightly jobs run: {_PUSH_ONLY};"
        in recorded["reason"]
    ) is behind


def test_a_pull_request_behind_dev_gets_no_ui_lane_for_devs_ui_change(
    tmp_path, monkeypatch, capsys
):
    """TASK-43230 x TASK-42809: the UI lane follows the PR's own range too. From
    the base GitHub records, dev's UI change would add 42 UI shards to a PR
    that touched no UI source."""
    devs_ui = "tldw_chatbook/UI/devs_screen.py"
    repo, left, dev, head, merge = _tested_merge(
        tmp_path, {"Docs/note.md": "new"}, {devs_ui: "x = 1"}
    )

    outputs, plan = _run_policy(
        tmp_path, monkeypatch, capsys, **_dev_pr(left, head), sha=merge, cwd=repo
    )

    assert outputs["ui"] is False and plan["ui_reason"] == "No UI source change"
    monkeypatch.chdir(repo)
    recorded = policy.changed_paths(left, merge)
    assert policy.ui_lane(recorded, left, merge) == (True, f"UI source: {devs_ui}")


@pytest.mark.parametrize(
    "pr_change,reason",
    [
        (
            {"scripts/ci/run_light.py": "changed"},
            "CI, build or test configuration: scripts/ci/run_light.py",
        ),
        (
            {"tldw_chatbook/Chat/old.py": None},
            "Removed application file: tldw_chatbook/Chat/old.py",
        ),
        (
            {_PUSH_ONLY: "def test_the_prs_own(): pass"},
            f"Test file only push or nightly jobs run: {_PUSH_ONLY}",
        ),
    ],
)
def test_a_pull_request_that_changes_a_full_run_path_itself_still_notes_it(
    pr_change, reason, tmp_path, monkeypatch, capsys
):
    """TASK-43230: a dev PR never runs broad; its own full-run path is a broad
    input of its plan, behind dev or not."""
    repo, left, dev, head, merge = _tested_merge(
        tmp_path, pr_change, {"Docs/guide.md": "dev moved on"}
    )

    outputs, plan = _run_policy(
        tmp_path, monkeypatch, capsys, **_dev_pr(left, head), sha=merge, cwd=repo
    )

    assert (outputs["full"], outputs["light"], outputs["ui"]) == (False, True, False)
    assert set(policy.BASE_TESTS) <= set(outputs["targets"])
    assert _PUSH_ONLY not in outputs["targets"]
    _noted(plan, reason)
    assert plan["range"] == f"{dev}..{merge}"


def test_a_pull_request_that_drops_devs_change_to_a_full_run_path_notes_it(
    tmp_path, monkeypatch, capsys
):
    """A branch that merges dev in can lose dev's lines. Against dev's tip that
    is a change to the lost file. Against the base GitHub records it is no
    change at all, so the recorded base would choose the light run."""
    lost = "scripts/ci/run_light.py"
    repo, left, dev, head, merge = _tested_merge(
        tmp_path, {"Docs/note.md": "new"}, {lost: "dev's own"}, drops_dev=True
    )
    assert _git(repo, "merge-base", dev, head) == dev  # the branch is up to date

    outputs, plan = _run_policy(
        tmp_path, monkeypatch, capsys, **_dev_pr(left, head), sha=merge, cwd=repo
    )

    assert (outputs["full"], outputs["light"]) == (False, True)
    _noted(plan, f"CI, build or test configuration: {lost}")
    # Control: from the recorded base the lost file never changed.
    recorded = policy.changed_paths(left, merge)
    assert recorded == [("A", "Docs/note.md")]
    assert not _held(policy.select_changes(recorded, repo))


@pytest.mark.parametrize("parents", [0, 1, 3])
def test_a_tested_commit_that_is_not_a_two_parent_merge_is_untrusted(
    parents, tmp_path, monkeypatch, capsys
):
    """Only GitHub's test merge names the base it was built on. Anything else
    has no trustworthy range, and a message quoting parent lines adds none.
    TASK-43230: as for an empty range, the smoke set and the UI lane with a
    broad input note, never the full run."""
    repo, left, dev, head, merge = _tested_merge(
        tmp_path, {"Docs/note.md": "new"}, {"Docs/guide.md": "dev moved on"}
    )
    named = [arg for parent in (dev, head, left)[:parents] for arg in ("-p", parent)]
    # Two quoted lines: read as parents, they would make the root commit a merge.
    message = f"not a test merge\n\nparent {left}\nparent {dev}\n"
    tree = _git(repo, "rev-parse", f"{merge}^{{tree}}")
    sha = _git(repo, "commit-tree", tree, *named, "-m", message)

    outputs, plan = _run_policy(
        tmp_path, monkeypatch, capsys, **_dev_pr(left, head), sha=sha, cwd=repo
    )

    assert policy.tested_base(sha) is None
    assert outputs == {
        "full": False,
        "light": True,
        "ui": True,
        "targets": sorted(policy.BASE_TESTS),
        "light_shards": [1],
    }
    untrusted = f"No trustworthy change range: {sha} is not a two-parent merge"
    _noted(plan, untrusted)
    assert plan["broad"] == [untrusted] and plan["ui_reason"] == untrusted
    assert "range" not in plan
    with pytest.raises(ValueError, match="immutable commit SHAs"):
        policy.tested_base("HEAD")


def test_an_untrusted_range_still_defers_the_ui_lane_while_queued_behind_dev(
    tmp_path, monkeypatch, capsys
):
    """The UI lane an untrusted range adds is still subject to dev's
    behind-PR deferral (PR #3997): with MERGE_QUEUE=on and the PR head behind
    dev, the queue's rebase runs the lane instead. The smoke set and the note
    stay."""
    repo, left, dev, head, merge = _tested_merge(
        tmp_path, {"Docs/note.md": "new"}, {"Docs/guide.md": "dev moved on"}
    )
    tree = _git(repo, "rev-parse", f"{merge}^{{tree}}")
    sha = _git(repo, "commit-tree", tree, "-p", head, "-m", "not a test merge")
    asked = []

    def behind(repo_name, base_ref, head_sha, token):
        asked.append((base_ref, head_sha))
        return True, "PR head is 1 commit(s) behind dev"

    monkeypatch.setattr(policy, "_pr_is_behind_base", behind)

    outputs, plan = _run_policy(
        tmp_path,
        monkeypatch,
        capsys,
        **_dev_pr(left, head),
        sha=sha,
        cwd=repo,
        env={"MERGE_QUEUE": "on", "GH_TOKEN": "tok"},
    )

    untrusted = f"No trustworthy change range: {sha} is not a two-parent merge"
    assert asked == [("dev", head)]
    assert outputs["light"] is True and outputs["ui"] is False
    assert outputs["targets"] == sorted(policy.BASE_TESTS)
    assert plan["broad"] == [untrusted]
    assert plan["ui_reason"].startswith("Deferred while MERGE_QUEUE=on")


@pytest.mark.parametrize("trusted", [True, False])
def test_the_full_label_adds_every_lane_to_the_pull_requests_own_selection(
    trusted, tmp_path, monkeypatch, capsys
):
    """TASK-60143: `ci:full` used to swap the PR's own selection for the full
    lanes. Those run fixed lists, so a changed test file no lane names ran
    nowhere: people added the label to be safer and got less. The label now
    only adds; an untrusted range still gets the lanes with its smoke set.

    With MERGE_QUEUE=on nothing is deferred and the compare API is not asked:
    the behind-PR rule is for the UI lane of a light run."""
    unlaned = "Tests/Notes/test_own.py"
    repo, left, dev, head, merge = _tested_merge(
        tmp_path,
        {unlaned: "def test_own(): pass", "tldw_chatbook/UI/own_screen.py": "x = 1"},
        {"Docs/guide.md": "dev moved on"},
    )
    if not trusted:
        tree = _git(repo, "rev-parse", f"{merge}^{{tree}}")
        merge = _git(repo, "commit-tree", tree, "-p", head, "-m", "not a test merge")
    where = {"sha": merge, "cwd": repo}

    plain, _ = _run_policy(
        tmp_path, monkeypatch, capsys, **_dev_pr(left, head), **where
    )
    monkeypatch.setattr(
        policy, "_pr_is_behind_base", lambda *_: pytest.fail("asked the compare API")
    )
    labelled, _ = _run_policy(
        tmp_path,
        monkeypatch,
        capsys,
        **_dev_pr(left, head, ["ci:full"]),
        **where,
        env={"MERGE_QUEUE": "on", "GH_TOKEN": "tok"},
    )

    assert (plain["full"], plain["light"], plain["ui"]) == (False, True, True)
    assert (unlaned in plain["targets"]) is trusted
    # `ui` stays off: the full tier runs the UI lane itself.
    assert labelled == {**plain, "full": True, "ui": False}


@pytest.mark.parametrize("depth,fetched", [(2, False), (1, True)])
def test_the_own_change_is_found_in_a_shallow_checkout(
    depth, fetched, tmp_path, monkeypatch
):
    """The preflight checkout has depth 2: the test merge and both its parents,
    so the range needs no fetch. At depth 1 the commit object still names the
    first parent, and that one commit is fetched. The base GitHub records lies
    further back and is never needed."""
    repo, left, dev, head, merge = _tested_merge(
        tmp_path, {"Docs/note.md": "new"}, {"Docs/guide.md": "dev moved on"}
    )
    _git(repo, "checkout", "-q", "-B", "tested")
    shallow = tmp_path / "shallow"
    clone = ["clone", "-q", f"--depth={depth}", "--branch", "tested"]
    _git(repo, *clone, repo.as_uri(), str(shallow))

    def has(commit):
        probe = ["git", "cat-file", "-e", f"{commit}^{{commit}}"]
        return subprocess.run(probe, cwd=shallow, capture_output=True).returncode == 0

    assert has(dev) is not fetched
    if not fetched:
        _git(shallow, "remote", "remove", "origin")  # any fetch would now fail
    monkeypatch.chdir(shallow)

    assert policy.tested_base(merge) == dev
    assert policy.changed_paths(dev, merge) == [("A", "Docs/note.md")]
    assert has(dev) and not has(left)
    assert has(head) is not fetched  # at depth 1 only the first parent is added
    assert _git(shallow, "rev-parse", "--is-shallow-repository") == "true"


def test_the_preflight_checkout_already_holds_the_test_merges_parents():
    """Depth 2 is the test merge and both its parents (0 is all history), so the
    range needs no fetch in the job that computes it."""
    steps = workflow("derived-artifacts.yml")["jobs"]["preflight"]["steps"]
    uses = [str(step.get("uses", "")) for step in steps]
    checkout = next(
        i for i, use in enumerate(uses) if use.startswith("actions/checkout@")
    )
    depth = steps[checkout].get("with", {}).get("fetch-depth", 1)
    assert depth == 0 or depth >= 2
    assert checkout < next(
        i for i, step in enumerate(steps) if step.get("id") == "tier"
    )


def test_a_dev_push_computes_no_change_range(tmp_path, monkeypatch, capsys):
    """The merged tree gets the smoke set, whatever the event's `before` says."""

    def never(*_):
        raise AssertionError("a dev push must not compute a change range")

    monkeypatch.setattr(policy, "tested_base", never)
    monkeypatch.setattr(policy, "changed_paths", never)

    outputs, plan = _run_policy(
        tmp_path,
        monkeypatch,
        capsys,
        event={"before": "a" * 40},
        kind="push",
        ref="refs/heads/dev",
        sha="b" * 40,
        cwd=tmp_path,
    )

    assert outputs == {
        "full": False,
        "light": True,
        "ui": False,
        "targets": policy.BASE_TESTS,
        "light_shards": [1],  # TASK-47841: the merged-dev smoke keeps one runner
    }
    assert plan["reason"] == "Merged dev smoke"
    assert "range" not in plan


runner_spec = importlib.util.spec_from_file_location(
    "run_light", ROOT / "scripts/ci/run_light.py"
)
runner = importlib.util.module_from_spec(runner_spec)
runner_spec.loader.exec_module(runner)


def test_light_job_installs_the_workers_its_runner_asks_for():
    """TASK-42628: run_light.py passes `-n 4` to Tests/CI, which needs xdist."""
    job = workflow("derived-artifacts.yml")["jobs"]["dev-light"]
    install = next(
        s for s in job["steps"] if s.get("name") == "Install smoke dependencies"
    )
    assert runner.CONTRACT_WORKERS == ["-n", "4"]
    assert "pytest-xdist" in install["run"].split()


def test_light_runner_gives_each_file_its_own_process_and_whole_files_win():
    """TASK-42521 review C1/M4: grouping is by file, and `f` beats `f::node`."""
    assert runner.plan(
        [
            "Tests/test_smoke.py",
            "Tests/UI/test_nav.py::test_a",
            "Tests/UI/test_nav.py::test_b",
            "Tests/Chat/test_x.py::test_c",
            "Tests/Chat/test_x.py",
        ]
    ) == [
        ["Tests/CI"],
        ["Tests/test_smoke.py"],
        ["Tests/UI/test_nav.py::test_a", "Tests/UI/test_nav.py::test_b"],
        ["Tests/Chat/test_x.py"],
    ]


@pytest.mark.parametrize("targets", [[], "Tests/x.py", ["../x.py"], ["Docs/x.py"], [3]])
def test_light_runner_refuses_a_missing_or_invalid_selection(targets):
    with pytest.raises(SystemExit, match="Refusing"):
        runner.plan(targets)


def test_light_runner_fails_on_any_red_file_and_warns_on_an_empty_one(
    monkeypatch, capsys
):
    """Review M1/M4: exit 5 warns and passes; any other non-zero fails, all reported."""
    canvas = "Tests/Backup_Recovery/test_canvas_recovery_validation.py"
    one_lineage = f"{canvas}::test_all_four_frozen_lineages_remain_accepted_and_migrate[81]"
    retry_tests = "Tests/Chat/test_console_failed_call_retry_ownership.py"
    hook_trace_tests = "Tests/Chat/test_console_hook_context_trace_component.py"
    trace_tests = "Tests/Chat/test_console_trace_action_calls.py"
    recovery_tests = "Tests/UI/test_console_trace_recovery_after_provider_error.py"
    native_journeys = "Tests/Chat/test_workflow_native_journeys.py"
    phase_wave = "Tests/Chat/test_workflow_phase_wave_native.py"
    controls = "Tests/UI/test_console_workflow_controls.py"
    scheduling = "Tests/Chat/test_console_workflow_scheduling.py"
    settings_parallel = [
        "Tests/UI/test_settings_advanced_disclosures.py",
        "Tests/UI/test_settings_connect_key_rows.py",
        "Tests/UI/test_settings_connect_rows.py",
        "Tests/UI/test_settings_connect_tab_budget.py",
        "Tests/UI/test_settings_state_line_unsaved_count.py",
    ]
    codes = {
        "Tests/CI": 0,
        "Tests/a.py": 5,
        "Tests/b.py": 1,
        "Tests/c.py": 2,
        canvas: 1,
        one_lineage: 0,
        retry_tests: 0,
        hook_trace_tests: 0,
        trace_tests: 0,
        recovery_tests: 0,
        native_journeys: 0,
        phase_wave: 1,
        controls: 2,
        scheduling: 0,
        **{path: 0 for path in settings_parallel},
    }
    calls = []

    def fake_run(argv):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, codes[argv[3]])

    monkeypatch.setenv(
        "CI_TEST_TARGETS",
        json.dumps(
            [
                "Tests/a.py",
                "Tests/b.py",
                "Tests/c.py",
                canvas,
                retry_tests,
                hook_trace_tests,
                trace_tests,
                recovery_tests,
                native_journeys,
                phase_wave,
                controls,
                *settings_parallel,
                scheduling,
            ]
        ),
    )
    assert runner.main(run=fake_run) == 1
    out = capsys.readouterr().out
    assert "::warning::Tests/a.py collected no tests" in out
    assert f"Failed: Tests/b.py, Tests/c.py, {canvas}, {phase_wave}, {controls}" in out
    assert all(argv[-2:] == ["--timeout=180", "--tb=short"] for argv in calls)
    parallel = [argv for argv in calls if "-n" in argv]
    assert [argv[3] for argv in parallel] == [
        "Tests/CI",
        canvas,
        retry_tests,
        hook_trace_tests,
        trace_tests,
        recovery_tests,
        native_journeys,
        phase_wave,
        controls,
        *settings_parallel,
        scheduling,
    ]
    assert all(argv[4:6] == ["-n", "4"] for argv in parallel[:-1])
    assert parallel[-1][4:6] == ["-n", "2"]
    one_scheduled_case = (
        f"{scheduling}::test_actual_foreign_finish_notifies_same_armed_workflow_event"
    )
    codes[one_scheduled_case] = 0
    monkeypatch.setenv(
        "CI_TEST_TARGETS", json.dumps(["Tests/a.py", one_lineage, one_scheduled_case])
    )
    assert runner.main(run=fake_run) == 0
    assert [argv[3:] for argv in calls[-2:]] == [
        [node, "--timeout=180", "--tb=short"]
        for node in (one_lineage, one_scheduled_case)
    ]


@pytest.mark.parametrize(
    "suite",
    [
        "Tests/Architecture/test_backup_owner_inventory.py",
        "Tests/Backup_Recovery/test_home_citation_retirement.py",
        "Tests/Chat/test_workflow_activity_admission.py",
        "Tests/UI/test_console_workflow_navigation.py",
    ],
)
def test_light_workers_apply_to_the_qualified_whole_file_only(monkeypatch, suite):
    calls = []

    def run(argv):
        calls.append(argv[3:])
        return subprocess.CompletedProcess(argv, 1 if argv[3] == suite else 0)

    later = "Tests/test_smoke.py"
    monkeypatch.setenv("CI_TEST_TARGETS", json.dumps([suite, later]))
    assert runner.main(run=run) == 1
    assert calls[1:] == [
        [suite, "-n", "4", "--timeout=180", "--tb=short"],
        [later, "--timeout=180", "--tb=short"],
    ]

    node = f"{suite}::test_selected_case"
    monkeypatch.setenv("CI_TEST_TARGETS", json.dumps([node]))
    assert runner.main(run=run) == 0
    assert calls[-1] == [node, "--timeout=180", "--tb=short"]


def test_light_job_runs_the_tested_runner_with_the_lanes_plugin_setup():
    job = workflow("derived-artifacts.yml")["jobs"]["dev-light"]
    step = next(
        s
        for s in job["steps"]
        if s.get("name") == "Run CI contracts and selected smoke tests"
    )
    assert step["run"].strip() == "python scripts/ci/run_light.py"
    assert "PYTEST_DISABLE_PLUGIN_AUTOLOAD" not in step.get("env", {})


def test_light_job_is_a_matrix_the_preflight_sizes():
    """TASK-47841: preflight sizes the smoke matrix and each job takes its share."""
    jobs = workflow("derived-artifacts.yml")["jobs"]
    job = jobs["dev-light"]
    assert jobs["preflight"]["outputs"]["light_shards"] == (
        "${{ steps.tier.outputs.light_shards }}"
    )
    assert job["strategy"] == {
        "fail-fast": False,
        "matrix": {"shard": "${{ fromJSON(needs.preflight.outputs.light_shards) }}"},
    }
    assert "max-parallel" not in job["strategy"]
    step = next(
        s
        for s in job["steps"]
        if s.get("name") == "Run CI contracts and selected smoke tests"
    )
    assert step["env"]["LIGHT_SHARD"] == "${{ strategy.job-index }}"
    assert step["env"]["LIGHT_SHARDS"] == "${{ strategy.job-total }}"


@pytest.mark.parametrize(
    ("files", "shards"),
    [(0, [1]), (8, [1]), (9, [1, 2]), (17, [1, 2]), (18, [1, 2, 3]), (27, [1, 2, 3, 4])],
)
def test_light_shards_hold_nine_files_each_tests_ci_included(files, shards):
    """TASK-47841: a shard per LIGHT_SHARD_FILES files, so a small PR keeps one runner."""
    targets = [f"Tests/test_{n}.py" for n in range(files)]
    assert policy.LIGHT_SHARD_FILES == 9
    assert policy.light_shards(targets) == shards
    # Node ids of one file are one file, as run_light.py runs them.
    nodes = [f"{target}::test_{n}" for target in targets for n in range(3)]
    assert policy.light_shards(nodes) == shards
    assert policy.light_shards(policy.BASE_TESTS) == [1]


def test_light_runner_deals_every_file_to_exactly_one_shard(monkeypatch):
    """TASK-47841: the shards together run the selection once; Tests/CI in the first."""
    targets = [f"Tests/test_{n}.py" for n in range(9)]
    targets += ["Tests/UI/test_nav.py::test_a", "Tests/UI/test_nav.py::test_b"]
    monkeypatch.setenv("CI_TEST_TARGETS", json.dumps(targets))
    groups = runner.plan(targets)
    for total in (1, 2, 3, 11):
        dealt = []
        for index in range(total):
            calls = []

            def fake_run(argv, calls=calls):
                calls.append(argv)
                return subprocess.CompletedProcess(argv, 0)

            monkeypatch.setenv("LIGHT_SHARD", str(index))
            monkeypatch.setenv("LIGHT_SHARDS", str(total))
            assert runner.main(run=fake_run) == 0
            assert calls, (index, total)
            # The nodes before the workers (`-n 4`) and the timeout flags.
            shard = [
                argv[3 : argv.index("-n") if "-n" in argv else argv.index("--timeout=180")]
                for argv in calls
            ]
            assert (["Tests/CI"] in shard) is (index == 0)
            dealt += shard
        assert sorted(dealt) == sorted(groups)


@pytest.mark.parametrize(
    ("index", "total"), [("1", "1"), ("-1", "2"), ("0", "0"), ("x", "2"), ("0", "")]
)
def test_light_runner_refuses_a_shard_it_cannot_run(index, total, monkeypatch):
    """TASK-47841: a bad index would run nothing and pass, so the job fails."""
    monkeypatch.setenv("CI_TEST_TARGETS", json.dumps(["Tests/test_smoke.py"]))
    monkeypatch.setenv("LIGHT_SHARD", index)
    monkeypatch.setenv("LIGHT_SHARDS", total)
    with pytest.raises(SystemExit, match="Refusing an invalid smoke shard"):
        runner.main(run=lambda argv: pytest.fail(f"ran {argv}"))


def test_application_code_with_its_own_schema_is_noted(tmp_path):
    """Review I2: feature modules that create or version SQLite tables."""
    root = _tree(tmp_path, [])
    feature = root / "tldw_chatbook/Feature"
    feature.mkdir(parents=True)
    (feature / "repository.py").write_text('SQL = "CREATE TABLE things (id INTEGER)"\n')
    (feature / "view.py").write_text("def render():\n    return 1\n")
    _noted(
        policy.select_changes([("M", "tldw_chatbook/Feature/repository.py")], root),
        "Schema code: tldw_chatbook/Feature/repository.py",
    )
    assert not _held(
        policy.select_changes([("M", "tldw_chatbook/Feature/view.py")], root)
    )


def test_changed_test_data_runs_the_tests_that_read_it(tmp_path):
    """Review M3: a data file selects the test files that name it."""
    root = _tree(
        tmp_path,
        {
            "Tests/UI/shortfall.tsv": "",
            "Tests/UI/test_reader.py": 'DATA = "shortfall.tsv"\n',
            "Tests/UI/test_other.py": "",
        },
    )
    plan = policy.select_changes([("M", "Tests/UI/shortfall.tsv")], root)
    assert not plan["full"]
    assert "Tests/UI/test_reader.py" in plan["targets"]
    assert "Tests/UI/test_other.py" not in plan["targets"]


def test_importers_are_found_through_parentheses_and_transitively(tmp_path):
    """Review N1: multi-line imports and importers of importers both count."""
    root = _tree(
        tmp_path,
        {
            "Tests/Sync/test_base.py": "",
            "Tests/Plugins/test_paren.py": "from Tests.Sync import (\n    test_base as suite,\n)\n",
            "Tests/Chat/test_rig.py": "from Tests.Sync.test_base import Recorder\n",
            "Tests/Chat/test_caller.py": "from Tests.Chat.test_rig import rig\n",
        },
    )
    plan = policy.select_changes([("M", "Tests/Sync/test_base.py")], root)
    assert {
        "Tests/Plugins/test_paren.py",
        "Tests/Chat/test_rig.py",
        "Tests/Chat/test_caller.py",
    } <= set(plan["targets"])


def test_importers_are_resolved_by_module_path_not_by_name(tmp_path):
    """Review I1: a same-named module elsewhere, and prose, are not importers."""
    target = "Tests/UI/test_dup.py"
    files = {target: "", "Tests/Chat/test_dup.py": ""}
    # The Chat module's importers sort first and name the same stem.
    for n in range(policy.IMPORTER_CAP + 1):
        files[f"Tests/Chat/test_c{n}.py"] = "from Tests.Chat.test_dup import X\n"
    importers = {
        "Tests/UI/test_abs.py": "import Tests.UI.test_dup\n",
        "Tests/UI/test_from_pkg.py": "from Tests.UI import (\n    other,\n    test_dup,\n)\n",
        "Tests/UI/test_from_mod.py": "def f():\n    from Tests.UI.test_dup import Y\n",
        "Tests/UI/test_rel.py": "from .test_dup import Z\n",
        "Tests/UI/test_rel_pkg.py": "from . import test_dup\n",
        "Tests/UI/test_bare.py": "from test_dup import W\n",  # beside it
        "Tests/UI/test_broken.py": "def (:\n    test_dup\n",  # does not parse: counts
    }
    files.update(importers)
    files["Tests/UI/test_prose.py"] = '"""Mirrors test_dup."""\nimport test_dup_extra\n'
    files["Tests/Other/test_bare.py"] = "from test_dup import W\n"  # not beside it
    root = _tree(tmp_path, files)
    plan = policy.select_changes([("M", target)], root)
    assert _sampled(plan, target) == set(importers)
    assert plan["reason"] == (
        "Sanity checks; nightly and release runs are the broad gates"
    )


def test_a_child_script_embedded_as_a_string_imports_too(tmp_path):
    """Round 2: tests that run a child script load what the script imports."""
    rig = "Tests/fixture_runner.py"
    importers = {
        # A plain importer too, so the name fallback for unimported helpers
        # never runs: the child scripts must be resolved as imports.
        "Tests/UI/test_code.py": "from Tests.fixture_runner import owner\n",
        "Tests/UI/test_child.py": (
            "SCRIPT = '''\nimport sys\nfrom Tests.fixture_runner import owner\n'''\n"
        ),
        # A template with placeholders does not parse whole: its import lines count.
        "Tests/UI/test_template.py": (
            'CHILD = """\nsys.path.insert(0, {repo!r})\n'
            'from Tests.fixture_runner import owner\n"""\n'
        ),
        "Tests/UI/test_fragments.py": (
            'CODE = "import os; " "from Tests.fixture_runner import owner; owner()"\n'
        ),
    }
    files = {rig: "", **importers}
    files["Tests/UI/test_prose.py"] = (
        '"""From the fixture_runner docs: import none."""\n'
    )
    root = _tree(tmp_path, files)
    assert _sampled(policy.select_changes([("M", rig)], root)) == set(importers)


def test_an_unrunnable_or_helper_importer_takes_no_sample_slot(tmp_path):
    """Review I2/M3(b): the search counts runnable test files only."""
    base = "Tests/Chat/test_base.py"
    imports = "from Tests.Chat.test_base import X\n"
    users = [f"Tests/Chat/test_u{n}.py" for n in range(policy.IMPORTER_CAP + 1)]
    root = _tree(
        tmp_path,
        {
            base: "",
            "Tests/Chat/test_deselected.py": imports,
            **dict.fromkeys(users, imports),
        },
    )
    _lane_workflow(
        root,
        {
            "pr-fast-lane": [
                "pytest Tests/Chat "
                '"--deselect=Tests/Chat/test_deselected.py::test_known_red"'
            ]
        },
    )
    plan = policy.select_changes([("M", base)], root)
    assert _sampled(plan, base) == set(users[: policy.IMPORTER_CAP])
    assert (
        f"sampled 8 of 9+ importers of {base} a PR lane runs,"
        " skipping 1 the light job cannot run" in plan["reason"]
    )
    # Nine helpers that sort first: their importers fill the sample instead.
    rig = "Tests/Core/base_rig.py"
    files = {rig: ""}
    for n in range(policy.IMPORTER_CAP + 1):
        files[f"Tests/Core/a_rig_{n}.py"] = "from Tests.Core.base_rig import X\n"
        files[f"Tests/Core/test_user_{n}.py"] = f"from Tests.Core.a_rig_{n} import X\n"
    root = _laned(_tree(tmp_path / "helpers", files), "Tests/Core")
    plan = policy.select_changes([("M", rig)], root)
    assert len(_sampled(plan)) == policy.IMPORTER_CAP


def test_a_tests_ci_importer_runs_anyway_and_is_not_counted(tmp_path):
    """Review M3(c): Tests/CI runs whole, so it takes no slot from the sample."""
    base = "Tests/UI/test_base.py"
    imports = "from Tests.UI.test_base import X\n"
    users = [f"Tests/UI/test_u{n}.py" for n in range(policy.IMPORTER_CAP)]
    only_ci = "Tests/UI/test_only_ci.py"
    files = {base: "", only_ci: "", "Tests/CI/test_ci_user.py": imports}
    files.update(dict.fromkeys(users, imports))
    files["Tests/CI/test_ci_only_user.py"] = "from Tests.UI.test_only_ci import X\n"
    root = _tree(tmp_path, files)
    plan = policy.select_changes([("M", base)], root)
    assert _sampled(plan, base) == set(users)
    assert (
        plan["reason"] == "Sanity checks; nightly and release runs are the broad gates"
    )
    plan = policy.select_changes([("M", only_ci)], root)
    assert not plan["full"]
    assert plan["reason"] == (
        f"Sanity checks; Tests/CI covers {only_ci}; nightly and release runs are the broad gates"
    )
    # Sampling with Tests/CI laned, as on dev: the CI importer (it sorts first)
    # still takes no place among the nine the search counts.
    ninth = "Tests/UI/test_u_last.py"
    (root / ninth).write_text(imports)
    _laned(root, "Tests/CI", "Tests/UI")
    plan = policy.select_changes([("M", base)], root)
    assert _sampled(plan, base) == set(users)
    assert f"sampled 8 of 9+ importers of {base} a PR lane runs" in plan["reason"]


def test_the_search_is_breadth_first(tmp_path):
    """Review M3(d): the first helper's importers come before the second's."""
    rig = "Tests/Core/base_rig.py"
    imports = "from Tests.Core.base_rig import X\n"
    direct = [f"Tests/Core/test_d{n}.py" for n in range(4)]
    files = {rig: "", "Tests/Core/a_rig.py": imports, "Tests/Core/b_rig.py": imports}
    files.update(dict.fromkeys(direct, imports))
    for helper in ("a", "b"):
        for n in range(policy.IMPORTER_CAP):
            files[f"Tests/Core/test_v{helper}{n}.py"] = (
                f"from Tests.Core.{helper}_rig import X\n"
            )
    root = _laned(_tree(tmp_path, files), "Tests/Core")
    plan = policy.select_changes([("M", rig)], root)
    assert _sampled(plan) == {*direct, *(f"Tests/Core/test_va{n}.py" for n in range(4))}


def test_a_data_file_samples_its_readers_and_a_reading_helpers_importers(tmp_path):
    """Review I2/M3(a): heavy readers are skipped and noted; something must run."""
    data = "Tests/UI/golden.json"
    reads = 'DATA = "golden.json"\n'
    files = {
        data: "{}",
        "Tests/UI/loader.py": reads,
        "Tests/UI/test_library_shell.py": reads,
        "Tests/UI/test_reader.py": reads,
        "Tests/Chat/test_uses_loader.py": "from Tests.UI.loader import DATA\n",
        "Tests/UI/heavy_only.tsv": "",
        "Tests/UI/orphan.tsv": "",
        "Tests/UI/orphan_rig.py": 'DATA = "orphan.tsv"\n',
    }
    files["Tests/UI/test_library_shell.py"] += 'MORE = "heavy_only.tsv"\n'
    root = _tree(tmp_path, files)
    # As on dev: a PR lane runs the reader, and a push job the heavy file.
    _lane_workflow(
        root,
        {"pr-fast-lane": ["pytest Tests/UI/test_reader.py"]},
        other="pytest Tests/UI/test_library_shell.py",
    )
    plan = policy.select_changes([("M", data)], root)
    assert _sampled(plan) == {
        "Tests/UI/test_reader.py",
        "Tests/Chat/test_uses_loader.py",
    }
    assert (
        f"sampled 2 of 2 readers of {data}, skipping 1 the light job cannot run"
        in plan["reason"]
    )
    plan = policy.select_changes([("M", "Tests/UI/heavy_only.tsv")], root)
    _noted(
        plan,
        "Only the full run reaches the laned dependents of Tests/UI/heavy_only.tsv:"
        " Tests/UI/test_library_shell.py",
    )
    assert _sampled(plan) == set()
    # A helper nothing imports: nothing runs anywhere, so broad adds nothing.
    plan = policy.select_changes([("M", "Tests/UI/orphan.tsv")], root)
    assert _sampled(plan) == set()
    assert "no test file depends on Tests/UI/orphan.tsv;" in plan["reason"]


def test_the_cap_is_shared_in_turn_and_the_notes_follow_the_cut(tmp_path):
    """Review M1: per-module notes after the 20-file cut; readers capped per file."""
    files = {}
    for m in "abc":
        files[f"Tests/M{m}/test_shared.py"] = ""
        for n in range(policy.IMPORTER_CAP + 1):
            files[f"Tests/M{m}/test_user_{n}.py"] = (
                f"from Tests.M{m}.test_shared import X\n"
            )
    small = [f"Tests/Md/test_user_{n}.py" for n in range(5)]
    files["Tests/Md/test_shared.py"] = ""
    files.update(dict.fromkeys(small, "from Tests.Md.test_shared import X\n"))
    root = _laned(_tree(tmp_path, files), "Tests/Ma", "Tests/Mb", "Tests/Mc")
    changes = [("M", f"Tests/M{m}/test_shared.py") for m in "abcd"]
    plan = policy.select_changes(changes, root)
    assert plan["reason"] == (
        "Sanity checks; 8 sampled files in all;"
        " sampled 3 of 9+ importers of Tests/Ma/test_shared.py a PR lane runs;"
        " sampled 3 of 9+ importers of Tests/Mb/test_shared.py a PR lane runs;"
        " sampled 2 of 9+ importers of Tests/Mc/test_shared.py a PR lane runs;"
        " nightly and release runs are the broad gates"
    )
    # The module under the cap runs all its importers, outside the 8-file budget.
    assert set(small) <= set(plan["targets"])
    assert len(_sampled(plan, *(c[1] for c in changes))) == 5 + 8
    readers = {
        f"Tests/A/test_reader_{n:02d}.py": 'P = "common.json"\n' for n in range(25)
    }
    users = {
        f"Tests/Z/test_user_{n}.py": "from Tests.Z.test_shared import X\n"
        for n in range(3)
    }
    root = _tree(
        tmp_path / "data",
        {"Tests/A/common.json": "{}", "Tests/Z/test_shared.py": "", **readers, **users},
    )
    _laned(root, "Tests/A")
    plan = policy.select_changes(
        [("M", "Tests/A/common.json"), ("M", "Tests/Z/test_shared.py")], root
    )
    assert _sampled(plan, "Tests/Z/test_shared.py") == {
        *sorted(readers)[: policy.IMPORTER_CAP],
        *users,
    }


def test_a_sample_holds_only_dependents_a_pr_lane_runs(tmp_path):
    """Round 3: unlaned files have no known health; the search goes past them."""
    base = "Tests/Mix/test_base.py"
    imports = "from Tests.Mix.test_base import X\n"
    unlaned = [f"Tests/Mix/test_a{n:02d}.py" for n in range(20)]
    laned = [f"Tests/Mix/zlaned/test_z{n}.py" for n in range(policy.IMPORTER_CAP + 1)]
    files = {base: "", **dict.fromkeys(unlaned + laned, imports)}
    root = _laned(_tree(tmp_path, files), "Tests/Mix/zlaned")
    plan = policy.select_changes([("M", base)], root)
    assert _sampled(plan, base) == set(laned[: policy.IMPORTER_CAP])
    assert plan["reason"] == (
        f"Sanity checks; sampled 8 of 9+ importers of {base} a PR lane runs,"
        " skipping 20+ no PR lane runs; nightly and release runs are the broad gates"
    )
    for extra in laned[3:]:
        (root / extra).unlink()
    plan = policy.select_changes([("M", base)], root)
    assert _sampled(plan, base) == set(laned[:3])
    assert (
        f"sampled 3 of 3 importers of {base} a PR lane runs, skipping 20 no PR lane runs"
        in plan["reason"]
    )


def test_noted_only_when_the_full_run_reaches_what_light_cannot(tmp_path):
    """Round 3: a laned dependent the light job cannot run, and none laned to run.
    TASK-43230: a note, not the broad run; under the cap the others still run."""
    base = "Tests/Mix/test_base.py"
    imports = "from Tests.Mix.test_base import X\n"
    unlaned = [f"Tests/Mix/test_u{n}.py" for n in range(policy.IMPORTER_CAP + 1)]
    deselected = "Tests/Mix/test_deselected.py"
    root = _tree(
        tmp_path, {base: "", deselected: imports, **dict.fromkeys(unlaned, imports)}
    )
    _lane_workflow(
        root,
        {"pr-fast-lane": [f'pytest {deselected} "--deselect={deselected}::test_red"']},
    )
    for users, ran in ((unlaned, set()), (unlaned[:3], set(unlaned[:3]))):
        for gone in set(unlaned) - set(users):  # sampling, then under the cap
            (root / gone).unlink()
        plan = policy.select_changes([("M", base)], root)
        _noted(
            plan,
            f"Only the full run reaches the laned dependents of {base}: {deselected}",
        )
        assert _sampled(plan, base) == ran
    # One laned file among them: light, and under the cap all of them run.
    (root / "Tests/Mix/zlaned").mkdir()
    (root / "Tests/Mix/zlaned/test_l.py").write_text(imports)
    _lane_workflow(
        root,
        {
            "pr-fast-lane": [
                f'pytest {deselected} "--deselect={deselected}::test_red"',
                "pytest Tests/Mix/zlaned",
            ]
        },
    )
    plan = policy.select_changes([("M", base)], root)
    assert _sampled(plan, base) == {*unlaned[:3], "Tests/Mix/zlaned/test_l.py"}
    assert "skipping 1 the light job cannot run" in plan["reason"]


def test_no_pr_lane_runs_any_dependent_stays_light_and_says_so(tmp_path):
    """Round 3: broad would run none of them either; only the release run does."""
    base = "Tests/Mix/test_base.py"
    users = [f"Tests/Mix/test_u{n}.py" for n in range(policy.IMPORTER_CAP + 1)]
    root = _tree(
        tmp_path,
        {base: "", **dict.fromkeys(users, "from Tests.Mix.test_base import X\n")},
    )
    plan = policy.select_changes([("M", base)], root)
    assert _sampled(plan, base) == set()
    assert plan["reason"] == (
        f"Sanity checks; no PR lane runs a dependent of {base};"
        " only the release run covers its 9 test files;"
        " nightly and release runs are the broad gates"
    )


def test_a_helper_run_by_path_or_module_name_has_its_runners_as_readers(tmp_path):
    """Round 4 (I-A): a child process or spec-loaded helper nothing imports."""
    child = "Tests/Z/child_proc.py"
    module = "Tests/Z/child_mod.py"
    files = {
        child: "print('hi')\n",
        module: "print('hi')\n",
        "Tests/Z/unnamed_rig.py": "",
        "Tests/Z/test_runs_child.py": (
            "import subprocess, sys\nfrom pathlib import Path\n\n\ndef test_x():\n"
            "    subprocess.run([sys.executable, str(Path(__file__).with_name("
            "'child_proc.py'))])\n"
        ),
        "Tests/Y/test_runs_module.py": (
            "CMD = ['python', '-m', 'Tests.Z.child_mod']\n"
        ),
    }
    root = _tree(tmp_path, files)
    plan = policy.select_changes([("M", child)], root)
    assert _sampled(plan) == {"Tests/Z/test_runs_child.py"}
    plan = policy.select_changes([("D", module)], root)
    assert _sampled(plan) == {"Tests/Y/test_runs_module.py"}
    plan = policy.select_changes([("M", "Tests/Z/unnamed_rig.py")], root)
    assert not plan["full"] and _sampled(plan) == set()
    assert "nothing imports or names Tests/Z/unnamed_rig.py" in plan["reason"]


def test_a_helper_a_conftest_loads_by_path_is_noted(tmp_path):
    """Round 4 (I-A, AC #8): a conftest loads it with spec_from_file_location."""
    files = {
        "Tests/Perf/conftest.py": (
            "import importlib.util\nfrom pathlib import Path\n\n\ndef load():\n"
            "    p = Path(__file__).with_name('ratchet.py')\n"
            "    return importlib.util.spec_from_file_location('r', p)\n"
        ),
        "Tests/Perf/ratchet.py": "",
        "Tests/Perf/test_budget.py": "",
    }
    root = _tree(tmp_path, files)
    plan = policy.select_changes([("M", "Tests/Perf/ratchet.py")], root)
    _noted(
        plan, "Named at conftest time by Tests/Perf/conftest.py: Tests/Perf/ratchet.py"
    )
    real = "Tests/Performance/boot_budget_ratchet.py"
    plan = policy.select_changes([("M", real)], ROOT)
    _noted(plan, f"Named at conftest time by Tests/Performance/conftest.py: {real}")


def test_data_a_conftest_names_only_by_a_common_file_name_stays_light(tmp_path):
    """Round 4 (M-D): a zip member "README.md" is not every fixture README."""
    files = {
        "Tests/Books/conftest.py": 'MEMBER = "README.md"\nGOLDEN = "pack/golden.json"\n',
        "Tests/Books/fixtures/pack/README.md": "",
        "Tests/Books/fixtures/pack/golden.json": "",
        "Tests/Books/test_reader.py": 'DATA = "README.md"\n',
    }
    root = _tree(tmp_path, files)
    plan = policy.select_changes([("M", "Tests/Books/fixtures/pack/README.md")], root)
    assert not plan["full"] and _sampled(plan) == {"Tests/Books/test_reader.py"}
    plan = policy.select_changes([("M", "Tests/Books/fixtures/pack/golden.json")], root)
    _noted(
        plan,
        "Named at conftest time by Tests/Books/conftest.py:"
        " Tests/Books/fixtures/pack/golden.json",
    )


def test_data_a_conftest_loaded_helper_reads_is_noted(tmp_path):
    """Round 4 (M-C N6): the helper reads it at conftest time, like the conftest."""
    files = {
        "Tests/conftest.py": "from Tests.fixtures import doubles\n",
        "Tests/fixtures/doubles.py": 'GOLDEN = "golden.json"\n',
        "Tests/fixtures/golden.json": "{}",
    }
    root = _tree(tmp_path, files)
    plan = policy.select_changes([("M", "Tests/fixtures/golden.json")], root)
    _noted(
        plan,
        "Named at conftest time by Tests/fixtures/doubles.py: Tests/fixtures/golden.json",
    )


def test_a_package_init_has_the_packages_own_files_as_dependents(tmp_path):
    """Round 4 (M-C N7, N8): they load it without naming it."""
    files = {
        "Tests/Pkg/__init__.py": "",
        "Tests/Pkg/test_in.py": "",
        "Tests/Pkg/sub/__init__.py": "",
        "Tests/Pkg/sub/test_deep.py": "",
        "Tests/Other/test_out.py": "from Tests.Pkg import thing\n",
        "Tests/Other/test_unrelated.py": "# Pkg mentioned\n",
    }
    root = _tree(tmp_path, files)
    plan = policy.select_changes([("M", "Tests/Pkg/__init__.py")], root)
    assert _sampled(plan) == {
        "Tests/Pkg/test_in.py",
        "Tests/Pkg/sub/test_deep.py",
        "Tests/Other/test_out.py",
    }


def test_under_the_cap_counts_runnable_dependents_not_all_of_them(tmp_path):
    """Round 4 (M-C N10): 8 runnable plus 1 the light job cannot run all fit."""
    base = "Tests/UI/test_base.py"
    imports = "from Tests.UI.test_base import X\n"
    users = [f"Tests/UI/test_u{n}.py" for n in range(policy.IMPORTER_CAP)]
    files = {base: "", "Tests/UI/test_library_shell.py": imports}
    files.update(dict.fromkeys(users, imports))
    root = _tree(tmp_path, files)
    plan = policy.select_changes([("M", base)], root)
    assert _sampled(plan, base) == set(users)
    assert (
        f"sampled 8 of 8 importers of {base}, skipping 1 the light job cannot run"
        in plan["reason"]
    )


def test_the_sample_budget_never_takes_the_total_past_twenty(tmp_path):
    """Round 4 (M-C N16): 18 own files leave 2 slots for the 8-file budget."""
    own = [f"Tests/Own/test_f{n:02d}.py" for n in range(policy.LIGHT_FILE_CAP - 2)]
    shared = "Tests/Mix/test_shared.py"
    users = [f"Tests/Mix/test_u{n}.py" for n in range(policy.IMPORTER_CAP + 1)]
    files = {**dict.fromkeys(own, ""), shared: ""}
    files.update(dict.fromkeys(users, "from Tests.Mix.test_shared import X\n"))
    root = _laned(_tree(tmp_path, files), "Tests/Mix")
    plan = policy.select_changes([("M", f) for f in [*own, shared]], root)
    assert len(_sampled(plan)) == policy.LIGHT_FILE_CAP
    assert plan["reason"].startswith("Sanity checks; cut to 20 test files;")


def test_a_blocked_change_keeps_a_laned_dependent_ahead_of_the_cut(tmp_path):
    """Rounds 4-5 (M-A, m5): its first laned dependent goes ahead of the PR's own
    overflow; only with no slot left at all does the plan note it (TASK-43230:
    it used to go broad)."""
    files = {f"Tests/Own/test_f{n:02d}.py": "" for n in range(policy.LIGHT_FILE_CAP)}
    files["Tests/Q/rig.py"] = ""
    files["Tests/Q/test_laned.py"] = "from Tests.Q.rig import X\n"
    files["Tests/Q/test_push.py"] = "from Tests.Q.rig import X\n"
    root = _tree(tmp_path, files)
    _lane_workflow(
        root,
        {"pr-fast-lane": ["pytest Tests/Q/test_laned.py"]},
        other="pytest Tests/Q/test_push.py",
    )
    own = [("M", f) for f in files if f.startswith("Tests/Own/")]
    plan = policy.select_changes([*own, ("M", "Tests/Q/rig.py")], root)
    assert not plan["full"] and "Tests/Q/test_laned.py" in plan["targets"]
    assert "not running the PR's own Tests/Own/test_f19.py" in plan["reason"]
    # K6: the laned dependent is one of the PR's own files past the cut.
    files = {
        f"Tests/Own/test_f{n:02d}.py": "" for n in range(policy.LIGHT_FILE_CAP + 1)
    }
    files["Tests/Own/test_f20.py"] = "from Tests.Q.rig import X\n"
    files["Tests/Q/rig.py"] = ""
    files["Tests/Q/test_push.py"] = "from Tests.Q.rig import X\n"
    root = _tree(tmp_path / "k6", files)
    _lane_workflow(
        root,
        {"pr-fast-lane": ["pytest Tests/Own"]},
        other="pytest Tests/Q/test_push.py",
    )
    own = [("M", f) for f in files if f.startswith("Tests/Own/")]
    plan = policy.select_changes([*own, ("M", "Tests/Q/rig.py")], root)
    assert not plan["full"] and "Tests/Own/test_f20.py" in plan["targets"]
    # 21 blocked changes for 20 slots: the last has nothing laned left: noted.
    files, laned_files, pushed = {}, [], []
    for n in range(policy.LIGHT_FILE_CAP + 1):
        files[f"Tests/B{n:02d}/rig.py"] = ""
        for kind, bucket in (("laned", laned_files), ("push", pushed)):
            name = f"Tests/B{n:02d}/test_{kind}.py"
            files[name] = f"from Tests.B{n:02d}.rig import X\n"
            bucket.append(name)
    root = _tree(tmp_path / "many", files)
    _lane_workflow(
        root,
        {"pr-fast-lane": ["pytest " + " ".join(laned_files)]},
        other="pytest " + " ".join(pushed),
    )
    rigs = [("M", f) for f in files if f.endswith("/rig.py")]
    plan = policy.select_changes(rigs, root)
    _noted(
        plan,
        "Only the full run reaches the laned dependents of Tests/B20/rig.py:"
        " Tests/B20/test_push.py",
    )
    assert len(_sampled(plan)) == policy.LIGHT_FILE_CAP
    # Nine sampled modules share 8 slots: the one with a blocked dependent picks first.
    files, lane_files = {}, []
    for m in range(9):
        files[f"Tests/M{m}/test_shared.py"] = ""
        for n in range(policy.IMPORTER_CAP + 1):
            files[f"Tests/M{m}/test_user_{n}.py"] = (
                f"from Tests.M{m}.test_shared import X\n"
            )
            lane_files.append(f"Tests/M{m}/test_user_{n}.py")
    files["Tests/M8/test_push_only.py"] = "from Tests.M8.test_shared import X\n"
    root = _tree(tmp_path / "nine", files)
    _lane_workflow(
        root,
        {"pr-fast-lane": ["pytest " + " ".join(lane_files)]},
        other="pytest Tests/M8/test_push_only.py",
    )
    plan = policy.select_changes(
        [("M", f"Tests/M{m}/test_shared.py") for m in range(9)], root
    )
    assert not plan["full"] and "Tests/M8/test_user_0.py" in plan["targets"]
    # The blocked change's lead counts toward the 8 sampled files.
    shared = [f"Tests/M{m}/test_shared.py" for m in range(9)]
    assert len(_sampled(plan, *shared)) == policy.IMPORTER_CAP


def test_the_input_order_of_changes_does_not_matter(tmp_path):
    """Round 4 (nit): the same changes in any order give the same plan."""
    files = {}
    for m in "abc":
        files[f"Tests/M{m}/test_shared.py"] = ""
        for n in range(policy.IMPORTER_CAP + 1):
            files[f"Tests/M{m}/test_user_{n}.py"] = (
                f"from Tests.M{m}.test_shared import X\n"
            )
    root = _laned(_tree(tmp_path, files), "Tests/Ma", "Tests/Mb", "Tests/Mc")
    changes = [("M", f"Tests/M{m}/test_shared.py") for m in "abc"]
    assert policy.select_changes(changes, root) == policy.select_changes(
        changes[::-1], root
    )


def test_a_late_broad_input_is_noted_and_the_prs_own_test_still_runs(tmp_path):
    """Round 4 (M-B) kept the search behind the cheap reasons for the full run.
    TASK-43230: there is no full run to skip to, so a late pyproject.toml is
    noted and the PR's own test file still runs."""
    root = _tree(tmp_path, {"Tests/UI/test_x.py": ""})
    for late in (
        "pyproject.toml",
        "requirements-dev.txt",
        "tldw_chatbook/DB/migrations/x.sql",
    ):
        plan = policy.select_changes([("M", "Tests/UI/test_x.py"), ("M", late)], root)
        assert _held(plan) and late in plan["reason"]
        assert "Tests/UI/test_x.py" in plan["targets"]


def test_every_broad_input_is_noted_and_a_long_list_is_shortened(tmp_path):
    """TASK-43230: one note per input, first reason per path, at most five."""
    root = _tree(tmp_path, [])
    late = [f".github/workflows/w{n}.yml" for n in range(policy.BROAD_NOTES + 2)]
    plan = policy.select_changes([("M", path) for path in late], root)
    for path in late[: policy.BROAD_NOTES]:
        _noted(plan, f"CI, build or test configuration: {path}")
    assert late[-1] not in plan["reason"]
    assert "; ... and 2 more broad inputs;" in plan["reason"]
    assert plan["targets"] == sorted(policy.BASE_TESTS)


def test_a_docstring_showing_an_import_is_not_an_import(tmp_path):
    """Round 4 (nit): only a child script's imports count, not usage prose."""
    files = {
        "Tests/Z/rig.py": "",
        "Tests/Z/test_user.py": "from Tests.Z.rig import X\n",
    }
    files["Tests/A/test_docs.py"] = '"""Usage:\n\n    from Tests.Z.rig import X\n"""\n'
    root = _tree(tmp_path, files)
    plan = policy.select_changes([("M", "Tests/Z/rig.py")], root)
    assert _sampled(plan) == {"Tests/Z/test_user.py"}


def test_a_long_reason_is_shortened(tmp_path):
    """Round 4 (nit): a 400-module PR must not print a 53 KB reason."""
    own = [f"Tests/Own/test_f{n:02d}.py" for n in range(policy.LIGHT_FILE_CAP + 7)]
    rigs = [f"Tests/Rig/rig_{n:02d}.py" for n in range(12)]
    root = _tree(tmp_path, {**dict.fromkeys(own, ""), **dict.fromkeys(rigs, "")})
    plan = policy.select_changes([("M", f) for f in [*own, *rigs]], root)
    reason = plan["reason"]
    assert "not running the PR's own Tests/Own/test_f20.py" in reason
    assert ", ... and 2 more" in reason
    assert "... and 3 more notes" in reason


def test_a_file_name_inside_a_longer_name_is_not_a_reader(tmp_path):
    """Round 5 (m1): `guard.py` is not named by `test_focus_guard.py`; a helper's
    precise readers win over bare-name ones."""
    guard = "Tests/Plugins/fixtures/cursor/guard.py"
    files = {
        guard: "",
        "Tests/Plugins/test_adapters.py": 'GUARD = FIXTURES / "cursor" / "guard.py"\n',
        "Tests/UI/test_focus_guard.py": "",
        # It also has the word "guard", so the word index offers it as a reader.
        "Tests/UI/test_lists.py": (
            'FILES = ["test_focus_guard.py", "settings_quit_guard.py"]  # guard\n'
        ),
    }
    root = _tree(tmp_path, files)
    assert _sampled(policy.select_changes([("M", guard)], root)) == {
        "Tests/Plugins/test_adapters.py"
    }
    (root / "Tests/Plugins/test_precise.py").write_text(
        'P = "fixtures/cursor/guard.py"\n'
    )
    assert _sampled(policy.select_changes([("M", guard)], root)) == {
        "Tests/Plugins/test_precise.py"
    }


def test_a_conftest_literal_must_end_the_data_path(tmp_path):
    """Round 5 (m2): `skills/audit/SKILL.md` is not every `audit/SKILL.md`."""
    under = "Tests/Pl/fixtures/a/skills/audit/SKILL.md"
    beside = "Tests/Pl/fixtures/b/picked/audit/SKILL.md"
    files = {
        "Tests/Pl/conftest.py": 'FILE = package / "skills/audit/SKILL.md"\n',
        under: "",
        beside: "",
        "Tests/Pl/test_reader.py": 'DATA = "picked/audit/SKILL.md"\n',
    }
    root = _tree(tmp_path, files)
    _noted(
        policy.select_changes([("M", under)], root),
        f"Named at conftest time by Tests/Pl/conftest.py: {under}",
    )
    plan = policy.select_changes([("M", beside)], root)
    assert not _held(plan) and _sampled(plan) == {"Tests/Pl/test_reader.py"}
    # A unique name the conftest writes under another folder: not this file.
    golden = "Tests/Pl/fixtures/alpha/golden_unique.json"
    (root / golden).parent.mkdir(parents=True)
    (root / golden).write_text("{}")
    (root / "Tests/Pl/conftest.py").write_text(
        'OUT = "other/alpha/golden_unique.json"\n'
    )
    assert not _held(policy.select_changes([("M", golden)], root))


def test_a_common_data_file_name_needs_its_directory_named(tmp_path):
    """Round 5 (m3): one of two LICENSE files is read by files naming its folder."""
    first = "Tests/Pl/fixtures/cursor-a1/LICENSE"
    files = {
        first: "",
        "Tests/Pl/fixtures/arch-b2/LICENSE": "",
        "Tests/Pl/test_cursor.py": 'P = ROOT / "cursor-a1" / "LICENSE"\n',
        "Tests/Other/test_any_license.py": 'NAME = "LICENSE"\n',
        # Names the folder only inside a longer word.
        "Tests/Other/test_near_miss.py": 'NAME = "LICENSE"  # cursor-a1-secret\n',
        "Tests/Pl/fixtures/unique_golden.json": "",
        "Tests/Other/test_golden.py": 'G = "unique_golden.json"\n',
    }
    root = _tree(tmp_path, files)
    assert _sampled(policy.select_changes([("M", first)], root)) == {
        "Tests/Pl/test_cursor.py"
    }
    plan = policy.select_changes([("M", "Tests/Pl/fixtures/unique_golden.json")], root)
    assert _sampled(plan) == {"Tests/Other/test_golden.py"}


def test_a_test_file_nothing_imports_is_not_read_by_name(tmp_path):
    """Round 5 (m4 R4): a test file runs itself; a list naming it is no reader."""
    own = "Tests/UI/test_alone.py"
    files = {own: "", "Tests/Chat/test_lists.py": 'FILES = ["test_alone.py"]\n'}
    root = _tree(tmp_path, files)
    plan = policy.select_changes([("M", own)], root)
    assert _sampled(plan, own) == set()
    assert (
        plan["reason"] == "Sanity checks; nightly and release runs are the broad gates"
    )


def test_a_tests_ci_dependent_covers_a_blocked_change(tmp_path):
    """Round 5 (m4 R5): Tests/CI runs whole, so the change stays light."""
    files = {
        "Tests/Z/rig.py": "",
        "Tests/Z/test_only_push.py": "from Tests.Z.rig import X\n",
        "Tests/CI/test_contract.py": "from Tests.Z.rig import X\n",
    }
    root = _tree(tmp_path, files)
    _lane_workflow(
        root,
        {"pr-fast-lane": ["pytest Tests/CI"]},
        other="pytest Tests/Z/test_only_push.py",
    )
    plan = policy.select_changes([("M", "Tests/Z/rig.py")], root)
    assert not plan["full"]
    assert "Tests/CI covers Tests/Z/rig.py" in plan["reason"]


def test_the_list_of_files_only_the_full_run_reaches_is_shortened(tmp_path):
    """Round 5 (m4 R10): five blocked dependents print three and a count."""
    pushed = [f"Tests/Z/test_push_{n}.py" for n in range(5)]
    files = {
        "Tests/Z/rig.py": "",
        **dict.fromkeys(pushed, "from Tests.Z.rig import X\n"),
    }
    root = _tree(tmp_path, files)
    _lane_workflow(root, {"pr-fast-lane": ["true"]}, other="pytest " + " ".join(pushed))
    plan = policy.select_changes([("M", "Tests/Z/rig.py")], root)
    _noted(
        plan,
        "Only the full run reaches the laned dependents of Tests/Z/rig.py: "
        + ", ".join(pushed[:3])
        + ", ... and 2 more",
    )


def test_a_helper_met_in_the_search_is_read_by_name_too(tmp_path):
    """Round 5 (m6): lib.py <- child_script.py, which a test runs with -m."""
    files = {
        "Tests/T/lib.py": "",
        "Tests/T/child_script.py": "from Tests.T.lib import go\n",
        "Tests/T/test_spawn.py": (
            "import subprocess\nsubprocess.run(['python', '-m', 'Tests.T.child_script'])\n"
        ),
        "Tests/T/only_helpers.py": "",
        "Tests/T/probe.py": "from Tests.T.only_helpers import X\n",
    }
    root = _tree(tmp_path, files)
    plan = policy.select_changes([("M", "Tests/T/lib.py")], root)
    assert _sampled(plan) == {"Tests/T/test_spawn.py"}
    plan = policy.select_changes([("M", "Tests/T/only_helpers.py")], root)
    assert _sampled(plan) == set()
    assert "no test file depends on Tests/T/only_helpers.py" in plan["reason"]


def test_a_tests_ci_file_naming_only_a_bare_name_covers_nothing(tmp_path):
    """Round 6 (CI gap): a synthetic fixture name in Tests/CI is not a reader."""
    data = "Tests/Hooks/hooks_manifest.json"
    files = {
        data: "{}",
        "Tests/Hooks/test_push.py": "P = 'hooks_manifest.json'\n",
        "Tests/CI/test_policy.py": "FIXTURES = {'Tests/X/hooks_manifest.json': '{}'}\n",
    }
    root = _tree(tmp_path, files)
    _lane_workflow(
        root,
        {"pr-fast-lane": ["pytest Tests/CI"]},
        other="pytest Tests/Hooks/test_push.py",
    )
    plan = policy.select_changes([("M", data)], root)
    _noted(
        plan,
        f"Only the full run reaches the laned dependents of {data}: Tests/Hooks/test_push.py",
    )


def test_leads_never_take_sampled_files_past_eight(tmp_path):
    """Round 6 (n1): ten blocked sampled changes; the ninth gets no lead."""
    files, lane, pushed = {}, [], []
    for m in range(10):
        files[f"Tests/S{m}/rig.py"] = ""
        for n in range(policy.IMPORTER_CAP + 1):
            lane.append(f"Tests/S{m}/test_s{n}.py")
            files[lane[-1]] = f"from Tests.S{m}.rig import X\n"
        pushed.append(f"Tests/S{m}/test_push.py")
        files[pushed[-1]] = f"from Tests.S{m}.rig import X\n"
    root = _tree(tmp_path, files)
    _lane_workflow(
        root,
        {"pr-fast-lane": ["pytest " + " ".join(lane)]},
        other="pytest " + " ".join(pushed),
    )
    plan = policy.select_changes([("M", f"Tests/S{m}/rig.py") for m in range(10)], root)
    # The ninth and tenth get no lead; the 8 sampled files stay 8.
    for m in (8, 9):
        _noted(
            plan,
            f"Only the full run reaches the laned dependents of Tests/S{m}/rig.py:"
            f" Tests/S{m}/test_push.py",
        )
    assert "Tests/S7/rig.py:" not in plan["reason"]
    assert len(_sampled(plan)) == policy.IMPORTER_CAP


def test_a_lead_that_is_the_prs_own_file_is_not_a_sampled_file(tmp_path):
    """Round 6 (n1, L8): the PR's own changed file runs anyway; 8 remain."""
    files, lane = {"Tests/S/rig.py": "", "Tests/T/rig.py": ""}, []
    for rig in "ST":
        for n in range(policy.IMPORTER_CAP + 1):
            lane.append(f"Tests/{rig}/test_{rig.lower()}{n}.py")
            files[lane[-1]] = f"from Tests.{rig}.rig import X\n"
    files["Tests/S/test_push.py"] = "from Tests.S.rig import X\n"
    root = _tree(tmp_path, files)
    _lane_workflow(
        root,
        {"pr-fast-lane": ["pytest " + " ".join(lane)]},
        other="pytest Tests/S/test_push.py",
    )
    own = "Tests/S/test_s0.py"
    changes = [("M", "Tests/S/rig.py"), ("M", own), ("M", "Tests/T/rig.py")]
    plan = policy.select_changes(changes, root)
    assert not plan["full"] and own in plan["targets"]
    assert len(_sampled(plan, own)) == policy.IMPORTER_CAP


def test_a_common_name_needs_its_folder_on_the_same_line(tmp_path):
    """Round 6 (n2): `age_v1/official.age` and an unrelated "README.md" elsewhere."""
    readme = "Tests/Backup/fixtures/age_v1/README.md"
    files = {
        readme: "",
        "Tests/Other/README.md": "",
        "Tests/Pkg/test_distribution.py": (
            'FIXTURE = "Tests/Backup/fixtures/age_v1/official.age"\n\n'
            'SHIPPED = ["README.md"]\n'
        ),
        "Tests/Pkg/test_readme.py": 'R = FIXTURES / "age_v1" / "README.md"\n',
        # A list of fixture folders under a named parent, the name built elsewhere.
        "Tests/Pkg/test_listed.py": (
            'ROOT = HERE / "fixtures"\nFOLDERS = [\n    "age_v1",\n]\nNAME = "README.md"\n'
        ),
        # The same list with the parent folder only inside a longer name.
        "Tests/Pkg/test_generic.py": (
            'ROOT = "fixtures-old"\nFOLDERS = [\n    "age_v1",\n]\nNAME = "README.md"\n'
        ),
    }
    root = _tree(tmp_path, files)
    plan = policy.select_changes([("M", readme)], root)
    assert _sampled(plan) == {"Tests/Pkg/test_readme.py", "Tests/Pkg/test_listed.py"}


def test_deleting_one_of_two_same_named_files_keeps_the_name_common(tmp_path):
    """Round 6 (n3): the tree no longer has the deleted twin, but it counted."""
    files = {
        "Tests/P/a/LICENSE": "x",
        "Tests/P/c/LICENSE": "z",
        "Tests/P/test_reads_a.py": "P = 'a/LICENSE'\n",
    }
    root = _tree(tmp_path, files)
    _lane_workflow(
        root, {"pr-fast-lane": ["true"]}, other="pytest Tests/P/test_reads_a.py"
    )
    (root / "Tests/P/c/LICENSE").unlink()
    plan = policy.select_changes([("D", "Tests/P/c/LICENSE")], root)
    assert not plan["full"]
    assert "nothing imports or names Tests/P/c/LICENSE" in plan["reason"]


def test_a_conftest_literal_may_start_with_a_dot_directory(tmp_path):
    """Round 6 (n4): `.acme-plugin/plugin.json` is a directory, not a `./`."""
    data = "Tests/Pl/fixtures/acme/.acme-plugin/plugin.json"
    files = {
        "Tests/Pl/conftest.py": "MANIFEST = '.acme-plugin/plugin.json'\n",
        data: "{}",
        "Tests/Pl/test_x.py": "P = 'acme/.acme-plugin/plugin.json'\n",
    }
    root = _tree(tmp_path, files)
    plan = policy.select_changes([("M", data)], root)
    _noted(plan, f"Named at conftest time by Tests/Pl/conftest.py: {data}")


def test_a_blocked_change_leads_with_its_first_laned_dependent(tmp_path):
    """Round 6 (n5, K1): the laned dependent sorts after two unlaned ones."""
    files = {
        f"Tests/Own/test_f{n:02d}.py": "" for n in range(policy.LIGHT_FILE_CAP - 2)
    }
    files["Tests/Q/rig.py"] = ""
    for name in ("test_a_unlaned", "test_b_unlaned", "test_c_laned", "test_push"):
        files[f"Tests/Q/{name}.py"] = "from Tests.Q.rig import X\n"
    root = _tree(tmp_path, files)
    _lane_workflow(
        root,
        {"pr-fast-lane": ["pytest Tests/Q/test_c_laned.py"]},
        other="pytest Tests/Q/test_push.py",
    )
    own = [("M", f) for f in files if f.startswith("Tests/Own/")]
    plan = policy.select_changes([*own, ("M", "Tests/Q/rig.py")], root)
    assert not plan["full"] and "Tests/Q/test_c_laned.py" in plan["targets"]


def test_a_same_named_helper_without_precise_readers_needs_its_folder(tmp_path):
    """Round 6 (n6): two guard.py fixtures do not share their bare-name readers."""
    alpha = "Tests/Pl/fixtures/alpha/guard.py"
    files = {
        alpha: "",
        "Tests/Pl/fixtures/beta/guard.py": "",
        "Tests/Pl/test_alpha.py": 'A = FIXTURES / "alpha" / "guard.py"\n',
        "Tests/Pl/test_beta.py": 'B = FIXTURES / "beta" / "guard.py"\n',
    }
    root = _tree(tmp_path, files)
    assert _sampled(policy.select_changes([("M", alpha)], root)) == {
        "Tests/Pl/test_alpha.py"
    }


def test_name_counts_come_from_tracked_files(tmp_path):
    """Round 6 (nit): an untracked twin, such as local junk, does not count."""
    files = {
        "Tests/P/x/LICENSE": "x",
        "Tests/P/y/LICENSE": "junk",
        "Tests/P/test_any.py": "NAME = 'LICENSE'\n",
    }
    root = _tree(tmp_path, files)

    def git(*args):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)

    git("init", "-q")
    git("add", "Tests/P/x/LICENSE", "Tests/P/test_any.py", *policy.BASE_TESTS)
    plan = policy.select_changes([("M", "Tests/P/x/LICENSE")], root)
    assert _sampled(plan) == {"Tests/P/test_any.py"}


def test_a_common_name_needs_its_folder_right_before_it(tmp_path):
    """Round 7 (m1): `superpowers_skills/GUIDE.md` is not `Tests/GUIDE.md`."""
    files = {
        "Tests/GUIDE.md": "",
        "Tests/fixtures/sp/GUIDE.md": "",
        "Tests/Pkg/test_nested.py": 'P = "Tests/fixtures/sp/GUIDE.md"\n',
        "Tests/Pkg/test_top.py": 'P = ROOT / "Tests" / "GUIDE.md"\n',
        # A generic folder literal with no parent folder named is no reader either.
        "Tests/Pkg/test_review.py": 'KIND = "Tests"\nNAME = "GUIDE.md"\n',
    }
    root = _tree(tmp_path, files)
    assert _sampled(policy.select_changes([("M", "Tests/GUIDE.md")], root)) == {
        "Tests/Pkg/test_top.py"
    }


def test_a_same_named_helper_met_in_the_search_needs_its_folder(tmp_path):
    """Round 7 (m2 T4): lib.py <- alpha/guard.py, read by `"alpha" / "guard.py"`."""
    files = {
        "Tests/Z/lib.py": "",
        "Tests/Pl/fixtures/alpha/guard.py": "from Tests.Z.lib import go\n",
        "Tests/Pl/fixtures/beta/guard.py": "",
        "Tests/Pl/test_alpha.py": 'A = FIXTURES / "alpha" / "guard.py"\n',
        "Tests/Pl/test_beta.py": 'B = FIXTURES / "beta" / "guard.py"\n',
    }
    root = _tree(tmp_path, files)
    assert _sampled(policy.select_changes([("M", "Tests/Z/lib.py")], root)) == {
        "Tests/Pl/test_alpha.py"
    }


def _license_twins(tmp_path):
    files = {
        "Tests/P/x/LICENSE": "x",
        "Tests/P/y/LICENSE": "y",
        "Tests/P/test_any.py": "NAME = 'LICENSE'\n",
    }
    return _tree(tmp_path, files)


def test_name_counts_fall_back_to_disk_when_git_lists_no_tests(tmp_path):
    """Round 7 (m2 T8): a root inside another repository, Tests untracked."""
    root = _license_twins(tmp_path)
    subprocess.run(["git", "-C", str(root), "init", "-q"], check=True)
    plan = policy.select_changes([("M", "Tests/P/x/LICENSE")], root)
    assert not plan["full"] and _sampled(plan) == set()  # common: needs its folder


def test_name_counts_fall_back_to_disk_without_a_git_binary(tmp_path, monkeypatch):
    """Round 7 (nit): no git binary must not break the plan."""
    root = _license_twins(tmp_path)

    def no_git(*_args, **_kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(policy.subprocess, "run", no_git)
    plan = policy.select_changes([("M", "Tests/P/x/LICENSE")], root)
    assert not plan["full"] and _sampled(plan) == set()


def test_a_longer_path_before_the_folder_must_go_through_its_parent(tmp_path):
    """Round 8 (m1, U3): `skills/audit/SKILL.md` is not `custom/audit/SKILL.md`."""
    custom = "Tests/P/fixtures/custom/audit/SKILL.md"
    files = {
        custom: "",
        "Tests/P/fixtures/picked/audit/SKILL.md": "",
        "Tests/P/test_skills.py": 'FILE = package / "skills/audit/SKILL.md"\n',
        "Tests/P/test_custom.py": 'FILE = FIXTURES / "custom/audit/SKILL.md"\n',
        # Through the comma alone: no other clause admits it.
        "Tests/P/test_joined.py": 'FILE = os.path.join(FIXTURES, "audit", "SKILL.md")\n',
    }
    root = _tree(tmp_path, files)
    assert _sampled(policy.select_changes([("M", custom)], root)) == {
        "Tests/P/test_custom.py",
        "Tests/P/test_joined.py",
    }


def test_an_inherited_git_dir_does_not_point_at_another_index(tmp_path, monkeypatch):
    """Round 8 (m2): hooks export GIT_DIR; the counts must come from the root."""
    other = tmp_path / "other"
    other.mkdir()
    (other / "Tests/P/x").mkdir(parents=True)
    (other / "Tests/P/x/LICENSE").write_text("x")
    subprocess.run(["git", "-C", str(other), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(other), "add", "Tests"], check=True)
    root = _license_twins(tmp_path / "root")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    plan = policy.select_changes([("M", "Tests/P/x/LICENSE")], root)
    assert not plan["full"] and _sampled(plan) == set()  # two on disk: common


def test_a_twin_the_pr_deletes_still_counts_for_a_helper_met_in_the_search(tmp_path):
    """Round 8 (deleted twins, U2): beta/guard.py is deleted; alpha's stays common."""
    files = {
        "Tests/Z/lib.py": "",
        "Tests/Pl/fixtures/alpha/guard.py": "from Tests.Z.lib import go\n",
        "Tests/Pl/test_alpha.py": 'A = FIXTURES / "alpha" / "guard.py"\n',
        "Tests/Pl/test_bare.py": 'NAME = "guard.py"\n',
    }
    root = _tree(tmp_path, files)
    changes = [("M", "Tests/Z/lib.py"), ("D", "Tests/Pl/fixtures/beta/guard.py")]
    assert _sampled(policy.select_changes(changes, root)) == {"Tests/Pl/test_alpha.py"}


def test_a_fixture_package_copied_by_its_folder_has_the_copying_tests(tmp_path):
    """Round 8 (fixture folders): only a distinctive folder name counts."""
    files = {
        "Tests/Pl/fixtures/interop/pack-1/guard.py": "",
        "Tests/Pl/test_inspect.py": 'PACKAGE = interop_package("pack-1")\n',
        "Tests/Pl/fixtures/rules/always.mdc": "",
        "Tests/Pl/test_rules.py": 'KIND = "rules"\n',
        "Tests/Pl/fixtures/a/pack-2/x.json": "",
        "Tests/Pl/fixtures/b/pack-2/y.json": "",
        "Tests/Pl/test_pack_2.py": 'P = "pack-2"\n',
    }
    root = _tree(tmp_path, files)
    plan = policy.select_changes(
        [("M", "Tests/Pl/fixtures/interop/pack-1/guard.py")], root
    )
    assert _sampled(plan) == {"Tests/Pl/test_inspect.py"}
    for generic in (
        "Tests/Pl/fixtures/rules/always.mdc",
        "Tests/Pl/fixtures/a/pack-2/x.json",
    ):
        plan = policy.select_changes([("M", generic)], root)
        assert _sampled(plan) == set() and "nothing imports or names" in plan["reason"]
    # Built from parts: a literal of the whole path here would make this file a
    # precise reader, and Tests/CI would then cover the change itself.
    real = "/".join(
        [
            "Tests",
            "Plugins",
            "fixtures",
            "interop",
            "cursor" + "-guard",
            "guard" + ".py",
        ]
    )
    plan = policy.select_changes([("M", real)], ROOT)
    # Its copying tests (test_retained_inspection.py and two more) are its readers:
    # over the cap, so only the laned dependents run, but it is no longer orphaned.
    assert f"readers of {real} a PR lane runs" in plan["reason"]


def test_a_deletion_outside_tests_does_not_make_a_name_common(tmp_path):
    """Round 9 (m1): deleting `Docs/old/golden_z.json` leaves the Tests one unique."""
    data = "Tests/X/data/golden_z.json"
    files = {data: "{}", "Tests/X/test_r.py": "P = 'golden_z.json'\n"}
    root = _tree(tmp_path, files)
    changes = [("M", data), ("D", "Docs/old/golden_z.json")]
    assert _sampled(policy.select_changes(changes, root)) == {"Tests/X/test_r.py"}


def test_a_quoted_path_component_before_the_folder_must_be_its_parent(tmp_path):
    """Round 9: `"skills" / "audit" / "SKILL.md"` is still not `custom/audit/`."""
    custom = "Tests/P/fixtures/custom/audit/SKILL.md"
    files = {
        custom: "",
        "Tests/P/fixtures/picked/audit/SKILL.md": "",
        "Tests/P/test_joined_path.py": 'F = package / "skills" / "audit" / "SKILL.md"\n',
        "Tests/P/test_join_call.py": 'F = os.path.join("skills", "audit", "SKILL.md")\n',
        "Tests/P/test_custom.py": 'F = FIXTURES / "custom" / "audit" / "SKILL.md"\n',
    }
    root = _tree(tmp_path, files)
    assert _sampled(policy.select_changes([("M", custom)], root)) == {
        "Tests/P/test_custom.py"
    }


def test_a_comma_separates_path_parts_only_in_a_join(tmp_path):
    """Round 10: call arguments and list items are not a path; a join's are."""
    custom = "Tests/P/fixtures/custom/audit/SKILL.md"
    files = {
        custom: "",
        "Tests/P/fixtures/chosen/audit/SKILL.md": "",
        "Tests/P/test_call.py": 'F = make("plugin", "audit/SKILL.md")\n',
        "Tests/P/test_list.py": 'NAMES = [\n    "alpha",\n    "audit/SKILL.md",\n]\n',
        "Tests/P/test_joinpath.py": 'F = root.joinpath("skills", "audit", "SKILL.md")\n',
        # The folder does not open its line: the line above is not its path.
        "Tests/P/test_join_arg.py": (
            'F = os.path.join("skills",\n                 other, "audit", "SKILL.md")\n'
        ),
    }
    root = _tree(tmp_path, files)
    assert _sampled(policy.select_changes([("M", custom)], root)) == {
        "Tests/P/test_call.py",
        "Tests/P/test_list.py",
        "Tests/P/test_join_arg.py",
    }


def test_the_look_back_takes_the_line_above_without_its_comment(tmp_path):
    """Round 10: a chain split over lines, a comment or wide spacing in it."""
    custom = "Tests/P/fixtures/custom/audit/SKILL.md"
    files = {
        custom: "",
        "Tests/P/fixtures/chosen/audit/SKILL.md": "",
        "Tests/P/test_above.py": 'F = ("skills" /\n     "audit" / "SKILL.md")\n',
        "Tests/P/test_comment.py": (
            'F = ("skills" /  # the skills folder\n     "audit" / "SKILL.md")\n'
        ),
        "Tests/P/test_spaces.py": 'F = "skills" /'
        + " " * 250
        + '"audit" / "SKILL.md"\n',
        "Tests/P/test_two.py": 'A = "skills", "x"\nB = "audit/SKILL.md"\n',
        "Tests/P/test_through.py": 'F = ROOT / "skills" / "custom/audit/SKILL.md"\n',
    }
    root = _tree(tmp_path, files)
    assert _sampled(policy.select_changes([("M", custom)], root)) == {
        "Tests/P/test_two.py",
        "Tests/P/test_through.py",
    }


def test_the_folder_fallback_limits(tmp_path):
    """Round 9 (F3, F4, conftest, ancestors): where a folder literal reads nothing."""
    files = {
        # A top-level folder is too broad, however distinctive.
        "Tests/pack-9/x.json": "",
        "Tests/Pl/test_top.py": 'P = "pack-9"\n',
        # Only Tests/CI names this one.
        "Tests/Pl/fixtures/interop/pack-1/guard.py": "",
        "Tests/CI/test_policy_fixture.py": 'P = interop_package("pack-1")\n',
        # Another pack-3 holds only a subfolder: the name is shared all the same.
        "Tests/Pl/fixtures/a/pack-3/x.json": "",
        "Tests/Pl/fixtures/b/pack-3/sub/y.json": "",
        "Tests/Pl/test_pack_3.py": 'P = "pack-3"\n',
    }
    root = _tree(tmp_path, files)
    for path in (
        "Tests/pack-9/x.json",
        "Tests/Pl/fixtures/interop/pack-1/guard.py",
        "Tests/Pl/fixtures/a/pack-3/x.json",
    ):
        plan = policy.select_changes([("M", path)], root)
        assert _sampled(plan) == set(), path
        assert f"nothing imports or names {path}" in plan["reason"]
    # A conftest naming a distinctive folder reads it at conftest time.
    (root / "Tests/Pl/conftest.py").write_text('PACKAGE = interop_package("pack-1")\n')
    plan = policy.select_changes(
        [("M", "Tests/Pl/fixtures/interop/pack-1/guard.py")], root
    )
    _noted(
        plan,
        "Named at conftest time by Tests/Pl/conftest.py:"
        " Tests/Pl/fixtures/interop/pack-1/guard.py",
    )


def _lane_workflow(root, lanes, other=""):
    """A workflow skeleton: PR lane jobs the required check needs, and a dev-only job."""
    names = list(lanes)
    body = "jobs:\n"
    for name, steps in lanes.items():
        body += f"  {name}:\n    steps:\n"
        for run in steps:
            body += "      - name: step\n        run: |\n          " + run + "\n"
    body += (
        "  library-shell-dev:\n    steps:\n      - run: |\n          " + other + "\n"
    )
    body += (
        f"  derived-artifacts:\n    needs: [preflight, dev-light, {', '.join(names)}]\n"
    )
    path = root / ".github/workflows/derived-artifacts.yml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)


def test_a_file_split_by_a_deselect_another_step_runs_is_run_whole(tmp_path):
    """TASK-43740: one step runs a file with nodes deselected and another runs
    exactly those nodes, so every test is on a lane and the light job runs the
    file whole. A deselected node no lane runs still keeps the file out."""
    split = "Tests/Chat/test_split_p0.py"
    root = _tree(tmp_path, [split])
    home = f"pytest {split} --deselect={split}::test_b"
    _lane_workflow(root, {"console-p0-gate": [home, f"pytest {split}::test_b"]})
    assert split in policy.select_changes([("M", split)], root)["targets"]
    _lane_workflow(root, {"console-p0-gate": [home]})
    plan = policy.select_changes([("M", split)], root)
    _noted(plan, f"Test file a PR lane runs with deselected nodes: {split}")
    assert split not in plan["targets"]


def test_a_file_the_lanes_run_only_by_node_runs_those_nodes(tmp_path):
    """Review N2: never run whole a file no PR lane runs whole; run its lane nodes."""
    root = _tree(tmp_path, ["Tests/UI/test_nodes.py", "Tests/UI/test_whole.py"])
    _lane_workflow(
        root,
        {
            "pr-fast-lane": [
                "pytest Tests/UI/test_nodes.py::test_a \\\n"
                "            'Tests/UI/test_nodes.py::test_b[anthropic-200,000]' \\\n"
                "            Tests/UI/test_whole.py Tests/UI/test_whole.py::test_c"
            ]
        },
    )
    nodes = policy.select_changes([("M", "Tests/UI/test_nodes.py")], root)
    assert not nodes["full"]
    assert {
        "Tests/UI/test_nodes.py::test_a",
        "Tests/UI/test_nodes.py::test_b[anthropic-200,000]",
    } <= set(nodes["targets"])
    assert "Tests/UI/test_nodes.py" not in nodes["targets"]
    whole = policy.select_changes([("M", "Tests/UI/test_whole.py")], root)
    assert "Tests/UI/test_whole.py" in whole["targets"]


def test_census_node_ids_are_read_as_whole_lines(tmp_path):
    """Final review I1: a comma inside a parametrize id must not cut the node id."""
    root = _tree(tmp_path, ["Tests/UI/test_disclosures.py"])
    _lane_workflow(
        root, {"ui-fast-lane": ["python scripts/check_ui_pr_gate_census.py --shard 1"]}
    )
    census = root / "scripts/ui_pr_gate_census.txt"
    census.parent.mkdir(parents=True)
    census.write_text(
        "# header\n\nTests/UI/test_disclosures.py::test_reset[openai-32,000]\n"
    )
    plan = policy.select_changes([("M", "Tests/UI/test_disclosures.py")], root)
    assert "Tests/UI/test_disclosures.py::test_reset[openai-32,000]" in plan["targets"]


def test_every_real_census_entry_is_a_lane_target():
    steps, _, _ = policy._lanes(ROOT)
    census = [
        line.strip()
        for line in (ROOT / policy.UI_CENSUS).read_text().splitlines()
        if line.strip().startswith("Tests/")
    ]
    assert census and all(entry in steps for entry in census)


def test_nightly_only_deselected_and_split_files_are_noted_not_run(tmp_path):
    """Final review I2 and the split-step Minor. TASK-43230: a note, and the
    light job does not run them."""
    files = [
        "Tests/Backup_Recovery/test_slow.py",
        "Tests/Chat/test_deselected.py",
        "Tests/Chat/test_split.py",
    ]
    root = _tree(tmp_path, files)
    _lane_workflow(
        root,
        {
            "pr-fast-lane": [
                "pytest Tests/Chat/test_deselected.py "
                '"--deselect=Tests/Chat/test_deselected.py::test_known_red" '
                "Tests/Chat/test_split.py::test_a",
                "pytest Tests/Chat/test_split.py::test_b",
            ]
        },
        other="pytest Tests/Backup_Recovery/test_slow.py -n 4",
    )
    for path in files:
        plan = policy.select_changes([("M", path)], root)
        assert _held(plan) and path in plan["reason"], path
        assert not {t for t in plan["targets"] if t.startswith(path)}, path


def test_schema_ddl_is_matched_case_sensitively(tmp_path):
    """Final review Minor: ALTER TABLE and CREATE TRIGGER count; prose does not."""
    root = _tree(tmp_path, [])
    feature = root / "tldw_chatbook/Feature"
    feature.mkdir(parents=True)
    (feature / "keys.py").write_text('SQL = "ALTER TABLE meta ADD COLUMN k"\n')
    (feature / "dictionary.py").write_text('SQL = "CREATE TRIGGER t AFTER INSERT"\n')
    (feature / "notes.py").write_text("# we create table views for the user\n")
    for name, held in [("keys.py", True), ("dictionary.py", True), ("notes.py", False)]:
        plan = policy.select_changes([("M", f"tldw_chatbook/Feature/{name}")], root)
        assert _held(plan) is held, name


def test_only_the_pragma_versions_a_schema_not_a_python_name(tmp_path):
    """Fix round 1: #3769's `user_version` parameter is not schema code."""
    root = _tree(tmp_path, [])
    feature = root / "tldw_chatbook/Feature"
    feature.mkdir(parents=True)
    (feature / "repository.py").write_text(
        "def settle(row, user_version: int):\n"
        '    return row["current_user_version"] == user_version\n'
    )
    (feature / "store.py").write_text('conn.execute("PRAGMA user_version = 3")\n')
    for name, held in [("repository.py", False), ("store.py", True)]:
        plan = policy.select_changes([("M", f"tldw_chatbook/Feature/{name}")], root)
        assert _held(plan) is held, name


def test_a_db_module_is_schema_only_when_its_text_says_so(tmp_path):
    """TASK-42626 AC #21: #3686 and #3769 went broad on the DB/ directory alone."""
    root = _tree(tmp_path, [])
    db = root / "tldw_chatbook/DB"
    (db / "migrations").mkdir(parents=True)
    (db / "queries.py").write_text('SQL = "SELECT id FROM things WHERE k = ?"\n')
    (db / "store.py").write_text('SQL = "CREATE INDEX idx_k ON things(k)"\n')
    (db / "steps.py").write_text(
        'SQL = """\nUPDATE db_schema_version\n   SET version = ?\n"""\n'
    )
    (db / "reader.py").write_text('SQL = "SELECT version FROM db_schema_version"\n')
    (db / "migrations/v1_to_v2.sql").write_text("-- comment only\n")
    for name, held in [
        ("queries.py", False),
        ("store.py", True),
        ("steps.py", True),
        ("reader.py", False),
        ("migrations/v1_to_v2.sql", True),
    ]:
        plan = policy.select_changes([("M", f"tldw_chatbook/DB/{name}")], root)
        assert _held(plan) is held, name


def test_a_deleted_data_file_runs_the_tests_that_read_it(tmp_path):
    root = _tree(tmp_path, {"Tests/UI/test_reader.py": 'DATA = "gone.tsv"\n'})
    plan = policy.select_changes([("D", "Tests/UI/gone.tsv")], root)
    assert "Tests/UI/test_reader.py" in plan["targets"]


def test_a_real_node_only_ui_file_runs_exactly_its_census_nodes():
    """Final review: step names must not make `Tests/UI` a lane directory."""
    path = "Tests/UI/test_settings_advanced_disclosures.py"
    census = {
        line.strip()
        for line in (ROOT / policy.UI_CENSUS).read_text().splitlines()
        if line.strip().startswith(path + "::")
    }
    plan = policy.select_changes([("M", path)], ROOT)
    assert census and not plan["full"]
    assert path not in plan["targets"]
    assert {t for t in plan["targets"] if t.startswith(path)} == census


def test_step_names_and_env_are_not_lane_targets(tmp_path):
    root = _tree(tmp_path, ["Tests/UI/test_x.py"])
    workflow = root / ".github/workflows/derived-artifacts.yml"
    workflow.parent.mkdir(parents=True)
    workflow.write_text(
        "jobs:\n  ui-fast-lane:\n    steps:\n"
        "      - name: Run the gated Tests/UI slice\n"
        "        env:\n          TARGET: Tests/UI\n"
        "        run: |\n          echo ok  # Tests/UI in a comment\n"
        "          pytest Tests/UI/test_x.py::test_a\n"
        "  derived-artifacts:\n    needs: [preflight, ui-fast-lane]\n"
    )
    steps, _, _ = policy._lanes(root)
    assert set(steps) == {"Tests/UI/test_x.py::test_a"}


def test_the_plain_word_fallback_drops_quotes_from_deselects():
    words = policy._run_words(
        'name: x\n        run: |\n          pytest it\'s "--deselect=Tests/x.py::n"\n'
    )
    assert "--deselect=Tests/x.py::n" in words


# TASK-43230 (owner decision 2026-11-29): the UI lane on a light dev PR.


def test_ui_source_is_the_three_real_ui_directories():
    """The one list: UI source only, and every entry is a real directory."""
    assert policy.UI_SOURCE_PREFIXES == (
        "tldw_chatbook/UI/",
        "tldw_chatbook/Widgets/",
        "tldw_chatbook/css/",
    )
    for prefix in policy.UI_SOURCE_PREFIXES:
        assert (ROOT / prefix).is_dir(), prefix
    assert policy.UI_LANE_JOB in workflow("derived-artifacts.yml")["jobs"]


@pytest.mark.parametrize(
    "change,ui",
    [
        (("M", "tldw_chatbook/UI/Screens/settings_screen.py"), True),
        (("A", "tldw_chatbook/Widgets/new_widget.py"), True),
        (("D", "tldw_chatbook/Widgets/old_widget.py"), True),
        (("M", "tldw_chatbook/css/core/_variables.tcss"), True),
        # Tests/UI, the census and its scripts do not trigger it on their own.
        (("M", "Tests/UI/test_screen_navigation.py"), False),
        (("M", "scripts/ui_pr_gate_census.txt"), False),
        (("M", "scripts/check_ui_pr_gate_census.py"), False),
        (("M", "scripts/ui_lane_shard_replay.py"), False),
        (("M", "tldw_chatbook/Chat/console_send.py"), False),
        (("M", "tldw_chatbook/UIX/lookalike.py"), False),
        (("M", "Docs/User_Guide/ui.md"), False),
    ],
)
def test_only_ui_source_runs_the_ui_lane(change, ui):
    # No workflow edit, so no git read: any SHAs will do.
    decided, reason = policy.ui_lane([change], "a" * 40, "b" * 40)
    assert decided is ui, reason
    assert reason == (f"UI source: {change[1]}" if ui else "No UI source change")


@pytest.mark.parametrize(
    "path", ["scripts/ui_lane_durations.json", "scripts/ui_lane_serial_only.txt"]
)
def test_a_change_to_the_ui_lane_deal_runs_the_ui_lane(path):
    """TASK-43400 review I1: a durations refresh or a serial-list change moves
    entries between shards and streams, so its own PR runs the lane on the
    new deal."""
    assert path in policy.UI_DEAL_FILES
    assert (ROOT / path).is_file()
    for kind in ("M", "A", "D"):
        assert policy.ui_lane([(kind, path)], "a" * 40, "b" * 40) == (
            True, f"UI lane deal: {path}"
        )
    assert policy.ui_lane(
        [("M", "Docs/x.md"), ("M", "scripts/ui_lane_serial_only.txt"), ("M", "scripts/ui_lane_durations.json")],
        "a" * 40, "b" * 40,
    ) == (True, "UI lane deal: scripts/ui_lane_durations.json, scripts/ui_lane_serial_only.txt")


def test_many_ui_sources_are_named_briefly():
    changes = [("M", f"tldw_chatbook/UI/m{n}.py") for n in range(5)]
    assert policy.ui_lane(changes, "a" * 40, "b" * 40) == (
        True,
        "UI source: tldw_chatbook/UI/m0.py, tldw_chatbook/UI/m1.py,"
        " tldw_chatbook/UI/m2.py, ... and 2 more",
    )


_LANES_YAML = """\
name: Lanes
on:
  pull_request:
jobs:
  preflight:
    steps:
      - run: python scripts/check.py
  ui-fast-lane:
    # census shards
    strategy:
      matrix:
        shard: [1, 2]
    steps:
      - run: pytest Tests/UI/test_a.py
  derived-artifacts:
    needs: [preflight, ui-fast-lane]
"""


@pytest.fixture
def lane_repo(tmp_path, monkeypatch):
    """A repository whose only file is a small derived-artifacts.yml."""
    monkeypatch.chdir(tmp_path)
    for key in [k for k in os.environ if k.startswith("GIT_")]:
        monkeypatch.delenv(key)

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    git("init", "-q")
    git("config", "user.email", "ci@example.invalid")
    git("config", "user.name", "CI test")
    path = tmp_path / policy.LANE_WORKFLOW
    path.parent.mkdir(parents=True)
    path.write_text(_LANES_YAML)
    git("add", ".")
    git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD")

    def change(old, new):
        """Commit an edit on top of base; return (base, head)."""
        git("checkout", "-q", base)
        path.write_text(_LANES_YAML.replace(old, new))
        git("commit", "-qam", f"{old!r} -> {new!r}")
        return base, git("rev-parse", "HEAD")

    return change


@pytest.mark.parametrize(
    "old,new,jobs",
    [
        # A rewritten line inside the UI lane, an insertion and a deletion.
        ("pytest Tests/UI/test_a.py", "pytest Tests/UI/test_b.py", {"ui-fast-lane"}),
        ("        shard: [1, 2]\n", "        shard: [1, 2]\n      max-parallel: 2\n",
         {"ui-fast-lane"}),
        ("    # census shards\n", "", {"ui-fast-lane"}),
        # Elsewhere: another job, the top-level keys, the aggregate's needs.
        ("python scripts/check.py", "python scripts/check2.py", {"preflight"}),
        ("  pull_request:\n", "  pull_request:\n  push:\n", {""}),
        ("needs: [preflight, ui-fast-lane]", "needs: [preflight]", {"derived-artifacts"}),
        # Removing the job's header line belongs to the job on the old side.
        ("  ui-fast-lane:\n", "  ui-lane:\n", {"ui-fast-lane", "ui-lane"}),
    ],
)
def test_an_edit_is_located_in_its_own_job_from_the_hunks(lane_repo, old, new, jobs):
    base, head = lane_repo(old, new)
    assert policy.edited_jobs(base, head) == jobs
    decided, reason = policy.ui_lane([("M", policy.LANE_WORKFLOW)], base, head)
    assert decided is ("ui-fast-lane" in jobs), reason


def test_ui_detection_fails_safe(lane_repo, monkeypatch):
    """Anything it cannot read runs the lane; it never raises."""
    base, head = lane_repo("python scripts/check.py", "python scripts/other.py")
    edit = [("M", policy.LANE_WORKFLOW)]
    assert policy.ui_lane(edit, base, head)[0] is False
    # An object git does not have, and an empty change range.
    decided, reason = policy.ui_lane(edit, base, "c" * 40)
    assert decided and reason.startswith("UI change detection failed (CalledProcessError")
    assert policy.ui_lane([], base, head) == (True, "No trustworthy change range")

    def broken(*_args):
        raise IndexError("hunk past the end of the file")

    monkeypatch.setattr(policy, "edited_jobs", broken)
    assert policy.ui_lane(edit, base, head) == (
        True,
        "UI change detection failed (IndexError: hunk past the end of the file)",
    )


@pytest.mark.parametrize(
    "path,ui",
    [
        ("tldw_chatbook/css/core/_variables.tcss", True),
        # UI, Widgets and Notes changes select the most files of the small PRs
        # that must keep one runner.
        ("tldw_chatbook/UI/__init__.py", True),
        ("Docs/x.md", False),
    ],
)
def test_main_writes_the_ui_output_for_a_light_dev_pr(path, ui, tmp_path, monkeypatch):
    event_path = tmp_path / "event.json"
    event_path.write_text(
        json.dumps({"pull_request": {"base": {"ref": "dev", "sha": "a" * 40}}})
    )
    output = tmp_path / "output"
    for key, value in {
        "GITHUB_EVENT_PATH": str(event_path),
        "GITHUB_EVENT_NAME": "pull_request",
        "GITHUB_REF": "refs/pull/1/merge",
        "GITHUB_SHA": "b" * 40,
        "GITHUB_OUTPUT": str(output),
        "TIERED_ENABLED": "true",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(policy, "tested_base", lambda head: "a" * 40)
    monkeypatch.setattr(policy, "changed_paths", lambda *_: [("M", path)])
    policy.main()
    result = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert set(result) == {"full", "light", "ui", "targets", "light_shards"}
    assert (result["full"], result["light"], result["ui"]) == (
        "false", "true", json.dumps(ui)
    )
    assert result["light_shards"] == "[1]"  # TASK-47841: a small PR keeps one runner


@pytest.mark.parametrize("module", ["importer.py", "publication.py", "runtime.py"])
def test_persona_visual_changes_select_the_golden_fallback_in_dev_light(
    module, tmp_path, monkeypatch, capsys
):
    changed = f"tldw_chatbook/Persona_Visual/{module}"
    golden_test = (
        "Tests/Persona_Visual/test_server_video_fallback.py::"
        "test_server_video_fallback_activates_every_raster_state"
    )
    root = _tree(tmp_path / "repo", [changed, golden_test])
    base, head = "a" * 40, "b" * 40
    monkeypatch.setattr(policy, "tested_base", lambda _: base)
    monkeypatch.setattr(policy, "changed_paths", lambda *_: [("M", changed)])
    outputs, _ = _run_policy(
        tmp_path, monkeypatch, capsys, **_dev_pr(base, head), sha="c" * 40, cwd=root
    )

    assert outputs["light"] is True
    assert outputs["full"] is False
    assert set(policy.BASE_TESTS) <= set(outputs["targets"])
    assert policy.CTRL_S_BINDING_CONTRACT in outputs["targets"]
    assert policy.BARE_STORE_OFFLOAD_CENSUS in outputs["targets"]
    assert golden_test in outputs["targets"]


# TASK-43230 review I1: a conftest edit runs a test below it.

_REAL_CONFTESTS = sorted(
    path.relative_to(ROOT).as_posix()
    for path in (ROOT / "Tests").rglob("conftest.py")
)


@pytest.mark.parametrize("conftest", _REAL_CONFTESTS)
def test_a_changed_real_conftest_runs_a_test_below_it(conftest):
    """Each real conftest selects a test file below its directory, unless no PR
    lane runs any test there (the full run never did either), which it says."""
    below = f"{Path(conftest).parent.as_posix()}/"
    plan = policy.select_changes([("M", conftest)], ROOT)
    _noted(plan, f"CI, build or test configuration: {conftest}")
    ran = [t for t in plan["targets"] if t.startswith(below)]
    steps, _, _ = policy._lanes(ROOT)
    laned = any(f"{target}/".startswith(below) for target in steps)
    if ran or laned:
        assert ran, plan["reason"]
    else:
        assert (
            f"no PR lane runs a test below {conftest}; only the release run covers it"
            in plan["reason"]
        )


def test_a_conftest_edit_prefers_smoke_then_the_first_laned_runnable_file(tmp_path):
    files = {
        "Tests/Widgets/conftest.py": "",
        "Tests/Pl/conftest.py": "",
        "Tests/Pl/test_a_unlaned.py": "",
        "Tests/Pl/test_b_heavy.py": "",
        "Tests/Pl/test_c_laned.py": "",
        "Tests/Pl/test_d_laned.py": "",
        "Tests/Solo/conftest.py": "",
        "Tests/Solo/test_x.py": "",
        "Tests/Deselected/conftest.py": "",
        "Tests/Deselected/test_y.py": "",
    }
    root = _tree(tmp_path, files)
    _lane_workflow(
        root,
        {
            "pr-fast-lane": [
                "pytest Tests/Pl/test_c_laned.py Tests/Pl/test_d_laned.py "
                "Tests/Deselected/test_y.py "
                '"--deselect=Tests/Deselected/test_y.py::test_red"'
            ]
        },
    )
    widget_smoke = policy.SUBSYSTEM_TESTS["tldw_chatbook/Widgets/"][0]
    for status in ("M", "D"):
        plan = policy.select_changes([(status, "Tests/Widgets/conftest.py")], root)
        assert widget_smoke in plan["targets"], status
        plan = policy.select_changes([(status, "Tests/Pl/conftest.py")], root)
        assert _sampled(plan) == {"Tests/Pl/test_c_laned.py"}, status
        assert "Tests/Pl/test_c_laned.py runs below Tests/Pl/conftest.py" in plan["reason"]
    # No PR lane runs a test below it: the full run never did either.
    plan = policy.select_changes([("M", "Tests/Solo/conftest.py")], root)
    assert _sampled(plan) == set()
    assert (
        "no PR lane runs a test below Tests/Solo/conftest.py;"
        " only the release run covers it" in plan["reason"]
    )
    # A lane runs one, but not as the light job can: that is a broad input.
    _noted(
        policy.select_changes([("M", "Tests/Deselected/conftest.py")], root),
        "Only the full run runs a test below Tests/Deselected/conftest.py",
    )
    # The PR's own test file below it is enough.
    plan = policy.select_changes(
        [("M", "Tests/Pl/conftest.py"), ("M", "Tests/Pl/test_a_unlaned.py")], root
    )
    assert _sampled(plan, "Tests/Pl/test_a_unlaned.py") == set()
    assert "runs below Tests/Pl/conftest.py" not in plan["reason"]


def test_a_conftest_edit_takes_no_slot_past_the_cap(tmp_path):
    own = [f"Tests/Own/test_f{n:02d}.py" for n in range(policy.LIGHT_FILE_CAP)]
    files = {**dict.fromkeys(own, ""), "Tests/Pl/conftest.py": "", "Tests/Pl/test_l.py": ""}
    root = _tree(tmp_path, files)
    _lane_workflow(root, {"pr-fast-lane": ["pytest Tests/Pl/test_l.py"]})
    plan = policy.select_changes(
        [*(("M", f) for f in own), ("M", "Tests/Pl/conftest.py")], root
    )
    _noted(plan, "No slot left for a test below Tests/Pl/conftest.py")
    assert len(_sampled(plan)) == policy.LIGHT_FILE_CAP


# TASK-43230 review M1: a removed application module runs its importers.


def test_a_removed_application_module_runs_the_tests_that_import_it(tmp_path):
    imports = {
        "Tests/Feature/test_from_module.py": "from tldw_chatbook.Feature.gone import X\n",
        "Tests/Feature/test_from_package.py": (
            "from tldw_chatbook.Feature import (\n    other,\n    gone,\n)\n"
        ),
        "Tests/Feature/test_patch.py": (
            'TARGET = "tldw_chatbook.Feature.gone.render"\n'  # monkeypatch.setattr
        ),
        "Tests/Feature/rig.py": "import tldw_chatbook.Feature.gone as gone\n",
        "Tests/Feature/test_via_rig.py": "from Tests.Feature.rig import gone\n",
    }
    files = {
        **imports,
        # A longer name, prose and a same-named module elsewhere are no readers.
        "Tests/Feature/test_longer.py": "import tldw_chatbook.Feature.gone_extra\n",
        "Tests/Feature/test_prose.py": "# gone is mentioned, not imported\n",
        "Tests/Feature/test_elsewhere.py": "from tldw_chatbook.Other import gone\n",
    }
    root = _tree(tmp_path, files)
    for gone in ("tldw_chatbook/Feature/gone.py", "tldw_chatbook/Feature/gone/__init__.py"):
        plan = policy.select_changes([("D", gone)], root)
        _noted(plan, f"Removed application file: {gone}")
        # TASK-34000.40.1: a product module's subsystem smoke is the Ctrl+S
        # binding contract (the catch-all SUBSYSTEM_TESTS key).
        assert _sampled(plan, *_PRODUCT_CONTRACTS) == {
            "Tests/Feature/test_from_module.py",
            "Tests/Feature/test_from_package.py",
            "Tests/Feature/test_patch.py",
            "Tests/Feature/test_via_rig.py",
        }, gone
    plan = policy.select_changes([("D", "tldw_chatbook/Feature/lonely.py")], root)
    assert _sampled(plan) == _PRODUCT_CONTRACTS
    assert "nothing imports or names tldw_chatbook/Feature/lonely.py" in plan["reason"]
    # A modified module is not searched this way: its tests are its own. Only
    # its UI-gate importers run (TASK-45217, below), and this tree has no gate.
    assert _sampled(
        policy.select_changes([("M", "tldw_chatbook/Feature/gone.py")], root)
    ) == _PRODUCT_CONTRACTS


# TASK-45217: a changed application module runs the UI-gate files that import it.

_STUDY = "tldw_chatbook/Study_Interop/server_study_service.py"
_STUDY_IMPORT = "from tldw_chatbook.Study_Interop.server_study_service import X\n"


def _gate(root, seconds, files=None, recording=True):
    """A UI gate for a synthetic tree: the census `seconds` names (entry ->
    recorded seconds, None for an entry the lane has not timed), its lane job,
    and the lane's recording. Each census file imports `_STUDY` unless `files`
    gives its text."""
    files = files or {}
    for name in {entry.split("::", 1)[0] for entry in seconds} | set(files):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(files.get(name, _STUDY_IMPORT))
    _lane_workflow(
        root, {"ui-fast-lane": ["python scripts/check_ui_pr_gate_census.py --shard 1"]}
    )
    census = root / policy.UI_CENSUS
    census.parent.mkdir(parents=True, exist_ok=True)
    census.write_text("# header\n\n" + "".join(f"{entry}\n" for entry in seconds))
    if recording:
        rows = {e: {} if s is None else {"seconds": s} for e, s in seconds.items()}
        (root / policy.UI_DURATIONS).write_text(json.dumps({"entries": rows}))
    return root


def _gated(plan, *changed):
    """The files a plan runs beyond the smoke set, `changed` and the product
    contracts every product module's plan runs (the Ctrl+S contract since
    TASK-34000.40.1, the store-offload census since TASK-34100.16.1.5): for
    these tests, the UI-gate importers the rule added."""
    return _sampled(plan, *_PRODUCT_CONTRACTS, *changed)


def _gate_note(ran, of):
    return (
        f"ran {ran} of {of} UI-gate files that import the changed application"
        f" modules ({policy.GATED_BUDGET_SECONDS} s budget)"
    )


@pytest.mark.parametrize("status", ["M", "A"])
def test_a_changed_application_module_runs_the_ui_gate_files_that_import_it(
    tmp_path, status
):
    """PR 3878: the module changed, the UI lane was skipped (no UI source), and
    the gated test that imports the module ran nowhere."""
    files = {
        "Tests/UI/test_from_module.py": _STUDY_IMPORT,
        "Tests/UI/test_from_package.py": (
            "def test_x():\n"
            "    from tldw_chatbook.Study_Interop import (\n"
            "        other,\n        server_study_service,\n    )\n"
        ),
        "Tests/UI/test_patch.py": (
            'TARGET = "tldw_chatbook.Study_Interop.server_study_service.fetch"\n'
        ),
        # The package form with spaces around its dots, or split by a line
        # join: Python reads both, so the text shortcut must not skip them.
        "Tests/UI/test_spaced_dots.py": (
            "from tldw_chatbook . Study_Interop import server_study_service\n"
        ),
        "Tests/UI/test_line_join.py": (
            "from tldw_chatbook.Study_Interop \\\n    import server_study_service\n"
        ),
        # No readers: another module, a longer name, prose, and the same last
        # name in another package.
        "Tests/UI/test_other.py": "from tldw_chatbook.Study_Interop.local import X\n",
        "Tests/UI/test_longer.py": (
            "import tldw_chatbook.Study_Interop.server_study_service_extra\n"
        ),
        "Tests/UI/test_prose.py": "# server_study_service is mentioned only\n",
        "Tests/UI/test_elsewhere.py": "from tldw_chatbook.Other import server_study_service\n",
    }
    root = _gate(_tree(tmp_path, []), {name: 1.0 for name in files}, files)
    # An importer outside the gate is the module's own test, as before.
    (root / "Tests/Study_Interop").mkdir()
    (root / "Tests/Study_Interop/test_unit.py").write_text(_STUDY_IMPORT)
    plan = policy.select_changes([(status, _STUDY)], root)
    assert _gated(plan) == {
        "Tests/UI/test_from_module.py",
        "Tests/UI/test_from_package.py",
        "Tests/UI/test_patch.py",
        "Tests/UI/test_spaced_dots.py",
        "Tests/UI/test_line_join.py",
    }
    assert plan["reason"] == (
        f"Sanity checks; {_gate_note(5, 5)}; nightly and release runs are the broad gates"
    )
    assert not plan["broad"]


@pytest.mark.parametrize(
    "ui",
    [
        ("M", "tldw_chatbook/UI/Screens/study_screen.py"),
        # UI source that is not a changed application module counts too.
        ("M", "tldw_chatbook/css/components/_study.tcss"),
        ("D", "tldw_chatbook/Widgets/study_card.py"),
    ],
)
def test_ui_source_in_the_change_leaves_the_gate_files_to_the_ui_lane(tmp_path, ui):
    """The UI lane runs the whole census then, so the light job repeats none."""
    root = _gate(_tree(tmp_path, []), {"Tests/UI/test_contract.py": 1.0})
    changes = [("M", _STUDY), ui]
    assert policy.ui_lane(changes, "a" * 40, "b" * 40)[0]
    plan = policy.select_changes(changes, root)
    assert "Tests/UI/test_contract.py" not in plan["targets"]
    assert "UI-gate" not in plan["reason"]


def test_gate_importers_are_dealt_cheapest_first_in_turn_within_the_budget(tmp_path):
    """Each changed module's next cheapest importer in turn, while it fits."""
    twelfth = policy.GATED_BUDGET_SECONDS / 12

    def recorded(twelfths):  # so that the file, with its process, costs that much
        return twelfths * twelfth - policy.GATED_PROCESS_SECONDS

    quiz = "tldw_chatbook/Study_Interop/quiz.py"
    quiz_import = "from tldw_chatbook.Study_Interop.quiz import Y\n"
    files = {
        "Tests/UI/test_a_dear.py": _STUDY_IMPORT,  # sorts first, costs most
        "Tests/UI/test_b_mid.py": _STUDY_IMPORT,
        "Tests/UI/test_c_cheap.py": _STUDY_IMPORT,
        "Tests/UI/test_d_quiz_dear.py": quiz_import,
        "Tests/UI/test_e_quiz_cheap.py": quiz_import,
    }
    seconds = {
        "Tests/UI/test_a_dear.py": recorded(8),
        "Tests/UI/test_b_mid.py": recorded(4),
        "Tests/UI/test_c_cheap.py": recorded(3),
        "Tests/UI/test_d_quiz_dear.py": recorded(7),
        "Tests/UI/test_e_quiz_cheap.py": recorded(3),
    }
    root = _gate(_tree(tmp_path, []), seconds, files)
    plan = policy.select_changes([("M", quiz), ("M", _STUDY)], root)
    # Of twelve twelfths: quiz's 3 and study's 3 in the first turn. In the
    # second, quiz's 7 does not fit the 6 left and study's 4 does; study's 8
    # never fits. Quiz taking all it could first would run its 7 and leave
    # study nothing; path order would start with the dear files.
    assert _gated(plan) == {
        "Tests/UI/test_e_quiz_cheap.py",
        "Tests/UI/test_c_cheap.py",
        "Tests/UI/test_b_mid.py",
    }
    assert _gate_note(3, 5) in plan["reason"]


def test_a_gate_file_costs_its_recorded_seconds_plus_its_own_process(tmp_path):
    """A file fits when its seconds and its process equal what is left, and a
    file dearer than the whole budget never runs this way."""
    fits = policy.GATED_BUDGET_SECONDS - policy.GATED_PROCESS_SECONDS
    root = _gate(_tree(tmp_path, []), {"Tests/UI/test_contract.py": fits})
    plan = policy.select_changes([("M", _STUDY)], root)
    assert _gated(plan) == {"Tests/UI/test_contract.py"}
    root = _gate(root, {"Tests/UI/test_contract.py": fits + 0.01})
    plan = policy.select_changes([("M", _STUDY)], root)
    assert _gated(plan) == set()
    assert _gate_note(0, 1) in plan["reason"]


def test_a_gate_file_with_an_untimed_entry_never_runs_this_way(tmp_path, monkeypatch):
    """No file runs on a guessed cost: an untimed whole file can hold dozens of
    slow tests (one took about 340 s in a serial UI lane), and the 6 s the
    lane's deal guesses for it would have let it in (TASK-45217 review I1)."""
    spec = importlib.util.spec_from_file_location(
        "check_ui_pr_gate_census_for_tiers", ROOT / "scripts/check_ui_pr_gate_census.py"
    )
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    # The selector reads the recording the census checker validates.
    assert ROOT / policy.UI_DURATIONS == checker.DURATIONS_PATH
    nodes = "Tests/UI/test_nodes.py"
    seconds = {
        "Tests/UI/test_timed.py": 1.0,
        "Tests/UI/test_no_row.py": None,  # added to the census since the recording
        "Tests/UI/test_no_seconds.py": None,  # a row without seconds
        f"{nodes}::test_timed": 1.0,  # one node timed, one not: the file is unpriced
        f"{nodes}::test_untimed": None,
    }
    root = _gate(_tree(tmp_path, []), seconds)
    recording = root / policy.UI_DURATIONS
    rows = json.loads(recording.read_text())
    del rows["entries"]["Tests/UI/test_no_row.py"]
    recording.write_text(json.dumps(rows))
    cost = policy._gated_seconds(root, list(seconds))
    assert cost["Tests/UI/test_timed.py"] == 1.0 + policy.GATED_PROCESS_SECONDS
    assert [name for name, c in cost.items() if math.isinf(c)] == [
        "Tests/UI/test_no_row.py",
        "Tests/UI/test_no_seconds.py",
        nodes,
    ]
    # Not for want of room: the same with a budget no recorded time reaches.
    for budget in (policy.GATED_BUDGET_SECONDS, 10**9):
        monkeypatch.setattr(policy, "GATED_BUDGET_SECONDS", budget)
        plan = policy.select_changes([("M", _STUDY)], root)
        assert _gated(plan) == {"Tests/UI/test_timed.py"}, budget
        # The reason tells a stale recording from cost (TASK-45217 review 2).
        assert (
            f"{_gate_note(1, 4)}, 3 left out as not yet timed in {policy.UI_DURATIONS};"
            in plan["reason"]
        )


@pytest.mark.parametrize("status", ["M", "A"])
def test_the_untimed_count_holds_only_files_left_out_for_want_of_a_time(
    tmp_path, status
):
    """An untimed census file the PR itself changes runs as the PR's own file,
    and one the light job cannot run would not run once timed either: neither
    is counted as left out (TASK-45217 review 3)."""
    heavy = "Tests/UI/test_library_shell.py"
    assert heavy in policy.HEAVY_TEST_FILES
    new = "Tests/UI/test_new.py"
    root = _gate(
        _tree(tmp_path, []), {"Tests/UI/test_timed.py": 1.0, new: None, heavy: None}
    )
    plan = policy.select_changes([("M", _STUDY), (status, new)], root)
    assert {"Tests/UI/test_timed.py", new} <= set(plan["targets"])
    assert heavy not in plan["targets"]
    assert _gate_note(2, 3) in plan["reason"]
    assert "not yet timed" not in plan["reason"]


def test_a_gate_file_listed_by_node_runs_those_nodes_and_costs_their_sum(tmp_path):
    nodes = "Tests/UI/test_nodes.py"
    half = (policy.GATED_BUDGET_SECONDS - policy.GATED_PROCESS_SECONDS) / 2
    root = _gate(
        _tree(tmp_path, []), {f"{nodes}::test_a": half, f"{nodes}::test_b": half}
    )
    plan = policy.select_changes([("M", _STUDY)], root)
    assert _gated(plan) == {f"{nodes}::test_a", f"{nodes}::test_b"}
    root = _gate(root, {f"{nodes}::test_a": half, f"{nodes}::test_b": half + 0.01})
    assert _gated(policy.select_changes([("M", _STUDY)], root)) == set()


def test_gate_importers_take_only_the_room_the_file_cap_leaves(tmp_path):
    """They come last: the PR's own files are never cut for them, and a turn
    across the changed modules stops at the cap."""
    own = [
        f"Tests/Study_Interop/test_own_{n:02d}.py" for n in range(policy.LIGHT_FILE_CAP)
    ]
    quiz = "tldw_chatbook/Study_Interop/quiz.py"
    files = {
        "Tests/UI/test_gate_quiz.py": "from tldw_chatbook.Study_Interop.quiz import Y\n",
        "Tests/UI/test_gate_study_0.py": _STUDY_IMPORT,
        "Tests/UI/test_gate_study_1.py": _STUDY_IMPORT,
    }
    root = _gate(_tree(tmp_path, own), dict.fromkeys(files, 1.0), files)
    changes = [("M", quiz), ("M", _STUDY), *(("M", f) for f in own)]
    plan = policy.select_changes(changes, root)
    assert _gated(plan, *own) == set()
    assert set(own) <= set(plan["targets"])
    assert _gate_note(0, 3) in plan["reason"]
    # One slot free: the first module in turn takes it, the second gets none.
    plan = policy.select_changes(changes[:-1], root)
    assert _gated(plan, *own) == {"Tests/UI/test_gate_quiz.py"}
    assert _gate_note(1, 3) in plan["reason"]
    plan = policy.select_changes(changes[:-3], root)  # three slots free
    assert _gated(plan, *own) == set(files)
    assert _gate_note(3, 3) in plan["reason"]


def test_a_full_file_cap_is_not_put_down_to_a_missing_time(tmp_path):
    """When the deal ends at the file cap, an untimed importer might not have
    run even if timed: the plan does not say it was left out for want of a
    time (TASK-45217 review 4)."""
    own = [
        f"Tests/Study_Interop/test_own_{n:02d}.py" for n in range(policy.LIGHT_FILE_CAP)
    ]
    root = _gate(
        _tree(tmp_path, own),
        {"Tests/UI/test_timed.py": 1.0, "Tests/UI/test_new.py": None},
    )
    changes = [("M", _STUDY), *(("M", f) for f in own)]
    for free in (0, 1):  # the cap is full before the deal, or the deal fills it
        plan = policy.select_changes(changes[: len(changes) - free], root)
        assert _gate_note(free, 2) in plan["reason"], free
        assert "not yet timed" not in plan["reason"], free
    plan = policy.select_changes(changes[:-2], root)  # room to spare
    assert _gated(plan, *own) == {"Tests/UI/test_timed.py"}
    assert (
        f"{_gate_note(1, 2)}, 1 left out as not yet timed in {policy.UI_DURATIONS};"
        in plan["reason"]
    )


def test_a_gate_file_the_light_job_cannot_run_is_passed_over(tmp_path):
    heavy = "Tests/UI/test_library_shell.py"
    assert heavy in policy.HEAVY_TEST_FILES
    root = _gate(_tree(tmp_path, []), {heavy: 1.0, "Tests/UI/test_contract.py": 2.0})
    plan = policy.select_changes([("M", _STUDY)], root)
    assert _gated(plan) == {"Tests/UI/test_contract.py"}
    assert _gate_note(1, 2) in plan["reason"]


@pytest.mark.parametrize("recording", [None, "not json", "[]", '{"entries": []}'])
def test_without_a_readable_recording_no_gate_importer_runs(tmp_path, recording):
    """No file runs on a guessed cost: the plan says so and stays as it was."""
    root = _gate(
        _tree(tmp_path, []), {"Tests/UI/test_contract.py": 1.0}, recording=False
    )
    if recording is not None:
        (root / policy.UI_DURATIONS).write_text(recording)
    plan = policy.select_changes([("M", _STUDY)], root)
    assert plan["targets"] == sorted(
        {*policy.BASE_TESTS, *_PRODUCT_CONTRACTS}
    )
    assert (
        f"UI-gate importers not run: {policy.UI_DURATIONS} could not be read"
        in plan["reason"]
    )


def test_a_tree_without_a_ui_gate_selects_as_before(tmp_path):
    root = _tree(tmp_path, {"Tests/UI/test_contract.py": _STUDY_IMPORT})
    plan = policy.select_changes([("M", _STUDY)], root)
    assert plan["targets"] == sorted(
        {*policy.BASE_TESTS, *_PRODUCT_CONTRACTS}
    )
    assert plan["reason"] == (
        "Sanity checks; nightly and release runs are the broad gates"
    )


def test_the_change_of_pr_3878_runs_the_study_contract_test():
    """The real tree: PR 3878's own files (merged 2026-12-03). Its plan was
    the smoke set and its two test files; the contract test it turned red ran
    nowhere, and failed UI Fast Lane (8) on later PRs until dev repaired the
    test's fake (2562983ef5, PR 3899, merged 2026-12-05)."""
    contract = "Tests/UI/test_study_flashcards_real_service_contract.py"
    own = [
        "Tests/Study_Interop/test_study_scope_service.py",
        "Tests/Study_Interop/test_typed_quiz_and_deck_contract.py",
    ]
    changes = [
        ("M", "Docs/Architecture/study.md"),
        *(("M", path) for path in own),
        ("M", "tldw_chatbook/Study_Interop/quiz_scope_service.py"),
        ("M", "tldw_chatbook/Study_Interop/server_quiz_service.py"),
        ("M", _STUDY),
        ("M", "tldw_chatbook/Study_Interop/study_scope_service.py"),
    ]
    assert not policy.ui_lane(changes, "a" * 40, "b" * 40)[0]
    plan = policy.select_changes(changes, ROOT)
    # If the contract test is renamed or leaves the census, point this at
    # another UI-gate file that imports a Study_Interop module.
    assert contract in plan["targets"], plan["reason"]
    assert set(own) <= set(plan["targets"])
    assert "UI-gate files that import the changed application modules" in plan["reason"]


def test_real_gate_importers_stay_within_the_budget_and_the_file_cap():
    """The real tree and recording: a widely imported module adds at most the
    budget's worth of census entries, each one a real lane target timed in
    the recording (the Console modules import untimed whole files)."""
    steps, _, _ = policy._lanes(ROOT)
    census = [t for t, ids in steps.items() if "ui-census" in ids]
    cost = policy._gated_seconds(ROOT, census)
    assert cost
    smoke = {t for tests in policy.SUBSYSTEM_TESTS.values() for t in tests}
    # Read here, not through _gated_seconds, so a wrong price there shows.
    rows = json.loads((ROOT / policy.UI_DURATIONS).read_text(encoding="utf-8"))
    timed = {
        entry
        for entry, row in rows["entries"].items()
        if isinstance(row, dict)
        and isinstance(row.get("seconds"), (int, float))
        and not isinstance(row.get("seconds"), bool)  # as the selector reads it
    }
    for module in (
        "tldw_chatbook/app.py",
        "tldw_chatbook/config.py",
        "tldw_chatbook/Chat/console_chat_models.py",
        "tldw_chatbook/Chat/console_prompt_queue.py",
    ):
        plan = policy.select_changes([("M", module)], ROOT)
        added = _gated(plan) - smoke  # the Chat modules also run the Chat smoke
        assert policy.CTRL_S_BINDING_CONTRACT in plan["targets"], module
        assert policy.BARE_STORE_OFFLOAD_CENSUS in plan["targets"], module
        assert added and added <= set(census), module
        files = {target.split("::", 1)[0] for target in added}
        assert len(files) <= policy.LIGHT_FILE_CAP
        for name in files:
            entries = {e for e in census if e.split("::", 1)[0] == name}
            assert entries <= timed, (module, name)
        assert sum(cost[name] for name in files) <= policy.GATED_BUDGET_SECONDS


# TASK-43230 review I2: broad inputs are visible on the PR at no runner cost.


def _run_main(tmp_path, monkeypatch, changes, labels=()):
    event_path = tmp_path / "event.json"
    event_path.write_text(
        json.dumps(
            {
                "pull_request": {
                    "base": {"ref": "dev", "sha": "a" * 40},
                    "labels": [{"name": name} for name in labels],
                }
            }
        )
    )
    summary = tmp_path / "summary.md"
    for key, value in {
        "GITHUB_EVENT_PATH": str(event_path),
        "GITHUB_EVENT_NAME": "pull_request",
        "GITHUB_REF": "refs/pull/1/merge",
        "GITHUB_SHA": "b" * 40,
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        "GITHUB_STEP_SUMMARY": str(summary),
        "TIERED_ENABLED": "true",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(policy, "tested_base", lambda head: "a" * 40)
    monkeypatch.setattr(policy, "changed_paths", lambda *_: changes)
    policy.main()
    return summary.read_text()


def test_the_full_label_keeps_the_test_file_pr_3345_broke(tmp_path, monkeypatch):
    """The real tree. PR 3345 (`ci:full`, on dev since 2026-12-24) changed app
    code and broke the second file. That one imports the first, which the PR
    also changed, so a PR's own selection can reach it. No lane names it: with
    the label it ran nowhere, and it was still red on dev on 2026-12-29
    (PR 4606 repairs it).

    This is that one file's change, not the whole PR's: PR 3345 changed 637
    test files, and the 20-file cap leaves the second one out of a selection
    that large, with the label or without."""
    changed = "Tests/Backup_Recovery/test_config_companion_missing_record_evidence.py"
    broken = "Tests/Backup_Recovery/test_config_companion_missing_record_eligibility.py"
    laned = policy._lanes(ROOT)[0]
    # If either file moves, or a lane takes the second one, point this at
    # another test file that no lane names and that imports a test file.
    assert not [t for t in laned if broken.startswith(t.split("::", 1)[0])]

    _run_main(tmp_path, monkeypatch, [("M", changed)], ["ci:full"])

    lines = (tmp_path / "output").read_text().splitlines()
    outputs = {k: json.loads(v) for k, v in (line.split("=", 1) for line in lines)}
    assert (outputs["full"], outputs["light"]) == (True, True)
    assert {changed, broken} <= set(outputs["targets"])


def test_a_labelled_run_names_both_halves_and_does_not_suggest_the_label(
    tmp_path, monkeypatch, capsys
):
    """TASK-60143: it still lists what the light job cannot check alone."""
    summary = _run_main(tmp_path, monkeypatch, [("M", "pyproject.toml")], ["ci:full"])
    assert "::warning" not in capsys.readouterr().out
    assert summary.startswith(
        "## CI tier: full, plus the PR's own selection (ci:full)\n"
    )
    assert "**UI Fast Lane:** runs with the full tier" in summary
    assert "- CI, build or test configuration: pyproject.toml\n" in summary
    assert "consider" not in summary


def test_each_broad_input_is_a_warning_annotation_and_in_the_summary(
    tmp_path, monkeypatch, capsys
):
    changes = [
        ("M", ".github/workflows/plugin-qualification.yml"),
        ("M", "tldw_chatbook/css/core/_variables.tcss"),
    ]
    summary = _run_main(tmp_path, monkeypatch, changes)
    warnings = [line for line in capsys.readouterr().out.splitlines() if line.startswith("::")]
    reason = "CI, build or test configuration: .github/workflows/plugin-qualification.yml"
    # The toolkit escapes `:` in a property; GitHub shows the title as written.
    assert warnings == [f"::warning title=Broad input (consider ci%3Afull)::{reason}"]
    assert policy.BROAD_WARNING_TITLE == "Broad input (consider ci:full)"
    assert summary.startswith("## CI tier: light, with the UI Fast Lane\n")
    assert f"**Selection:** Sanity checks; broad input: {reason};" in summary
    assert "**UI Fast Lane:** runs (UI source: tldw_chatbook/css/core/_variables.tcss)" in summary
    assert f"- {reason}\n" in summary


def test_a_plan_with_no_broad_input_writes_a_summary_and_no_warning(
    tmp_path, monkeypatch, capsys
):
    summary = _run_main(tmp_path, monkeypatch, [("M", "Docs/User_Guide/x.md")])
    assert "::warning" not in capsys.readouterr().out
    assert summary.startswith("## CI tier: light\n")
    assert "**UI Fast Lane:** not added (No UI source change)" in summary
    assert "Broad inputs" not in summary


def test_broad_warnings_are_capped_and_escaped():
    broad = [f"CI, build or test configuration: w{n}.yml" for n in range(7)]
    broad[0] = "Odd 100%\nname"
    lines = policy.broad_warnings(broad)
    assert len(lines) == policy.BROAD_NOTES + 1
    assert lines[0].endswith("::Odd 100%25%0Aname")
    assert lines[-1].endswith("::... and 2 more broad inputs (see the CI tier summary)")


def test_yaml_anchors_in_either_version_run_the_ui_lane(lane_repo):
    """Review M2: an alias in one job can change another, so a hunk cannot be
    placed by indentation; either side using one runs the lane."""
    base, anchored = lane_repo(
        "      - run: python scripts/check.py\n",
        "      - &check\n        run: python scripts/check.py\n",
    )
    edit = [("M", policy.LANE_WORKFLOW)]
    decided, reason = policy.ui_lane(edit, base, anchored)
    assert decided and reason.startswith("UI change detection failed (ValueError: YAML")
    # The anchor only on the old side: removing it is no safer.
    subprocess.run(["git", "checkout", "-q", anchored], check=True)
    path = Path(policy.LANE_WORKFLOW)
    path.write_text(_LANES_YAML.replace("check.py", "check2.py"))
    subprocess.run(["git", "commit", "-qam", "drop the anchor"], check=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    assert policy.ui_lane(edit, anchored, head)[0] is True
    # Shell text that looks like one is not: `2>&1`, `&&`, a glob.
    for line in ("cmd 2>&1 && echo ok", "ls Tests/*.py", "${{ a && b }}"):
        assert not policy.YAML_REFERENCE.search(f"        run: {line}"), line
    for line in ("x: &base", "  <<: *base", "  - *step", "  steps: [*s]"):
        assert policy.YAML_REFERENCE.search(line), line
    workflow_lines = (ROOT / policy.LANE_WORKFLOW).read_text().split("\n")
    assert not [
        line
        for line in workflow_lines
        if not line.lstrip().startswith("#") and policy.YAML_REFERENCE.search(line)
    ], "the real workflow uses none, so its edits are located exactly"


# GitHub's YAML parser also starts a line at these; git counts only LF.
_YAML_ONLY_BREAKS = {"CR": 0x0D, "NEL": 0x85, "LS": 0x2028, "PS": 0x2029}


def _byte_exact_base(lane_repo):
    """The fixture's base commit, with core.autocrlf off from here on so
    `_commit_lanes` stores each version byte for byte."""
    fixture_base, _ = lane_repo("name: Lanes", "name: Lanes (unused)")
    subprocess.run(["git", "config", "core.autocrlf", "false"], check=True)
    return fixture_base


def _commit_lanes(text, parent=None):
    """Commit `text` as the workflow, byte for byte (on `parent` if given);
    return the new head."""
    if parent:
        # -f: with core.autocrlf off, a file write_text gave CRLF reads as modified.
        subprocess.run(["git", "checkout", "-qf", parent], check=True)
    Path(policy.LANE_WORKFLOW).write_bytes(text.encode("utf-8"))
    # The fixture's base may already hold these bytes (LF on a checkout that
    # normalises line ends), so an empty commit is fine.
    subprocess.run(["git", "commit", "-qam", "lanes", "--allow-empty"], check=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


@pytest.mark.parametrize("side", ["both", "head", "base"])
@pytest.mark.parametrize("code", _YAML_ONLY_BREAKS.values(), ids=_YAML_ONLY_BREAKS)
def test_a_line_break_git_does_not_count_runs_the_ui_lane(lane_repo, code, side):
    """TASK-42839: after a lone CR, NEL, U+2028 or U+2029 GitHub reads a new
    line, so the UI lane's header there starts the job; git reads one line,
    so every UI lane line counts as preflight's. With the break in both
    versions (once it is on dev), an edit inside the lane alone would not run
    it. Either version holding one runs the lane."""
    header = "python scripts/check.py\n  ui-fast-lane:"
    hidden = _LANES_YAML.replace(header, header.replace("\n", chr(code)))
    assert hidden != _LANES_YAML
    # Why it must fail safe: by git's lines, the lane's body is preflight's.
    assert "ui-fast-lane" not in policy._jobs_by_line(hidden.split("\n"))
    fixture_base = _byte_exact_base(lane_repo)
    # Both sides byte for byte, so the diff holds only these edits on any OS.
    edited = "pytest Tests/UI/test_a.py", "pytest Tests/UI/test_b.py"
    if side == "both":
        base = _commit_lanes(hidden, parent=fixture_base)
        head = _commit_lanes(hidden.replace(*edited))
    elif side == "head":
        base = _commit_lanes(_LANES_YAML, parent=fixture_base)
        head = _commit_lanes(hidden.replace(*edited))
    else:
        base = _commit_lanes(hidden, parent=fixture_base)
        head = _commit_lanes(_LANES_YAML.replace(*edited))
    decided, reason = policy.ui_lane([("M", policy.LANE_WORKFLOW)], base, head)
    assert decided, reason
    assert reason == (
        "UI change detection failed (ValueError: Line break git does not count:"
        f" U+{code:04X})"
    )


def test_crlf_line_ends_are_located_like_lf(lane_repo):
    """A CRLF workflow is not a reason to fail safe: git and YAML both count
    one line per CRLF, so an edit outside the UI lane still skips it."""
    fixture_base = _byte_exact_base(lane_repo)
    crlf = _LANES_YAML.replace("\n", "\r\n")
    base = _commit_lanes(crlf, parent=fixture_base)
    # Else a global attributes file (`* text=auto`) could store LF, and this
    # would pass without testing CRLF.
    blob = subprocess.check_output(["git", "show", f"{base}:{policy.LANE_WORKFLOW}"])
    assert blob.count(b"\r\n") == _LANES_YAML.count("\n")
    head = _commit_lanes(crlf.replace("check.py", "check2.py"))
    assert policy.edited_jobs(base, head) == {"preflight"}
    assert policy.ui_lane([("M", policy.LANE_WORKFLOW)], base, head)[0] is False
    edit = _commit_lanes(crlf.replace("test_a.py", "test_b.py"), parent=base)
    assert policy.edited_jobs(base, edit) == {"ui-fast-lane"}


@pytest.mark.parametrize("job", policy.UI_LANE_JOBS)
@pytest.mark.parametrize(
    "variant",
    [
        ("  {job}:", "  '{job}':"),
        ("  {job}:", '  "{job}":'),
        # Every job indented by four spaces, not two.
        ("\n  ", "\n    "),
        # The job as a flow mapping on its header line.
        (
            "  {job}:\n    # census shards\n    strategy:\n      matrix:\n"
            "        shard: [1, 2]\n    steps:\n      - run: pytest Tests/UI/test_a.py\n",
            "  {job}: {{strategy: {{matrix: {{shard: [1, 2]}}}},"
            " steps: [{{run: pytest Tests/UI/test_a.py}}]}}\n",
        ),
    ],
    ids=["single-quoted", "double-quoted", "four-space", "flow"],
)
def test_a_lane_header_the_locator_cannot_read_runs_the_ui_lane(lane_repo, variant, job):
    """TASK-42839 review: GitHub reads a quoted job key or jobs indented by
    four spaces; `_jobs_by_line` does not, and gives the lane's lines to the
    job above or to none. A version naming a UI lane job as a key it does not
    read as that job's header runs the lane. (A version without the job at
    all does not: `_LANES_YAML` has no hybrid lane, and an edit outside its
    UI lane still skips it in the locating test above.)"""
    lanes = _LANES_YAML.replace("ui-fast-lane", job)
    jobs = lanes.index("jobs:\n")
    old, new = (part.format(job=job) for part in variant)
    other = lanes[:jobs] + lanes[jobs:].replace(old, new)
    assert job not in policy._jobs_by_line(other.split("\n"))
    edited = "pytest Tests/UI/test_a.py", "pytest Tests/UI/test_b.py"
    base = _commit_lanes(other, parent=_byte_exact_base(lane_repo))
    head = _commit_lanes(other.replace(*edited))
    assert job not in policy.edited_jobs(base, head), "the gap"
    decided, reason = policy.ui_lane([("M", policy.LANE_WORKFLOW)], base, head)
    assert decided, reason
    assert reason == (
        f"UI change detection failed (ValueError: {job} is a key not read as"
        " its job header)"
    )
    # The real workflow has the plain headers, so it never fails safe for this.
    real = (ROOT / policy.LANE_WORKFLOW).read_text().split("\n")
    assert job in policy._jobs_by_line(real)


_STEP_A = "      - run: pytest Tests/UI/test_a.py\n"
_SHARDS = "        shard: [1, 2]\n"


@pytest.mark.parametrize(
    "old,new,first",
    [
        (_STEP_A, '      - run: "pytest Tests/UI/test_x.py\nTests/UI/test_y.py"\n' + _STEP_A,
         'Tests/UI/test_y.py"'),
        (_STEP_A, '      - run: "pytest Tests/UI/test_x.py\nname: b"\n' + _STEP_A, 'name: b"'),
        (_STEP_A, "      - run: \"pytest Tests/UI/test_x.py\n'on': b\"\n" + _STEP_A, "'on': b\""),
        (_STEP_A, '      - run: "pytest Tests/UI/test_x.py\nenv:\n  b"\n' + _STEP_A, "env:"),
        (_SHARDS, "        shard: [1,\nconcurrency: x]\n", "concurrency: x]"),
    ],
    ids=["plain", "name-key", "quoted-on-key", "bare-env", "flow-close"],
)
def test_a_continuation_line_at_column_zero_runs_the_ui_lane(lane_repo, old, new, first):
    """TASK-42839 review: GitHub reads on inside a job after a quoted string
    or flow collection continued at column 0 (each workflow here parses, with
    the lane's steps or matrix intact); `_jobs_by_line` reads that line as
    leaving `jobs:` and gives the rest of the lane to no job, even when it
    starts like a top-level key. Before `jobs:` only GitHub's top-level keys
    and YAML's document markers may start at column 0, and after it nothing."""
    continued = _LANES_YAML.replace(old, new)
    assert continued != _LANES_YAML
    owners = policy._jobs_by_line(continued.split("\n"))
    assert owners[continued.split("\n").index(_STEP_A.rstrip("\n"))] == "", "the gap"
    edited = "pytest Tests/UI/test_a.py", "pytest Tests/UI/test_b.py"
    base = _commit_lanes(continued, parent=_byte_exact_base(lane_repo))
    head = _commit_lanes(continued.replace(*edited))
    decided, reason = policy.ui_lane([("M", policy.LANE_WORKFLOW)], base, head)
    assert decided, reason
    assert reason == (
        "UI change detection failed (ValueError: Column-0 line the locator would"
        f" misread: {first})"
    )
    # What may start there before `jobs:`: every top-level key the real
    # workflow uses, the quoted `on`, and the document markers.
    for line in (
        "name: x",
        "run-name: y",
        "on:",
        "'on':",
        "concurrency:",
        "permissions:",
        "jobs:",
        "---",
        "...",
    ):
        assert policy.WORKFLOW_TOP_LEVEL.match(line), line
    for line in ("Tests/UI/test_y.py\"", "foo: bar", "jobsx:", "-", "]"):
        assert not policy.WORKFLOW_TOP_LEVEL.match(line), line


# TASK-43230 review I3: what the UI lane installs is UI input too.


def test_dependency_manifests_are_the_root_pyproject_and_requirements_files():
    assert policy.UI_DEPENDENCY_MANIFESTS == ("pyproject.toml", "requirements*.txt")
    for name in ("pyproject.toml", "requirements.txt", "requirements-test.txt"):
        assert (ROOT / name).is_file(), name
    import tomllib

    dependencies = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"][
        "dependencies"
    ]
    assert any(spec.startswith("textual") for spec in dependencies)


@pytest.mark.parametrize(
    "path,ui",
    [
        ("requirements.txt", True),
        ("requirements-test.txt", True),
        ("requirements-dev.txt", True),
        ("Docs/requirements.txt", False),
        ("packages/tldw_profile_core/requirements.txt", False),
        ("requirements.md", False),
    ],
)
def test_a_requirements_file_change_runs_the_ui_lane(path, ui):
    decided, reason = policy.ui_lane([("M", path)], "a" * 40, "b" * 40)
    assert decided is ui
    assert reason == (f"Dependency manifest: {path}" if ui else "No UI source change")


_PYPROJECT = """\
[project]
name = "demo"
dependencies = ["textual==8.2.8", "rich"]

[project.optional-dependencies]
dev = ["pytest"]

[tool.ruff]
line-length = 88
"""


@pytest.mark.parametrize(
    "old,new,ui",
    [
        ('"textual==8.2.8"', '"textual==8.3.0"', True),
        ('"rich"]', '"rich", "rich-pixels"]', True),
        ("line-length = 88", "line-length = 100", False),
        ('dev = ["pytest"]', 'dev = ["pytest", "hypothesis"]', False),
    ],
)
def test_pyproject_runs_the_ui_lane_only_for_project_dependencies(
    tmp_path, monkeypatch, old, new, ui
):
    monkeypatch.chdir(tmp_path)
    for key in [k for k in os.environ if k.startswith("GIT_")]:
        monkeypatch.delenv(key)

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    git("init", "-q")
    git("config", "user.email", "ci@example.invalid")
    git("config", "user.name", "CI test")
    (tmp_path / "pyproject.toml").write_text(_PYPROJECT)
    git("add", ".")
    git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    (tmp_path / "pyproject.toml").write_text(_PYPROJECT.replace(old, new))
    git("commit", "-qam", "edit")
    head = git("rev-parse", "HEAD")
    decided, reason = policy.ui_lane([("M", "pyproject.toml")], base, head)
    assert decided is ui, reason
    assert reason == ("Dependency manifest: pyproject.toml" if ui else "No UI source change")
    # A pyproject that does not parse fails safe.
    (tmp_path / "pyproject.toml").write_text("[project\n")
    git("commit", "-qam", "broken")
    decided, reason = policy.ui_lane([("M", "pyproject.toml")], head, git("rev-parse", "HEAD"))
    assert decided and reason.startswith("UI change detection failed (TOMLDecodeError")


def test_behind_pr_defers_ui_lane_only_when_merge_queue_is_on(tmp_path, monkeypatch):
    """When MERGE_QUEUE=on, a PR strictly behind dev defers UI Fast Lane until queue rebase."""
    event_file = tmp_path / "event.json"
    out_file = tmp_path / "output.txt"
    base_sha, head_sha = "a" * 40, "b" * 40
    event_file.write_text(
        json.dumps(
            {
                "pull_request": {
                    "base": {"ref": "dev", "sha": base_sha},
                    "head": {"sha": head_sha},
                    "labels": [],
                    "draft": False,
                }
            }
        )
    )
    monkeypatch.setattr(
        policy, "changed_paths", lambda b, h: [("M", "tldw_chatbook/UI/screen.py")]
    )
    monkeypatch.setattr(policy, "select_changes", lambda c, r: {"full": False, "targets": policy.BASE_TESTS, "reason": "Sanity"})
    monkeypatch.setattr(policy, "ui_lane", lambda c, b, h: (True, "UI source"))
    monkeypatch.setattr(policy, "tested_base", lambda head: base_sha)

    def run_case(*, merge_queue, behind_result):
        out_file.write_text("")
        monkeypatch.setattr(policy, "_pr_is_behind_base", lambda *a: behind_result)
        monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_file))
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
        monkeypatch.setenv("GITHUB_SHA", head_sha)
        monkeypatch.setenv("GITHUB_OUTPUT", str(out_file))
        monkeypatch.setenv("GITHUB_REPOSITORY", "rmusser01/tldw_chatbook")
        monkeypatch.setenv("TIERED_ENABLED", "true")
        monkeypatch.setenv("MERGE_QUEUE", merge_queue)
        monkeypatch.setenv("GH_TOKEN", "tok")
        monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
        policy.main()
        return dict(
            line.split("=", 1) for line in out_file.read_text().splitlines() if "=" in line
        )

    # Behind + MERGE_QUEUE=on -> defers UI lane, keeps light sanity check.
    deferred = run_case(merge_queue="on", behind_result=(True, "PR head is 3 commit(s) behind dev"))
    assert deferred["light"] == "true" and deferred["ui"] == "false"

    # Up-to-date + MERGE_QUEUE=on -> runs UI lane.
    current = run_case(merge_queue="on", behind_result=(False, None))
    assert current["light"] == "true" and current["ui"] == "true"

    # Behind + MERGE_QUEUE=off -> runs UI lane.
    queue_off = run_case(merge_queue="off", behind_result=(True, "PR head is 3 commit(s) behind dev"))
    assert queue_off["light"] == "true" and queue_off["ui"] == "true"


def test_pr_is_behind_base_fails_safe_on_errors(monkeypatch):
    # Missing token or invalid SHA -> fail safe (False, None).
    assert policy._pr_is_behind_base("rmusser01/tldw_chatbook", "dev", "b" * 40, None) == (False, None)
    assert policy._pr_is_behind_base("rmusser01/tldw_chatbook", "dev", "not-a-sha", "tok") == (False, None)

    class _FakeResp:
        status = 200

        def __init__(self, payload):
            self._payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(self._payload).encode("utf-8")

    monkeypatch.setattr(policy.urllib.request, "urlopen", lambda req, timeout=10: _FakeResp({"behind_by": 4}))
    assert policy._pr_is_behind_base("rmusser01/tldw_chatbook", "dev", "b" * 40, "tok") == (
        True,
        "PR head is 4 commit(s) behind dev",
    )

    monkeypatch.setattr(policy.urllib.request, "urlopen", lambda req, timeout=10: _FakeResp({"behind_by": 0}))
    assert policy._pr_is_behind_base("rmusser01/tldw_chatbook", "dev", "b" * 40, "tok") == (False, None)

    def _boom(*a, **k):
        raise OSError("network down")

    monkeypatch.setattr(policy.urllib.request, "urlopen", _boom)
    assert policy._pr_is_behind_base("rmusser01/tldw_chatbook", "dev", "b" * 40, "tok") == (False, None)


def test_first_send_guards_cover_light_changes_and_full_admission():
    workflow = (ROOT / ".github/workflows/derived-artifacts.yml").read_text()
    step = workflow.split("Run the admission-sensitive 2 Console P0 regression tests", 1)[1]
    cases = {
        "Tests/Chat/test_console_first_send_review_imports.py": (
            "Chat/console_agent_reply.py",
            "Chat/console_review_delivery.py",
            "Agents/agent_lesson_promotion.py",
            "Chat/console_received_dispatch.py",
            "Chat/console_first_send_modules.py",
        ),
        "Tests/Performance/test_first_send_warmup_gc_overlap.py": (
            "Utils/ui_responsiveness.py",
            "Utils/text_selection_crash_guard.py",
            "Chat/console_first_send_modules.py",
            "UI/Console_Modules/transcript.py",
            "Widgets/Console/console_transcript.py",
            "app_idle_warmup.py",
        ),
    }
    for guard, inputs in cases.items():
        assert guard in step.split("--timeout=300", 1)[0]
        for source in inputs:
            path = "tldw_chatbook/" + source
            assert (ROOT / path).is_file(), path
            assert guard in policy.select_changes([("M", path)], ROOT)["targets"]
