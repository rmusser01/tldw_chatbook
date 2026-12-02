"""TASK-19572: the shape of the one CI check that is meant to be required.

The `Tests` workflow has produced no verdict since 2026-06-26 -- 200-227 minute
runtime against 23-50 merges/day on `dev`, with cancel-in-progress killing every
in-flight run. `derived-artifacts.yml` is the replacement gate: install-free,
~90 s, and safe to mark as a required status check.

These tests pin the properties that make it requireable at all. They are
deliberately shape-only (the workflow cannot be executed here), and every
assertion below corresponds to a way the gate would silently stop gating.
"""

from __future__ import annotations

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = PROJECT_ROOT / ".github" / "workflows" / "derived-artifacts.yml"
LANES = "needs.preflight.outputs.full == 'true' && (github.event_name == 'pull_request' || (github.event_name == 'workflow_dispatch' && (inputs.nightly || inputs.release || inputs.pr != '' || github.ref != 'refs/heads/dev')))"
#: TASK-43230: the UI lane also runs for a light dev PR whose preflight says `ui`.
UI_LANE = "(needs.preflight.outputs.full == 'true' || needs.preflight.outputs.ui == 'true') && (github.event_name == 'pull_request' || (github.event_name == 'workflow_dispatch' && (inputs.nightly || inputs.release || inputs.pr != '' || github.ref != 'refs/heads/dev')))"


#: TASK-43400: the hybrid mode (variable or nightly) picks one of the two UI jobs.
HYBRID = "(vars.UI_LANE_MODE == 'hybrid' || (github.event_name == 'workflow_dispatch' && inputs.nightly))"
PR_3345 = (
    "(github.repository == 'rmusser01/tldw_chatbook' && "
    "((github.event_name == 'pull_request' && github.event.pull_request.base.ref == "
    "'dev' && github.event.pull_request.number == '3345') || "
    "(github.event_name == 'workflow_dispatch' && inputs.pr == '3345')))"
)
SERIAL_UI_LANE = f"{UI_LANE} && !{HYBRID} && !{PR_3345}"
HYBRID_UI_LANE = f"{UI_LANE} && {HYBRID} && !{PR_3345}"
PR_3345_UI_LANE = "(needs.preflight.outputs.full == 'true' || needs.preflight.outputs.ui == 'true')" + f" && {PR_3345}"


def _lane_condition(lane: str) -> str:
    """The `if` a PR lane runs under, which its verdict step repeats."""
    return {
        "ui-fast-lane": SERIAL_UI_LANE,
        "ui-fast-lane-hybrid": HYBRID_UI_LANE,
        "ui-fast-lane-pr-3345": PR_3345_UI_LANE,
    }.get(lane, LANES)
CHECKERS = (
    "tldw_chatbook/css/check_bundle_sync.py",
    "scripts/check_canvas_mermaid_assets.py",
    "scripts/check_profile_owned_path_inventory.py",
    "scripts/check_persistent_diagnostic_inventory.py",
    "scripts/check_backlog_task_ids.py",
    "scripts/check_backlog_task_files.py",
    "scripts/check_adr_numbers.py",
    # TASK-20971. VALID_TABLES['chachanotes'] went stale, was repaired, and
    # went stale again 14.5 hours later; this is its authoring-time half.
    "scripts/check_schema_table_allowlist.py",
    # TASK-21593. Every shipped database index must have an explicit query-plan
    # decision instead of being assumed useful because it exists.
    "scripts/check_index_plan_pins.py",
    # TASK-32800.4. Three of the four P0s in the 2026-09-17 core-runtime review
    # were one defect class with no guard: a synchronous callable handed to
    # run_worker, and a query_one resuming into a removed subtree.
    "scripts/check_textual_worker_contract.py",
    # TASK-32803.1 / ADR-173. Timestamp writers must go through the shared UTC
    # helper: datetime.utcnow() is forbidden and naive datetime.now().isoformat()
    # is ratcheted.
    "scripts/check_timestamp_writers.py",
    # TASK-1513. The production markup census must gate new or grown sites.
    "scripts/check_markup_interpolation.py",
    # TASK-32908. Tests/UI gated nothing on a PR; a verified-green subset now
    # runs in the ui-fast-lane job, and this checker is what stops that subset
    # from being quietly edited away instead of fixed.
    "scripts/check_ui_pr_gate_census.py",
)


#: Each lane the required aggregate depends on, and its verdict step.
VERDICTS = {
    "pr-fast-lane": "Require successful PR fast lane",
    "pr-fast-lane-admission": "Require successful PR fast lane (admission-sensitive)",
    "pr-fast-lane-admission-2": "Require successful PR fast lane (admission-sensitive 2)",
    "pr-fast-lane-admission-3": "Require successful PR fast lane (admission-sensitive 3)",
    "pr-fast-lane-admission-4": "Require successful PR fast lane (admission-sensitive 4)",
    "ui-fast-lane": "Require successful UI fast lane",
    "ui-fast-lane-hybrid": "Require successful UI fast lane (hybrid)",
    "ui-fast-lane-pr-3345": "Require successful UI fast lane (PR 3345)",
    "plugins-recovery-ui": "Require successful managed plugin recovery UI",
    "console-p0-gate": "Require successful Console P0 regression gate",
    "dreams-boundary": "Require successful Dreams and Guardian boundary contracts",
    "dreams-tracking": "Require successful Dreams tracking tests and unlaned riders",
    "architecture-guards": "Require successful Architecture guard contracts",
    "pr-fast-lane-arch": "Require successful PR fast lane (architecture-review tests)",
    "recovered-suites": "Require successful PR lane (recovered suites)",
}


def _workflow() -> dict:
    return yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))


def _job() -> dict:
    return _workflow()["jobs"]["derived-artifacts"]


def _steps() -> list[dict]:
    return _workflow()["jobs"]["preflight"]["steps"]


def test_workflow_has_one_fast_prerequisite_and_one_required_aggregator():
    """The added lanes must not create a second branch-protection context.

    TASK-32908 added `ui-fast-lane` beside `pr-fast-lane`. Both are ordinary
    jobs that report their own square; neither is named under branch
    protection. `derived-artifacts` stays the single required context, and
    `needs` + its verdict steps are what make a red lane fail it -- see
    `test_required_aggregator_fails_when_either_lane_fails`.

    `queue-tick` (the merge queue, spec 2026-10-03) runs after the aggregate and
    is never a required context.
    """
    assert list(_workflow()["jobs"]) == [
        "preflight",
        "dev-light",
        "release-qualification",
        "pr-fast-lane",
        # TASK-34916: the PR Fast Lane's admission-sensitive pytest invocation,
        # moved out when the two steps together reached the 35-min cap.
        "pr-fast-lane-admission",
        # TASK-35575: the admission-sensitive suites' second job, split out
        # when Phase 9's targets took the first to 29.8 of its 35 min.
        "pr-fast-lane-admission-2",
        # Roleplay frame B2b (owner decision 2026-10-31): B2b's mounted Roleplay
        # suites, split out of lane 2 when it hit its 35-min cap at 99%.
        "pr-fast-lane-admission-3",
        # Follow-ups burn-down lanes (owner decision 2026-11-18): the
        # bootstrap_profile files TASK-41307, 41310 and 41313..41316 laned.
        "pr-fast-lane-admission-4",
        "ui-fast-lane",
        # TASK-43400 (owner decision 2026-11-30): the hybrid UI lane, run instead
        # of ui-fast-lane when UI_LANE_MODE=hybrid and on the nightly.
        "ui-fast-lane-hybrid",
        "ui-fast-lane-pr-3345",
        "plugins-recovery-ui",
        # TASK-33621.27: the Console review's P0 regression tests, moved out
        # of pr-fast-lane when they took it to 33m41s of its 35-min cap.
        "console-p0-gate",
        # TASK-34986: PR2921's Dreams/Guardian steps, moved out of
        # console-p0-gate when they took it to 18.7 min of its 20-min cap.
        "dreams-boundary",
        # TASK-34929: Tests/Dreams/test_track_service.py, in no PR lane before.
        "dreams-tracking",
        # TASK-38989: Architecture guards red on dev in no PR lane before.
        "architecture-guards",
        # Architecture-review program tests, split out of pr-fast-lane (cap).
        "pr-fast-lane-arch",
        # Owner decision 2026-11-06: suites runnable again, in no PR lane before.
        "recovered-suites",
        "derived-artifacts",
        "queue-tick",
        # TASK-39153 (owner decision 2026-11-10): Tests/UI/test_library_shell.py
        # by node on pushes to dev; never a PR job, never in the aggregate.
        "library-shell-dev",
        # TASK-40307 (owner decision 2026-11-12, "Push-to-dev job only"): the
        # Backup_Recovery owner suites on pushes to dev; never a PR job.
        "backup-owner-suites-dev",
        # TASK-42154 AC#5 (coordinator decision 2026-11-21): the recovery and
        # first-binding files on pushes to dev, out of the owner-suite step.
        "backup-recovery-binding-dev",
    ]


def test_required_aggregator_fails_when_either_lane_fails():
    """A lane that goes red must take the REQUIRED check down with it.

    Without a verdict step a failing lane shows its own red square while
    `Derived artifacts reproduce from their sources` stays green -- the
    "guard nobody is gated on" shape this whole workflow exists to replace.
    """
    job = _workflow()["jobs"]["derived-artifacts"]
    assert job.get("needs") == ["preflight", "dev-light", "release-qualification", *VERDICTS]
    for lane, step_name in VERDICTS.items():
        verdict = next(step for step in job["steps"] if step.get("name") == step_name)
        # Round 4: `!cancelled()` so one red lane cannot skip the next verdict.
        # TASK-43230: the verdict repeats the lane's own `if`, so it checks the
        # lane exactly when the tier runs it.
        assert verdict["if"] == (
            f"${{{{ !cancelled() && ({_lane_condition(lane)}) && needs.{lane}.result != 'success' }}}}"
        )
        assert verdict["if"] == (
            f"${{{{ !cancelled() && ({_workflow()['jobs'][lane]['if']}) && needs.{lane}.result != 'success' }}}}"
        )
        assert "exit 1" in verdict["run"]


def test_ui_fast_lane_runs_the_census_in_serial_round_robin_shards():
    """TASK-32908: the run CI performs must be the run the census was verified
    against.

    The census was verified serially, in file order, on the same minimal
    dependency set pr-fast-lane installs. xdist, a different plugin set, or a
    different order would all be untested configurations for a gate whose
    entire value is that it is green -- and a gate that lands red trains
    people to ignore it.

    TASK-34353: the serial census outgrew the job's 20-minute cap, so it runs
    as parallel shards picked by the census checker -- each one a
    subsequence of the census, in census order -- never an xdist split.
    TASK-43400 deals those shards by recorded duration instead of round-robin;
    each is still a census subsequence, run serially.
    """
    job = _workflow()["jobs"]["ui-fast-lane"]

    assert job["if"] == SERIAL_UI_LANE
    strategy = job["strategy"]
    assert strategy["fail-fast"] is False  # one red shard must not hide another
    assert list(strategy["matrix"]) == ["shard"]
    # TASK-34917: six, chosen by replaying 26 PR runs' shard logs against the
    # census (heaviest shard 19.7 min at four, 17.4 at five, 14.1 at six; the
    # cap is 20 and a hung private-profile test needs ~3m18s to be reported).
    # A different count re-deals every entry: replay before changing it.
    # TASK-33007 (PR #3057): ten, by the same replay once Phase 7's 92 census
    # entries joined (heaviest shard 15.2 pytest min at nine, 13.7 at ten).
    # TASK-37266..37268: measured 32 slices, retaining the 17-runner ceiling.
    # TASK-39144 (owner decision 2026-11-07, "36 shards, 18 at once"): no
    # re-deal of 34 kept every shard's slowest job 5 min under the cap once
    # the round-12 tail entries joined; 18 at once keeps two waves.
    # Round-14 closeout (owner decision relayed 2026-11-15, "38 shards, 19 at
    # once"): with round 14's tail entries the census floor at 36 was 13.7
    # pytest min a shard; 38 re-deals to 12.94-12.99, still two waves.
    # Round-15 closeout (owner decision 2026-11-16, "42 shards, 21 at once
    # (Recommended)"): with round 15's 97 new entries the census floor at 38
    # was 13.67 pytest min a shard; 42 re-deals to 11.66-12.80, still two waves.
    # TASK-43400 (owner decision 2026-11-30: fewer UI jobs and runner-minutes,
    # shards balanced by recorded duration): 17 shards, all at once, at
    # 29.2 worst-case recorded test-minutes plus 1.75 min of setup and
    # collection a shard, under a 45-min cap with about 24% to grow
    # (test_every_shard_fits_its_cap_at_its_recorded_worst pins that sum).
    assert strategy["matrix"]["shard"] == list(range(1, 18))
    assert strategy["max-parallel"] == 17
    assert job["timeout-minutes"] == 45

    install = next(
        step
        for step in job["steps"]
        if step.get("name") == "Install fast-lane dependencies"
    )["run"]
    assert "requirements-test.txt" not in install
    assert "pytest-xdist" not in install
    assert ".[" not in install

    run = next(
        step
        for step in job["steps"]
        if step.get("name") == "Run the gated Tests/UI slice"
    )["run"]
    # The census checker reads scripts/ui_pr_gate_census.txt and picks the shard, sized by the matrix; its output goes
    # through a file (so its failure fails the step) and an empty shard is
    # refused (bare `pytest` would collect the whole tree).
    assert "scripts/check_ui_pr_gate_census.py --shard" in run
    assert '"${{ strategy.job-index }}" "${{ strategy.job-total }}"' in run
    assert 'mapfile -t SHARD < "$RUNNER_TEMP/ui-shard.txt"' in run
    assert 'test "${#SHARD[@]}" -gt 0' in run
    assert 'pytest "${SHARD[@]}"' in run
    assert "-n auto" not in run and "--dist" not in run
    assert "-p no:randomly" not in run  # not installed; order is collection order


def test_pr_3345_keeps_its_published_ui_budget():
    jobs = _workflow()["jobs"]
    job = jobs["ui-fast-lane-pr-3345"]
    assert job["needs"] == ["preflight"]
    assert job["runs-on"] == jobs["ui-fast-lane"]["runs-on"]
    assert job["timeout-minutes"] == 20
    assert job["strategy"] == {
        "fail-fast": False,
        "max-parallel": 21,
        "matrix": {"shard": list(range(1, 43))},
    }
    assert not job.get("continue-on-error", False)
    steps = job["steps"]
    setup = next(step for step in steps if step.get("uses") == "actions/setup-python@v5")
    assert setup["with"] == {"python-version": "3.12"}
    for name in ("Install fast-lane dependencies", "Run the gated Tests/UI slice"):
        step = next(step for step in steps if step.get("name") == name)
        ordinary = next(
            step for step in jobs["ui-fast-lane"]["steps"] if step.get("name") == name
        )
        if name == "Run the gated Tests/UI slice":
            ordinary = {
                **ordinary,
                "run": ordinary["run"].replace(
                    "check_ui_pr_gate_census.py --shard",
                    "check_ui_pr_gate_census.py --pr-3345-shard",
                ),
            }
        assert step == ordinary
        assert not step.get("continue-on-error", False)
    run = next(step["run"] for step in steps if step.get("name") == "Run the gated Tests/UI slice")
    assert "--timeout=180" in run
    context = {
        "github.repository": "rmusser01/tldw_chatbook",
        "github.event_name": "pull_request",
        "github.event.pull_request.base.ref": "dev",
        "github.event.pull_request.number": 3345,
        "needs.preflight.outputs.full": "true",
    }
    for mode in ("", "hybrid"):
        context["vars.UI_LANE_MODE"] = mode
        assert _evaluate(job["if"], context)
        assert not _evaluate(jobs["ui-fast-lane"]["if"], context)
        assert not _evaluate(jobs["ui-fast-lane-hybrid"]["if"], context)


def _ui_lane_shard_count() -> int:
    return len(_workflow()["jobs"]["ui-fast-lane"]["strategy"]["matrix"]["shard"])


# Every split up to the one the workflow runs, read from the workflow so a
# shard added there is covered here without a second edit.
@pytest.mark.parametrize("total", range(1, _ui_lane_shard_count() + 1))
def test_ui_gate_shards_cover_the_census_once_each_in_census_order(total):
    """TASK-34353: the shards the UI lane runs are exactly the census.

    Drives the real `--shard` command the workflow runs, for each shard of a
    `total`-way split: every census file lands in exactly one shard, no shard
    is empty, and each shard keeps census order.
    """
    import subprocess
    import sys

    checker = PROJECT_ROOT / "scripts" / "check_ui_pr_gate_census.py"
    census = [
        line.strip()
        for line in (PROJECT_ROOT / "scripts" / "ui_pr_gate_census.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    shards = [
        subprocess.run(
            [sys.executable, str(checker), "--shard", str(index), str(total)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
        for index in range(total)
    ]

    assert all(shards)
    assert sorted(path for shard in shards for path in shard) == sorted(census)
    for shard in shards:
        assert shard == [path for path in census if path in shard]


def test_pr_3345_redistributes_the_two_expensive_whole_files(capsys):
    """The dedicated plan moves only its reviewed files and preserves the census."""
    import importlib.util

    checker = PROJECT_ROOT / "scripts" / "check_ui_pr_gate_census.py"
    spec = importlib.util.spec_from_file_location("check_ui_pr_gate_census", checker)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    census = module.read_census(module.CENSUS_PATH)
    total = len(
        _workflow()["jobs"]["ui-fast-lane-pr-3345"]["strategy"]["matrix"]["shard"]
    )

    def assignments(flag):
        owners = {}
        for index in range(total):
            assert module.main([flag, str(index), str(total)]) == 0
            shard = capsys.readouterr().out.splitlines()
            assert shard and set(shard) <= set(census), (flag, shard[:1])
            assert shard == [entry for entry in census if entry in shard]
            for entry in shard:
                assert entry not in owners
                owners[entry] = index + 1
        assert set(owners) == set(census)
        return owners

    ordinary = assignments("--shard")
    integration = assignments("--pr-3345-shard")
    relocated = {
        "Tests/UI/test_console_compaction_hold_cardless_sends.py": 12,
        "Tests/UI/test_console_prompt_queue.py": 20,
        "Tests/UI/test_settings_session_summary_save.py": 25,
        "Tests/UI/test_library_ingest_tilde_path_and_enter_waits.py": 25,
        "Tests/UI/test_settings_save_selected_not_cancelled.py": 27,
        "Tests/UI/test_console_send_draft_snapshot.py": 19,
    }
    assert integration == ordinary | relocated


def test_ui_gate_shard_refuses_an_index_outside_the_split():
    """A mistyped matrix must fail the step, not silently gate nothing."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "check_ui_pr_gate_census",
        PROJECT_ROOT / "scripts" / "check_ui_pr_gate_census.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    with pytest.raises(ValueError):
        module.shard(["a", "b"], 2, 2)


def test_ui_gate_census_is_non_empty_and_every_entry_exists():
    """A census of renamed-away paths collects nothing and still exits 0."""
    census = PROJECT_ROOT / "scripts" / "ui_pr_gate_census.txt"
    entries = [
        line.strip()
        for line in census.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert entries, "the gated Tests/UI census must not be empty"
    assert len(entries) == len(set(entries))
    for entry in entries:
        assert entry.startswith("Tests/UI/")
        # TASK-33621.27: an entry may be one test's node id (`file::test`).
        file_part = entry.split("::", 1)[0]
        assert (PROJECT_ROOT / file_part).is_file(), f"censused file is gone: {entry}"


def test_triggers_are_not_path_filtered():
    """A path-filtered required check never reports and blocks the PR forever.

    GitHub leaves a skipped required check on "Expected - waiting for status to
    be reported", so a docs-only PR would be unmergeable. At ~90 s the job is
    cheap enough to run unconditionally; adding `paths:` is the one edit that
    would brick merges without failing anything.
    """
    triggers = _workflow()[True]  # PyYAML parses the bare `on:` key as True
    assert set(triggers) == {"pull_request", "push", "workflow_dispatch"}
    for event, config in triggers.items():
        assert not (config or {}).get("paths"), f"{event} must not be path-filtered"
        assert not (config or {}).get("paths-ignore"), f"{event} must not path-ignore"


def test_every_checker_runs():
    """Every registered checker is invoked, so one job covers the census."""
    script = "\n".join(step.get("run", "") for step in _steps())
    for checker in CHECKERS:
        assert checker in script, f"{checker} is not run by the required job"


def test_local_preflight_runs_the_same_checker_inventory_in_order():
    """Local authoring checks must not silently omit a required CI checker."""
    preflight = (PROJECT_ROOT / "scripts" / "preflight.sh").read_text(encoding="utf-8")

    positions = [preflight.index(checker) for checker in CHECKERS]

    assert positions == sorted(positions)


def test_checker_steps_survive_an_earlier_failure():
    """One red checker must not hide the others.

    With the default `success()` condition the first failure skips the rest, so
    a burn-down needs one push per checker. `!cancelled()` reports all of the
    drift in a single run while still failing the job.
    """
    checker_steps = [
        step for step in _steps()
        if any(checker in step.get("run", "") for checker in CHECKERS)
    ]
    assert len(checker_steps) == len(CHECKERS)
    for step in checker_steps:
        assert "cancelled()" in str(
            step.get("if", "")
        ), f"step {step.get('name')!r} would be skipped after an earlier failure"


def test_job_installs_nothing():
    """Install-free is what keeps this at ~90 s; a pip install re-creates the
    runtime that made the Tests workflow unusable."""
    job = _job()
    assert "pip install" not in yaml.safe_dump(job)
    for step in job["steps"]:
        uses = step.get("uses", "")
        assert not uses.startswith("actions/setup-python") or "cache" not in (
            step.get("with") or {}
        ), "no pip cache is needed when nothing is installed"


def test_preflight_must_pass_before_every_application_lane():
    jobs = _workflow()["jobs"]
    preflight = jobs["preflight"]
    assert "needs" not in preflight and "if" not in preflight
    assert preflight["timeout-minutes"] == 10
    assert not preflight.get("continue-on-error", False)
    assert all(not step.get("continue-on-error", False) for step in preflight["steps"])
    for lane in VERDICTS:
        assert jobs[lane]["needs"] == ["preflight"]
        if lane not in {"dev-light", "release-qualification"}:
            assert jobs[lane]["if"] == _lane_condition(lane)
    verdict = next(step for step in _job()["steps"] if step.get("name") == "Require successful preflight")
    assert verdict["if"] == "${{ !cancelled() && needs.preflight.result != 'success' }}"
    assert "exit 1" in verdict["run"]
    assert _job()["if"] == "${{ always() }}"


def test_preflight_checks_selectors_without_installing_or_loading_the_application():
    steps = _steps()
    install = next(step for step in steps if step.get("name") == "Install preflight test tools")
    assert install["run"] == "python -m pip install pytest PyYAML ruff==0.16.6"
    selector = next(step for step in steps if step.get("name") == "PR lane test targets resolve without overlaps")
    assert selector["if"] == "${{ !cancelled() }}"
    assert "--noconftest" in selector["run"]
    assert "test_every_pr_lane_pytest_step_has_disjoint_targets" in selector["run"]
    assert "test_every_node_id_target_in_a_pr_lane_step_resolves" in selector["run"]
    assert "uses" not in _job()["steps"][0], "aggregate must not repeat checkout or setup"


def test_derived_artifact_checkers_use_mermaid_builder_python_pin():
    setup = next(
        step for step in _steps() if step.get("uses") == "actions/setup-python@v5"
    )

    assert setup["with"] == {"python-version": "3.12.11"}
    assert _workflow()["jobs"]["preflight"]["runs-on"] == (
        "${{ (github.event_name != 'pull_request' || "
        "github.event.pull_request.head.repo.full_name == github.repository) && "
        "vars.CI_CONTROL_RUNNER || 'ubuntu-24.04' }}"
    )


def test_required_check_name_is_stable():
    """Renaming this silently detaches branch protection from the job."""
    assert _job()["name"] == "Derived artifacts reproduce from their sources"


def test_dispatch_inputs_name_the_pr_or_the_run_to_wait_for():
    """A manual full-gate dispatch names its PR. A queue kick names none, so the lanes skip; the
    queue's own kick names the run its tick waits for (spec V4: the queue wakes through this file,
    the only queue file on main, so the only one GitHub will dispatch)."""
    dispatch = _workflow()[True]["workflow_dispatch"]
    assert dispatch["inputs"]["pr"] == {"description": "PR number (manual full-gate dispatch)", "required": False,
                                        "type": "string", "default": ""}
    assert dispatch["inputs"]["wait_run"] == {
        "description": "A run the queue tick waits for before deciding (set by the merge queue)",
        "required": False, "type": "string", "default": ""}


def test_queue_tick_runs_after_ci_and_is_never_required():
    jobs = _workflow()["jobs"]
    tick = jobs["queue-tick"]
    assert tick["needs"] == ["derived-artifacts"]
    assert "queue-tick" not in jobs["derived-artifacts"].get("needs", [])
    assert tick["if"].startswith("!cancelled() &&")
    assert "vars.MERGE_QUEUE == 'dry' || vars.MERGE_QUEUE == 'on'" in tick["if"]
    assert "github.event_name == 'workflow_dispatch'" in tick["if"]
    assert "auto_merge" not in tick["if"], (
        "the payload's auto_merge is a trigger-time snapshot; disarm-push-rearm leaves it null, "
        "so gating on it means red author runs never wake the queue"
    )
    assert "github.event.pull_request.head.repo.full_name == github.repository" in tick["if"]
    assert "push" not in tick["if"], "pushes to dev are merge-queue.yml's job"
    assert tick["permissions"] == {"contents": "write", "pull-requests": "write", "actions": "write"}
    assert _workflow()["permissions"] == {"contents": "read"}
    checkout = tick["steps"][0]
    assert checkout["uses"] == "actions/checkout@v4" and checkout["with"] == {
        "ref": "dev",
        "persist-credentials": False,
    }
    assert tick["steps"][1]["run"] == "python3 scripts/merge_queue.py"
    assert tick["steps"][1]["env"] == {"GH_TOKEN": "${{ github.token }}", "MERGE_QUEUE": "${{ vars.MERGE_QUEUE }}",
                                       "WAIT_RUN": "${{ inputs.wait_run }}"}


def test_branch_dispatch_without_pr_runs_the_gate():
    """A no-`pr` dispatch off `dev` must still run the lanes, or the required check

    can be greened with zero tests run (spike F2: a dispatched run counts as the
    PR's required context). Only a no-`pr` dispatch ON `dev` is the cheap manual
    queue kick.
    """
    workflow = _workflow()
    for job_name in VERDICTS:
        assert workflow["jobs"][job_name]["if"] == _lane_condition(job_name)
    for lane, step_name in VERDICTS.items():
        step = next(
            step
            for step in workflow["jobs"]["derived-artifacts"]["steps"]
            if step.get("name") == step_name
        )
        if lane == "ui-fast-lane-pr-3345":
            assert not _evaluate(step["if"], {
                "github.event_name": "workflow_dispatch",
                "github.ref": "refs/heads/integration",
                "needs.preflight.outputs.full": "true",
                f"needs.{lane}.result": "skipped",
            })
        else:
            assert "github.ref != 'refs/heads/dev'" in step["if"]


def _evaluate(expression: str, context: dict) -> object:
    """A GitHub Actions expression over `context` (dotted names; missing is
    null), for the operators these conditions use: `!`, `&&`, `||`, `==`,
    `!=`, parentheses, string literals, `cancelled()` and `always()`. `&&` and
    `||` return an operand, and `==` compares strings case-insensitively and
    other mixes as numbers, as GitHub does."""
    import math
    import re

    text = expression.strip()
    if text.startswith("${{") and text.endswith("}}"):
        text = text[3:-2]
    tokens = re.findall(r"'[^']*'|==|!=|&&|\|\||[!()]|[A-Za-z_][\w.-]*", text)
    assert "".join(tokens) == re.sub(r"\s+", "", text), f"untokenized: {text}"
    position = 0

    def peek():
        return tokens[position] if position < len(tokens) else None

    def take():
        nonlocal position
        position += 1
        return tokens[position - 1]

    def truthy(value):
        return value not in (None, False, "", 0)

    def number(value):
        if value is None or value == "":
            return 0.0
        if isinstance(value, bool):
            return float(value)
        try:
            return float(value)
        except ValueError:
            return math.nan

    def equal(left, right):
        if isinstance(left, str) and isinstance(right, str):
            return left.lower() == right.lower()
        return number(left) == number(right)

    def primary():
        token = take()
        if token == "(":
            value = either()
            assert take() == ")"
            return value
        if token.startswith("'"):
            return token[1:-1]
        if peek() == "(":
            take(), take()
            return {"cancelled": False, "always": True}[token]
        return context.get(token)

    # GitHub's precedence, tightest first: `!`, then `==`/`!=`, `&&`, `||`. So
    # `!a == b` is `(!a) == b` (review M8).
    def unary():
        if peek() == "!":
            take()
            return not truthy(unary())
        return primary()

    def comparison():
        left = unary()
        while peek() in ("==", "!="):
            operator, right = take(), unary()
            left = equal(left, right) is (operator == "==")
        return left

    def both():
        left = comparison()
        while peek() == "&&":
            take()
            right = comparison()
            left = right if truthy(left) else left
        return left

    def either():
        left = both()
        while peek() == "||":
            take()
            right = both()
            left = left if truthy(left) else right
        return left

    value = either()
    assert position == len(tokens), f"trailing tokens in {text}"
    return value


#: Preflight's outputs and the event, for each kind of run (TASK-43230).
_TIERS = {
    "dev PR, no UI source": (
        {"github.event_name": "pull_request", "github.ref": "refs/pull/1/merge"},
        {"full": "false", "light": "true", "ui": "false"},
        {"dev-light"},
    ),
    "dev PR, UI source": (
        {"github.event_name": "pull_request", "github.ref": "refs/pull/1/merge"},
        {"full": "false", "light": "true", "ui": "true"},
        {"dev-light", "ui-fast-lane"},
    ),
    "dev PR, UI source, UI_LANE_MODE=hybrid": (
        {"github.event_name": "pull_request", "github.ref": "refs/pull/1/merge",
         "vars.UI_LANE_MODE": "hybrid"},
        {"full": "false", "light": "true", "ui": "true"},
        {"dev-light", "ui-fast-lane-hybrid"},
    ),
    "dev PR, UI source, UI_LANE_MODE=other": (
        {"github.event_name": "pull_request", "github.ref": "refs/pull/1/merge",
         "vars.UI_LANE_MODE": "serial"},
        {"full": "false", "light": "true", "ui": "true"},
        {"dev-light", "ui-fast-lane"},
    ),
    "main PR, or ci:full": (
        {"github.event_name": "pull_request", "github.ref": "refs/pull/1/merge"},
        {"full": "true", "light": "false", "ui": "false"},
        set(VERDICTS) - {"ui-fast-lane-hybrid", "ui-fast-lane-pr-3345"},
    ),
    "main PR, UI_LANE_MODE=hybrid": (
        {"github.event_name": "pull_request", "github.ref": "refs/pull/1/merge",
         "vars.UI_LANE_MODE": "hybrid"},
        {"full": "true", "light": "false", "ui": "false"},
        set(VERDICTS) - {"ui-fast-lane", "ui-fast-lane-pr-3345"},
    ),
    "PR 3345, even if hybrid is enabled": (
        {"github.repository": "rmusser01/tldw_chatbook", "github.event_name": "pull_request",
         "github.event.pull_request.number": 3345, "github.event.pull_request.base.ref": "dev",
         "vars.UI_LANE_MODE": "hybrid"},
        {"full": "true", "light": "false", "ui": "false"},
        set(VERDICTS) - {"ui-fast-lane", "ui-fast-lane-hybrid"},
    ),
    "manual dispatch naming PR 3345": (
        {
            "github.repository": "rmusser01/tldw_chatbook",
            "github.event_name": "workflow_dispatch",
            "github.ref": "refs/heads/integration",
            "inputs.pr": "3345",
            "vars.UI_LANE_MODE": "hybrid",
        },
        {"full": "true", "light": "false", "ui": "false"},
        set(VERDICTS) - {"ui-fast-lane", "ui-fast-lane-hybrid"},
    ),
    "manual dispatch naming a different PR": (
        {
            "github.repository": "rmusser01/tldw_chatbook",
            "github.event_name": "workflow_dispatch",
            "github.ref": "refs/heads/integration",
            "inputs.pr": "3346",
        },
        {"full": "true", "light": "false", "ui": "false"},
        set(VERDICTS) - {"ui-fast-lane-hybrid", "ui-fast-lane-pr-3345"},
    ),
    "push to dev": (
        {"github.event_name": "push", "github.ref": "refs/heads/dev"},
        {"full": "false", "light": "true", "ui": "false"},
        {"dev-light"},
    ),
    "nightly dispatch": (
        {"github.event_name": "workflow_dispatch", "github.ref": "refs/heads/dev",
         "inputs.nightly": True, "inputs.release": False, "inputs.pr": ""},
        {"full": "true", "light": "true", "ui": "false"},
        {"dev-light", *VERDICTS} - {"ui-fast-lane", "ui-fast-lane-pr-3345"},  # hybrid, whatever the variable
    ),
    "queue kick on dev": (
        {"github.event_name": "workflow_dispatch", "github.ref": "refs/heads/dev",
         "inputs.nightly": False, "inputs.release": False, "inputs.pr": ""},
        {"full": "true", "light": "false", "ui": "false"},
        set(),
    ),
}


@pytest.mark.parametrize("tier", list(_TIERS))
def test_each_verdict_accepts_a_skip_only_when_its_tier_skips_the_lane(tier):
    """TASK-43230: the required job always reports. A lane the tier skips may be
    `skipped`; a lane it runs must succeed, so a failure, a cancellation or an
    unexpected skip of that lane fails the required check."""
    event, outputs, running = _TIERS[tier]
    jobs = _workflow()["jobs"]
    steps = {step.get("name"): step for step in jobs["derived-artifacts"]["steps"]}
    verdicts = {**VERDICTS, "dev-light": "Require selected dev smoke tests"}
    context = {**event, **{f"needs.preflight.outputs.{k}": v for k, v in outputs.items()}}
    ran = set()
    for lane, step_name in verdicts.items():
        runs = bool(_evaluate(jobs[lane]["if"], context))
        ran |= {lane} if runs else set()
        for result in ("success", "failure", "cancelled", "skipped"):
            fails = bool(
                _evaluate(steps[step_name]["if"], {**context, f"needs.{lane}.result": result})
            )
            assert fails is (runs and result != "success"), (tier, lane, result)
    assert ran == running
    # TASK-43400: one UI mode per run, never both and never neither when it should run.
    assert len({"ui-fast-lane", "ui-fast-lane-hybrid", "ui-fast-lane-pr-3345"} & ran) <= 1


def test_the_expression_reader_follows_github_semantics():
    assert _evaluate("${{ !cancelled() && 'A' == 'a' }}", {}) is True
    assert _evaluate("x || 'fallback'", {}) == "fallback"
    assert _evaluate("inputs.pr != ''", {}) is False  # null equals '' as a number
    assert _evaluate("(a == 'true' || b == 'true') && c", {"b": "true", "c": "x"}) == "x"


def test_not_binds_tighter_than_equality_as_in_github():
    """Review M8: `!a == b` is `(!a) == b`, not `!(a == b)`."""
    context = {"a": "", "b": "x"}
    assert _evaluate("!a == b", context) is False  # true == 'x': 1 vs NaN
    assert _evaluate("!(a == b)", context) is True
    assert _evaluate("!a == b", {"a": "x", "b": False}) is True  # false == false
    assert _evaluate("!a != b && !c", {"a": "", "b": "x", "c": ""}) is True


def _pytest_step_targets() -> list[tuple[str, tuple[str, ...]]]:
    import shlex

    steps = []
    for job_name in (
        "pr-fast-lane",
        "pr-fast-lane-admission",
        "pr-fast-lane-admission-2",
        "pr-fast-lane-admission-3",
        "pr-fast-lane-admission-4",
        "plugins-recovery-ui",
        "console-p0-gate",
        "dreams-boundary",
        "dreams-tracking",
        "architecture-guards",
        "pr-fast-lane-arch",
        "recovered-suites",
    ):
        for step in _workflow()["jobs"][job_name]["steps"]:
            run = step.get("run", "")
            if not run.lstrip().startswith("pytest"):
                continue
            tokens = shlex.split(run.replace("\\\n", " "))
            targets = tuple(t for t in tokens[1:] if t == "Tests" or t.startswith("Tests/"))
            steps.append((f"{job_name}: {step['name']}", targets))
    return steps


def _census_checker():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "census_overlap", PROJECT_ROOT / "scripts" / "check_ui_pr_gate_census.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_pr_lane_pytest_step_has_disjoint_targets():
    """TASK-33621.27 review: pytest collapses overlapping arguments (ADR-103).

    With a file listed whole beside its own node ids, pytest collected 1 of
    its 21 tests and the step stayed green. The census checker refuses that
    for the UI lane; this is the same rule, through the same helper, for
    every pytest step of the PR lanes: no node id beside its whole file, no
    target under a listed directory, nothing listed twice.
    """
    steps = _pytest_step_targets()
    assert tuple(name for name, _ in steps) == (
        "pr-fast-lane: Run fast PR contract",
        "pr-fast-lane-admission: Run admission-sensitive suites",
        "pr-fast-lane-admission-2: Run project-chat UAT",
        "pr-fast-lane-admission-2: Run admission-sensitive suites 2",
        "pr-fast-lane-admission-3: Run admission-sensitive suites 3",
        "pr-fast-lane-admission-4: Run admission-sensitive suites 4",
        "plugins-recovery-ui: Run managed plugin recovery UI journeys",
        "plugins-recovery-ui: Run managed native hook and MCP event suites",
        "console-p0-gate: Run the sandboxed Console P0 regression tests",
        "console-p0-gate: Run the restore Console P0 regression tests",
        "console-p0-gate: Run the traced Console P0 regression tests",
        "console-p0-gate: Run the admission-sensitive Console P0 regression tests",
        "console-p0-gate: Run the admission-sensitive 2 Console P0 regression tests",
        "dreams-boundary: Run Dreams and Guardian boundary contracts",
        "dreams-boundary: Run Dreams admission-sensitive contracts",
        "dreams-tracking: Run the Dreams tracking tests and unlaned riders",
        "architecture-guards: Run Architecture guard contracts",
        "pr-fast-lane-arch: Run the architecture-review tests",
        "recovered-suites: Run the recovered suites",
    )
    overlapping = _census_checker().overlapping_targets
    for name, targets in steps:
        assert targets, f"{name} lists no targets"
        problems = overlapping(targets)
        assert not problems, f"{name}:\n" + "\n".join(problems)


def test_every_node_id_target_in_a_pr_lane_step_resolves():
    """A renamed test or parametrize id makes pytest exit 4 with "not found"."""
    resolve = _census_checker().resolve_node
    for name, targets in _pytest_step_targets():
        for target in targets:
            file_part, _, node = target.partition("::")
            assert (PROJECT_ROOT / file_part).exists(), f"{name}: {file_part} is gone"
            if node:
                reason = resolve(PROJECT_ROOT / file_part, node)
                assert reason is None, f"{name}: {target}: {reason}"


@pytest.mark.parametrize(
    "mutation", ["wrong-job", "moved-back", "missing", "duplicate", "order", "overlap", "unresolved"]
)
def test_pr_step_contract_rejects_location_and_target_drift(monkeypatch, mutation):
    workflow = _workflow()
    fast = workflow["jobs"]["pr-fast-lane"]["steps"]
    # TASK-34986: the Dreams/Guardian boundary steps' own job.
    p0 = workflow["jobs"]["dreams-boundary"]["steps"]
    step = p0[-2]
    if mutation == "wrong-job":
        fast.append(p0.pop(-2))
    elif mutation == "moved-back":
        workflow["jobs"]["console-p0-gate"]["steps"].append(p0.pop(-2))
    elif mutation == "missing":
        p0.pop(-2)
    elif mutation == "duplicate":
        p0.append(dict(step))
    elif mutation == "order":
        p0[-2:] = reversed(p0[-2:])
    elif mutation == "overlap":
        step["run"] += " Tests/Dreams/test_dispatch_currentness.py"
    else:
        step["run"] = step["run"].replace(
            "Tests/Dreams/test_dispatch_currentness.py",
            "Tests/Dreams/test_dispatch_currentness.py::test_missing_ci_witness",
        )
    monkeypatch.setattr(f"{__name__}._workflow", lambda: workflow)
    with pytest.raises(AssertionError):
        test_every_pr_lane_pytest_step_has_disjoint_targets()
        test_every_node_id_target_in_a_pr_lane_step_resolves()


# TASK34406: bounded current source/custody witnesses in the real required lane.
# TASK-42513 (round 26): the GC node now runs inside its whole file in
# dreams-tracking, so it is no longer listed here (nothing runs twice).
_PR3023_CRITICAL_TARGETS = (
    "Tests/Chat/test_console_trace_admission_gc.py::test_collection_between_admission_and_reservation_preserves_exact_revision",
    "Tests/Chat/test_console_trace_admission_gc.py::test_canonical_ancestry_cannot_retain_payload_through_another_owners_policy",
    "Tests/Chat/test_console_retry_json_wire.py::test_json_schema_retry_fence_precedes_actual_http[unchanged-groq]",
    "Tests/Chat/test_console_retry_json_wire.py::test_json_schema_retry_fence_precedes_actual_http[changed-type-groq]",
    "Tests/Chat/test_console_retry_json_identity.py::test_failed_retry_rejects_python_equal_json_changes[true-to-one-response_format-deepseek]",
    "Tests/Chat/test_console_retry_json_identity.py::test_failed_retry_rejects_python_equal_json_changes[unchanged-response_format-deepseek]",
    "Tests/Chat/test_console_native_commit.py::test_owned_native_commit_drains_original_callback_and_connection_after_global_cancel",
    "Tests/Chat/test_console_shared_tool_cache.py::test_stock_cold_adopts_once_and_warm_reuses_without_payload_decode",
    "Tests/Chat/test_console_context_presentation_current.py::test_context_display_retains_exact_native_handle_through_cancel[True]",
    "Tests/UI/test_console_hook_refresh_lifetime.py::test_cancelled_visit_drains_actual_native_custody[True]",
    "Tests/UI/test_console_received_intent_feedback.py::test_actual_send_receives_intent_before_original_configuration_read",
    "Tests/UI/test_console_browser_current_native_lifetime.py::test_current_host_shutdown_drains_original_browser_callback[all_created-False]",
    "Tests/UI/test_console_preparing_current_sources.py::test_preparing_changed_source_after_original_tab_await_replays_full",
    "Tests/UI/test_console_final_poll_completion.py::test_idle_final_poll_waits_for_original_full_refresh",
    "Tests/Performance/test_collections_extraction_shutdown.py::test_collections_shutdown_retains_real_interrupted_settlement[all_created]",
)
# TASK-42533 (round 26): they moved, still last, with the admission-sensitive
# step's tail into its own matrix profile.
_PR3023_STEP = (
    "console-p0-gate: Run the admission-sensitive 2 Console P0 regression tests"
)


def test_pr3023_critical_targets_run_in_required_admission_step():
    steps = _pytest_step_targets()
    targets = dict(steps)[_PR3023_STEP]
    assert tuple(targets[-len(_PR3023_CRITICAL_TARGETS):]) == _PR3023_CRITICAL_TARGETS
    for target in _PR3023_CRITICAL_TARGETS:
        assert sum(targets.count(target) for _, targets in steps) == 1, target


# TASK-34975 (PR #3493 port, 2026-11-22): the held context-display read that
# Close must drain. It runs in the same step just before the PR3023 nodes, in
# its own group: TASK-34406's tuple above is a bounded set that stays last.
_TASK34975_CLOSE_DRAIN_TARGETS = (
    "Tests/Chat/test_console_context_presentation_current.py::test_session_close_drains_context_display_and_refuses_a_new_read",
)


def test_task34975_close_drain_target_runs_just_before_the_pr3023_witnesses():
    steps = _pytest_step_targets()
    targets = dict(steps)[_PR3023_STEP]
    end = len(targets) - len(_PR3023_CRITICAL_TARGETS)
    start = end - len(_TASK34975_CLOSE_DRAIN_TARGETS)
    assert tuple(targets[start:end]) == _TASK34975_CLOSE_DRAIN_TARGETS
    for target in _TASK34975_CLOSE_DRAIN_TARGETS:
        assert sum(targets.count(target) for _, targets in steps) == 1, target


# TASK-42342 (2026-11-22): the held prompt mix-in reads that Close must drain,
# a controller-owned read the runtime never observed, and a controller read
# started during Close's hook drain. Its own group, just before TASK-34975's,
# so that group's slice above stays exact.
_TASK42342_CLOSE_DRAIN_TARGETS = (
    "Tests/Chat/test_console_context_presentation_current.py::test_session_close_drains_a_prompt_mixin_read_and_refuses_a_new_one",
    "Tests/Chat/test_console_context_presentation_current.py::test_session_close_drains_a_controller_read_issued_during_its_hook_drain",
)


def test_task42342_close_drain_target_runs_just_before_the_task34975_group():
    steps = _pytest_step_targets()
    targets = dict(steps)[_PR3023_STEP]
    end = (
        len(targets)
        - len(_PR3023_CRITICAL_TARGETS)
        - len(_TASK34975_CLOSE_DRAIN_TARGETS)
    )
    start = end - len(_TASK42342_CLOSE_DRAIN_TARGETS)
    assert tuple(targets[start:end]) == _TASK42342_CLOSE_DRAIN_TARGETS
    for target in _TASK42342_CLOSE_DRAIN_TARGETS:
        assert sum(targets.count(target) for _, targets in steps) == 1, target


@pytest.mark.parametrize("mutation", ["missing", "wrong-step", "duplicate", "order"])
def test_pr3023_membership_rejects_actual_workflow_drift(monkeypatch, mutation):
    workflow = _workflow()
    steps = workflow["jobs"]["console-p0-gate"]["steps"]
    step = next(s for s in steps if s.get("name") == _PR3023_STEP.split(": ", 1)[1])
    target = _PR3023_CRITICAL_TARGETS[0]
    assert target in step["run"]  # A negative test must first have the real witness.
    if mutation == "missing":
        step["run"] = step["run"].replace(target, "", 1)
    elif mutation == "wrong-step":
        step["run"] = step["run"].replace(target, "", 1)
        other = next(s for s in steps if s.get("name") == "Run the sandboxed Console P0 regression tests")
        other["run"] += " " + target
    elif mutation == "duplicate":
        step["run"] += " " + target
    else:
        following = _PR3023_CRITICAL_TARGETS[1]
        step["run"] = step["run"].replace(target, "PR3023_SWAP", 1).replace(following, target, 1).replace("PR3023_SWAP", following, 1)
    monkeypatch.setattr(f"{__name__}._workflow", lambda: workflow)
    with pytest.raises(AssertionError):
        test_pr3023_critical_targets_run_in_required_admission_step()


def _library_shell_shard_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "library_shell_push_shard",
        PROJECT_ROOT / "scripts" / "library_shell_push_shard.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_library_shell_runs_by_node_on_dev_pushes_only_and_is_never_required():
    """TASK-39153 (owner decision 2026-11-10, "Push-to-dev job only").

    The file runs whole, split by node, on each push to dev and on no pull
    request; a red shard must never reach the required aggregate. Same
    install line and serial pytest flags as the UI lane.
    """
    import shlex

    workflow = _workflow()
    jobs = workflow["jobs"]
    job = jobs["library-shell-dev"]
    assert job["needs"] == ["preflight"]
    assert job["if"] == "(github.event_name == 'push' && github.ref == 'refs/heads/dev' && vars.CI_TIERED_ENABLED != 'true') || (github.event_name == 'workflow_dispatch' && inputs.nightly)"
    assert "library-shell-dev" not in jobs["derived-artifacts"]["needs"]
    assert not any(
        "library-shell-dev" in str(step.get("if", "")) + str(step.get("run", ""))
        for step in jobs["derived-artifacts"]["steps"]
    )
    assert job["timeout-minutes"] == 20
    strategy = job["strategy"]
    assert strategy["fail-fast"] is False
    assert strategy["matrix"] == {"shard": list(range(1, 15))}
    assert strategy["max-parallel"] == 7
    assert not job.get("continue-on-error", False)
    install = next(
        s for s in job["steps"] if s.get("name") == "Install fast-lane dependencies"
    )
    fast = next(
        s
        for s in jobs["pr-fast-lane"]["steps"]
        if s.get("name") == "Install fast-lane dependencies"
    )
    assert shlex.split(install["run"]) == shlex.split(fast["run"])
    run = next(
        s for s in job["steps"] if s.get("name") == "Run the Library shell shard"
    )["run"]
    assert "pytest --collect-only -q Tests/UI/test_library_shell.py" in run
    assert "python scripts/library_shell_push_shard.py" in run
    assert 'test "${#SHARD[@]}" -gt 0' in run
    ui_run = next(
        s
        for s in jobs["ui-fast-lane"]["steps"]
        if s.get("name") == "Run the gated Tests/UI slice"
    )["run"]
    for flag in ("--timeout=180", "--durations=0 --durations-min=0", "--tb=short"):
        assert flag in run and flag in ui_run
    assert "-n" not in shlex.split(run.replace("\\\n", " "), comments=True)
    # TASK-38948 (owner decision 2026-11-10, "Off the gate, reorder next"): the
    # 100 ms Send-feedback nodes keep running on dev pushes, once (the first
    # shard) and whatever that shard's own result, as the job's last step with
    # the UI lane's flags. CI showed them passing (16 of 16 cases in eight
    # dev-push runs, 2026-11-13..15), so they are back on the UI census by node
    # (2026-11-15, round-14 closeout); the watch step stays.
    watch = job["steps"][-1]
    assert watch["name"] == "Watch the 100 ms Send-feedback nodes"
    assert watch["if"] == "${{ !cancelled() && strategy.job-index == 0 }}"
    watched = [
        "Tests/UI/test_console_received_intent_feedback.py::"
        f"test_actual_send_paints_sending_and_accepts_input_within_100ms[{case}]"
        for case in ("enter", "send-button")
    ]
    assert shlex.split(watch["run"].replace("\\\n", " ")) == [
        "pytest",
        *watched,
        "--timeout=180",
        "--durations=0",
        "--durations-min=0",
        "--tb=short",
    ]
    census = (PROJECT_ROOT / "scripts" / "ui_pr_gate_census.txt").read_text(
        encoding="utf-8"
    )
    assert all(census.splitlines().count(node) == 1 for node in watched)
    assert "Tests/UI/test_console_received_intent_feedback.py\n" not in census


def test_library_shell_shards_partition_the_kept_nodes():
    """Every kept node runs in exactly one shard, in collection order; the
    deselected ones run in none; a stale deselect entry is refused."""
    module = _library_shell_shard_module()
    target = module.TARGET
    nodes = [f"{target}::test_{index}" for index in range(30)]
    collect = "\n".join([*nodes, "", "30 tests collected in 1.00s"])
    assert module.collected_nodes(collect) == nodes
    deselected = [nodes[3], nodes[17]]
    shards = [module.shard(nodes, deselected, index, 4) for index in range(4)]
    flat = [node for shard in shards for node in shard]
    assert sorted(flat) == sorted(set(nodes) - set(deselected))
    assert len(flat) == len(set(flat))
    for shard in shards:
        assert shard == sorted(shard, key=nodes.index)
    with pytest.raises(ValueError, match="deselected but not collected"):
        module.shard(nodes, [f"{target}::test_gone"], 0, 4)
    with pytest.raises(ValueError):
        module.shard(nodes, [], 4, 4)


def test_library_shell_deselect_entries_resolve_and_each_says_why():
    """Each left-out node is a test the file defines, under a reason line."""
    module = _library_shell_shard_module()
    lines = module.DESELECT_PATH.read_text(encoding="utf-8").splitlines()
    entries = module.read_deselected()
    assert entries, "an empty list would mean the file is green: remove the list"
    assert len(entries) == len(set(entries))
    resolve = _census_checker().resolve_node
    for entry in entries:
        file_part, _, node = entry.partition("::")
        assert file_part == module.TARGET
        assert resolve(PROJECT_ROOT / file_part, node) is None, entry
        above = lines[lines.index(entry) - 1]
        assert above.startswith("# ") and len(above) > 2, f"{entry} has no reason line"


def _assert_mcp_workbench_census_coverage(entries):
    import ast
    from collections import Counter

    path = "Tests/UI/test_mcp_workbench.py"
    source = ast.parse((PROJECT_ROOT / path).read_text())
    expected = {
        f"{path}::{node.name}"
        for node in source.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
    }
    assert len(expected) == 279
    selected = [entry for entry in entries if entry.split("::", 1)[0] == path]
    assert Counter(selected) == Counter(expected)
    overlaps = _census_checker().overlapping_targets
    for name, targets in _pytest_step_targets():
        assert not overlaps([*selected, *targets]), name


def test_mcp_workbench_coverage_moves_whole_to_existing_ui_shards():
    census = _census_checker()
    _assert_mcp_workbench_census_coverage(census.read_census(census.CENSUS_PATH))


@pytest.mark.parametrize(
    "mutation", ("missing", "duplicate", "whole-file", "second-owner")
)
def test_mcp_workbench_relocation_rejects_coverage_loss_or_overlap(
    monkeypatch, mutation
):
    census = _census_checker()
    entries = census.read_census(census.CENSUS_PATH)
    path = "Tests/UI/test_mcp_workbench.py"
    target = next(entry for entry in entries if entry.startswith(path + "::"))
    if mutation == "missing":
        entries.remove(target)
    elif mutation == "duplicate":
        entries.append(target)
    elif mutation == "whole-file":
        entries.append(path)
    else:
        monkeypatch.setitem(
            globals(), "_pytest_step_targets", lambda: [("second owner", (path,))]
        )
    with pytest.raises(AssertionError):
        _assert_mcp_workbench_census_coverage(entries)
