"""Run the light tier's selected tests in a separate pytest invocation per file.

bootstrap_profile and sandboxed suites must not share a process (TASK-32873),
so each file gets its own. The CI contracts and the PARALLEL_SUITES files use
xdist workers to fit the light tier's time budget. Every failure is reported.

TASK-47841: a large selection runs on several runners. Each matrix job runs
every LIGHT_SHARDS-th file from position LIGHT_SHARD (strategy.job-index and
job-total), so Tests/CI runs once, in the first shard.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

NO_TESTS_COLLECTED = 5
# TASK-42628: the CI contracts took about 10 min serially, most of a light run.
CONTRACT_WORKERS = ["-n", "4"]
# These suites have been qualified with these workers to meet the smoke budget.
PARALLEL_SUITES = {
    "Tests/Architecture/test_backup_owner_inventory.py": CONTRACT_WORKERS,
    "Tests/Backup_Recovery/test_canvas_recovery_validation.py": CONTRACT_WORKERS,
    "Tests/Backup_Recovery/test_home_citation_retirement.py": CONTRACT_WORKERS,
    # PR #3771: 12 to 20 minutes serially.
    "Tests/Backup_Recovery/test_mobile_captured_sqlite.py": ["-n", "2"],
    # TASK-48754: 6.5 (10 on a slow runner) and 14 minutes serially, in one
    # shard. Two workers, as their child processes have time limits.
    "Tests/Backup_Recovery/test_mobile_content_settings.py": ["-n", "2"],
    "Tests/Backup_Recovery/test_mobile_history_files.py": ["-n", "2"],
    # TASK-32472: 16 to 19 (23 on a slow runner) and 12 to 15 minutes serially,
    # in one shard that was cancelled at the 40-minute cap twice in PR 4367.
    "Tests/Backup_Recovery/test_mobile_consolidation_lifecycle.py": ["-n", "2"],
    "Tests/Backup_Recovery/test_mobile_source_control_inventory.py": ["-n", "2"],
    "Tests/CI": CONTRACT_WORKERS,
    "Tests/Chat/test_console_failed_call_retry_ownership.py": CONTRACT_WORKERS,
    "Tests/Chat/test_console_hook_context_trace_component.py": CONTRACT_WORKERS,
    "Tests/Chat/test_console_trace_action_calls.py": CONTRACT_WORKERS,
    # The native scheduling probes use two workers to limit contention.
    "Tests/Chat/test_console_workflow_scheduling.py": ["-n", "2"],
    "Tests/Chat/test_workflow_activity_admission.py": CONTRACT_WORKERS,
    "Tests/Chat/test_workflow_native_journeys.py": CONTRACT_WORKERS,
    "Tests/Chat/test_workflow_phase_wave_native.py": CONTRACT_WORKERS,
    "Tests/UI/test_console_trace_recovery_after_provider_error.py": CONTRACT_WORKERS,
    # TASK-47790: the native chat flow suites, which a harness change runs all
    # four of (tier_policy.HARNESS_SUITES); serially they took the smoke job
    # past its 40 minutes.
    "Tests/UI/test_console_native_chat_flow_messages.py": CONTRACT_WORKERS,
    "Tests/UI/test_console_native_chat_flow_send.py": CONTRACT_WORKERS,
    "Tests/UI/test_console_native_chat_flow_sessions.py": CONTRACT_WORKERS,
    "Tests/UI/test_console_native_chat_flow_workspace.py": CONTRACT_WORKERS,
    "Tests/UI/test_console_workflow_controls.py": CONTRACT_WORKERS,
    "Tests/UI/test_console_workflow_navigation.py": CONTRACT_WORKERS,
    "Tests/UI/test_settings_advanced_disclosures.py": CONTRACT_WORKERS,
    "Tests/UI/test_settings_connect_key_rows.py": CONTRACT_WORKERS,
    "Tests/UI/test_settings_connect_rows.py": CONTRACT_WORKERS,
    "Tests/UI/test_settings_connect_tab_budget.py": CONTRACT_WORKERS,
    "Tests/UI/test_settings_state_line_unsaved_count.py": CONTRACT_WORKERS,
}


def plan(targets: object) -> list[list[str]]:
    """Group `Tests/CI` plus the targets by file; a whole file wins over its nodes."""
    if (
        not isinstance(targets, list)
        or not targets
        or not all(
            isinstance(t, str) and t.startswith("Tests/") and ".." not in t.split("/")
            for t in targets
        )
    ):
        raise SystemExit("Refusing missing or invalid test selection")
    files: dict[str, list[str]] = {}
    for target in ["Tests/CI", *targets]:
        files.setdefault(target.split("::", 1)[0], []).append(target)
    # pytest narrows `f f::n` to `f::n`, so a whole file must run alone.
    return [[path] if path in nodes else nodes for path, nodes in files.items()]


def shard() -> tuple[int, int]:
    """This job's (index, total) of the smoke matrix; (0, 1) when run alone."""
    try:
        index = int(os.environ.get("LIGHT_SHARD", "0"))
        total = int(os.environ.get("LIGHT_SHARDS", "1"))
    except ValueError:
        index, total = -1, 0
    # A bad index would run nothing and pass, so it fails the job instead.
    if not 0 <= index < total:
        raise SystemExit("Refusing an invalid smoke shard")
    return index, total


def main(run=subprocess.run) -> int:
    failed = []
    index, total = shard()
    for nodes in plan(json.loads(os.environ["CI_TEST_TARGETS"]))[index::total]:
        # Same flags as the PR lanes: plugin autoload on, 180 s per test.
        workers = PARALLEL_SUITES.get(nodes[0], []) if len(nodes) == 1 else []
        code = run(
            [sys.executable, "-m", "pytest", *nodes, *workers]
            + ["--timeout=180", "--tb=short"]
        ).returncode
        if code == NO_TESTS_COLLECTED:
            print(f"::warning::{nodes[0]} collected no tests", flush=True)
        elif code:
            failed.append(nodes[0].split("::", 1)[0])
    if failed:
        print("Failed: " + ", ".join(failed), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
