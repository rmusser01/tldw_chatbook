"""ADR-367: opt-in local capacity must preserve hosted and fork routing."""

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
TEST_JOBS = (
    "pr-fast-lane",
    "pr-fast-lane-admission",
    "pr-fast-lane-admission-2",
    "pr-fast-lane-admission-3",
    "pr-fast-lane-admission-4",
    "ui-fast-lane",
    "ui-fast-lane-pr-3345",
    "console-p0-gate",
    "dreams-boundary",
    "dreams-tracking",
    "architecture-guards",
    "pr-fast-lane-arch",
    "recovered-suites",
)
ROUTES = [
    ("derived-artifacts.yml", job, "test", "ubuntu-latest") for job in TEST_JOBS
] + [
    ("derived-artifacts.yml", "preflight", "control", "ubuntu-24.04"),
    ("derived-artifacts.yml", "derived-artifacts", "control", "ubuntu-latest"),
    ("derived-artifacts.yml", "queue-tick", "control", "ubuntu-latest"),
    ("merge-queue.yml", "cancel-superseded", "control", "ubuntu-latest"),
    ("merge-queue.yml", "queue", "control", "ubuntu-latest"),
    ("lint.yml", "gate-new", "control", "ubuntu-latest"),
    ("lint.yml", "gate-ratchet", "control", "ubuntu-latest"),
    ("derived-artifacts.yml", "library-shell-dev", "hosted", "ubuntu-latest"),
]


@pytest.fixture(scope="module")
def workflows():
    return {
        name: yaml.safe_load((WORKFLOWS / name).read_text())
        for name in {route[0] for route in ROUTES}
    }


def _runner(expression: str, context: dict[str, str]) -> str:
    if not expression.startswith("${{"):
        return expression
    expression = expression.removeprefix("${{").removesuffix("}}").strip()
    for name, value in context.items():
        expression = expression.replace(name, repr(value))
    # These expressions use only string equality and short-circuit operators,
    # whose value-returning semantics match Python for these string inputs.
    return eval(
        expression.replace("&&", " and ").replace("||", " or "), {"__builtins__": {}}
    )


@pytest.mark.parametrize("workflow,job,pool,hosted", ROUTES)
@pytest.mark.parametrize(
    "event,head_repo",
    [
        ("pull_request", "owner/repo"),
        ("pull_request", "fork/repo"),
        ("pull_request", ""),
        ("push", ""),
        ("workflow_dispatch", ""),
    ],
)
@pytest.mark.parametrize("test_label", ["", "local-test"])
@pytest.mark.parametrize("control_label", ["", "local-control"])
def test_runner_routing(
    workflows, workflow, job, pool, hosted, event, head_repo, test_label, control_label
):
    selected = _runner(
        workflows[workflow]["jobs"][job]["runs-on"],
        {
            "github.event_name": event,
            "github.event.pull_request.head.repo.full_name": head_repo,
            "github.repository": "owner/repo",
            "vars.CI_TEST_RUNNER": test_label,
            "vars.CI_CONTROL_RUNNER": control_label,
        },
    )
    expected = hosted
    if event == "pull_request":
        if head_repo == "owner/repo":
            if pool == "test":
                expected = test_label or hosted
            elif pool == "control":
                expected = control_label or hosted
    elif pool == "control":
        expected = control_label or hosted
    assert selected == expected


def test_p0_profiles_each_run_once_without_fail_fast(workflows):
    jobs = workflows["derived-artifacts.yml"]["jobs"]
    p0 = jobs["console-p0-gate"]
    assert p0["strategy"] == {
        "fail-fast": False,
        "max-parallel": (
            "${{ (github.repository == 'rmusser01/tldw_chatbook' && "
            "github.event_name == 'pull_request' && "
            "github.event.pull_request.base.ref == 'dev' && "
            "github.event.pull_request.number == '3345') && 4 || 5 }}"
        ),
        # TASK-42533: the admission-sensitive step's tail is a fourth profile.
        "matrix": {
            "profile": [
                "sandboxed",
                "restore",
                "traced",
                "admission-sensitive",
                "admission-sensitive 2",
            ]
        },
    }
    tests = [
        step
        for step in p0["steps"]
        if step.get("run", "").lstrip().startswith("pytest")
    ]
    for profile in p0["strategy"]["matrix"]["profile"]:
        selected = [
            step
            for step in tests
            if step.get("if")
            == "${{ !cancelled() && matrix.profile == '" + profile + "' }}"
        ]
        assert len(selected) == 1
        assert selected[0]["name"] == f"Run the {profile} Console P0 regression tests"
    assert len(tests) == 5  # TASK-43740: the traced profile
    assert p0["timeout-minutes"] == 35
    assert jobs["dreams-boundary"]["timeout-minutes"] == 35
    assert {"console-p0-gate", "dreams-boundary"} <= set(
        jobs["derived-artifacts"]["needs"]
    )


@pytest.mark.parametrize(
    "job,contract_name",
    [
        ("pr-fast-lane", "Run fast PR contract"),
        ("dev-light", "Run CI contracts and selected smoke tests"),
    ],
)
def test_fast_lane_provisions_node_before_executable_ci_contracts(
    workflows, job, contract_name
):
    steps = workflows["derived-artifacts.yml"]["jobs"][job]["steps"]
    contract = next(
        i for i, step in enumerate(steps) if step.get("name") == contract_name
    )
    assert any(
        step.get("uses", "").startswith("actions/setup-node@")
        and str(step.get("with", {}).get("node-version")) == "24"
        and not step.get("if")
        for step in steps[:contract]
    )
