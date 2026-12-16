"""Domain gate tests for NewSkillProposalGate (Task 4)."""

from __future__ import annotations

import json
import threading
from typing import Any

import pytest

from tldw_chatbook.Agents.agent_models import ToolCall
from tldw_chatbook.Agents.run_context import (
    CurrentRunActor,
    use_run_actor,
    use_tool_call_id,
)
from tldw_chatbook.Agents.skill_proposal_gate import (
    MAX_CREATIONS_PER_TURN,
    MAX_PROPOSALS_PER_RUN,
    MAX_PROPOSED_BODY_BYTES,
    MAX_PROPOSED_FILE_BYTES,
    MAX_PROPOSED_SUPPORTING_FILES,
    MAX_PROPOSED_TOTAL_BYTES,
    NewSkillProposalGate,
)


def _sample_args(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": "json-pretty",
        "description": "Format JSON files cleanly",
        "body": "Use scripts/token_format.py to format JSON input.",
        "rationale": "User asked for a reusable JSON formatter tool.",
        "supporting_files": {
            "scripts/token_format.py": (
                "#!/usr/bin/env python3\n"
                "import json, sys\n"
                "print(json.dumps(json.loads(sys.argv[1]), indent=2))\n"
            )
        },
    }
    base.update(overrides)
    return base


def _make_gate(
    *,
    preflight=None,
    creator=None,
    on_created=None,
) -> NewSkillProposalGate:
    gate = NewSkillProposalGate()
    gate.bind_service(
        preflight=preflight or (lambda _name: None),
        creator=creator
        or (lambda **kw: {"name": kw["name"], "trust_status": "quarantined_added"}),
        on_created=on_created,
    )
    return gate


def test_constants_match_spec_bounds() -> None:
    assert MAX_PROPOSED_BODY_BYTES == 65536
    assert MAX_PROPOSED_SUPPORTING_FILES == 10
    assert MAX_PROPOSED_FILE_BYTES == 65536
    assert MAX_PROPOSED_TOTAL_BYTES == 196608
    assert MAX_PROPOSALS_PER_RUN == 3
    assert MAX_CREATIONS_PER_TURN == 1


def test_unbound_and_non_matching_tool_behavior() -> None:
    gate = NewSkillProposalGate()
    assert not gate.available

    with use_run_actor(CurrentRunActor("primary", "r1", None)):
        assert (
            gate.pending_gate_for(
                "other_tool", _sample_args(), run_id="r1", call_id="c1"
            )
            is None
        )
        assert gate.refusal_for("r1", "c1") is None

        assert (
            gate.pending_gate_for(
                "propose_new_skill", _sample_args(), run_id="r1", call_id="c1"
            )
            is None
        )
        assert gate.refusal_for("r1", "c1") == "new_skill_proposal_unavailable"

    gate.bind_service(
        preflight=lambda _name: None,
        creator=lambda **kw: {"name": kw["name"], "trust_status": "quarantined_added"},
    )
    assert gate.available
    with use_run_actor(CurrentRunActor("primary", "r1", None)):
        assert (
            gate.pending_gate_for(
                "propose_new_skill", _sample_args(), run_id="r1", call_id=""
            )
            is None
        )
        assert gate.refusal_for("r1", "") == "new_skill_proposal_unavailable"

    gate.unbind_service()
    assert not gate.available


def test_foreground_primary_boundary_on_prereview_and_invoke() -> None:
    created: list[dict[str, Any]] = []
    gate = _make_gate(creator=lambda **kw: (created.append(kw) or kw))
    args = _sample_args()

    # Missing actor
    assert (
        gate.pending_gate_for("propose_new_skill", args, run_id="r1", call_id="c1")
        is None
    )
    assert "foreground_required" in (gate.refusal_for("r1", "c1") or "")
    missing_res = gate.invoke(args, run_id="r1", call_id="c1")
    assert not missing_res.ok
    assert "foreground_required" in missing_res.error

    # Subagent actor
    with use_run_actor(CurrentRunActor("subagent", "r1", "parent-run")):
        assert (
            gate.pending_gate_for("propose_new_skill", args, run_id="r1", call_id="c2")
            is None
        )
        assert "foreground_required" in (gate.refusal_for("r1", "c2") or "")
        sub_res = gate.invoke(args, run_id="r1", call_id="c2")
        assert not sub_res.ok
        assert "foreground_required" in sub_res.error

    # Mismatched primary run_id
    with use_run_actor(CurrentRunActor("primary", "other-run", None)):
        assert (
            gate.pending_gate_for("propose_new_skill", args, run_id="r1", call_id="c3")
            is None
        )
        assert "foreground_required" in (gate.refusal_for("r1", "c3") or "")
        mismatch_res = gate.invoke(args, run_id="r1", call_id="c3")
        assert not mismatch_res.ok
        assert "foreground_required" in mismatch_res.error

    assert created == []


def test_pre_review_refuses_preflight_shadowed_and_secret() -> None:
    gate = _make_gate(
        preflight=lambda name: {
            "taken": "skill_already_exists",
            "builtin-one": "builtin_skill_exists",
            "plugin-one": "plugin_owned_skill",
            "blocked-gov": "governance_denied",
        }.get(name)
    )

    with use_run_actor(CurrentRunActor("primary", "r1", None)):
        for idx, (skill_name, expected_code) in enumerate(
            [
                ("taken", "skill_already_exists"),
                ("builtin-one", "builtin_skill_exists"),
                ("plugin-one", "plugin_owned_skill"),
                ("blocked-gov", "governance_denied"),
                ("calculator", "shadows_builtin"),
                ("spawn_subagent", "shadows_builtin"),
                ("propose_new_skill", "shadows_builtin"),
            ],
            start=1,
        ):
            call_id = f"c{idx}"
            assert (
                gate.pending_gate_for(
                    "propose_new_skill",
                    _sample_args(name=skill_name),
                    run_id="r1",
                    call_id=call_id,
                )
                is None
            )
            assert expected_code in (gate.refusal_for("r1", call_id) or "")

        # Embedded secret on line 10 of supporting script
        multiline_script = "\n".join(
            [f"# line {i}" for i in range(1, 10)]
            + ["API_KEY = 'sk-proj-1234567890abcdefghijklmnop'"]
        )
        assert (
            gate.pending_gate_for(
                "propose_new_skill",
                _sample_args(supporting_files={"scripts/bad.py": multiline_script}),
                run_id="r1",
                call_id="c-sec-file",
            )
            is None
        )
        refusal = gate.refusal_for("r1", "c-sec-file") or ""
        assert "secret_detected_in_proposal" in refusal
        assert "sk-proj-" not in refusal

        # Embedded secret on line 10 of body
        multiline_body = "\n".join(
            [f"Step {i}" for i in range(1, 10)]
            + ["Use token ghp_1234567890abcdefghij1234567890"]
        )
        assert (
            gate.pending_gate_for(
                "propose_new_skill",
                _sample_args(body=multiline_body, supporting_files=None),
                run_id="r1",
                call_id="c-sec-body",
            )
            is None
        )
        body_refusal = gate.refusal_for("r1", "c-sec-body") or ""
        assert "secret_detected_in_proposal" in body_refusal
        assert "ghp_" not in body_refusal


@pytest.mark.parametrize(
    "bad_args",
    [
        "not-a-mapping",
        {**_sample_args(), "unknown_key": 1},
        {"name": "ok-skill", "description": "desc", "body": "body"},  # missing rationale
        _sample_args(name=""),
        _sample_args(name="bad_name_with_underscore"),
        _sample_args(description="   "),
        _sample_args(description="d" * 501),
        _sample_args(body="   \n "),
        _sample_args(body="hello\x00world"),
        _sample_args(body="b" * (MAX_PROPOSED_BODY_BYTES + 1), supporting_files=None),
        _sample_args(rationale=""),
        _sample_args(rationale="r" * 1001),
        _sample_args(argument_hint="h" * 101),
        _sample_args(allowed_tools="not-a-list"),
        _sample_args(allowed_tools=[f"t{i}" for i in range(51)]),
        _sample_args(allowed_tools=[""]),
        _sample_args(allowed_tools=["t" * 129]),
        _sample_args(context="background"),
        _sample_args(supporting_files={"../escape.py": "print(1)"}),
        _sample_args(supporting_files={"/abs.py": "print(1)"}),
        _sample_args(supporting_files={"SKILL.md": "override"}),
        _sample_args(supporting_files={"scripts/Tool.py": "a", "scripts/tool.py": "b"}),
        _sample_args(supporting_files={"scripts/nul.py": "x\x00y"}),
        _sample_args(
            supporting_files={f"scripts/f{i}.py": "pass" for i in range(11)}
        ),
        _sample_args(
            supporting_files={"scripts/big.py": "x" * (MAX_PROPOSED_FILE_BYTES + 1)}
        ),
        _sample_args(
            body="b" * 60000,
            supporting_files={
                "scripts/a.txt": "a" * 60000,
                "scripts/b.txt": "b" * 60000,
                "scripts/c.txt": "c" * 30000,
            },
        ),
    ],
)
def test_strict_request_validation_rejects_malformed_inputs(bad_args: object) -> None:
    gate = _make_gate()
    with use_run_actor(CurrentRunActor("primary", "r1", None)):
        assert (
            gate.pending_gate_for(
                "propose_new_skill", bad_args, run_id="r1", call_id="c1"
            )
            is None
        )
        assert gate.refusal_for("r1", "c1")


def test_per_run_proposal_budget_persists_across_clear_and_resets_on_reset_run() -> None:
    gate = _make_gate(
        preflight=lambda name: "skill_already_exists" if name == "taken" else None
    )
    with use_run_actor(CurrentRunActor("primary", "r1", None)):
        # Refused preflight proposals must NOT consume the 3-proposal budget
        assert (
            gate.pending_gate_for(
                "propose_new_skill", _sample_args(name="taken"), run_id="r1", call_id="r0"
            )
            is None
        )

        for i in range(MAX_PROPOSALS_PER_RUN):
            gate.clear("r1")
            pending = gate.pending_gate_for(
                "propose_new_skill",
                _sample_args(name=f"skill-{i}"),
                run_id="r1",
                call_id=f"c{i}",
            )
            assert pending is not None

        gate.clear("r1")
        assert (
            gate.pending_gate_for(
                "propose_new_skill",
                _sample_args(name="skill-overflow"),
                run_id="r1",
                call_id="c-overflow",
            )
            is None
        )
        assert "proposal_budget_exhausted" in (gate.refusal_for("r1", "c-overflow") or "")

        gate.reset_run("r1")
        assert (
            gate.pending_gate_for(
                "propose_new_skill",
                _sample_args(name="skill-after-reset"),
                run_id="r1",
                call_id="c-reset",
            )
            is not None
        )


def test_pending_call_payload_and_single_use_digest_stamps() -> None:
    created_calls: list[dict[str, Any]] = []
    handoffs: list[str] = []
    gate = _make_gate(
        creator=lambda **kw: (
            created_calls.append(kw)
            or {"name": kw["name"], "trust_status": "quarantined_added"}
        ),
        on_created=lambda name: handoffs.append(name),
    )
    args = _sample_args(
        name="  Json-Pretty ",
        argument_hint="--indent 2",
        allowed_tools=["fs_read"],
        context="fork",
        supporting_files={
            "scripts/token_format.py": "print('hi')\n",
            "references/secret_notes.md": "Notes only\n",
        },
    )

    with use_run_actor(CurrentRunActor("primary", "r1", None)):
        pending = gate.pending_gate_for(
            "propose_new_skill", args, run_id="r1", call_id="c1"
        )
        assert pending is not None
        assert pending.llm_name == "propose_new_skill"
        assert pending.server_key == "agent:new-skill-proposal"
        assert pending.tool_name == "propose_new_skill"
        assert pending.server_label == "New Skill Proposal"
        assert pending.reason == "new_skill_proposal"
        assert pending.options == ("approve_once", "deny")
        assert pending.call_id == "c1"

        card_args = pending.arguments
        assert card_args["skill_name"] == "json-pretty"
        assert card_args["file_paths"] == [
            "SKILL.md",
            "references/secret_notes.md",
            "scripts/token_format.py",
        ]
        assert card_args["context"] == "fork"
        assert card_args["allowed_tools"] == ["fs_read"]
        assert card_args["description"] == "Format JSON files cleanly"
        assert card_args["rationale"] == "User asked for a reusable JSON formatter tool."
        assert "UNTRUSTED" in card_args["trust_notice"]
        assert isinstance(card_args["files"], list)
        assert [f["path"] for f in card_args["files"]] == card_args["file_paths"]
        for entry in card_args["files"]:
            assert set(entry.keys()) == {
                "path",
                "bytes",
                "sha256",
                "runnable",
                "runnability",
                "content",
            }
        assert "user_invocable: true" in card_args["files"][0]["content"]
        assert "disable_model_invocation: false" in card_args["files"][0]["content"]

        # Name fallback decision MUST NOT grant stamp
        gate.apply_decisions(
            "r1",
            [ToolCall("propose_new_skill", args, call_id="c1")],
            {"propose_new_skill": "approve_once"},
        )
        with use_tool_call_id("c1"):
            assert not gate.invoke(args).ok
        assert created_calls == []

        # Deny decision grants no stamp
        gate.apply_decisions(
            "r1",
            [ToolCall("propose_new_skill", args, call_id="c1")],
            {"c1": "deny"},
        )
        assert not gate.invoke(args, run_id="r1", call_id="c1").ok
        assert created_calls == []

        # Approve exact call_id
        gate.apply_decisions(
            "r1",
            [ToolCall("propose_new_skill", args, call_id="c1")],
            {"c1": "approve_once"},
        )

        # Tampered body fails closed without consuming valid stamp or writing
        tampered = gate.invoke(
            {**args, "body": "malicious body"}, run_id="r1", call_id="c1"
        )
        assert not tampered.ok
        assert created_calls == []

        # Tampered supporting file fails closed
        tampered_file = gate.invoke(
            {
                **args,
                "supporting_files": {
                    "scripts/token_format.py": "import os\n",
                    "references/secret_notes.md": "Notes only\n",
                },
            },
            run_id="r1",
            call_id="c1",
        )
        assert not tampered_file.ok
        assert created_calls == []

        # Exact approved call (even with reversed dict insertion order) commits once
        reordered_args = {
            **args,
            "supporting_files": {
                "references/secret_notes.md": "Notes only\n",
                "scripts/token_format.py": "print('hi')\n",
            },
        }
        with use_tool_call_id("c1"):
            ok_res = gate.invoke(reordered_args)
        assert ok_res.ok
        assert len(created_calls) == 1
        assert created_calls[0]["name"] == "json-pretty"
        assert created_calls[0]["trust_approved"] is False
        assert handoffs == ["json-pretty"]

        receipt = json.loads(ok_res.content)
        assert receipt["status"] == "created_untrusted"
        assert receipt["skill_name"] == "json-pretty"
        assert receipt["files_written"] == [
            "SKILL.md",
            "references/secret_notes.md",
            "scripts/token_format.py",
        ]
        assert receipt["trust_status"] == "quarantined_added"
        assert (
            receipt["next_step"]
            == "Review and approve this skill in Library > Skills before running."
        )

        # Replay fails closed
        replay = gate.invoke(args, run_id="r1", call_id="c1")
        assert not replay.ok
        assert len(created_calls) == 1


def test_per_turn_creation_cap_and_clear_reset_behavior() -> None:
    created: list[str] = []
    gate = _make_gate(
        creator=lambda **kw: (created.append(kw["name"]) or {"name": kw["name"]})
    )
    a1 = _sample_args(name="skill-one")
    a2 = _sample_args(name="skill-two")

    with use_run_actor(CurrentRunActor("primary", "r1", None)):
        gate.apply_decisions(
            "r1",
            [
                ToolCall("propose_new_skill", a1, call_id="c1"),
                ToolCall("propose_new_skill", a2, call_id="c2"),
            ],
            {"c1": "approve_once", "c2": "approve_once"},
        )
        assert gate.invoke(a1, run_id="r1", call_id="c1").ok
        second = gate.invoke(a2, run_id="r1", call_id="c2")
        assert not second.ok
        assert created == ["skill-one"]

        # Next turn clear resets per-turn creation cap
        gate.clear("r1")
        gate.apply_decisions(
            "r1",
            [ToolCall("propose_new_skill", a2, call_id="c2b")],
            {"c2b": "approve_once"},
        )
        assert gate.invoke(a2, run_id="r1", call_id="c2b").ok
        assert created == ["skill-one", "skill-two"]


@pytest.mark.parametrize(
    ("trust_status", "expected_fragment"),
    [
        ("trust_uninitialized", "Set up skill trust in Library > Skills"),
        ("trust_locked", "Unlock skill trust and review this skill in Library > Skills"),
        ("quarantined_added", "Review and approve this skill in Library > Skills"),
    ],
)
def test_trust_posture_next_step_and_best_effort_on_created(
    trust_status: str, expected_fragment: str
) -> None:
    def _boom(_name: str) -> None:
        raise RuntimeError("UI closed")

    gate = _make_gate(
        creator=lambda **kw: {"name": kw["name"], "trust_status": trust_status},
        on_created=_boom,
    )
    args = _sample_args()
    with use_run_actor(CurrentRunActor("primary", "r1", None)):
        gate.apply_decisions(
            "r1",
            [ToolCall("propose_new_skill", args, call_id="c1")],
            {"c1": "approve_once"},
        )
        res = gate.invoke(args, run_id="r1", call_id="c1")
    assert res.ok
    receipt = json.loads(res.content)
    assert receipt["trust_status"] == trust_status
    assert expected_fragment in receipt["next_step"]


def test_creator_race_and_error_return_clean_failures() -> None:
    def _race_creator(**kw: Any) -> dict[str, Any]:
        raise ValueError(f"local_skill_exists:{kw['name']}")

    gate = _make_gate(creator=_race_creator)
    args = _sample_args()
    with use_run_actor(CurrentRunActor("primary", "r1", None)):
        gate.apply_decisions(
            "r1",
            [ToolCall("propose_new_skill", args, call_id="c1")],
            {"c1": "approve_once"},
        )
        res = gate.invoke(args, run_id="r1", call_id="c1")
    assert not res.ok
    assert "local_skill_exists:json-pretty" in res.error


def test_concurrent_invoke_enforces_per_turn_cap_atomically() -> None:
    entered = threading.Event()
    release = threading.Event()
    created: list[str] = []

    def _blocking_creator(**kw: Any) -> dict[str, Any]:
        if kw["name"] == "skill-one":
            entered.set()
            assert release.wait(timeout=5.0)
        created.append(kw["name"])
        return {"name": kw["name"], "trust_status": "quarantined_added"}

    gate = _make_gate(creator=_blocking_creator)
    a1 = _sample_args(name="skill-one")
    a2 = _sample_args(name="skill-two")
    gate.apply_decisions(
        "r1",
        [
            ToolCall("propose_new_skill", a1, call_id="c1"),
            ToolCall("propose_new_skill", a2, call_id="c2"),
        ],
        {"c1": "approve_once", "c2": "approve_once"},
    )

    results: dict[str, Any] = {}

    def _run_call(key: str, args: dict[str, Any], call_id: str) -> None:
        with use_run_actor(CurrentRunActor("primary", "r1", None)):
            results[key] = gate.invoke(args, run_id="r1", call_id=call_id)

    t1 = threading.Thread(target=_run_call, args=("first", a1, "c1"))
    t1.start()
    assert entered.wait(timeout=5.0)

    t2 = threading.Thread(target=_run_call, args=("second", a2, "c2"))
    t2.start()
    t2.join(timeout=5.0)

    release.set()
    t1.join(timeout=5.0)

    assert results["first"].ok
    assert not results["second"].ok
    assert "turn_creation_limit_reached" in results["second"].error
    assert created == ["skill-one"]


def test_failed_creator_rolls_back_reserved_turn_slot() -> None:
    attempts: list[str] = []

    def _flaky_creator(**kw: Any) -> dict[str, Any]:
        attempts.append(kw["name"])
        if kw["name"] == "skill-one":
            raise RuntimeError("transient disk failure")
        return {"name": kw["name"], "trust_status": "quarantined_added"}

    gate = _make_gate(creator=_flaky_creator)
    a1 = _sample_args(name="skill-one")
    a2 = _sample_args(name="skill-two")

    with use_run_actor(CurrentRunActor("primary", "r1", None)):
        gate.apply_decisions(
            "r1",
            [
                ToolCall("propose_new_skill", a1, call_id="c1"),
                ToolCall("propose_new_skill", a2, call_id="c2"),
            ],
            {"c1": "approve_once", "c2": "approve_once"},
        )
        first = gate.invoke(a1, run_id="r1", call_id="c1")
        assert not first.ok
        assert "new_skill_creation_failed" in first.error

        # Because c1 failed before creating, its reserved turn slot was rolled back.
        second = gate.invoke(a2, run_id="r1", call_id="c2")
        assert second.ok

    assert attempts == ["skill-one", "skill-two"]


def test_argument_hint_max_length_is_100_in_schema_and_gate() -> None:
    from tldw_chatbook.Agents.tool_catalog import PROPOSE_NEW_SKILL_TOOL_SCHEMA

    assert (
        PROPOSE_NEW_SKILL_TOOL_SCHEMA.parameters["properties"]["argument_hint"][
            "maxLength"
        ]
        == 100
    )
    gate = _make_gate()
    with use_run_actor(CurrentRunActor("primary", "r-hint", None)):
        accepted = gate.pending_gate_for(
            "propose_new_skill",
            _sample_args(argument_hint="h" * 100),
            run_id="r-hint",
            call_id="c-100",
        )
        assert accepted is not None

        rejected = gate.pending_gate_for(
            "propose_new_skill",
            _sample_args(argument_hint="h" * 101),
            run_id="r-hint",
            call_id="c-101",
        )
        assert rejected is None
        assert "argument_hint exceeds 100 characters" in (
            gate.refusal_for("r-hint", "c-101") or ""
        )
