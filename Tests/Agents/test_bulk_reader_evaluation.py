"""Focused evidence for the opt-in bulk-reader comparison tool."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "evaluate_bulk_reader.py"
TEST_PYTHON = Path(sys.executable)


@pytest.fixture(autouse=True)
def synthetic_model_capacity(monkeypatch):
    # The recording models have no provider catalog entry. Give them a known
    # context capacity so the real schema-budget policy can disclose four tools.
    monkeypatch.setattr(
        "tldw_chatbook.Agents.agent_service.get_model_token_limit",
        lambda *_args: 128_000,
    )


def _load_evaluator():
    assert SCRIPT_PATH.is_file(), "bulk-reader evaluator has not been implemented"
    spec = importlib.util.spec_from_file_location("bulk_reader_evaluator", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fence(name: str, args: dict) -> str:
    return f"```tool_call\n{json.dumps({'name': name, 'arguments': args})}\n```"


def _corpus(path: Path, *, source_path: str = "notes/policy.txt") -> Path:
    payload = {
        "schema_version": 1,
        "id": "bulk-reader-test-corpus",
        "description": "A minimal pinned synthetic comparison corpus.",
        "rubric": {
            "method": "manual",
            "criteria": ["fact coverage", "citation accuracy", "absence honesty"],
        },
        "cases": [
            {
                "id": "renewal-exception",
                "category": "repository",
                "question": "What is the renewal period and its exception?",
                "sources": {
                    source_path: (
                        "Standard renewal is 30 days.\n"
                        "Exception: lunar accounts renew after 45 days.\n"
                    )
                },
                "expected_facts": [
                    "Standard renewal is 30 days.",
                    "Lunar accounts renew after 45 days.",
                ],
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class RecordingGateway:
    """Deterministic provider boundary; the runtime, tools and DB stay real."""

    def __init__(
        self,
        *,
        ignore_delegation: bool = False,
        fail_direct: bool = False,
        ad_hoc_delegation: bool = False,
        omit_usage_field: str | None = None,
        loop_direct: bool = False,
        oversized_final: bool = False,
        direct_skips_read: bool = False,
        worker_skips_read: bool = False,
        parent_rereads_after_worker: bool = False,
        length_on_final: bool = False,
    ):
        self.ignore_delegation = ignore_delegation
        self.fail_direct = fail_direct
        self.ad_hoc_delegation = ad_hoc_delegation
        self.omit_usage_field = omit_usage_field
        self.loop_direct = loop_direct
        self.oversized_final = oversized_final
        self.direct_skips_read = direct_skips_read
        self.worker_skips_read = worker_skips_read
        self.parent_rereads_after_worker = parent_rereads_after_worker
        self.length_on_final = length_on_final
        self.calls: list[dict] = []

    async def stream_chat(self, resolution, messages, *, signals=None, **_kwargs):
        from tldw_chatbook.Agents.agent_service import SUBAGENT_SYSTEM_PROMPT
        from tldw_chatbook.Chat.console_provider_gateway import (
            ProviderToolCalls,
            ProviderTurnMetadata,
        )

        rows = list(messages)
        system = str(rows[0].get("content", "")) if rows else ""
        is_worker = system.startswith(SUBAGENT_SYSTEM_PROMPT)
        has_read_result = any(
            str(row.get("content", "")).startswith("Tool result for fs_read:")
            for row in rows
        )
        has_spawn_result = any(
            str(row.get("content", "")).startswith("Tool result for spawn_subagent:")
            for row in rows
        )
        offered_spawn = "spawn_subagent" in system
        self.calls.append(
            {
                "model": resolution.model,
                "is_worker": is_worker,
                "messages": rows,
            }
        )

        if self.fail_direct and not offered_spawn and not is_worker:
            raise RuntimeError("synthetic provider failure")
        if is_worker and self.worker_skips_read:
            reply = "Worker answered without opening a source."
        elif is_worker and not has_read_result:
            reply = _fence("fs_read", {"path": "notes/policy.txt"})
        elif is_worker:
            reply = "Worker: 30 days; lunar exception is 45 days (policy.txt:1-2)."
        elif offered_spawn and not has_spawn_result:
            if self.ignore_delegation:
                reply = "I chose not to delegate and answered directly."
            else:
                spawn_args = {
                    "task": (
                        "Answer the supplied question using only these paths: "
                        "notes/policy.txt"
                    )
                }
                if not self.ad_hoc_delegation:
                    spawn_args["agent"] = "bulk-reader"
                reply = _fence(
                    "spawn_subagent",
                    spawn_args,
                )
        elif offered_spawn and self.parent_rereads_after_worker and not has_read_result:
            reply = _fence("fs_read", {"path": "notes/policy.txt"})
        elif offered_spawn:
            reply = "Delegated answer: 30 days, except lunar accounts use 45."
        elif self.direct_skips_read:
            reply = "Direct answer without opening a source."
        elif not has_read_result or self.loop_direct:
            reply = _fence(
                "fs_read",
                {"path": "notes/policy.txt", "offset": len(self.calls)},
            )
        else:
            reply = "Direct answer: 30 days, except lunar accounts use 45."

        if self.oversized_final and not reply.startswith("```tool_call"):
            reply = "x" * 20_000

        yield reply
        usage = (
            {
                "prompt_tokens": 20,
                "prompt_tokens_details": {"cached_tokens": 5},
                "completion_tokens": 4,
            }
            if resolution.model == "worker-test"
            else {
                "prompt_tokens": 40,
                "prompt_tokens_details": {"cached_tokens": 10},
                "completion_tokens": 6,
            }
        )
        usage.pop(self.omit_usage_field, None)
        if signals is not None:
            signals.record_usage_payload(usage)
        yield ProviderToolCalls(
            (),
            metadata=ProviderTurnMetadata(
                finish_reason=(
                    "length"
                    if self.length_on_final and not reply.startswith("```tool_call")
                    else "stop"
                ),
                usage=usage,
            ),
        )
        if signals is not None:
            signals.close_usage_call()


class MetadataCapturingGateway:
    """Test-only bridge from deterministic sentinels to the evaluator recorder."""

    def __init__(self, gateway, recorder):
        self.gateway = gateway
        self.recorder = recorder

    async def stream_chat(self, *args, **kwargs):
        recorded = False
        try:
            async for item in self.gateway.stream_chat(*args, **kwargs):
                metadata = getattr(item, "metadata", None)
                if metadata is not None:
                    self.recorder.record(metadata)
                    recorded = True
                yield item
        finally:
            if not recorded:
                self.recorder.record(None)

    def __getattr__(self, name):
        return getattr(self.gateway, name)


def _pricing_catalog(*, worker_cache_rate=0.5, provider="openai"):
    from tldw_chatbook.LLM_Calls.pricing_catalog import PricingCatalog

    return PricingCatalog(
        config={
            "models": {
                f"{provider}:main-test": {
                    "input_per_mtok": 2.0,
                    "output_per_mtok": 8.0,
                    "cache_read_per_mtok": 0.25,
                    "cache_write_per_mtok": 2.5,
                    "as_of": "2026-09-07",
                },
                f"{provider}:worker-test": {
                    "input_per_mtok": 1.0,
                    "output_per_mtok": 4.0,
                    "cache_read_per_mtok": worker_cache_rate,
                    "cache_write_per_mtok": 1.25,
                    "as_of": "2026-09-07",
                },
            }
        }
    )


def _resolution():
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderResolution

    return ConsoleProviderResolution(
        provider="OpenAI",
        base_url="https://example.invalid/v1",
        model="main-test",
        ready=True,
        readiness_key="openai",
        execution_key="openai",
        streaming=True,
        max_tokens=2_048,
        request_timeout=60.0,
        request_retries=0,
        request_retry_delay=0.0,
    )


def _run_evaluation(tmp_path: Path, gateway, *, pricing_catalog=None):
    evaluator = _load_evaluator()
    metadata = evaluator.ProviderMetadataRecorder()
    recording_gateway = MetadataCapturingGateway(gateway, metadata)
    tmp_path.mkdir(parents=True, exist_ok=True)
    corpus = _corpus(tmp_path / "corpus.json")
    output = tmp_path / "report.json"
    report = asyncio.run(
        evaluator.evaluate_comparison(
            corpus_path=corpus,
            output_path=output,
            provider="OpenAI",
            main_model="main-test",
            worker_model="worker-test",
            gateway=recording_gateway,
            resolution=_resolution(),
            pricing_catalog=pricing_catalog or _pricing_catalog(),
            provider_metadata=metadata,
        )
    )
    assert json.loads(output.read_text(encoding="utf-8")) == report
    return evaluator, report


def test_real_runtime_comparison_records_delegation_reads_models_and_worker_cost(
    tmp_path,
):
    gateway = RecordingGateway()
    evaluator, report = _run_evaluation(tmp_path, gateway)

    assert report["status"] == "complete", {
        "status_reasons": {
            arm: report["cases"][0][arm]["status_reasons"]
            for arm in ("direct", "delegated")
        },
        "tool_results": [
            row["content"]
            for call in gateway.calls
            for row in call["messages"]
            if str(row.get("content", "")).startswith("Tool result for fs_read:")
        ],
    }
    assert report["quality_review"] == {
        "status": "pending",
        "rubric": {
            "method": "manual",
            "criteria": [
                "fact coverage",
                "citation accuracy",
                "absence honesty",
            ],
        },
    }
    case = report["cases"][0]
    direct = case["direct"]
    delegated = case["delegated"]
    assert direct["status"] == delegated["status"] == "completed"
    assert direct["delegation_occurred"] is False
    assert delegated["delegation_occurred"] is True
    assert delegated["child_runs"][0]["agent_definition"] == "bulk-reader"
    assert delegated["child_runs"][0]["status"] == "done"
    assert delegated["worker_output"].startswith("Worker: 30 days")

    assert {call["model"] for call in direct["calls"]} == {"main-test"}
    assert {call["model"] for call in delegated["calls"]} == {
        "main-test",
        "worker-test",
    }
    worker_calls = [
        call for call in delegated["calls"] if call["model"] == "worker-test"
    ]
    assert len(worker_calls) == 2
    assert worker_calls[0]["usage"] == {
        "uncached_input": 15,
        "cache_read": 5,
        "cache_write": 0,
        "output": 4,
        "audio_input": 0,
        "audio_output": 0,
        "transcription_seconds": 0.0,
        "provider": "OpenAI",
        "model": "worker-test",
        "partial": False,
    }
    assert all(call["cost_status"] == "known" for call in delegated["calls"])
    assert delegated["total_cost_usd"] == round(
        sum(call["cost"]["total"] for call in delegated["calls"]), 6
    )

    assert direct["tool_reads"] == [
        {"run_kind": "primary", "tool": "fs_read", "path": "notes/policy.txt"}
    ]
    assert delegated["tool_reads"] == [
        {
            "run_kind": "subagent",
            "tool": "fs_read",
            "path": "notes/policy.txt",
        }
    ]
    assert case["sources"][0]["sha256"]
    assert report["limits"] == evaluator.REPORT_LIMITS
    assert report["execution_order"] == ["direct", "delegated"]
    direct_input = gateway.calls[0]["messages"][1]["content"]
    delegated_input = gateway.calls[2]["messages"][1]["content"]
    assert direct_input == delegated_input
    assert "Standard renewal is 30 days" not in direct_input


def test_missing_or_unknown_per_call_accounting_keeps_total_cost_unknown(tmp_path):
    _evaluator, report = _run_evaluation(
        tmp_path,
        RecordingGateway(),
        pricing_catalog=_pricing_catalog(worker_cache_rate=None),
    )

    delegated = report["cases"][0]["delegated"]
    worker_calls = [
        call for call in delegated["calls"] if call["model"] == "worker-test"
    ]
    assert {call["cost_status"] for call in worker_calls} == {"unknown"}
    assert all(call["cost"] is None for call in worker_calls)
    assert delegated["total_cost_usd"] is None
    assert delegated["cost_status"] == "unknown"


@pytest.mark.parametrize("omitted", ["prompt_tokens", "completion_tokens"])
def test_incomplete_raw_usage_is_partial_and_never_priced(tmp_path, omitted):
    _evaluator, report = _run_evaluation(
        tmp_path,
        RecordingGateway(omit_usage_field=omitted),
    )

    calls = report["cases"][0]["direct"]["calls"]
    assert calls
    assert all(call["usage"]["partial"] is True for call in calls)
    assert all(call["cost_status"] == "unknown" for call in calls)
    assert report["cases"][0]["direct"]["total_cost_usd"] is None


def test_failed_and_nondelegating_arms_are_not_labeled_successful(tmp_path):
    _evaluator, report = _run_evaluation(
        tmp_path,
        RecordingGateway(ignore_delegation=True, fail_direct=True),
    )

    case = report["cases"][0]
    assert report["status"] == "incomplete"
    assert case["direct"]["status"] == "failed"
    assert case["direct"]["runtime_status"] == "error"
    assert case["direct"]["calls"][0]["status"] == "failed"
    assert case["direct"]["calls"][0]["usage"] is None
    assert case["delegated"]["runtime_status"] == "done"
    assert case["delegated"]["status"] == "non_delegating"
    assert case["delegated"]["delegation_occurred"] is False
    assert case["delegated"]["child_runs"] == []


def test_ad_hoc_child_does_not_count_as_named_bulk_reader_delegation(tmp_path):
    _evaluator, report = _run_evaluation(
        tmp_path,
        RecordingGateway(ad_hoc_delegation=True),
    )

    delegated = report["cases"][0]["delegated"]
    assert delegated["runtime_status"] == "done"
    assert delegated["status"] == "non_delegating"
    assert delegated["delegation_occurred"] is False
    assert delegated["child_runs"][0]["agent_definition"] is None
    assert {call["model"] for call in delegated["calls"]} == {"main-test"}


def test_direct_answer_without_content_read_is_incomplete(tmp_path):
    _evaluator, report = _run_evaluation(
        tmp_path,
        RecordingGateway(direct_skips_read=True),
    )

    direct = report["cases"][0]["direct"]
    assert direct["runtime_status"] == "done"
    assert direct["status"] == "incomplete"
    assert direct["status_reasons"] == ["direct_content_read_missing"]
    assert direct["tool_reads"] == []


def test_parent_reread_does_not_hide_named_worker_without_content_read(tmp_path):
    _evaluator, report = _run_evaluation(
        tmp_path,
        RecordingGateway(
            worker_skips_read=True,
            parent_rereads_after_worker=True,
        ),
    )

    delegated = report["cases"][0]["delegated"]
    assert delegated["runtime_status"] == "done"
    assert delegated["delegation_occurred"] is True
    assert delegated["status"] == "incomplete"
    assert delegated["status_reasons"] == ["bulk_reader_content_read_missing"]
    assert delegated["tool_reads"] == [
        {"run_kind": "primary", "tool": "fs_read", "path": "notes/policy.txt"}
    ]


def test_short_provider_length_finish_marks_arms_incomplete_with_known_cost(tmp_path):
    _evaluator, report = _run_evaluation(
        tmp_path,
        RecordingGateway(length_on_final=True),
    )

    for arm_name in ("direct", "delegated"):
        arm = report["cases"][0][arm_name]
        assert arm["status"] == "incomplete"
        assert "provider_output_token_limit" in arm["status_reasons"]
        limited = [call for call in arm["calls"] if call["provider_output_limited"]]
        assert limited
        assert all(call["finish_reason"] == "length" for call in limited)
        assert all(call["status"] == "incomplete" for call in limited)
        assert all(call["cost_status"] == "known" for call in limited)
        assert all(call["cost"] is not None for call in limited)
        assert all(call["output_truncated"] is False for call in limited)


def test_real_console_gateway_fence_path_exposes_length_to_call_recorder():
    evaluator = _load_evaluator()
    from tldw_chatbook.Chat.console_agent_bridge import _StreamingModelAdapter
    from tldw_chatbook.Chat.console_provider_gateway import (
        ConsoleProviderGateway,
        ConsoleProviderResolution,
        ConsoleProviderStreamSignals,
    )
    from tldw_chatbook.LLM_Calls.hosted_chat import HostedChatTurn

    usage = {"prompt_tokens": 12, "completion_tokens": 3}

    def deterministic_provider(**_kwargs):
        text = "A short provider-limited answer."
        turn = HostedChatTurn(
            text=text,
            tool_calls=(),
            assistant_message={"role": "assistant", "content": text},
            finish_reason="length",
            usage=usage,
        )

        class DeterministicStream:
            def __init__(self):
                self.items = iter(
                    [
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": text},
                                    "finish_reason": "length",
                                }
                            ],
                            "usage": usage,
                        }
                    ]
                )

            def __iter__(self):
                return self

            def __next__(self):
                return next(self.items)

            @property
            def terminal_turn(self):
                return turn

            @property
            def provider_continuation(self):
                return None

            def close(self) -> None:
                return None

        return DeterministicStream()

    async def exercise():
        metadata = evaluator.ProviderMetadataRecorder()
        gateway = ConsoleProviderGateway(
            chat_api_call_fn=metadata.wrap_chat_api_call(deterministic_provider),
            environ={},
        )
        resolution = ConsoleProviderResolution(
            provider="moonshot",
            base_url="https://example.invalid/v1",
            model="main-test",
            ready=True,
            readiness_key="moonshot",
            execution_key="moonshot",
            api_key="secret",
            streaming=True,
            max_tokens=2_048,
            request_timeout=60.0,
            request_retries=0,
            request_retry_delay=0.0,
        )

        store = ConsoleChatStore()
        session = store.ensure_session()
        assistant = store.append_message(
            session.id, role=ConsoleMessageRole.ASSISTANT, content=""
        )
        signals = ConsoleProviderStreamSignals()
        adapter = _StreamingModelAdapter(
            store=store,
            provider_gateway=gateway,
            resolution=resolution,
            assistant_message_id=assistant.id,
            should_cancel=lambda: False,
            loop=asyncio.get_running_loop(),
            native_tools=False,
            provider_stream_signals=signals,
        )
        recorded = evaluator.RecordingChatCall(
            adapter,
            resolution,
            signals,
            _pricing_catalog(provider="moonshot"),
            metadata,
        )
        try:
            response = await asyncio.to_thread(
                recorded,
                messages_payload=[
                    {"role": "system", "content": "Read before answering."},
                    {"role": "user", "content": "Question"},
                ],
                model="main-test",
                api_endpoint="moonshot",
            )
        finally:
            await gateway.aclose()
        return response, recorded.calls

    response, calls = asyncio.run(exercise())
    assert response["choices"][0]["message"]["content"] == (
        "A short provider-limited answer."
    )
    assert calls[0]["finish_reason"] == "length"
    assert calls[0]["provider_output_limited"] is True
    assert calls[0]["status"] == "incomplete"
    assert calls[0]["cost_status"] == "known"


def test_model_turn_and_recorded_output_caps_make_arms_incomplete(tmp_path):
    looping_gateway = RecordingGateway(loop_direct=True)
    evaluator, looped = _run_evaluation(
        tmp_path / "looped",
        looping_gateway,
    )
    direct = looped["cases"][0]["direct"]
    # Current runtime asks for a final summary after budget exhaustion. The
    # evaluator records its refusal without dispatching a ninth provider call.
    assert len(direct["calls"]) == evaluator.MAX_PROVIDER_CALLS_PER_ARM + 1
    assert direct["calls"][-1]["failure"] == "provider_call_limit_exceeded"
    direct_gateway_calls = [
        call
        for call in looping_gateway.calls
        if not call["is_worker"]
        and "spawn_subagent" not in call["messages"][0]["content"]
    ]
    assert len(direct_gateway_calls) == evaluator.MAX_PROVIDER_CALLS_PER_ARM
    assert direct["runtime_status"] == "stuck"
    assert direct["status"] == "incomplete"

    evaluator, oversized = _run_evaluation(
        tmp_path / "oversized",
        RecordingGateway(oversized_final=True),
    )
    direct = oversized["cases"][0]["direct"]
    assert len(direct["answer"]) == evaluator.MAX_RECORDED_OUTPUT_CHARS
    assert direct["calls"][-1]["output_truncated"] is True
    assert direct["status"] == "incomplete"


def test_process_agent_overrides_are_restored(tmp_path, monkeypatch):
    names = {
        "TLDW_AGENTS_MAX_LIVE_SUBAGENTS": "7",
        "TLDW_AGENTS_RUN_LOG_ENABLED": "true",
        "TLDW_AGENTS_RUN_LOG_EVICT_ENABLED": "true",
    }
    for name, value in names.items():
        monkeypatch.setenv(name, value)

    _run_evaluation(tmp_path, RecordingGateway())

    assert {name: __import__("os").environ[name] for name in names} == names


def test_checked_in_corpus_is_pinned_and_loadable():
    evaluator = _load_evaluator()
    corpus, digest = evaluator._load_corpus(evaluator.DEFAULT_CORPUS)

    assert corpus.id == "bulk-reader-pilot-v1"
    assert len(corpus.cases) == 4
    assert len(digest) == 64


@pytest.mark.parametrize("unsafe_path", ["../secret.txt", "/tmp/secret.txt"])
def test_corpus_refuses_paths_outside_materialized_workspace(tmp_path, unsafe_path):
    evaluator = _load_evaluator()
    corpus = _corpus(tmp_path / "corpus.json", source_path=unsafe_path)
    gateway = RecordingGateway()

    with pytest.raises(ValueError, match="relative confined path"):
        asyncio.run(
            evaluator.evaluate_comparison(
                corpus_path=corpus,
                output_path=tmp_path / "report.json",
                provider="OpenAI",
                main_model="main-test",
                worker_model="worker-test",
                gateway=gateway,
                resolution=_resolution(),
                pricing_catalog=_pricing_catalog(),
                provider_metadata=evaluator.ProviderMetadataRecorder(),
            )
        )
    assert gateway.calls == []


def test_materializer_refuses_symlink_ancestors(tmp_path):
    evaluator = _load_evaluator()
    root = tmp_path / "workspace"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "notes").symlink_to(outside, target_is_directory=True)
    corpus, _ = evaluator._load_corpus(_corpus(tmp_path / "corpus.json"))
    case = corpus.cases[0]

    with pytest.raises(ValueError, match="symlink"):
        evaluator.materialize_case(case, root)
    assert list(outside.iterdir()) == []


def test_existing_output_refuses_before_provider_calls(tmp_path):
    evaluator = _load_evaluator()
    output = tmp_path / "report.json"
    output.write_text("keep", encoding="utf-8")
    gateway = RecordingGateway()

    with pytest.raises(FileExistsError, match="already exists"):
        asyncio.run(
            evaluator.evaluate_comparison(
                corpus_path=_corpus(tmp_path / "corpus.json"),
                output_path=output,
                provider="OpenAI",
                main_model="main-test",
                worker_model="worker-test",
                gateway=gateway,
                resolution=_resolution(),
                pricing_catalog=_pricing_catalog(),
                provider_metadata=evaluator.ProviderMetadataRecorder(),
            )
        )
    assert output.read_text(encoding="utf-8") == "keep"
    assert gateway.calls == []


@pytest.mark.parametrize(
    ("field", "value"),
    [("main_model", "main\ntest"), ("worker_model", "worker\x00test")],
)
def test_live_request_rejects_control_characters_in_models(tmp_path, field, value):
    evaluator = _load_evaluator()
    args = evaluator.build_parser().parse_args(
        [
            "--provider",
            "ZAI",
            "--main-model",
            "main-test",
            "--worker-model",
            "worker-test",
            "--output",
            str(tmp_path / "report.json"),
            "--confirm-billable",
        ]
    )
    setattr(args, field, value)

    with pytest.raises(ValueError):
        evaluator.validate_live_request(args)
    assert not args.output.exists()


def test_output_path_uses_shared_safeguards_before_provider_calls(tmp_path):
    evaluator = _load_evaluator()
    gateway = RecordingGateway()
    # TASK-38227: dev pinned this with "report;unexpected.json"; ";" is a
    # legal file-name character this PR admits, so the kept double-parent
    # refusal carries the safeguard-ordering pin now. The spelling resolves
    # INSIDE tmp_path (a/b do not exist), so a validator that let it through
    # could not write outside the test's directory.
    output = tmp_path / "a" / "b" / ".." / ".." / "report-unexpected.json"

    with pytest.raises(ValueError, match="dangerous pattern"):
        asyncio.run(
            evaluator.evaluate_comparison(
                corpus_path=_corpus(tmp_path / "corpus.json"),
                output_path=output,
                provider="OpenAI",
                main_model="main-test",
                worker_model="worker-test",
                gateway=gateway,
                resolution=_resolution(),
                pricing_catalog=_pricing_catalog(),
                provider_metadata=evaluator.ProviderMetadataRecorder(),
            )
        )
    assert gateway.calls == []
    assert not output.exists()


@pytest.mark.parametrize("bad_field", ["expected_facts", "rubric", "schema_version"])
def test_corpus_rejects_malformed_grading_contract_before_calls(tmp_path, bad_field):
    evaluator = _load_evaluator()
    path = _corpus(tmp_path / "corpus.json")
    payload = json.loads(path.read_text())
    if bad_field == "expected_facts":
        payload["cases"][0]["expected_facts"] = [17]
    elif bad_field == "rubric":
        payload["rubric"] = {"factual_coverage": 17}
    else:
        payload["schema_version"] = 2
    path.write_text(json.dumps(payload))

    with pytest.raises(ValueError):
        evaluator._load_corpus(path)


def test_run_history_query_is_bounded_in_the_held_transaction(tmp_path, monkeypatch):
    from tldw_chatbook.DB.AgentRuns_DB import AgentRunsDB

    original = AgentRunsDB.list_runs
    statements = []

    def observe_read(db, *args, **kwargs):
        with db.connection() as conn:
            conn.set_trace_callback(
                lambda sql: statements.append((sql, conn.in_transaction))
            )
            try:
                return original(db, *args, **kwargs)
            finally:
                conn.set_trace_callback(None)

    monkeypatch.setattr(AgentRunsDB, "list_runs", observe_read)
    _, report = _run_evaluation(tmp_path, RecordingGateway())
    history_reads = [
        (sql, in_transaction)
        for sql, in_transaction in statements
        if sql.startswith("SELECT * FROM agent_runs WHERE conversation_id =")
    ]

    assert report["status"] == "complete"
    assert history_reads
    assert all(in_transaction for _, in_transaction in history_reads)
    assert all(sql.endswith("LIMIT 3") for sql, _ in history_reads)


def test_unexpected_run_history_cannot_report_complete_evidence(tmp_path, monkeypatch):
    from tldw_chatbook.Agents.agent_service import AgentService

    original = AgentService.run_turn

    def add_unexpected_history(service, **kwargs):
        run_id, outcome = original(service, **kwargs)
        for _ in range(3):
            extra_id = service.db.create_run(
                conversation_id=kwargs["conversation_id"], agent_kind="primary"
            )
            service.db.set_status(extra_id, "done")
        return run_id, outcome

    monkeypatch.setattr(AgentService, "run_turn", add_unexpected_history)
    _, report = _run_evaluation(tmp_path, RecordingGateway())

    assert report["status"] == "incomplete"
    for arm in ("direct", "delegated"):
        result = report["cases"][0][arm]
        assert result["status"] != "completed"
        assert "run_history_limit_exceeded" in result["status_reasons"]


@pytest.mark.parametrize("config_shape", ["normalized", "raw"])
def test_live_entry_point_preserves_configured_model_prices(
    tmp_path, monkeypatch, config_shape
):
    import toml

    from Tests.Backup_Recovery.config_test_support import select_config_source

    evaluator = _load_evaluator()
    data_dir = tmp_path / "pricing-data"
    data_dir.mkdir(mode=0o700)
    config_path = tmp_path / "pricing-config.toml"
    raw_config = {
        "paths": {"data_dir": str(data_dir)},
        "providers": {"ZAI": ["main-test", "worker-test"]},
        "api_settings": {"zai": {"api_key_env_var": "BULK_READER_TEST_ZAI_KEY"}},
        "pricing": {
            "models": {
                "zai:main-test": {
                    "input_per_mtok": 1.4,
                    "output_per_mtok": 4.4,
                    "cache_read_per_mtok": 0.26,
                },
                "zai:worker-test": {
                    "input_per_mtok": 0.075,
                    "output_per_mtok": 0.25,
                    "cache_read_per_mtok": 0.015,
                },
            }
        },
    }
    config_path.write_text(toml.dumps(raw_config), encoding="utf-8")
    # TASK-45911: a bare TLDW_CONFIG_PATH setenv fails the config admission
    # (raw_source_selection_changed); select the file as a config source.
    app_config = select_config_source(monkeypatch, config_path)
    monkeypatch.setenv("BULK_READER_TEST_ZAI_KEY", "synthetic-evaluation-key")
    if config_shape == "raw":
        monkeypatch.setattr(app_config, "load_settings", lambda **_: raw_config)

    checked = []

    async def inspect_comparison(**kwargs):
        # Stop at the billable boundary, while configuration, resolution and
        # pricing use their real implementations.
        pricing = kwargs["pricing_catalog"]
        main = pricing.get_pricing("ZAI", "main-test")
        worker = pricing.get_pricing("ZAI", "worker-test")
        assert main is not None, "configured main-model pricing was lost"
        assert worker is not None, "configured worker-model pricing was lost"
        assert (main.input_per_mtok, main.output_per_mtok) == (1.4, 4.4)
        assert (worker.input_per_mtok, worker.output_per_mtok) == (0.075, 0.25)
        assert (main.cache_read_per_mtok, worker.cache_read_per_mtok) == (
            0.26,
            0.015,
        )
        assert pricing.get_pricing("ZAI", "unpriced-model") is None
        checked.append(True)

    monkeypatch.setattr(evaluator, "evaluate_comparison", inspect_comparison)
    args = evaluator.build_parser().parse_args(
        [
            "--provider",
            "ZAI",
            "--main-model",
            "main-test",
            "--worker-model",
            "worker-test",
            "--output",
            str(tmp_path / "report.json"),
            "--confirm-billable",
        ]
    )
    assert asyncio.run(evaluator.run_live(args)) == 0
    assert checked == [True]


def test_cli_help_and_billable_refusal_do_not_import_application(tmp_path):
    probe = (
        "import runpy,sys; "
        f"sys.argv=[{str(SCRIPT_PATH)!r},*sys.argv[1:]]; "
        "code=0; "
        "\ntry: runpy.run_path(sys.argv[0],run_name='__main__')"
        "\nexcept SystemExit as exc: code=int(exc.code or 0)"
        "\nprint('APP_IMPORTED='+str(any(k=='tldw_chatbook' or "
        "k.startswith('tldw_chatbook.') for k in sys.modules)))"
        "\nraise SystemExit(code)"
    )
    help_run = subprocess.run(
        [str(TEST_PYTHON), "-c", probe, "--help"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert help_run.returncode == 0
    assert "--confirm-billable" in help_run.stdout
    assert "--corpus" not in help_run.stdout
    assert "APP_IMPORTED=False" in help_run.stdout

    refusal = subprocess.run(
        [
            str(TEST_PYTHON),
            "-c",
            probe,
            "--provider",
            "Moonshot",
            "--main-model",
            "main-test",
            "--worker-model",
            "worker-test",
            "--output",
            str(tmp_path / "report.json"),
        ],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert refusal.returncode == 2
    assert "Refusing provider calls without --confirm-billable" in refusal.stderr
    assert "APP_IMPORTED=False" in refusal.stdout

    unsupported = subprocess.run(
        [
            str(TEST_PYTHON),
            "-c",
            probe,
            "--provider",
            "OpenAI",
            "--main-model",
            "main-test",
            "--worker-model",
            "worker-test",
            "--output",
            str(tmp_path / "report.json"),
            "--confirm-billable",
        ],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert unsupported.returncode == 2
    assert "invalid choice" in unsupported.stderr
    assert "APP_IMPORTED=False" in unsupported.stdout
