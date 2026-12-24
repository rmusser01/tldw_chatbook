"""Unit and integration tests for WritingHelperRuntime, isolated completion, and shutdown hook."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_chatbook.Tools.web_tool_impls import WebSearchItem
from tldw_chatbook.UI.Writing_Modules.writing_assistant_controller import (
    GatewayWritingAssistantBackend,
    WritingAssistantCapabilities,
)
from tldw_chatbook.UI.Writing_Modules.writing_helper_models import WritingHelperRequest
from tldw_chatbook.UI.Writing_Modules.writing_helper_runtime import (
    SaveJobResult,
    WritingHelperRuntime,
)
from tldw_chatbook.Writing_Interop.local_writing_service import LocalWritingService
from tldw_chatbook.Writing_Interop.writing_scope_service import WritingScopeService


def _build_scope_with_project(tmp_path) -> tuple[WritingScopeService, str, str, str]:
    """Create a real SQLite-backed WritingScopeService with one project and two scenes."""
    local = LocalWritingService(tmp_path / "writing.db")
    scope = WritingScopeService(local_service=local, server_service=None)
    project = local.create_project(title="Glass Harbor", genre="Mystery")
    chapter = local.create_chapter(project["id"], title="Chapter 1")
    scene_a = local.create_scene(
        chapter["id"],
        title="The Foggy Pier",
        content_markdown="Elena inspected the brass compass beside the harbor beacon.",
    )
    scene_b = local.create_scene(
        chapter["id"],
        title="The Lantern Room",
        content_markdown="A quiet room overlooking the sea.",
    )
    return scope, project["id"], scene_a["id"], scene_b["id"]


def _make_request(
    *,
    project_id: str,
    scene_id: str | None = None,
    kind: str = "custom",
    prompt: str = "Summarize pacing issues",
    source: str = "local",
    research_sources: tuple[str, ...] = ("project", "library", "web"),
) -> WritingHelperRequest:
    return WritingHelperRequest(
        source=source,  # type: ignore[arg-type]
        project_id=project_id,
        project_title="Glass Harbor",
        project_genre="Mystery",
        project_synopsis="A harbor mystery.",
        origin_scene_id=scene_id,
        origin_scene_title="The Foggy Pier" if scene_id else None,
        origin_chapter_title="Chapter 1",
        cursor_offset=0,
        kind=kind,  # type: ignore[arg-type]
        prompt=prompt,
        scene_excerpt="Elena inspected the brass compass beside the harbor beacon.",
        research_sources=research_sources,  # type: ignore[arg-type]
    )


async def _wait_for_statuses(
    runtime: WritingHelperRuntime,
    *,
    source: str,
    project_id: str,
    expected: dict[str, str],
    timeout_s: float = 3.0,
) -> dict[str, dict[str, Any]]:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while True:
        jobs = await runtime.list_jobs(source=source, project_id=project_id)
        by_id = {job["id"]: job for job in jobs}
        if all(by_id.get(jid, {}).get("status") == st for jid, st in expected.items()):
            return by_id
        if asyncio.get_running_loop().time() >= deadline:
            actual = {jid: by_id.get(jid, {}).get("status") for jid in expected}
            raise AssertionError(f"Timed out waiting for {expected}, got {actual}")
        await asyncio.sleep(0.01)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_bounded_concurrency_caps_active_jobs_and_drains_queue(tmp_path) -> None:
    scope, project_id, scene_a, _ = _build_scope_with_project(tmp_path)
    active = 0
    peak = 0
    two_running = asyncio.Event()
    release = asyncio.Event()

    async def _runner(messages, *, cancel_event=None, timeout_s=90.0):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == 2:
            two_running.set()
        try:
            await release.wait()
            return ("Test · model", "Done")
        finally:
            active -= 1

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_runner,
        provider_label_resolver=lambda: ("Test · model", None),
        max_concurrency=2,
    )
    events: list[tuple[str, str, str]] = []
    runtime.subscribe(lambda kind, src, pid: events.append((kind, src, pid)))

    j1 = await runtime.dispatch(_make_request(project_id=project_id, scene_id=scene_a, prompt="Task 1"))
    j2 = await runtime.dispatch(_make_request(project_id=project_id, scene_id=scene_a, prompt="Task 2"))
    j3 = await runtime.dispatch(_make_request(project_id=project_id, scene_id=scene_a, prompt="Task 3"))

    await asyncio.wait_for(two_running.wait(), timeout=2.0)
    await asyncio.sleep(0.02)

    assert peak == 2
    mid_jobs = {
        j["id"]: j["status"]
        for j in await runtime.list_jobs(source="local", project_id=project_id)
    }
    assert list(mid_jobs.values()).count("running") == 2
    assert mid_jobs[j3["id"]] == "queued"

    release.set()
    final_jobs = await _wait_for_statuses(
        runtime,
        source="local",
        project_id=project_id,
        expected={j1["id"]: "ready", j2["id"]: "ready", j3["id"]: "ready"},
    )
    assert peak == 2
    assert all(final_jobs[jid]["result_markdown"] == "Done" for jid in (j1["id"], j2["id"], j3["id"]))
    assert any(ev[0] == "ready" for ev in events)
    await runtime.shutdown()
    scope.local_service.close()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_user_cancel_affects_only_target_and_shutdown_marks_interrupted(tmp_path) -> None:
    scope, project_id, scene_a, _ = _build_scope_with_project(tmp_path)
    started: dict[str, asyncio.Event] = {
        "Cancel me": asyncio.Event(),
        "Keep running": asyncio.Event(),
    }
    release_sibling = asyncio.Event()

    async def _runner(messages, *, cancel_event=None, timeout_s=90.0):
        user_msg = messages[-1]["content"]
        if "Cancel me" in user_msg:
            started["Cancel me"].set()
            assert cancel_event is not None
            await cancel_event.wait()
            raise asyncio.CancelledError()
        if "Keep running" in user_msg:
            started["Keep running"].set()
            await release_sibling.wait()
            return ("Test · model", "Sibling finished")
        await asyncio.sleep(10.0)
        return ("Test · model", "Never")

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_runner,
        provider_label_resolver=lambda: ("Test · model", None),
        max_concurrency=2,
    )

    j_cancel = await runtime.dispatch(
        _make_request(project_id=project_id, scene_id=scene_a, prompt="Cancel me")
    )
    j_keep = await runtime.dispatch(
        _make_request(project_id=project_id, scene_id=scene_a, prompt="Keep running")
    )

    await asyncio.wait_for(started["Cancel me"].wait(), timeout=2.0)
    await asyncio.wait_for(started["Keep running"].wait(), timeout=2.0)

    cancelled = await runtime.cancel(j_cancel["id"])
    assert cancelled is True

    release_sibling.set()
    after_cancel = await _wait_for_statuses(
        runtime,
        source="local",
        project_id=project_id,
        expected={j_cancel["id"]: "cancelled", j_keep["id"]: "ready"},
    )
    assert after_cancel[j_keep["id"]]["result_markdown"] == "Sibling finished"

    # Now dispatch two active jobs and call shutdown() -> both become interrupted.
    j_shut_1 = await runtime.dispatch(
        _make_request(project_id=project_id, scene_id=scene_a, prompt="Long job 1")
    )
    j_shut_2 = await runtime.dispatch(
        _make_request(project_id=project_id, scene_id=scene_a, prompt="Long job 2")
    )
    await asyncio.sleep(0.02)
    await runtime.shutdown(timeout_s=2.0)
    # Idempotent second call.
    await runtime.shutdown(timeout_s=2.0)

    after_shutdown = {
        j["id"]: j
        for j in await runtime.list_jobs(source="local", project_id=project_id)
    }
    assert after_shutdown[j_shut_1["id"]]["status"] == "interrupted"
    assert after_shutdown[j_shut_2["id"]]["status"] == "interrupted"
    scope.local_service.close()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_research_partial_source_failure_and_zero_source_fallback(tmp_path) -> None:
    scope, project_id, scene_a, _ = _build_scope_with_project(tmp_path)

    async def _rag_ok(query: str, top_k: int):
        return SimpleNamespace(
            status="ready",
            results=(
                SimpleNamespace(
                    result_id="rag-1",
                    source_id="note-42",
                    title="Harbor Beacon Notes",
                    snippet="Victorian beacons used Fresnel lenses.",
                ),
            ),
        )

    async def _web_fail(query: str, result_count: int):
        raise RuntimeError("Web backend unreachable sk-secret-token-12345")

    async def _llm_citing(messages, *, cancel_event=None, timeout_s=90.0):
        return (
            "Test · model",
            "The compass [S1] connects to Fresnel beacons [S2]. Bogus [S99] ignored.",
        )

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_llm_citing,
        provider_label_resolver=lambda: ("Test · model", None),
        rag_search_runner=_rag_ok,
        web_search_runner=_web_fail,
    )

    job = await runtime.dispatch(
        _make_request(
            project_id=project_id,
            scene_id=scene_a,
            kind="research",
            prompt="brass compass harbor beacon",
        )
    )
    done = await _wait_for_statuses(
        runtime,
        source="local",
        project_id=project_id,
        expected={job["id"]: "ready"},
    )
    payload = done[job["id"]]["result_payload"]
    assert payload["ungrounded"] is False
    assert [c["tag"] for c in payload["citations"]] == ["S1", "S2"]
    assert [c["source_type"] for c in payload["citations"]] == ["project", "library"]
    diag_by_src = {d["source"]: d for d in payload["diagnostics"]}
    assert diag_by_src["project"]["status"] == "ok"
    assert diag_by_src["library"]["status"] == "ok"
    assert diag_by_src["web"]["status"] == "failed"
    assert "sk-secret-token-12345" not in diag_by_src["web"]["detail"]

    # Zero-source fallback: all three sources empty -> ungrounded=True, citations=[].
    async def _rag_empty(query: str, top_k: int):
        return SimpleNamespace(status="empty", results=())

    async def _web_empty(query: str, result_count: int):
        return ("duckduckgo", ())

    runtime_empty = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_llm_citing,
        provider_label_resolver=lambda: ("Test · model", None),
        rag_search_runner=_rag_empty,
        web_search_runner=_web_empty,
    )
    empty_job = await runtime_empty.dispatch(
        _make_request(
            project_id=project_id,
            scene_id=scene_a,
            kind="research",
            prompt="xyzzynomatchterm987",
        )
    )
    empty_done = await _wait_for_statuses(
        runtime_empty,
        source="local",
        project_id=project_id,
        expected={empty_job["id"]: "ready"},
    )
    empty_payload = empty_done[empty_job["id"]]["result_payload"]
    assert empty_payload["ungrounded"] is True
    assert empty_payload["citations"] == []

    await runtime.shutdown()
    await runtime_empty.shutdown()
    scope.local_service.close()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_character_save_pins_origin_scene_and_is_idempotent(tmp_path) -> None:
    scope, project_id, scene_a, scene_b = _build_scope_with_project(tmp_path)

    async def _llm_character(messages, *, cancel_event=None, timeout_s=90.0):
        return (
            "Test · model",
            '{"name": "Captain Mirella", "role": "supporting", "personality": "Guarded"}',
        )

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_llm_character,
        provider_label_resolver=lambda: ("Test · model", None),
    )

    job = await runtime.dispatch(
        _make_request(
            project_id=project_id,
            scene_id=scene_a,
            kind="character",
            prompt="Draft the harbor captain",
        )
    )
    await _wait_for_statuses(
        runtime, source="local", project_id=project_id, expected={job["id"]: "ready"}
    )

    # Save with a DIFFERENT fallback_scene_id -> must still link strictly to scene_a.
    result1 = await runtime.save_job(job["id"], fallback_scene_id=scene_b)
    assert isinstance(result1, SaveJobResult)
    assert result1.saved is True
    assert result1.already_saved is False
    assert result1.warning is None
    assert len(result1.target_ids) == 1
    assert result1.job is not None and result1.job["status"] == "saved"

    chars = await scope.list_characters(mode="local", project_id=project_id)
    assert len(chars) == 1
    assert chars[0]["name"] == "Captain Mirella"
    links_a = await scope.list_scene_characters(mode="local", scene_id=scene_a)
    links_b = await scope.list_scene_characters(mode="local", scene_id=scene_b)
    assert [link["character_id"] for link in links_a] == [result1.target_ids[0]]
    assert links_b == []

    # Second save_job call returns already_saved=True without creating a duplicate.
    result2 = await runtime.save_job(job["id"], fallback_scene_id=scene_b)
    assert result2.saved is True
    assert result2.already_saved is True
    assert result2.target_ids == result1.target_ids
    assert len(await scope.list_characters(mode="local", project_id=project_id)) == 1

    await runtime.shutdown()
    scope.local_service.close()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_character_save_handles_deleted_origin_scene_with_warning(tmp_path) -> None:
    scope, project_id, scene_a, scene_b = _build_scope_with_project(tmp_path)

    async def _llm_character(messages, *, cancel_event=None, timeout_s=90.0):
        return (
            "Test · model",
            '{"name": "Harbor Watchman", "role": "minor"}',
        )

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_llm_character,
        provider_label_resolver=lambda: ("Test · model", None),
    )

    job = await runtime.dispatch(
        _make_request(
            project_id=project_id,
            scene_id=scene_a,
            kind="character",
            prompt="Draft the watchman",
        )
    )
    await _wait_for_statuses(
        runtime, source="local", project_id=project_id, expected={job["id"]: "ready"}
    )

    # Delete origin scene before saving -> link_scene_character raises.
    await scope.delete_scene(mode="local", scene_id=scene_a)

    res = await runtime.save_job(job["id"], fallback_scene_id=scene_b)
    assert res.saved is True
    assert len(res.target_ids) == 1
    assert res.warning and "originating scene" in res.warning.lower()
    assert res.job is not None and res.job["status"] == "saved"
    # Must NOT have linked silently to fallback scene_b.
    assert await scope.list_scene_characters(mode="local", scene_id=scene_b) == []

    await runtime.shutdown()
    scope.local_service.close()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_research_partial_citation_batch_failure_resumes_without_duplicates(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scope, project_id, scene_a, _ = _build_scope_with_project(tmp_path)

    async def _web_three(query: str, result_count: int):
        return (
            "duckduckgo",
            (
                WebSearchItem("Source One", "https://example.com/1", "Snippet 1"),
                WebSearchItem("Source Two", "https://example.com/2", "Snippet 2"),
                WebSearchItem("Source Three", "https://example.com/3", "Snippet 3"),
            ),
        )

    async def _llm_three(messages, *, cancel_event=None, timeout_s=90.0):
        return ("Test · model", "Facts from [S1], [S2], and [S3].")

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_llm_three,
        provider_label_resolver=lambda: ("Test · model", None),
        web_search_runner=_web_three,
    )
    job = await runtime.dispatch(
        _make_request(
            project_id=project_id,
            scene_id=scene_a,
            kind="research",
            prompt="maritime law",
            research_sources=("web",),
        )
    )
    await _wait_for_statuses(
        runtime, source="local", project_id=project_id, expected={job["id"]: "ready"}
    )

    real_create_citation = scope.create_citation
    call_count = 0

    async def _flaky_create_citation(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("Transient DB lock")
        return await real_create_citation(*args, **kwargs)

    monkeypatch.setattr(scope, "create_citation", _flaky_create_citation)

    first = await runtime.save_job(job["id"])
    assert first.saved is False
    assert first.error and "Transient DB lock" in first.error
    assert len(first.target_ids) == 1
    assert len(await scope.list_citations(mode="local", scene_id=scene_a)) == 1

    # Retry save -> must only create the remaining 2 citations (zero duplicates).
    second = await runtime.save_job(job["id"])
    assert second.saved is True
    assert len(second.target_ids) == 3
    assert second.job is not None and second.job["status"] == "saved"
    citations = await scope.list_citations(mode="local", scene_id=scene_a)
    assert len(citations) == 3
    assert [c["source_title"] for c in citations] == [
        "Source One",
        "Source Two",
        "Source Three",
    ]

    await runtime.shutdown()
    scope.local_service.close()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_retry_rejects_disallowed_statuses_and_reruns_recoverable_jobs(
    tmp_path,
) -> None:
    scope, project_id, scene_a, _ = _build_scope_with_project(tmp_path)
    should_fail = True
    gate = asyncio.Event()

    async def _runner(messages, *, cancel_event=None, timeout_s=90.0):
        prompt_text = messages[-1]["content"]
        if "Hold me" in prompt_text:
            await gate.wait()
            return ("Test · model", "Held done")
        if should_fail:
            raise RuntimeError("Upstream 503")
        return ("Test · model", "Recovered output")

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_runner,
        provider_label_resolver=lambda: ("Test · model", None),
    )

    # 1. Failed -> retry succeeds.
    j_fail = await runtime.dispatch(
        _make_request(project_id=project_id, scene_id=scene_a, prompt="Fail once")
    )
    await _wait_for_statuses(
        runtime, source="local", project_id=project_id, expected={j_fail["id"]: "failed"}
    )
    should_fail = False
    retried = await runtime.retry(j_fail["id"])
    assert retried["status"] == "queued"
    await _wait_for_statuses(
        runtime, source="local", project_id=project_id, expected={j_fail["id"]: "ready"}
    )

    # 2. Rejects ready.
    with pytest.raises(ValueError):
        await runtime.retry(j_fail["id"])

    # 3. Rejects saved.
    await runtime.mark_done(j_fail["id"])
    with pytest.raises(ValueError):
        await runtime.retry(j_fail["id"])

    # 4. Rejects running.
    j_run = await runtime.dispatch(
        _make_request(project_id=project_id, scene_id=scene_a, prompt="Hold me")
    )
    await _wait_for_statuses(
        runtime, source="local", project_id=project_id, expected={j_run["id"]: "running"}
    )
    with pytest.raises(ValueError):
        await runtime.retry(j_run["id"])
    gate.set()
    await _wait_for_statuses(
        runtime, source="local", project_id=project_id, expected={j_run["id"]: "ready"}
    )

    # 5. Succeeds on interrupted and cancelled jobs.
    j_int = await scope.create_helper_job(
        source="local",
        project_id=project_id,
        kind="custom",
        title="Interrupted job",
        prompt="Resume me",
        status="interrupted",
    )
    j_can = await scope.create_helper_job(
        source="local",
        project_id=project_id,
        kind="custom",
        title="Cancelled job",
        prompt="Restart me",
        status="cancelled",
    )
    await runtime.retry(j_int["id"])
    await runtime.retry(j_can["id"])
    await _wait_for_statuses(
        runtime,
        source="local",
        project_id=project_id,
        expected={j_int["id"]: "ready", j_can["id"]: "ready"},
    )

    await runtime.shutdown()
    scope.local_service.close()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ensure_initialized_recovers_once_and_duplicate_name_check(tmp_path) -> None:
    scope, project_id, scene_a, _ = _build_scope_with_project(tmp_path)
    await scope.create_helper_job(
        source="local",
        project_id=project_id,
        kind="custom",
        title="Stuck",
        prompt="Stuck job",
        status="running",
    )
    await scope.create_character(mode="local", project_id=project_id, name="Elena Vance")

    async def _llm_char(messages, *, cancel_event=None, timeout_s=90.0):
        return ("Test · model", '{"name": "elena vance", "role": "protagonist"}')

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_llm_char,
        provider_label_resolver=lambda: ("Test · model", None),
    )

    recovered_first = await runtime.ensure_initialized()
    recovered_second = await runtime.ensure_initialized()
    assert recovered_first == 1
    assert recovered_second == 0

    job = await runtime.dispatch(
        _make_request(
            project_id=project_id,
            scene_id=scene_a,
            kind="character",
            prompt="Draft Elena",
        )
    )
    done = await _wait_for_statuses(
        runtime, source="local", project_id=project_id, expected={job["id"]: "ready"}
    )
    warning = await runtime.check_duplicate_name(done[job["id"]])
    assert warning is not None and "elena vance" in warning.lower()

    counts = await runtime.counts_for_project(source="local", project_id=project_id)
    assert counts.ready == 1
    assert counts.interrupted == 1

    await runtime.shutdown()
    scope.local_service.close()


@dataclass
class _FakeResolution:
    ready: bool = True
    provider: str = "openai"
    model: str | None = "gpt-4o-mini"
    streaming: bool = True
    visible_copy: str | None = None


class _IsolatedFakeGateway:
    def __init__(
        self,
        *,
        stream_chunks: list[str] | None = None,
        non_stream_chunks: list[str] | None = None,
        fail_streaming: bool = False,
        delay_s: float = 0.0,
    ) -> None:
        self.stream_chunks = list(stream_chunks or [])
        self.non_stream_chunks = list(non_stream_chunks or [])
        self.fail_streaming = fail_streaming
        self.delay_s = delay_s
        self.closed = False
        self.calls: list[bool] = []

    async def resolve_for_send(self, selection: Any) -> _FakeResolution:
        return _FakeResolution(
            ready=True,
            provider=selection.provider,
            model=selection.explicit_model or selection.configured_model,
            streaming=selection.streaming,
        )

    async def stream_chat(self, resolution: _FakeResolution, messages, *, route=None):
        self.calls.append(resolution.streaming)
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if resolution.streaming:
            if self.fail_streaming:
                raise RuntimeError("SSE failed")
            for chunk in self.stream_chunks:
                yield chunk
        else:
            for chunk in self.non_stream_chunks:
                yield chunk

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_gateway_backend_isolated_completion_and_capabilities() -> None:
    config = {
        "chat_defaults": {"provider": "openai", "model": "gpt-4o-mini"},
        "api_settings": {"openai": {"api_key": "sk-test-valid-key-123456"}},
    }
    chat_gateway = _IsolatedFakeGateway(stream_chunks=["Chat stream"])
    created_gateways: list[_IsolatedFakeGateway] = []

    def _factory() -> _IsolatedFakeGateway:
        gw = _IsolatedFakeGateway(
            fail_streaming=True,
            non_stream_chunks=["Isolated ", "reply."],
        )
        created_gateways.append(gw)
        return gw

    backend = GatewayWritingAssistantBackend(
        config_provider=lambda: config,
        gateway=chat_gateway,
        gateway_factory=_factory,
        environ={},
    )
    assert backend.capabilities() == WritingAssistantCapabilities(
        supports_tools=False,
        supports_background_jobs=True,
    )
    gen_before = backend._generation

    label, text = await backend.complete_isolated_messages(
        [{"role": "user", "content": "Hello"}]
    )
    assert "gpt-4o-mini" in label
    assert text == "Isolated reply."
    assert backend._generation == gen_before
    assert backend._gateway is chat_gateway
    assert chat_gateway.calls == []
    assert chat_gateway.closed is False
    assert len(created_gateways) == 1
    assert created_gateways[0].calls == [True, False]
    assert created_gateways[0].closed is True

    # Cancel event aborts cleanly and still closes temporary gateway.
    slow_gateways: list[_IsolatedFakeGateway] = []

    def _slow_factory() -> _IsolatedFakeGateway:
        gw = _IsolatedFakeGateway(stream_chunks=["late"], delay_s=5.0)
        slow_gateways.append(gw)
        return gw

    slow_backend = GatewayWritingAssistantBackend(
        config_provider=lambda: config,
        gateway_factory=_slow_factory,
        environ={},
    )
    cancel_ev = asyncio.Event()
    task = asyncio.create_task(
        slow_backend.complete_isolated_messages(
            [{"role": "user", "content": "Wait"}],
            cancel_event=cancel_ev,
            timeout_s=5.0,
        )
    )
    await asyncio.sleep(0.02)
    cancel_ev.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(slow_gateways) == 1
    assert slow_gateways[0].closed is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_app_lifecycle_shutdown_writing_helper_runtime_is_idempotent() -> None:
    from tldw_chatbook.app_lifecycle import LifecycleMixin
    from tldw_chatbook.app_services import shutdown_writing_helper_runtime

    class _FakeRuntime:
        def __init__(self) -> None:
            self.calls = 0
            self.entered = asyncio.Event()
            self.release = asyncio.Event()

        async def shutdown(self) -> None:
            self.calls += 1
            self.entered.set()
            await self.release.wait()

    class _AppStub(LifecycleMixin):
        def __init__(self, runtime: Any) -> None:
            self._writing_helper_runtime = runtime

    class _BareStub:
        pass

    # No-op when runtime attribute is absent or None.
    await shutdown_writing_helper_runtime(_BareStub())
    await shutdown_writing_helper_runtime(_AppStub(None))

    # Concurrent and repeated calls share one shielded shutdown task.
    fake_rt = _FakeRuntime()
    app = _AppStub(fake_rt)
    first = asyncio.create_task(shutdown_writing_helper_runtime(app))
    await asyncio.wait_for(fake_rt.entered.wait(), timeout=2.0)
    second = asyncio.create_task(shutdown_writing_helper_runtime(app))
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    fake_rt.release.set()
    await second
    await shutdown_writing_helper_runtime(app)
    assert fake_rt.calls == 1

    # Exceptions from runtime.shutdown() are logged and swallowed so quit never blocks.
    class _FailingRuntime:
        async def shutdown(self) -> None:
            raise RuntimeError("boom")

    await shutdown_writing_helper_runtime(_AppStub(_FailingRuntime()))

    # Both on_shutdown_request and _run_approved_quit_cleanup share one runtime shutdown.
    class _CountingRuntime:
        def __init__(self) -> None:
            self.calls = 0

        async def shutdown(self) -> None:
            self.calls += 1

    class _LifecycleHarness:
        on_shutdown_request = LifecycleMixin.on_shutdown_request
        _run_approved_quit_cleanup = LifecycleMixin._run_approved_quit_cleanup

        def __init__(self, runtime: Any) -> None:
            self._writing_helper_runtime = runtime
            self._shutting_down = False
            self._rich_log_handler = None
            self.db_status_manager = SimpleNamespace(stop_periodic_updates=lambda: None)
            self.loguru_logger = SimpleNamespace(info=lambda *_a, **_k: None)
            self.exited = False

        def _close_boot_worker_gate(self, _reason: str) -> None:
            return None

        async def _cancel_and_settle_workers(self, _phase: str) -> None:
            return None

        def _stop_footer_status_timers(self) -> None:
            return None

        async def _cleanup_audio_for_quit(self) -> None:
            return None

        def _run_blocking_quit_persistence(self) -> None:
            return None

        def exit(self) -> None:
            self.exited = True

    counting_rt = _CountingRuntime()
    harness = _LifecycleHarness(counting_rt)
    await harness.on_shutdown_request()
    await harness._run_approved_quit_cleanup()
    assert counting_rt.calls == 1
    assert harness.exited is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_runtime_shutdown_itself_shares_and_shields_one_task(
    tmp_path,
) -> None:
    scope, project_id, scene_a, _scene_b = _build_scope_with_project(tmp_path)
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def _slow_completion(messages, *, cancel_event=None, timeout_s=90.0):
        nonlocal calls
        calls += 1
        entered.set()
        await release.wait()
        return ("Test · model", "never")

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_slow_completion,
        provider_label_resolver=lambda: ("Test · model", None),
    )
    job = await runtime.dispatch(
        _make_request(
            project_id=project_id,
            scene_id=scene_a,
            kind="custom",
            prompt="Hold for shared shutdown",
        )
    )
    await asyncio.wait_for(entered.wait(), timeout=2.0)

    t1 = asyncio.create_task(runtime.shutdown(timeout_s=2.0))
    t2 = asyncio.create_task(runtime.shutdown(timeout_s=2.0))
    await asyncio.gather(t1, t2)
    assert runtime._shutdown_task is not None
    assert runtime._shutdown_task.done()
    assert calls == 1
    refreshed = await scope.get_helper_job(job["id"])
    assert refreshed is not None
    assert refreshed["status"] == "interrupted"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_world_info_save_override_name_duplicate_check_and_double_click_guard(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scope, project_id, scene_a, scene_b = _build_scope_with_project(tmp_path)

    async def _llm_lore(messages, *, cancel_event=None, timeout_s=90.0):
        return (
            "Test · model",
            '{"kind": "place", "name": "Glass Harbor", "description": "Foggy port.", "tags": ["port"]}',
        )

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_llm_lore,
        provider_label_resolver=lambda: ("Test · model", None),
    )

    job = await runtime.dispatch(
        _make_request(
            project_id=project_id,
            scene_id=scene_a,
            kind="world_info",
            prompt="Describe Glass Harbor",
        )
    )
    done = await _wait_for_statuses(
        runtime, source="local", project_id=project_id, expected={job["id"]: "ready"}
    )
    assert done[job["id"]]["result_payload"]["structured_valid"] is True
    assert done[job["id"]]["result_payload"]["draft"]["kind"] == "location"

    # Concurrent save_job guard (rapid double-click).
    real_create_wi = scope.create_world_info
    entered = asyncio.Event()
    release = asyncio.Event()

    async def _slow_create_wi(*args, **kwargs):
        entered.set()
        await release.wait()
        return await real_create_wi(*args, **kwargs)

    monkeypatch.setattr(scope, "create_world_info", _slow_create_wi)

    save_task = asyncio.create_task(
        runtime.save_job(job["id"], override_name="Old Glass Harbor", fallback_scene_id=scene_b)
    )
    await asyncio.wait_for(entered.wait(), timeout=2.0)
    second_click = await runtime.save_job(job["id"])
    assert second_click.saved is False
    assert second_click.warning == "Save already in progress"

    release.set()
    saved = await save_task
    assert saved.saved is True
    assert len(saved.target_ids) == 1
    items = await scope.list_world_info(mode="local", project_id=project_id)
    assert [it["name"] for it in items] == ["Old Glass Harbor"]
    links_a = await scope.list_scene_world_info(mode="local", scene_id=scene_a)
    links_b = await scope.list_scene_world_info(mode="local", scene_id=scene_b)
    assert [lk["world_info_id"] for lk in links_a] == [saved.target_ids[0]]
    assert links_b == []

    # Duplicate check matches existing world-info entry case-insensitively.
    dup_job = {
        "kind": "world_info",
        "source": "local",
        "project_id": project_id,
        "result_payload": {
            "structured_valid": True,
            "draft": {"name": "old glass harbor", "kind": "location"},
        },
    }
    warning = await runtime.check_duplicate_name(dup_job)
    assert warning is not None and "old glass harbor" in warning.lower()

    await runtime.shutdown()
    scope.local_service.close()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_discard_active_job_delete_saved_research_guards_and_closed_lifetime(
    tmp_path,
) -> None:
    scope, project_id, scene_a, _ = _build_scope_with_project(tmp_path)
    started = asyncio.Event()

    async def _slow_runner(messages, *, cancel_event=None, timeout_s=90.0):
        started.set()
        assert cancel_event is not None
        await cancel_event.wait()
        raise asyncio.CancelledError()

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_slow_runner,
        provider_label_resolver=lambda: ("Test · model", None),
    )

    def _bad_subscriber(_kind: str, _src: str, _pid: str) -> None:
        raise RuntimeError("Subscriber crash must be swallowed")

    runtime.subscribe(_bad_subscriber)

    # Discard an actively running job -> stays "discarded", not overwritten by "cancelled".
    job = await runtime.dispatch(
        _make_request(project_id=project_id, scene_id=scene_a, prompt="Discard running")
    )
    await asyncio.wait_for(started.wait(), timeout=2.0)
    discarded = await runtime.discard(job["id"])
    assert discarded is not None and discarded["status"] == "discarded"
    fetched = await scope.get_helper_job(job["id"])
    assert fetched is not None and fetched["status"] == "discarded"
    assert await runtime.list_jobs(source="local", project_id=project_id) == []

    # Delete saved job.
    assert await runtime.delete_saved(job["id"]) is True
    assert await scope.get_helper_job(job["id"]) is None

    # Research save error guards (missing scene, empty citations).
    no_scene_job = await scope.create_helper_job(
        source="local",
        project_id=project_id,
        kind="research",
        title="No scene",
        prompt="Query",
        status="ready",
    )
    await scope.update_helper_job(
        no_scene_job["id"],
        result_payload={"citations": [{"source_type": "web", "source_title": "X"}]},
    )
    res_no_scene = await runtime.save_job(no_scene_job["id"])
    assert res_no_scene.saved is False
    assert res_no_scene.error == "Open a scene to attach citations"

    empty_cit_job = await scope.create_helper_job(
        source="local",
        project_id=project_id,
        origin_scene_id=scene_a,
        kind="research",
        title="No citations",
        prompt="Query",
        status="ready",
    )
    await scope.update_helper_job(empty_cit_job["id"], result_payload={"citations": []})
    res_no_cit = await runtime.save_job(empty_cit_job["id"])
    assert res_no_cit.saved is False
    assert res_no_cit.error == "No grounded citations to save"

    # Closed ProducerLifetime handled gracefully by ensure_initialized().
    scope._maintenance_close_admission()
    runtime_closed = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        provider_label_resolver=lambda: ("Test · model", None),
    )
    assert await runtime_closed.ensure_initialized() == 0

    runtime.unsubscribe(_bad_subscriber)
    await runtime.shutdown()
    scope.local_service.close()


@pytest.mark.unit
def test_writing_modules_lazy_exports_helper_runtime_and_save_result() -> None:
    from tldw_chatbook.UI import Writing_Modules

    assert Writing_Modules.WritingHelperRuntime is WritingHelperRuntime
    assert Writing_Modules.SaveJobResult is SaveJobResult


@pytest.mark.unit
@pytest.mark.asyncio
async def test_shutdown_during_dispatch_and_retry_await_does_not_spawn_orphan_task(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scope, project_id, scene_a, _ = _build_scope_with_project(tmp_path)
    runner_calls = 0

    async def _never_run(messages, *, cancel_event=None, timeout_s=90.0):
        nonlocal runner_calls
        runner_calls += 1
        return ("Test · model", "Should never run")

    # 1. Shutdown fires while dispatch() is awaiting create_helper_job().
    rt_dispatch = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_never_run,
        provider_label_resolver=lambda: ("Test · model", None),
    )
    real_create = scope.create_helper_job
    created_id: list[str] = []

    async def _create_then_shutdown(*args, **kwargs):
        job = await real_create(*args, **kwargs)
        created_id.append(job["id"])
        await rt_dispatch.shutdown()
        return job

    monkeypatch.setattr(scope, "create_helper_job", _create_then_shutdown)
    with pytest.raises(RuntimeError, match="shutting down"):
        await rt_dispatch.dispatch(
            _make_request(project_id=project_id, scene_id=scene_a, prompt="Race dispatch")
        )
    await asyncio.sleep(0.02)
    assert rt_dispatch._tasks == {}
    assert runner_calls == 0
    persisted_dispatch = await scope.get_helper_job(created_id[0])
    assert persisted_dispatch is not None and persisted_dispatch["status"] == "interrupted"

    # 2. Shutdown fires while retry() is awaiting update_helper_job().
    monkeypatch.setattr(scope, "create_helper_job", real_create)
    failed_job = await scope.create_helper_job(
        source="local",
        project_id=project_id,
        kind="custom",
        title="Retry race",
        prompt="Race retry",
        status="failed",
    )
    rt_retry = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_never_run,
        provider_label_resolver=lambda: ("Test · model", None),
    )
    real_update = scope.update_helper_job
    triggered = False

    async def _update_then_shutdown(job_id: str, **fields):
        nonlocal triggered
        res = await real_update(job_id, **fields)
        if not triggered and job_id == failed_job["id"] and fields.get("status") == "queued":
            triggered = True
            await rt_retry.shutdown()
        return res

    monkeypatch.setattr(scope, "update_helper_job", _update_then_shutdown)
    with pytest.raises(RuntimeError, match="shutting down"):
        await rt_retry.retry(failed_job["id"])
    await asyncio.sleep(0.02)
    assert rt_retry._tasks == {}
    assert runner_calls == 0
    persisted_retry = await scope.get_helper_job(failed_job["id"])
    assert persisted_retry is not None and persisted_retry["status"] == "interrupted"

    scope.local_service.close()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_superseded_task_after_cancel_and_retry_cannot_overwrite_new_run(
    tmp_path,
) -> None:
    scope, project_id, scene_a, _ = _build_scope_with_project(tmp_path)
    t1_started = asyncio.Event()
    release_t1 = asyncio.Event()
    t1_exited = asyncio.Event()
    attempt = 0

    async def _runner(messages, *, cancel_event=None, timeout_s=90.0):
        nonlocal attempt
        attempt += 1
        my_attempt = attempt
        if my_attempt == 1:
            t1_started.set()
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                # Hold past cancel()'s 1.0s settle wait, then exit with CancelledError.
                await release_t1.wait()
                t1_exited.set()
                raise
        return ("Test · model", "Fresh retry output")

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_runner,
        provider_label_resolver=lambda: ("Test · model", None),
        max_concurrency=2,
    )

    job = await runtime.dispatch(
        _make_request(project_id=project_id, scene_id=scene_a, prompt="Slow cancel")
    )
    await asyncio.wait_for(t1_started.wait(), timeout=2.0)

    # cancel() times out after 1.0s while T1 is still blocked in cleanup, marks row cancelled.
    assert await runtime.cancel(job["id"]) is True
    after_cancel = await scope.get_helper_job(job["id"])
    assert after_cancel is not None and after_cancel["status"] == "cancelled"

    # User retries immediately -> T2 supersedes T1 and completes "ready".
    events_after_retry: list[str] = []
    runtime.subscribe(lambda kind, _src, _pid: events_after_retry.append(kind))
    await runtime.retry(job["id"])
    await _wait_for_statuses(
        runtime,
        source="local",
        project_id=project_id,
        expected={job["id"]: "ready"},
    )

    # Now let slow T1 finish exiting; it MUST NOT overwrite T2's ready state or emit cancelled.
    release_t1.set()
    await asyncio.wait_for(t1_exited.wait(), timeout=2.0)
    await asyncio.sleep(0.05)

    final_job = await scope.get_helper_job(job["id"])
    assert final_job is not None
    assert final_job["status"] == "ready"
    assert final_job["result_markdown"] == "Fresh retry output"
    assert "cancelled" not in events_after_retry
    assert "failed" not in events_after_retry

    await runtime.shutdown()
    scope.local_service.close()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_discard_preserves_discarded_when_runner_translates_cancel_to_exception(
    tmp_path,
) -> None:
    scope, project_id, scene_a, _ = _build_scope_with_project(tmp_path)
    started = asyncio.Event()

    async def _translating_runner(messages, *, cancel_event=None, timeout_s=90.0):
        started.set()
        try:
            await asyncio.sleep(30.0)
        except asyncio.CancelledError as exc:
            raise RuntimeError("Transport aborted on cancel") from exc
        return ("Test · model", "Never")

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_translating_runner,
        provider_label_resolver=lambda: ("Test · model", None),
    )
    events: list[str] = []
    runtime.subscribe(lambda kind, _src, _pid: events.append(kind))

    job = await runtime.dispatch(
        _make_request(project_id=project_id, scene_id=scene_a, prompt="Discard translate")
    )
    await asyncio.wait_for(started.wait(), timeout=2.0)

    discarded = await runtime.discard(job["id"])
    await asyncio.sleep(0.05)

    assert discarded is not None and discarded["status"] == "discarded"
    persisted = await scope.get_helper_job(job["id"])
    assert persisted is not None and persisted["status"] == "discarded"
    assert "failed" not in events

    await runtime.shutdown()
    scope.local_service.close()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_check_duplicate_names_batches_entity_list_fetches(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scope, project_id, scene_a, _ = _build_scope_with_project(tmp_path)
    await scope.create_character(mode="local", project_id=project_id, name="Elena Vance")
    await scope.create_world_info(
        mode="local", project_id=project_id, kind="location", name="Glass Harbor"
    )

    char_calls = 0
    world_calls = 0
    real_list_chars = scope.list_characters
    real_list_world = scope.list_world_info

    async def _spy_list_chars(*args, **kwargs):
        nonlocal char_calls
        char_calls += 1
        return await real_list_chars(*args, **kwargs)

    async def _spy_list_world(*args, **kwargs):
        nonlocal world_calls
        world_calls += 1
        return await real_list_world(*args, **kwargs)

    monkeypatch.setattr(scope, "list_characters", _spy_list_chars)
    monkeypatch.setattr(scope, "list_world_info", _spy_list_world)

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        provider_label_resolver=lambda: ("Test · model", None),
    )

    jobs = [
        {
            "id": "job-c1",
            "source": "local",
            "project_id": project_id,
            "kind": "character",
            "status": "ready",
            "result_payload": {"structured_valid": True, "draft": {"name": "elena vance"}},
        },
        {
            "id": "job-c2",
            "source": "local",
            "project_id": project_id,
            "kind": "character",
            "status": "ready",
            "result_payload": {"structured_valid": True, "draft": {"name": "Captain Vane"}},
        },
        {
            "id": "job-c3",
            "source": "local",
            "project_id": project_id,
            "kind": "character",
            "status": "ready",
            "result_payload": {"structured_valid": True, "draft": {"name": "ELENA VANCE"}},
        },
        {
            "id": "job-c-saved",
            "source": "local",
            "project_id": project_id,
            "kind": "character",
            "status": "saved",
            "result_payload": {"structured_valid": True, "draft": {"name": "Elena Vance"}},
        },
        {
            "id": "job-w1",
            "source": "local",
            "project_id": project_id,
            "kind": "world_info",
            "status": "ready",
            "result_payload": {"structured_valid": True, "draft": {"name": "glass harbor"}},
        },
        {
            "id": "job-w2",
            "source": "local",
            "project_id": project_id,
            "kind": "world_info",
            "status": "ready",
            "result_payload": {"structured_valid": True, "draft": {"name": "Iron Reef"}},
        },
    ]

    warnings = await runtime.check_duplicate_names(jobs)
    assert char_calls == 1
    assert world_calls == 1
    assert set(warnings.keys()) == {"job-c1", "job-c3", "job-w1"}
    assert "elena vance" in warnings["job-c1"].lower()
    assert "glass harbor" in warnings["job-w1"].lower()

    # Single-job delegate remains compatible.
    single = await runtime.check_duplicate_name(jobs[0])
    assert single is not None and "elena vance" in single.lower()
    assert char_calls == 2

    await runtime.shutdown()
    scope.local_service.close()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_pre_try_task_cancellation_cleans_tracking_dicts(tmp_path) -> None:
    scope, project_id, scene_a, _ = _build_scope_with_project(tmp_path)
    entered_runner = False

    async def _runner(messages, *, cancel_event=None, timeout_s=90.0):
        nonlocal entered_runner
        entered_runner = True
        return ("Test · model", "Should not run")

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_runner,
        provider_label_resolver=lambda: ("Test · model", None),
    )

    job = await runtime.dispatch(
        _make_request(project_id=project_id, scene_id=scene_a, prompt="Pre-try cancel")
    )
    job_id = job["id"]
    task = runtime._tasks[job_id]
    runtime._cancel_reasons[job_id] = "user"
    # Cancel BEFORE yielding so _run_job never enters its try: block.
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # Allow done callbacks to flush.
    await asyncio.sleep(0)

    assert entered_runner is False
    assert job_id not in runtime._tasks
    assert job_id not in runtime._cancel_events
    assert job_id not in runtime._cancel_reasons

    await runtime.shutdown()
    scope.local_service.close()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_gateway_isolated_completion_same_tick_cancel_precedence_and_timeout_cleanup() -> None:
    config = {
        "chat_defaults": {"provider": "openai", "model": "gpt-4o-mini"},
        "api_settings": {"openai": {"api_key": "sk-test-valid-key-123456"}},
    }
    cancel_ev = asyncio.Event()
    race_gateways: list[Any] = []

    class _SameTickCancelGateway(_IsolatedFakeGateway):
        async def stream_chat(self, resolution, messages, *, route=None):
            self.calls.append(resolution.streaming)
            yield "completed-just-in-time"
            # Set cancel_event right as the stream finishes so both collect_task
            # and cancel_task become done on the same event-loop tick.
            cancel_ev.set()

    def _race_factory() -> _SameTickCancelGateway:
        gw = _SameTickCancelGateway()
        race_gateways.append(gw)
        return gw

    race_backend = GatewayWritingAssistantBackend(
        config_provider=lambda: config,
        gateway_factory=_race_factory,
        environ={},
    )
    with pytest.raises(asyncio.CancelledError):
        await race_backend.complete_isolated_messages(
            [{"role": "user", "content": "Race"}],
            cancel_event=cancel_ev,
            timeout_s=5.0,
        )
    assert len(race_gateways) == 1
    assert race_gateways[0].closed is True

    # Timeout raises asyncio.TimeoutError and still closes the isolated gateway.
    timeout_gateways: list[_IsolatedFakeGateway] = []

    def _timeout_factory() -> _IsolatedFakeGateway:
        gw = _IsolatedFakeGateway(stream_chunks=["too-late"], delay_s=5.0)
        timeout_gateways.append(gw)
        return gw

    timeout_backend = GatewayWritingAssistantBackend(
        config_provider=lambda: config,
        gateway_factory=_timeout_factory,
        environ={},
    )
    with pytest.raises(asyncio.TimeoutError):
        await timeout_backend.complete_isolated_messages(
            [{"role": "user", "content": "Slow"}],
            timeout_s=0.05,
        )
    assert len(timeout_gateways) == 1
    assert timeout_gateways[0].closed is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_research_save_persists_anchor_offset_and_falls_back_on_deleted_origin_scene(
    tmp_path,
) -> None:
    scope, project_id, scene_a, scene_b = _build_scope_with_project(tmp_path)

    async def _web_one(query: str, result_count: int):
        return (
            "duckduckgo",
            (
                WebSearchItem("Tidal Almanac", "https://example.com/tides", "Spring tide data."),
            ),
        )

    async def _llm_one(messages, *, cancel_event=None, timeout_s=90.0):
        return ("Test · model", "Verified against [S1].")

    runtime = WritingHelperRuntime(
        scope,
        config_provider=lambda: {},
        completion_runner=_llm_one,
        provider_label_resolver=lambda: ("Test · model", None),
        web_search_runner=_web_one,
    )

    req_a = WritingHelperRequest(
        source="local",
        project_id=project_id,
        project_title="Glass Harbor",
        project_genre="Mystery",
        project_synopsis="A harbor mystery.",
        origin_scene_id=scene_a,
        origin_scene_title="The Foggy Pier",
        origin_chapter_title="Chapter 1",
        cursor_offset=137,
        kind="research",
        prompt="tidal almanac",
        scene_excerpt="Elena checked the tide.",
        research_sources=("web",),
    )
    job_a = await runtime.dispatch(req_a)
    await _wait_for_statuses(
        runtime, source="local", project_id=project_id, expected={job_a["id"]: "ready"}
    )

    res_a = await runtime.save_job(job_a["id"], fallback_scene_id=scene_b)
    assert res_a.saved is True
    assert res_a.warning is None
    cits_a = await scope.list_citations(mode="local", scene_id=scene_a)
    assert len(cits_a) == 1
    assert cits_a[0]["anchor_offset"] == 137

    # Second research job anchored at scene_a, then scene_a is deleted before saving.
    req_deleted = WritingHelperRequest(
        source="local",
        project_id=project_id,
        project_title="Glass Harbor",
        project_genre="Mystery",
        project_synopsis="A harbor mystery.",
        origin_scene_id=scene_a,
        origin_scene_title="The Foggy Pier",
        origin_chapter_title="Chapter 1",
        cursor_offset=99,
        kind="research",
        prompt="harbor signal",
        scene_excerpt="Elena watched the lamp.",
        research_sources=("web",),
    )
    job_del = await runtime.dispatch(req_deleted)
    await _wait_for_statuses(
        runtime, source="local", project_id=project_id, expected={job_del["id"]: "ready"}
    )
    await scope.delete_scene(mode="local", scene_id=scene_a)

    # Without a fallback scene -> clean actionable error.
    res_no_fallback = await runtime.save_job(job_del["id"], fallback_scene_id=None)
    assert res_no_fallback.saved is False
    assert (
        res_no_fallback.error
        == "Originating scene was deleted — open a scene to attach citations"
    )

    # With an active fallback scene -> attaches to scene_b with warning and anchor_offset=None.
    res_fallback = await runtime.save_job(job_del["id"], fallback_scene_id=scene_b)
    assert res_fallback.saved is True
    assert (
        res_fallback.warning
        == "Originating scene was deleted — attached citations to active scene"
    )
    cits_b = await scope.list_citations(mode="local", scene_id=scene_b)
    assert len(cits_b) == 1
    assert cits_b[0]["anchor_offset"] is None

    await runtime.shutdown()
    scope.local_service.close()


