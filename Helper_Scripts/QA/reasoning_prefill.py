"""Opt-in production Console native-prefill qualification; never self-promotes.

Dry runs perform no HTTP. Evidence contains synthetic requests only. Application
imports run under a credential-free temporary profile; selected provider settings
and credential/TLS resolution remain in memory. Output must be a pre-existing
canonical absolute directory. Use a new directory for each run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import threading
import tomllib
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Helper_Scripts.QA import reasoning_prefill_feasibility as feasibility

SYNTHETIC_SEED = "First, compute the units digit: "
MAX_RESPONSE_BYTES = 262144


def preflight(config: dict, provider: str, model: str, *, tools: bool) -> dict:
    """Validate an existing configured model without contacting its provider."""
    settings = config.get("api_settings", {}).get(provider, {})
    offered = {settings.get("model"), settings.get("api_model")}
    models = config.get("providers", {}).get(provider, [])
    if isinstance(models, list):
        offered.update(value for value in models if isinstance(value, str))
    if model not in offered:
        raise ValueError("Explicit model must already be configured.")
    report, _ = feasibility._candidate(config, provider, model)
    report["matrix"] = ["stream", "nonstream", "stop", "retry"]
    if tools:
        report["matrix"].append("two_tool_rounds_each_mode")
    report["tools_requested"] = tools
    report["qualification_only"] = True
    report["constraints"] = [
        "exact_configured_target_only",
        "no_answer_prefill",
        "calculator_only_two_calls" if tools else "no_tools",
    ]
    return report


def _wire_reasoning(wire: list[dict], *, streaming: bool) -> list[str]:
    """Read exact reasoning output for each actual model response round."""
    rounds = []
    for call in wire:
        raw = "".join(call["response_chunks"])
        events = (
            [
                json.loads(line[6:])
                for line in raw.splitlines()
                if line.startswith("data: {")
            ]
            if streaming
            else [json.loads(raw)]
        )
        rounds.append(
            "".join(
                choice.get("delta" if streaming else "message", {}).get(
                    "reasoning_content"
                )
                or ""
                for event in events
                for choice in event.get("choices", [])
            )
        )
    return rounds


def generated_suffix_verified(
    thinking: list[str], wire: list[dict], *, streaming: bool
) -> bool:
    """Require stored thinking to equal every wire suffix, stripping only first echo."""
    rounds = _wire_reasoning(wire, streaming=streaming)
    if not rounds or not rounds[0].startswith(SYNTHETIC_SEED):
        return False
    expected = rounds[0][len(SYNTHETIC_SEED) :] + "".join(rounds[1:])
    actual = "".join(thinking)
    return bool(actual.strip()) and SYNTHETIC_SEED not in actual and actual == expected


def support_inventory() -> list[dict]:
    """Inventory every offered execution family, plus selectable API variants."""
    from tldw_chatbook.Chat.console_provider_support import (
        supported_console_provider_catalog,
    )
    from tldw_chatbook.Chat.custom_endpoint_registry import ENDPOINT_FAMILIES

    rows = []
    for entry in supported_console_provider_catalog():
        provider = entry.execution_key
        modes = {
            "openai": ("chat_completions", "responses"),
            "deepseek": ("chat_completions", "responses"),
            "qwencloud": ("chat_completions", "responses"),
            "koboldcpp": ("generate",),
            "anthropic": ("messages",),
            "google": ("generate_content",),
            "cohere": ("chat",),
        }.get(provider, ("chat_completions",))
        for mode in modes:
            candidate = (
                provider
                in {"llama_cpp", "local_llamacpp", "deepseek", "vllm", "local_vllm"}
                or "custom" in provider
            )
            candidate = candidate and not (
                provider == "deepseek" and mode == "responses"
            )
            rows.append(
                {
                    "provider": provider,
                    "api_mode": mode,
                    "status": "unverified" if candidate else "unsupported",
                    "reason": "Exact destination native continuation requires reviewed live proof."
                    if candidate
                    else "Current adapter has no native reasoning-prefill serializer; enabled input is gated.",
                }
            )
    for family in sorted(ENDPOINT_FAMILIES):
        rows.append(
            {
                "provider": "custom-ep:" + family,
                "api_mode": "chat_completions",
                "status": "unverified",
                "reason": "Registry identity is not qualification; each resolved destination needs exact proof.",
            }
        )
    return rows


def qualification_gateway(config: dict, *, client=None):
    """Build a QA-only subclass authorizing exactly one freshly captured target."""
    from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
    from tldw_chatbook.Chat.reasoning_prefill import PrefillCapability

    class QualificationGateway(ConsoleProviderGateway):
        candidate = None

        def _active_http_client(self):
            client = super()._active_http_client()
            if not getattr(client, "_native_qa_recording", False):

                async def capture(response):
                    await _record_response(response, self)

                async def before_request(request):
                    if self.fail_next_request and request.url.path.endswith(
                        "/chat/completions"
                    ):
                        import httpx

                        self.fail_next_request = False
                        raise httpx.ConnectError(
                            "qualification_injected_failure", request=request
                        )

                client.event_hooks["request"].append(before_request)
                client.event_hooks["response"].append(capture)
                client._native_qa_recording = True
            return client

        def __init__(self, **kwargs):
            self.wire_evidence = []
            self.first_chunk = threading.Event()
            self.on_first_chunk = None
            self.fail_next_request = False
            super().__init__(**kwargs)

        def resolve_reasoning_prefill(self, target):
            if target != self.candidate:
                return super().resolve_reasoning_prefill(target)
            return PrefillCapability(
                target=target,
                status="supported",
                reason_code="qualification_only",
                wire_format="llamacpp_reasoning"
                if target.provider == "llama_cpp"
                else "deepseek_prefix",
                echo="full" if target.provider == "llama_cpp" else "suffix",
                supports_tools=target.tools_enabled,
                supports_response_prefill=False,
                evidence_ref="qualification-only:not-product-support",
            )

    return QualificationGateway(http_client=client, config_provider=lambda: config)


@asynccontextmanager
async def qualification_runtime(config: dict, folder: Path, gateway, *, tools: bool):
    """Use actual app-owned factories and durable SQLite in disposable storage."""
    from tldw_chatbook.Chat.console_runtime import ConsoleRuntime
    from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB

    database = CharactersRAGDB(folder / "qualification.sqlite", "native-qualification")
    # Deliberately omit general/logging: the runtime then reads this captured
    # configuration instead of reloading the user's mutable disk profile.
    app = SimpleNamespace(
        chachanotes_db=database,
        app_config={
            "api_settings": config.get("api_settings", {}),
            "providers": config.get("providers", {}),
            "console": {
                "native_tool_calls": tools,
                "project_instructions_enabled": False,
            },
            "chat_defaults": {},
        },
        console_provider_gateway_factory=lambda: gateway,
    )
    from tldw_chatbook.Chat.chat_conversation_service import ChatConversationService

    app.local_chat_conversation_service = ChatConversationService(database)
    if tools:
        from tldw_chatbook.Character_Chat.local_character_persona_service import (
            LocalCharacterPersonaService,
        )

        app.local_character_persona_service = LocalCharacterPersonaService(
            database, persona_store_path=folder / "personas.json"
        )
        try:
            app.local_character_persona_service.get_persona_profile("native-qa")
        except ValueError:
            app.local_character_persona_service.create_persona_profile(
                {
                    "id": "native-qa",
                    "name": "Native QA",
                    "policy_rules": [
                        {
                            "rule_kind": "mcp_tool",
                            "rule_name": "calculator",
                            "allowed": True,
                            "max_calls_per_turn": 2,
                        },
                        {"rule_kind": "skill", "rule_name": "*", "allowed": False},
                    ],
                }
            )
    runtime = ConsoleRuntime(app)
    app.console_runtime = runtime
    store = runtime.ensure_chat_store()
    runtime.ensure_provider_gateway()
    bridge = (
        runtime.ensure_agent_bridge(
            store_factory=lambda: store, provider_gateway_factory=lambda: gateway
        )
        if tools
        else None
    )
    controller = runtime.ensure_chat_controller(
        store=store,
        provider_gateway=gateway,
        agent_bridge=bridge,
        agent_runtime_enabled=tools,
    )
    controller.app = app
    try:
        yield SimpleNamespace(
            runtime=runtime,
            controller=controller,
            store=store,
            database=database,
            gateway=gateway,
            app=app,
        )
    finally:
        await runtime.dispose()
        database.close()


def configure_session(
    harness, session_id: str, provider: str, model: str, *, streaming: bool
) -> None:
    """Select the captured configured destination with a bounded output budget."""
    from tldw_chatbook.Chat.console_provider_endpoints import (
        effective_provider_endpoint,
    )
    from tldw_chatbook.Chat.console_session_settings import ConsoleSessionSettings

    harness.store.switch_session(session_id)
    settings = harness.app.app_config["api_settings"][provider]
    if harness.controller._agent_runtime_enabled:
        session = harness.store._session_or_raise(session_id)
        session.assistant_kind = "persona"
        session.assistant_id = "native-qa"
    harness.store.replace_session_settings(
        session_id,
        ConsoleSessionSettings(
            provider=provider,
            model=model,
            base_url=effective_provider_endpoint(provider, None, settings),
            max_tokens=256,
            temperature=0,
            streaming=streaming,
        ),
    )


async def capture_target(harness, session_id: str):
    """Use normal readiness, credentials and bounded local metadata refresh."""
    configuration = harness.controller.resolve_turn_configuration_snapshot(session_id)
    resolution = await harness.gateway.resolve_for_send(
        configuration.provider_selection
    )
    if not resolution.ready:
        raise ValueError("configured_target_unreachable_or_not_ready")
    await harness.gateway.refresh_native_continuation_identity(resolution)
    return harness.gateway.reasoning_prefill_target(
        configuration, resolution=resolution
    )


async def apply_editor(harness, session_id: str, scope: str, value) -> None:
    """Mount the real editor and execute its production originating-owner apply."""
    from textual.app import App
    from textual.screen import Screen
    from textual.widgets import Checkbox, TextArea

    from tldw_chatbook.UI.Console_Modules.reasoning_prefill import open_editor

    class EditorHost(Screen):
        def _ensure_console_chat_controller(self):
            return harness.controller

    class EditorApp(App):
        async def on_mount(self):
            await self.push_screen(EditorHost())

    app = EditorApp()
    async with app.run_test(size=(120, 40)) as pilot:
        open_editor(app.screen, session_id=session_id)
        await pilot.pause()
        modal = app.screen
        if value is not None:
            modal.query_one(f"#reasoning-{scope}-text", TextArea).load_text(value.text)
            modal.query_one(
                f"#reasoning-{scope}-enabled", Checkbox
            ).value = value.enabled
        await modal._submit(scope, "clear" if value is None else "save")
        state = harness.store.reasoning_prefill_state(session_id)
        saved = state.next_value if scope == "next_send" else state.pinned_value
        if saved != value:
            raise ValueError("editor_apply_did_not_save_exact_value")


def qualification_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--tools", action="store_true")
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args(argv)


def _safe_wire(value, *, key=""):
    """Keep synthetic wire content while hashing server-reported model paths."""
    if isinstance(value, dict):
        return {
            name: _safe_wire(item, key=name)
            for name, item in value.items()
            if name.lower() not in {"authorization", "api_key", "headers"}
        }
    if isinstance(value, list):
        return [_safe_wire(item, key=key) for item in value]
    if isinstance(value, str) and key in {"model", "model_path", "model_alias"}:
        return feasibility._safe_model_label(value)
    return value


async def _record_response(response, gateway):
    """Observe chunks without buffering ahead of the production stream reader."""
    import httpx

    if not response.request.url.path.endswith("/chat/completions"):
        return
    entry = {
        "request": _safe_wire(json.loads(response.request.content)),
        "status_code": response.status_code,
        "response_chunks": [],
    }
    gateway.wire_evidence.append(entry)
    source = response.stream

    class ObservedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            import codecs

            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            size = 0
            async for chunk in source:
                size += len(chunk)
                if size > MAX_RESPONSE_BYTES:
                    entry["observation_failure"] = "qualification_response_limit"
                    raise ValueError("qualification_response_limit")
                entry["response_chunks"].append(decoder.decode(chunk))
                gateway.first_chunk.set()
                if gateway.on_first_chunk is not None:
                    callback, gateway.on_first_chunk = gateway.on_first_chunk, None
                    await callback()
                yield chunk
            entry["response_chunks"].append(decoder.decode(b"", final=True))

        async def aclose(self):
            await source.aclose()

    response.stream = ObservedStream()


async def _boundary(harness, target, payload):
    """Revalidate feasibility metadata and render the actual runtime first body."""
    from dataclasses import asdict

    expected = {
        "server_version": feasibility.LOCAL_BUILD,
        "template_sha256": feasibility.LOCAL_TEMPLATE_SHA256,
        "served_model_sha256": "561c1cee1846c2afe2a2addd40d3dbd654042ff3cbac52703db96c9771bc00b6",
    }
    if any(getattr(target, key) != value for key, value in expected.items()):
        raise ValueError("configured_deployment_changed_since_feasibility")
    config = harness.controller.resolve_turn_configuration_snapshot(
        harness.store.active_session_id
    )
    resolution = await harness.gateway.resolve_for_send(config.provider_selection)
    response = await harness.gateway._active_http_client().post(
        resolution.base_url.rstrip("/").removesuffix("/v1") + "/apply-template",
        json=payload,
        headers=harness.gateway._authorization_headers(resolution.api_key),
        timeout=10,
        follow_redirects=False,
    )
    response.raise_for_status()
    if len(response.content) > 65536:
        raise ValueError("render_response_limit")
    prompt = response.json().get("prompt", "")
    expected_suffix = "<|turn>model\n<|channel>thought\n" + SYNTHETIC_SEED
    if not prompt.endswith(expected_suffix) or prompt.count(SYNTHETIC_SEED) != 1:
        raise ValueError("unfinished_native_boundary_not_verified")
    return {
        "target": asdict(target),
        "rendered_prompt": prompt,
        "identity_source": "SHA-256 of /props model_path; not model-file bytes",
    }


def _last_assistant(harness, session_id):
    from tldw_chatbook.Chat.console_chat_store import ConsoleMessageRole

    return next(
        (
            row
            for row in reversed(harness.store.messages_for_session(session_id))
            if row.role is ConsoleMessageRole.ASSISTANT
        ),
        None,
    )


async def _live_recovery(h, args):
    """Observe real stop settlement and a live retry after an injected failure."""
    from tldw_chatbook.Chat.reasoning_prefill import PrefillValue

    cases = []
    for streaming in (False, True):
        session = h.store.create_session(title="Synthetic retry qualification")
        configure_session(h, session.id, args.provider, args.model, streaming=streaming)
        h.gateway.candidate = await capture_target(h, session.id)
        await apply_editor(
            h, session.id, "next_send", PrefillValue(text=SYNTHETIC_SEED)
        )
        state = h.store.reasoning_prefill_state(session.id)
        h.gateway.fail_next_request = True
        await asyncio.wait_for(
            h.controller.submit_draft(
                "What is 17 + 25? Give a short answer.", session_id=session.id
            ),
            30,
        )
        failed = _last_assistant(h, session.id)
        retained = state.inspect()["failed_count"] == 1
        await apply_editor(
            h, session.id, "next_send", PrefillValue(text="Newer synthetic seed: ")
        )
        start = len(h.gateway.wire_evidence)
        await asyncio.wait_for(h.controller.retry_message(failed.id), 90)
        owner = _last_assistant(h, session.id)
        wire = h.gateway.wire_evidence[start:]
        cases.append(
            {
                "kind": "retry",
                "streaming": streaming,
                "failure_source": "QA-injected ConnectError before HTTP transport",
                "wire": wire,
                "answer": owner.content,
                "retained_after_failure": retained,
                "newer_seed_preserved": bool(
                    state.next_value
                    and state.next_value.text == "Newer synthetic seed: "
                ),
                "passed": retained
                and bool(wire)
                and wire[0]["request"]["messages"][-1].get("reasoning_content")
                == SYNTHETIC_SEED
                and owner.content.strip() == "42"
                and state.next_value.text == "Newer synthetic seed: ",
            }
        )
        session = h.store.create_session(title="Synthetic stop qualification")
        configure_session(h, session.id, args.provider, args.model, streaming=streaming)
        h.gateway.candidate = await capture_target(h, session.id)
        await apply_editor(
            h, session.id, "next_send", PrefillValue(text=SYNTHETIC_SEED)
        )
        h.gateway.first_chunk.clear()
        start = len(h.gateway.wire_evidence)
        stop_results = []
        owner_loop = asyncio.get_running_loop()

        async def stop_on_owner_loop(results=stop_results):
            results.append(h.controller.stop_active_run())

        async def observe_stop(loop=owner_loop, stop=stop_on_owner_loop):
            if asyncio.get_running_loop() is loop:
                await stop()
            else:
                future = asyncio.run_coroutine_threadsafe(stop(), loop)
                await asyncio.wrap_future(future)

        h.gateway.on_first_chunk = observe_stop
        task = asyncio.create_task(
            h.controller.submit_draft(
                "Calculate 17 + 25 and explain the calculation step by step.",
                session_id=session.id,
            )
        )
        try:
            chunk_seen = await asyncio.to_thread(h.gateway.first_chunk.wait, 30)
            await asyncio.wait_for(task, 90)
            stopped = bool(stop_results and stop_results[0])
            state = h.store.reasoning_prefill_state(session.id)
            cases.append(
                {
                    "kind": "stop",
                    "streaming": streaming,
                    "response_chunk_observed": chunk_seen,
                    "stop_accepted_while_active": stopped,
                    "wire": h.gateway.wire_evidence[start:],
                    "seed_consumed": state.next_value is None,
                    "passed": chunk_seen
                    and stopped
                    and state.next_value is None
                    and state.inspect()["reservation_count"] == 0,
                }
            )
        finally:
            h.gateway.on_first_chunk = None
            if not task.done():
                h.controller.stop_active_run()
                await asyncio.gather(task, return_exceptions=True)
    return cases


def sanitize_report(report):
    """Redact model identities in JSON/SSE while retaining synthetic native bytes."""
    report = _safe_wire(report)
    cases = report.get("cases", [])
    if cases:
        report["native_boundary_verified"] = len(cases) == 2 and all(
            case.get("boundary") for case in cases
        )
        report["stream_verified"] = any(
            case.get("streaming") is True and case.get("passed") for case in cases
        )
        report["nonstream_verified"] = any(
            case.get("streaming") is False and case.get("passed") for case in cases
        )
        report["echo_contract_verified"] = all(
            case.get("echo_contract_verified") is True for case in cases
        )
        report["reasoning_to_answer_verified"] = all(
            case.get("generated_suffix_verified") and case.get("final_answer_verified")
            for case in cases
        )
    for case in report.get("cases", []) + report.get("recovery", []):
        for wire in case.get("wire", []):
            body = "".join(wire.pop("response_chunks", []))
            if not body:
                continue
            if wire["request"].get("stream"):
                lines = []
                for line in body.splitlines():
                    if line.startswith("data: {"):
                        try:
                            line = "data: " + json.dumps(
                                _safe_wire(json.loads(line[6:])), ensure_ascii=False
                            )
                        except json.JSONDecodeError:
                            line = "data: [INCOMPLETE CHUNK OMITTED]"
                    lines.append(line)
                wire["response_body"] = "\n".join(lines)
            else:
                try:
                    wire["response_body"] = json.dumps(
                        _safe_wire(json.loads(body)), ensure_ascii=False
                    )
                except json.JSONDecodeError:
                    wire["response_body"] = "[INCOMPLETE BODY OMITTED]"
    return report


async def live_qualification(config, args, report):
    """Collect actual editor/runtime/HTTP outcomes, without changing support."""
    from dataclasses import asdict

    from tldw_chatbook.Chat.reasoning_prefill import PrefillValue

    report["cases"] = []
    report["status"] = "unverified"
    gateway = qualification_gateway(config)
    gateway.wire_evidence = []
    with tempfile.TemporaryDirectory(
        prefix="native-console-qualification-"
    ) as temporary:
        async with qualification_runtime(
            config, Path(temporary), gateway, tools=args.tools
        ) as h:
            for streaming in (False, True):
                session = h.store.create_session(title="Synthetic native qualification")
                configure_session(
                    h, session.id, args.provider, args.model, streaming=streaming
                )
                target = await capture_target(h, session.id)
                # Nothing besides a current exact captured local candidate is
                # authorized by this helper. Hosted mode needs separate reviewed
                # live credentials/contract selection and remains gated here.
                if target.provider != "llama_cpp":
                    raise ValueError("live_candidate_not_qualified_for_this_helper")
                expected_identity = (
                    feasibility.LOCAL_BUILD,
                    feasibility.LOCAL_TEMPLATE_SHA256,
                    "561c1cee1846c2afe2a2addd40d3dbd654042ff3cbac52703db96c9771bc00b6",
                )
                if (
                    target.server_version,
                    target.template_sha256,
                    target.served_model_sha256,
                ) != expected_identity:
                    raise ValueError("configured_deployment_changed_since_feasibility")
                gateway.candidate = target
                await apply_editor(
                    h, session.id, "next_send", PrefillValue(text=SYNTHETIC_SEED)
                )
                start = len(gateway.wire_evidence)
                result = await asyncio.wait_for(
                    h.controller.submit_draft(
                        "Use calculator to evaluate 17 + 25. Then in a separate second call use calculator to evaluate 42 + 1. Finally give the answer briefly."
                        if args.tools
                        else "What is 17 + 25? Give a short answer.",
                        session_id=session.id,
                    ),
                    timeout=90,
                )
                owner = _last_assistant(h, session.id)
                wire = gateway.wire_evidence[start:]
                case = {
                    "streaming": streaming,
                    "target": asdict(target),
                    "accepted": result.accepted,
                    "wire": wire,
                    "answer": owner.content if owner else "",
                    "thinking": [block.text for block in owner.thinking.blocks]
                    if owner and owner.thinking
                    else [],
                    "seed_consumed": h.store.reasoning_prefill_state(
                        session.id
                    ).next_value
                    is None,
                }
                report["cases"].append(case)
                if not wire:
                    case["failure"] = "no_native_http_dispatch"
                    continue
                case["boundary"] = await _boundary(h, target, wire[0]["request"])
                echoed = _wire_reasoning(wire, streaming=streaming)[0]
                case["echo_contract_verified"] = echoed.startswith(
                    SYNTHETIC_SEED
                ) and bool(echoed[len(SYNTHETIC_SEED) :].strip())
                case["generated_suffix_verified"] = case[
                    "echo_contract_verified"
                ] and generated_suffix_verified(
                    case["thinking"], wire, streaming=streaming
                )
                case["final_answer_verified"] = (
                    bool(case["answer"].strip()) and case["seed_consumed"]
                )
                checkpoint = owner.provider_continuation if owner else None
                case["completed_tool_rounds"] = (
                    sum(bool(round_.calls) for round_ in checkpoint.rounds)
                    if checkpoint
                    else 0
                )
                case["passed"] = (
                    case["generated_suffix_verified"]
                    and case["final_answer_verified"]
                    and (not args.tools or case["completed_tool_rounds"] >= 2)
                )
            report["status"] = (
                "generation_evidence_collected"
                if all(case.get("passed") for case in report["cases"])
                else "unverified"
            )
            report["recovery"] = await _live_recovery(h, args)
            report["limits"] = [
                "Retry failure is injected at the QA HTTP boundary; retry generation contacts the real target.",
                "No response-prefill coexistence claim.",
                "No application support record is modified.",
            ]
            if not all(case.get("passed") for case in report["recovery"]):
                report["status"] = "unverified"
    return report


def write_report(folder, report):
    """Create one private exclusive artifact; do not replace prior evidence."""
    report = sanitize_report(report)
    directory = feasibility.validate_canonical_directory(folder)
    directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fd = os.open(
            "reasoning-prefill-qualification.json",
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=directory_fd,
        )
        with os.fdopen(fd, "w") as output:
            json.dump(report, output, indent=2, ensure_ascii=False)
            output.write("\n")
    finally:
        os.close(directory_fd)


def main(argv=None):
    """Print a dry matrix or perform explicitly requested bounded live checks."""
    args = qualification_arguments(argv)
    report = {"status": "unverified", "product_qualified": False}
    try:
        feasibility.validate_canonical_directory(args.output_dir)
        profile = Path(
            os.environ.get("TLDW_CONFIG_PATH", "~/.config/tldw_cli/config.toml")
        ).expanduser()
        with profile.open("rb") as source:
            config = tomllib.load(source)
        report = preflight(config, args.provider, args.model, tools=args.tools)
        if args.live and not report["missing_prerequisites"]:
            with feasibility._isolated_bootstrap(config):
                report = asyncio.run(live_qualification(config, args, report))
    except Exception as error:  # noqa: BLE001 -- never emit provider/profile bodies
        report["failure_category"] = type(error).__name__
        safe_reasons = {
            "configured_target_unreachable_or_not_ready",
            "configured_deployment_changed_since_feasibility",
            "live_candidate_not_qualified_for_this_helper",
            "unfinished_native_boundary_not_verified",
            "render_response_limit",
            "editor_apply_did_not_save_exact_value",
        }
        if str(error) in safe_reasons:
            report["failure_reason"] = str(error)
        report["status"] = "unverified"
    try:
        report = sanitize_report(report)
        write_report(args.output_dir, report)
    except Exception:  # noqa: BLE001 -- unsafe output must fail closed
        print('{"status":"refused","reason":"output_unavailable"}')
        return 2
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key not in {"evidence", "cases", "recovery"}
            },
            indent=2,
        )
    )
    return (
        0 if not args.live or report["status"] == "generation_evidence_collected" else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
