"""Bounded, opt-in native reasoning prefix evidence; never product qualification.

Run from the checkout with its Python environment. Dry runs read the selected
TOML profile without importing the application's config bootstrap. --output-dir
must be an existing canonical absolute directory; evidence is created exclusively.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import tomllib
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

# Support direct script execution without requiring an editable installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tldw_chatbook.Utils.path_validation import validate_canonical_directory

SYNTHETIC_SEED = "First, compute the units digit: "
VERIFICATION_FIELDS = (
    "native_boundary_verified",
    "stream_verified",
    "nonstream_verified",
    "echo_contract_verified",
    "reasoning_to_answer_verified",
)
OFFICIAL_CONTRACT = "https://api-docs.deepseek.com/api/create-chat-completion/"
MAX_BYTES = 65536
LOCAL_BUILD = "b10430-4c1a0af40"
LOCAL_TEMPLATE_SHA256 = (
    "1d35a24a2a63cc600c0cab43628a6df4cd3318e959b03307cf5f9f7e29ecf783"
)
LOCAL_CONTRACT = "https://github.com/ggml-org/llama.cpp/blob/4c1a0af40/common/chat.cpp"


def feasibility_passes(report: dict[str, object]) -> bool:
    """Require every independent piece of native continuation evidence."""
    return all(report.get(key) is True for key in VERIFICATION_FIELDS)


def _configured_local_endpoint(settings: Mapping) -> str | None:
    # Match first_configured_endpoint's precedence without importing Chat's
    # writing config bootstrap during dry-run; live mode rechecks the result
    # with that shared resolver before any contact.
    for name in (
        "api_base_url",
        "api_base",
        "base_url",
        "api_url",
        "api_endpoint",
        "endpoint",
        "router_base_url",
        "huggingface_router_base_url",
    ):
        value = settings.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _safe_model_label(model: str) -> str:
    if "/" in model or "\\" in model:
        return "sha256:" + hashlib.sha256(model.encode()).hexdigest()
    return model


def _candidate(config: dict, provider: str, model: str | None) -> tuple[dict, str]:
    report = {key: False for key in VERIFICATION_FIELDS}
    report.update(
        status="unverified",
        provider=provider,
        product_qualified=False,
        missing_prerequisites=[],
        evidence={},
    )
    tables = config.get("api_settings", {})
    settings = tables.get(provider, {}) if isinstance(tables, Mapping) else {}
    missing = report["missing_prerequisites"]
    if not isinstance(settings, Mapping) or not settings:
        missing.append("missing_provider_configuration")
        return report, ""
    selected = model if model is not None else settings.get("model")
    if not isinstance(selected, str) or not re.fullmatch(
        r"[\w./:@+ -]{1,200}", selected
    ):
        missing.append("missing_model")
    else:
        report["model"] = _safe_model_label(selected)
    if provider == "llama_cpp":
        endpoint = _configured_local_endpoint(settings)
        try:
            parsed = urlsplit(endpoint or "")
            if (
                parsed.scheme not in ("http", "https")
                or parsed.hostname not in ("localhost", "127.0.0.1", "::1")
                or parsed.username
                or parsed.password
                or parsed.query
                or parsed.fragment
                or parsed.path.rstrip("/") not in ("", "/v1")
            ):
                raise ValueError
            report["endpoint"] = (
                endpoint.rstrip("/").removesuffix("/v1") + "/v1/chat/completions"
            )
        except ValueError:
            missing.append("explicit_loopback_endpoint_required")
        kwargs = settings.get("chat_template_kwargs", {})
        if not isinstance(kwargs, dict) or kwargs.get("enable_thinking") is False:
            missing.append("configured_thinking_required")
        report["contract_reference"] = LOCAL_CONTRACT
        report["constraints"] = [
            "synthetic_seed_without_leading_whitespace",
            "no_tools",
            "no_answer_prefill",
            "no_product_qualification",
        ]
        if not missing:
            report["status"] = "ready_for_live_probe"
        # Local credentials are optional. Resolve them only after live mode
        # can safely import the application's shared validity checker.
        return report, ""
    if provider != "deepseek":
        missing.append("native_contract_not_implemented")
        return report, ""
    key = os.environ.get("DEEPSEEK_API_KEY") or settings.get("api_key", "")
    if not isinstance(key, str) or not key.strip() or key.startswith("encrypted:"):
        missing.append("missing_credential")
        key = ""
    endpoint = settings.get("api_base_url")
    if (
        not isinstance(endpoint, str)
        or endpoint.rstrip("/") != "https://api.deepseek.com/beta"
    ):
        missing.append("explicit_beta_endpoint_required")
    else:
        report["endpoint"] = endpoint.rstrip("/") + "/chat/completions"
    report["contract_reference"] = OFFICIAL_CONTRACT
    if not missing:
        report["status"] = "ready_for_live_probe"
    return report, key.strip()


def _read_bounded(response) -> bytes:
    deadline = time.monotonic() + 45
    body = bytearray()
    for chunk in response.iter_content(chunk_size=4096):
        body.extend(chunk)
        if len(body) > MAX_BYTES or time.monotonic() > deadline:
            raise ValueError("response_limit")
    return bytes(body)


def _parse(body: bytes, streaming: bool) -> dict:
    text = body.decode("utf-8", errors="strict")
    reasoning, answer, finished, done = "", "", False, False
    fingerprints = set()
    models = set()
    if streaming:
        for line in text.splitlines():
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data: ") or done:
                raise ValueError("invalid_stream")
            item = line[6:]
            if item == "[DONE]":
                done = True
                continue
            event = json.loads(item)
            if event.get("system_fingerprint"):
                fingerprints.add(event["system_fingerprint"])
            if isinstance(event.get("model"), str):
                models.add(hashlib.sha256(event["model"].encode()).hexdigest())
            if "error" in event:
                raise ValueError("provider_error")
            choices = event.get("choices", [])
            if not choices and "usage" in event:
                continue
            if len(choices) != 1 or choices[0].get("index", 0) != 0 or finished:
                raise ValueError("invalid_choices")
            choice = choices[0]
            delta = choice["delta"]
            addition = delta.get("reasoning_content") or ""
            content = delta.get("content") or ""
            if not isinstance(addition, str) or not isinstance(content, str):
                raise TypeError("invalid_content")
            if answer and addition:
                raise ValueError("reasoning_after_answer")
            reasoning += addition
            answer += content
            if choice.get("finish_reason") is not None:
                if choice["finish_reason"] != "stop":
                    raise ValueError("incomplete_generation")
                finished = True
        if not done or not finished:
            raise ValueError("truncated_stream")
    else:
        event = json.loads(text)
        if event.get("system_fingerprint"):
            fingerprints.add(event["system_fingerprint"])
        if isinstance(event.get("model"), str):
            models.add(hashlib.sha256(event["model"].encode()).hexdigest())
        choices = event["choices"]
        if (
            "error" in event
            or len(choices) != 1
            or choices[0].get("finish_reason") != "stop"
        ):
            raise ValueError("incomplete_generation")
        message = choices[0]["message"]
        if message.get("role") != "assistant":
            raise ValueError("invalid_role")
        reasoning, answer = message.get("reasoning_content"), message.get("content")
    if (
        not isinstance(reasoning, str)
        or not reasoning.strip()
        or not isinstance(answer, str)
        or not answer.strip()
    ):
        raise ValueError("missing_reasoning_or_answer")
    if (
        reasoning.startswith(SYNTHETIC_SEED)
        and not reasoning[len(SYNTHETIC_SEED) :].strip()
    ):
        raise ValueError("missing_continuation")
    return {
        "reasoning": reasoning,
        "answer": answer,
        "system_fingerprints": sorted(fingerprints),
        "served_model_sha256": sorted(models),
        "observed_echo": "full"
        if reasoning.startswith(SYNTHETIC_SEED)
        else "no_exact_full_echo",
    }


def probe(
    config: dict,
    provider: str,
    model: str | None,
    *,
    live: bool = False,
    session_factory=None,
) -> dict:
    """Inspect one configured target and optionally capture two bounded requests.

    Args:
        config: Raw profile in memory; never persisted by this function.
        provider: Exact provider table key.
        model: Explicit selected model, or the configured model when omitted.
        live: Explicit authorization to contact an eligible configured endpoint.
        session_factory: HTTP-session seam; defaults to the application helper.

    Returns:
        Content-free verification fields plus separate synthetic evidence.
    """
    report, key = _candidate(config, provider, model)
    if not live or report["missing_prerequisites"]:
        return report
    # Chat's package initializer imports config; only reach the shared resolvers
    # after CLI live mode has isolated that legacy bootstrap.
    from tldw_chatbook.Chat.console_provider_endpoints import (
        effective_provider_endpoint,
    )
    from tldw_chatbook.config import resolve_provider_api_key

    settings = config["api_settings"][provider]
    resolved = effective_provider_endpoint(provider, None, settings)
    expected = report["endpoint"].removesuffix("/chat/completions")
    if provider == "llama_cpp":
        expected = expected.removesuffix("/v1")
        resolved = resolved.rstrip("/").removesuffix("/v1") if resolved else None
    if not resolved or resolved.rstrip("/") != expected:
        report["status"] = "unverified"
        report["missing_prerequisites"].append(
            "configured_endpoint_resolution_mismatch"
        )
        return report
    if provider == "llama_cpp":
        env_name = settings.get("api_key_env_var")
        env_name = (
            env_name.strip()
            if isinstance(env_name, str) and env_name.strip()
            else "LLAMA_CPP_API_KEY"
        )
        key = (
            resolve_provider_api_key(os.environ.get(env_name))
            or resolve_provider_api_key(settings.get("api_key"))
            or ""
        )
    else:
        key = resolve_provider_api_key(key) or ""
    if not key and provider == "deepseek":
        report["missing_prerequisites"].append("missing_credential")
        report["status"] = "unverified"
        return report
    if session_factory is None:
        from tldw_chatbook.Utils.egress import create_default_session

        session_factory = create_default_session
    local = provider == "llama_cpp"
    settings = config["api_settings"][provider]
    messages = [
        {"role": "user", "content": "What is 17 + 25? Give a short answer."},
        {"role": "assistant", "content": "", "reasoning_content": SYNTHETIC_SEED},
    ]
    if not local:
        messages[-1]["prefix"] = True
    base_payload = {"messages": messages}
    if local and "chat_template_kwargs" in settings:
        base_payload["chat_template_kwargs"] = settings["chat_template_kwargs"]
    headers = {"Authorization": "Bearer " + key} if key else {}
    if local:
        try:
            report["evidence"]["native_boundary"] = _local_boundary(
                report["endpoint"], base_payload, headers, session_factory
            )
            report["native_boundary_verified"] = True
        except Exception:  # noqa: BLE001 -- content-free diagnostic boundary
            report["status"] = "unverified"
            report["missing_prerequisites"].append(
                "current_local_identity_and_open_boundary_required"
            )
            return report
    for streaming in (False, True):
        mode = "stream" if streaming else "nonstream"
        payload = {
            **base_payload,
            "model": model if model is not None else settings["model"],
            "stream": streaming,
            "max_tokens": 512,
        }
        if "temperature" in settings:
            payload["temperature"] = settings["temperature"]
        evidence = {
            "payload": {**payload, "model": _safe_model_label(payload["model"])},
            "status": "failed",
        }
        report["evidence"][mode] = evidence
        try:
            with (
                session_factory() as http,
                http.post(
                    report["endpoint"],
                    json=payload,
                    headers=headers,
                    stream=True,
                    timeout=(5, 10),
                    allow_redirects=False,
                ) as response,
            ):
                if response.status_code != 200:
                    raise ValueError("http_refusal")
                parsed = _parse(_read_bounded(response), streaming)
                if local and parsed["system_fingerprints"] != [LOCAL_BUILD]:
                    raise ValueError("server_identity_changed")
                if local and parsed["served_model_sha256"] != [
                    report["evidence"]["native_boundary"]["model_alias_sha256"]
                ]:
                    raise ValueError("served_model_identity_changed")
                evidence.update(parsed)
            evidence["status"] = "observed"
            report[mode + "_verified"] = True
        except Exception:  # noqa: BLE001 -- content-free diagnostic boundary
            # Never retain exception text, traceback, headers, or HTTP error bodies.
            evidence["failure_code"] = "request_or_continuation_not_verified"
    complete = report["stream_verified"] and report["nonstream_verified"]
    if not local:
        report["native_boundary_verified"] = complete
    report["reasoning_to_answer_verified"] = complete
    if local:
        report["echo_contract"] = "full_for_probe_seed_without_leading_whitespace"
        report["echo_contract_verified"] = complete and all(
            report["evidence"][mode].get("observed_echo") == "full"
            for mode in ("stream", "nonstream")
        )
    else:
        report["missing_prerequisites"].append(
            "documented_exact_echo_contract_required"
        )
    report["status"] = (
        "feasibility_verified" if feasibility_passes(report) else "unverified"
    )
    # Provider output is untrusted, including accidental credential reflection.
    selected_model = model if model is not None else settings["model"]
    if _safe_model_label(selected_model) != selected_model:
        report = _redact(report, selected_model)
    return _redact(report, key)


def _redact(value, key: str):
    if isinstance(value, str):
        return value.replace(key, "[REDACTED]") if key else value
    if isinstance(value, dict):
        return {name: _redact(item, key) for name, item in value.items()}
    if isinstance(value, list):
        return [_redact(item, key) for item in value]
    return value


def _local_boundary(
    endpoint: str, payload: dict, headers: dict, session_factory
) -> dict:
    origin = endpoint.removesuffix("/v1/chat/completions")
    with session_factory() as http:
        with http.get(
            origin + "/props",
            headers=headers,
            stream=True,
            timeout=(5, 10),
            allow_redirects=False,
        ) as response:
            if response.status_code != 200:
                raise ValueError("metadata_unavailable")
            props = json.loads(_read_bounded(response))
        actual_model = props.get("model_path")
        if not isinstance(actual_model, str) or not actual_model.strip():
            raise ValueError("actual_model_identity_required")
        template_hash = hashlib.sha256(props["chat_template"].encode()).hexdigest()
        if (
            props.get("build_info") != LOCAL_BUILD
            or template_hash != LOCAL_TEMPLATE_SHA256
        ):
            raise ValueError("unverified_local_identity")
        with http.post(
            origin + "/apply-template",
            json=payload,
            headers=headers,
            stream=True,
            timeout=(5, 10),
            allow_redirects=False,
        ) as response:
            if response.status_code != 200:
                raise ValueError("render_unavailable")
            prompt = json.loads(_read_bounded(response))["prompt"]
        expected = "<|turn>model\n<|channel>thought\n" + SYNTHETIC_SEED
        if (
            not isinstance(prompt, str)
            or not prompt.endswith(expected)
            or prompt.count(SYNTHETIC_SEED) != 1
        ):
            raise ValueError("unfinished_reasoning_boundary_not_verified")
        return {
            "build": LOCAL_BUILD,
            "template_sha256": template_hash,
            "served_model_sha256": hashlib.sha256(actual_model.encode()).hexdigest(),
            "model_alias_sha256": hashlib.sha256(
                str(props.get("model_alias") or actual_model).encode()
            ).hexdigest(),
            "render_payload": payload,
            "rendered_prompt": prompt,
        }


def write_report(output_dir: Path, report: dict) -> None:
    """Create a private artifact without following aliases or replacing files."""
    directory = validate_canonical_directory(output_dir)
    directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fd = os.open(
            "reasoning-prefill-feasibility.json",
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=directory_fd,
        )
        with os.fdopen(fd, "w", encoding="utf-8") as artifact:
            json.dump(report, artifact, indent=2, ensure_ascii=False)
            artifact.write("\n")
    finally:
        os.close(directory_fd)


@contextmanager
def _isolated_bootstrap(config: dict):
    """Keep legacy config-import writes in a credential-free temporary profile."""
    with tempfile.TemporaryDirectory(prefix="reasoning-prefill-bootstrap-") as root:
        folder = Path(root).resolve()
        data = folder / "data"
        data.mkdir(mode=0o700)
        profile = folder / "config.toml"
        # Carry only TLS policy; neither provider credentials nor profile bodies
        # ever enter this temporary file. Credentials stay in probe's memory.
        network = config.get("network", {})
        ssl_verify = (
            network.get("ssl_verify", True) if isinstance(network, Mapping) else True
        )
        if not isinstance(ssl_verify, (bool, str)):
            raise TypeError("invalid_network_configuration")
        profile.write_text(
            "[paths]\ndata_dir = "
            + json.dumps(str(data))
            + "\n[network]\nssl_verify = "
            + json.dumps(ssl_verify)
            + "\n"
        )
        old = os.environ.get("TLDW_CONFIG_PATH")
        os.environ["TLDW_CONFIG_PATH"] = str(profile)
        try:
            from loguru import logger

            logger.disable("tldw_chatbook")
            yield
        finally:
            if old is None:
                os.environ.pop("TLDW_CONFIG_PATH", None)
            else:
                os.environ["TLDW_CONFIG_PATH"] = old


def main(argv: list[str] | None = None) -> int:
    """Run read-only preflight or explicitly requested live evidence capture."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", required=True)
    parser.add_argument("--model")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.output_dir:
            validate_canonical_directory(args.output_dir)
        path = Path(
            os.environ.get("TLDW_CONFIG_PATH", "~/.config/tldw_cli/config.toml")
        ).expanduser()
        try:
            with path.open("rb") as source:
                config = tomllib.load(source)
        except FileNotFoundError:
            config = {}
        report = probe(config, args.provider, args.model)
        if args.live and report["status"] == "ready_for_live_probe":
            with _isolated_bootstrap(config):
                report = probe(config, args.provider, args.model, live=True)
        if args.output_dir:
            write_report(args.output_dir, report)
        # Console output is content-free; synthetic bodies only in opt-in artifact.
        print(
            json.dumps({k: v for k, v in report.items() if k != "evidence"}, indent=2)
        )
        return 0 if not args.live or feasibility_passes(report) else 2
    except Exception:  # noqa: BLE001 -- content-free diagnostic boundary
        print(
            json.dumps(
                {"status": "refused", "reason": "configuration_or_output_not_safe"}
            )
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
