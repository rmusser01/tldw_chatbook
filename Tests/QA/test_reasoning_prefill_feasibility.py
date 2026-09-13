"""Hermetic HTTP-boundary coverage of the standalone feasibility gate."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

import pytest
import requests

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "Helper_Scripts/QA/reasoning_prefill_feasibility.py"
)


def helper():
    assert SCRIPT.exists(), "The bounded feasibility helper has not been implemented"
    spec = importlib.util.spec_from_file_location(
        "reasoning_prefill_feasibility", SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configured(**changes):
    return {
        "api_settings": {
            "deepseek": {
                "model": "deepseek-reasoner",
                "api_key": "fixture-credential-never-save",
                "api_base_url": "https://api.deepseek.com/beta",
                **changes,
            }
        }
    }


def response(
    stream=False,
    *,
    finish="stop",
    done=True,
    reasoning=" arithmetic gives 42.",
    answer="42",
):
    choice = {"index": 0, "finish_reason": finish}
    if stream:
        chunks = [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "reasoning_content": reasoning},
                        "finish_reason": None,
                    }
                ]
            },
            {
                "choices": [
                    {"index": 0, "delta": {"content": answer}, "finish_reason": None}
                ]
            },
            {"choices": [{**choice, "delta": {}}]},
        ]
        body = "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks)
        if done:
            body += "data: [DONE]\n\n"
        return body.encode()
    return json.dumps(
        {
            "choices": [
                {
                    **choice,
                    "message": {
                        "role": "assistant",
                        "reasoning_content": reasoning,
                        "content": answer,
                    },
                }
            ]
        }
    ).encode()


class Transport(requests.adapters.BaseAdapter):
    def __init__(self, bodies=None, status=200):
        self.requests = []
        self.bodies = bodies or [response(), response(True)]
        self.status = status

    def send(self, request, **kwargs):
        self.requests.append(request)
        reply = requests.Response()
        reply.status_code = self.status
        reply.request = request
        reply.url = request.url
        reply.raw = io.BytesIO(self.bodies[len(self.requests) - 1])
        if self.status == 302:
            reply.headers["Location"] = "https://unknown.invalid/steal"
        return reply

    def close(self):
        pass


def session(transport):
    result = requests.Session()
    result.trust_env = False
    result.mount("https://", transport)
    return result


def test_dry_run_never_constructs_http_session_or_mutates_config(tmp_path):
    module = helper()
    config = configured()
    before = json.dumps(config)

    def forbidden():
        pytest.fail("Dry run opened an HTTP session")

    report = module.probe(
        config, "deepseek", None, live=False, session_factory=forbidden
    )
    assert report["status"] == "ready_for_live_probe"
    assert not any(report[field] for field in module.VERIFICATION_FIELDS)
    assert json.dumps(config) == before


@pytest.mark.parametrize(
    "config, provider, reason",
    [
        ({}, "deepseek", "missing_provider_configuration"),
        (
            configured(api_base_url="https://api.deepseek.com"),
            "deepseek",
            "explicit_beta_endpoint_required",
        ),
        (configured(api_key=""), "deepseek", "missing_credential"),
        (configured(model=""), "deepseek", "missing_model"),
        (
            {"api_settings": {"vllm": {"model": "local"}}},
            "vllm",
            "native_contract_not_implemented",
        ),
        (
            {"api_settings": {"imaginary": {"model": "x"}}},
            "imaginary",
            "native_contract_not_implemented",
        ),
        (
            configured(api_base_url="https://api.deepseek.com/beta?key=do-not-show"),
            "deepseek",
            "explicit_beta_endpoint_required",
        ),
    ],
)
def test_ineligible_live_probe_refuses_without_network(config, provider, reason):
    module = helper()

    def forbidden():
        pytest.fail("Ineligible candidate contacted a provider")

    report = module.probe(config, provider, None, live=True, session_factory=forbidden)
    assert reason in report["missing_prerequisites"]
    assert not any(report[field] for field in module.VERIFICATION_FIELDS)
    assert "do-not-show" not in json.dumps(report)


def test_live_captures_exact_beta_payload_both_modes_and_bounded_evidence(tmp_path):
    module = helper()
    transport = Transport()
    report = module.probe(
        configured(),
        "deepseek",
        None,
        live=True,
        session_factory=lambda: session(transport),
    )
    assert len(transport.requests) == 2
    for request, streaming in zip(transport.requests, [False, True]):
        payload = json.loads(request.body)
        assert request.url == "https://api.deepseek.com/beta/chat/completions"
        assert payload["model"] == "deepseek-reasoner"
        assert payload["stream"] is streaming
        assert payload["messages"][-1] == {
            "role": "assistant",
            "content": "",
            "prefix": True,
            "reasoning_content": module.SYNTHETIC_SEED,
        }
        assert payload["max_tokens"] <= 512
        assert "thinking" not in payload
        assert (
            request.headers["Authorization"] == "Bearer fixture-credential-never-save"
        )
    assert report["stream_verified"] and report["nonstream_verified"]
    assert report["reasoning_to_answer_verified"]
    # Observing a suffix alone is not a documented echo guarantee.
    assert not report["echo_contract_verified"]
    assert not module.feasibility_passes(report)
    assert report["evidence"]["stream"]["payload"] == json.loads(
        transport.requests[1].body
    )
    module.write_report(tmp_path.resolve(), report)
    saved = (tmp_path / "reasoning-prefill-feasibility.json").read_text()
    assert "fixture-credential-never-save" not in saved
    assert "arithmetic gives 42" in saved


@pytest.mark.parametrize(
    "stream_body",
    [
        response(True, done=False),
        response(True, finish="length"),
        b'data: {"error":{"message":"fixture-credential-never-save"}}\n\n',
        response(True, reasoning=""),
        response(True, answer=""),
        b"data: not json\n\n",
        b"data: " + b"x" * 70000,
    ],
)
def test_truncated_invalid_or_incomplete_stream_cannot_pass(stream_body):
    module = helper()
    transport = Transport([response(), stream_body])
    report = module.probe(
        configured(),
        "deepseek",
        None,
        live=True,
        session_factory=lambda: session(transport),
    )
    assert not report["stream_verified"]
    assert not report["reasoning_to_answer_verified"]
    assert not module.feasibility_passes(report)
    assert "fixture-credential-never-save" not in json.dumps(report)


def test_redirect_is_not_followed_and_error_response_is_not_saved():
    module = helper()
    transport = Transport([b"fixture-credential-never-save"] * 2, status=302)
    report = module.probe(
        configured(),
        "deepseek",
        None,
        live=True,
        session_factory=lambda: session(transport),
    )
    assert len(transport.requests) == 2
    assert all(
        r.url == "https://api.deepseek.com/beta/chat/completions"
        for r in transport.requests
    )
    assert not report["stream_verified"] and not report["nonstream_verified"]
    assert "fixture-credential-never-save" not in json.dumps(report)


def test_output_symlink_and_existing_file_are_refused(tmp_path):
    module = helper()
    actual = tmp_path / "actual"
    actual.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(actual, target_is_directory=True)
    with pytest.raises(ValueError):
        module.write_report(alias, {})
    target = actual / "reasoning-prefill-feasibility.json"
    target.write_text("keep")
    with pytest.raises(FileExistsError):
        module.write_report(actual.resolve(), {})
    assert target.read_text() == "keep"


def local_config(**settings):
    return {
        "api_settings": {
            "llama_cpp": {
                "model": "local-model",
                "api_base_url": "http://127.0.0.1:9099",
                "chat_template_kwargs": {"enable_thinking": True},
                **settings,
            }
        }
    }


def local_bodies(*, template=None, build="b10430-4c1a0af40", suffix=None, echo=True):
    if template is None:
        template = (
            SCRIPT.parents[2] / "Tests/fixtures/reasoning_templates/gemma4_legacy.jinja"
        ).read_text()
    props = json.dumps(
        {
            "build_info": build,
            "chat_template": template,
            "model_path": "/private/do-not-save/model.gguf",
        }
    ).encode()
    if suffix is None:
        suffix = "<bos><|turn>user\nWhat is 17 + 25? Give a short answer.<|turn>end\n<|turn>model\n<|channel>thought\nFirst, compute the units digit: "
    render = json.dumps({"prompt": suffix}).encode()
    reasoning = (
        "First, compute the units digit: " if echo else ""
    ) + "7 + 5 = 12. The sum is 42."
    nonstream = json.loads(response(reasoning=reasoning))
    nonstream["system_fingerprint"] = build
    nonstream["model"] = "/private/do-not-save/model.gguf"
    stream = (
        response(True, reasoning=reasoning)
        .decode()
        .replace(
            '"choices":',
            '"system_fingerprint": "'
            + build
            + '", "model": "/private/do-not-save/model.gguf", "choices":',
        )
    )
    return [props, render, json.dumps(nonstream).encode(), stream.encode()]


def local_session(transport):
    result = session(transport)
    result.mount("http://", transport)
    return result


def test_local_exact_render_and_full_echo_can_pass_without_product_qualification():
    module = helper()
    transport = Transport(local_bodies())
    report = module.probe(
        local_config(),
        "llama_cpp",
        None,
        live=True,
        session_factory=lambda: local_session(transport),
    )
    assert module.feasibility_passes(report)
    assert report["product_qualified"] is False
    assert [r.url for r in transport.requests] == [
        "http://127.0.0.1:9099/props",
        "http://127.0.0.1:9099/apply-template",
        "http://127.0.0.1:9099/v1/chat/completions",
        "http://127.0.0.1:9099/v1/chat/completions",
    ]
    for request in transport.requests[1:]:
        payload = json.loads(request.body)
        assert payload["messages"][-1] == {
            "role": "assistant",
            "content": "",
            "reasoning_content": "First, compute the units digit: ",
        }
        assert payload["chat_template_kwargs"] == {"enable_thinking": True}
        assert "continue_final_message" not in payload
        assert "temperature" not in payload
    assert report["evidence"]["native_boundary"]["rendered_prompt"].endswith(
        "<|channel>thought\nFirst, compute the units digit: "
    )
    assert "do-not-save" not in json.dumps(report)


@pytest.mark.parametrize(
    "changes, max_requests",
    [
        ({"template": "unknown template"}, 1),
        ({"build": "future-build"}, 1),
        (
            {
                "suffix": "<|channel>thought\nFirst, compute the units digit: <|channel>final\n"
            },
            2,
        ),
        ({"suffix": "<|channel>thought\n"}, 2),
        ({"echo": False}, 4),
    ],
)
def test_local_unknown_identity_closed_boundary_or_wrong_echo_cannot_pass(
    changes, max_requests
):
    module = helper()
    transport = Transport(local_bodies(**changes))
    report = module.probe(
        local_config(),
        "llama_cpp",
        None,
        live=True,
        session_factory=lambda: local_session(transport),
    )
    assert not module.feasibility_passes(report)
    assert len(transport.requests) == max_requests


def test_local_disabled_thinking_is_not_silently_enabled():
    module = helper()

    def forbidden():
        pytest.fail("Disabled thinking cannot be switched on by the helper")

    report = module.probe(
        local_config(chat_template_kwargs={"enable_thinking": False}),
        "llama_cpp",
        None,
        live=True,
        session_factory=forbidden,
    )
    assert "configured_thinking_required" in report["missing_prerequisites"]


def test_cli_dry_run_does_not_import_bootstrap_write_profile_or_open_network(tmp_path):
    import os
    import subprocess
    import sys

    profile_dir = tmp_path / "profile"
    profile_dir.mkdir()
    profile = profile_dir / "config.toml"
    before = '[api_settings.deepseek]\nmodel = "deepseek-chat"\napi_key = "fixture-credential-never-save"\n'
    profile.write_text(before)
    wrapper = """
import runpy, sys
from pathlib import Path
profile_dir = Path(sys.argv[1]).parent
script = sys.argv[2]
def guard(event, args):
    if event == "socket.connect":
        raise AssertionError("No network in dry run")
    if event == "open" and isinstance(args[0], str) and str(profile_dir) in args[0]:
        mode = args[1] or ""
        if any(flag in mode for flag in "wax+"):
            raise AssertionError("Profile write in dry run")
sys.addaudithook(guard)
sys.argv = [script, "--provider", "deepseek"]
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit as result:
    assert result.code == 0
assert "tldw_chatbook.config" not in sys.modules, "Dry run imported writing config bootstrap"
"""
    env = {**os.environ, "TLDW_CONFIG_PATH": str(profile)}
    env.pop("DEEPSEEK_API_KEY", None)
    run = subprocess.run(
        [sys.executable, "-c", wrapper, str(profile), str(SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    report = json.loads(run.stdout)
    assert "explicit_beta_endpoint_required" in report["missing_prerequisites"]
    assert profile.read_text() == before
    assert "fixture-credential-never-save" not in run.stdout + run.stderr
    assert sorted(p.name for p in profile_dir.iterdir()) == ["config.toml"]


def test_cli_live_uses_existing_http_helper_inside_credential_free_bootstrap(tmp_path):
    import os
    import subprocess
    import sys

    profile_dir = tmp_path / "profile"
    profile_dir.mkdir()
    profile = profile_dir / "config.toml"
    before = '[api_settings.llama_cpp]\nmodel = "local-model"\napi_url = "http://127.0.0.1:9099"\napi_key = "fixture-credential-never-save"\n'
    profile.write_text(before)
    out = tmp_path / "evidence"
    out.mkdir()
    wrapper = """
import runpy, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).parents[2] / "Tests/QA"))
from test_reasoning_prefill_feasibility import Transport, local_bodies
import requests
transport = Transport(local_bodies())
requests.adapters.HTTPAdapter.send = lambda self, request, **kwargs: transport.send(request, **kwargs)
source_dir = Path(sys.argv[2]).parent
original = Path.write_text
def checked_write(self, data, *args, **kwargs):
    assert "fixture-credential-never-save" not in data, "Credential saved during bootstrap"
    assert not self.is_relative_to(source_dir), "User profile write"
    return original(self, data, *args, **kwargs)
Path.write_text = checked_write
sys.argv = [sys.argv[1], "--provider", "llama_cpp", "--live", "--output-dir", sys.argv[3]]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
    env = {**os.environ, "TLDW_CONFIG_PATH": str(profile)}
    run = subprocess.run(
        [sys.executable, "-c", wrapper, str(SCRIPT), str(profile), str(out.resolve())],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    report = json.loads(run.stdout)
    assert report["status"] == "feasibility_verified"
    assert profile.read_text() == before
    assert (
        "fixture-credential-never-save"
        not in run.stdout
        + run.stderr
        + (out / "reasoning-prefill-feasibility.json").read_text()
    )
    evidence = json.loads((out / "reasoning-prefill-feasibility.json").read_text())[
        "evidence"
    ]
    assert "chat_template_kwargs" not in evidence["stream"]["payload"]


def test_local_changed_served_model_identity_cannot_pass():
    module = helper()
    bodies = local_bodies()
    nonstream = json.loads(bodies[2])
    nonstream["model"] = "/different/served/model.gguf"
    bodies[2] = json.dumps(nonstream).encode()
    transport = Transport(bodies)
    report = module.probe(
        local_config(),
        "llama_cpp",
        None,
        live=True,
        session_factory=lambda: local_session(transport),
    )
    assert not report["nonstream_verified"]
    assert not module.feasibility_passes(report)


def test_reflected_credential_with_json_escapes_is_redacted(tmp_path):
    module = helper()
    key = 'credential"with\\escapes'
    transport = Transport(
        [response(reasoning=key + " 42"), response(True, reasoning=key + " 42")]
    )
    report = module.probe(
        configured(api_key=key),
        "deepseek",
        None,
        live=True,
        session_factory=lambda: session(transport),
    )
    module.write_report(tmp_path.resolve(), report)
    saved = json.loads((tmp_path / "reasoning-prefill-feasibility.json").read_text())
    assert key not in saved["evidence"]["stream"]["reasoning"]
    assert "[REDACTED]" in saved["evidence"]["stream"]["reasoning"]


@pytest.mark.parametrize(
    "endpoint_settings",
    [
        {"api_url": "http://127.0.0.1:9099"},
        {"api_base_url": "http://127.0.0.1:9099", "api_url": "http://127.0.0.1:8000"},
        {"api_base_url": "  ", "base_url": 123, "api_url": " http://127.0.0.1:9099 "},
    ],
)
def test_local_endpoint_alias_selection_matches_live_resolver(endpoint_settings):
    module = helper()
    config = {
        "api_settings": {"llama_cpp": {"model": "local-model", **endpoint_settings}}
    }
    dry_run = module.probe(config, "llama_cpp", None)
    assert dry_run["status"] == "ready_for_live_probe"
    assert dry_run["endpoint"] == "http://127.0.0.1:9099/v1/chat/completions"
    transport = Transport(local_bodies())
    report = module.probe(
        config,
        "llama_cpp",
        None,
        live=True,
        session_factory=lambda: local_session(transport),
    )
    assert module.feasibility_passes(report)
    assert transport.requests[0].url == "http://127.0.0.1:9099/props"


@pytest.mark.parametrize("explicit_model", [False, True])
def test_path_valued_model_is_sent_exactly_but_hashed_in_all_evidence(explicit_model):
    module = helper()
    private_model = "/private/PRIVATE_MODEL_DIRECTORY/model.gguf"
    config = local_config(model="local-model" if explicit_model else private_model)
    selected = private_model if explicit_model else None
    dry = module.probe(config, "llama_cpp", selected)
    assert private_model not in json.dumps(dry)
    assert dry["model"].startswith("sha256:")
    transport = Transport(local_bodies())
    report = module.probe(
        config,
        "llama_cpp",
        selected,
        live=True,
        session_factory=lambda: local_session(transport),
    )
    assert module.feasibility_passes(report)
    assert private_model not in json.dumps(report)
    assert json.loads(transport.requests[2].body)["model"] == private_model
    assert report["evidence"]["nonstream"]["payload"]["model"].startswith("sha256:")


@pytest.mark.parametrize("named_env", [False, True])
def test_local_credential_uses_environment_before_stored_key(monkeypatch, named_env):
    module = helper()
    name = "PREFILL_TEST_LOCAL_KEY" if named_env else "LLAMA_CPP_API_KEY"
    monkeypatch.setenv(name, "environment-fixture-key")
    extra = {"api_key_env_var": name} if named_env else {}
    transport = Transport(local_bodies())
    report = module.probe(
        local_config(api_key="stored-fixture-key", **extra),
        "llama_cpp",
        None,
        live=True,
        session_factory=lambda: local_session(transport),
    )
    assert module.feasibility_passes(report)
    assert all(
        request.headers["Authorization"] == "Bearer environment-fixture-key"
        for request in transport.requests
    )
    assert "environment-fixture-key" not in json.dumps(report)


def test_fixed_alias_cannot_mask_different_actual_model_identities():
    module = helper()
    actual_hashes = []
    for actual_path in ("/private/model-one.gguf", "/private/model-two.gguf"):
        bodies = local_bodies()
        props = json.loads(bodies[0])
        props.update(model_alias="fixed-alias", model_path=actual_path)
        bodies[0] = json.dumps(props).encode()
        for index in (2, 3):
            bodies[index] = bodies[index].replace(
                b"/private/do-not-save/model.gguf", b"fixed-alias"
            )
        transport = Transport(bodies)
        report = module.probe(
            local_config(),
            "llama_cpp",
            None,
            live=True,
            session_factory=lambda transport=transport: local_session(transport),
        )
        assert module.feasibility_passes(report)
        boundary = report["evidence"]["native_boundary"]
        actual_hashes.append(boundary["served_model_sha256"])
        assert boundary["served_model_sha256"] != boundary["model_alias_sha256"]
        assert actual_path not in json.dumps(report)
    assert actual_hashes[0] != actual_hashes[1]


def test_local_missing_actual_model_identity_refuses_generation():
    module = helper()
    bodies = local_bodies()
    props = json.loads(bodies[0])
    props.pop("model_path")
    props["model_alias"] = "fixed-alias"
    bodies[0] = json.dumps(props).encode()
    transport = Transport(bodies)
    report = module.probe(
        local_config(),
        "llama_cpp",
        None,
        live=True,
        session_factory=lambda: local_session(transport),
    )
    assert not module.feasibility_passes(report)
    assert len(transport.requests) == 1


@pytest.mark.parametrize(
    "environment_key", ["   ", "<API_KEY_HERE>", "YOUR_KEY", "your_key", "your-api-key"]
)
@pytest.mark.parametrize("named_env", [False, True])
def test_unusable_environment_credential_falls_back_to_valid_stored_key(
    monkeypatch, environment_key, named_env
):
    module = helper()
    env_name = "PREFILL_TEST_LOCAL_KEY" if named_env else "LLAMA_CPP_API_KEY"
    monkeypatch.setenv(env_name, environment_key)
    extra = {"api_key_env_var": env_name} if named_env else {}
    transport = Transport(local_bodies())
    report = module.probe(
        local_config(api_key="valid-stored-fixture-key", **extra),
        "llama_cpp",
        None,
        live=True,
        session_factory=lambda: local_session(transport),
    )
    assert module.feasibility_passes(report)
    assert all(
        request.headers.get("Authorization") == "Bearer valid-stored-fixture-key"
        for request in transport.requests
    )
    assert "valid-stored-fixture-key" not in json.dumps(report)


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("suffix", [" ", " \t\r\n"])
def test_local_full_echo_with_only_whitespace_suffix_is_not_continuation(
    streaming, suffix
):
    module = helper()
    bodies = local_bodies()
    index = 3 if streaming else 2
    bodies[index] = bodies[index].replace(
        b"7 + 5 = 12. The sum is 42.", json.dumps(suffix)[1:-1].encode()
    )
    transport = Transport(bodies)
    report = module.probe(
        local_config(),
        "llama_cpp",
        None,
        live=True,
        session_factory=lambda: local_session(transport),
    )
    assert not report["stream_verified" if streaming else "nonstream_verified"]
    assert not report["reasoning_to_answer_verified"]
    assert not module.feasibility_passes(report)
