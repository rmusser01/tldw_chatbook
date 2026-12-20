from __future__ import annotations

import hashlib
import socket
from collections import UserDict
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import ValidationError

from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
    ServerLaunchClaim,
)
from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRef
from tldw_chatbook.LLM_Management.snapshot_admission import (
    compatibility_matches,
    finalize_launch,
    prepare_launch,
    revalidate_files,
)
from tldw_chatbook.LLM_Management.snapshot_models import (
    CatalogPage,
    CompatibilityEvidence,
    FileIdentity,
    ManagerView,
    ReadinessObservation,
    SaveResult,
    SlotObservation,
    SlotReceipt,
    SnapshotError,
    SnapshotRecord,
    WorkingFile,
)

# Argument aliases, environment names, and domains below are fixtures from
# common/arg.cpp and tools/server/README.md at llama.cpp 427291b5b34cd914a31b3fd3b61a68f6184f4b9f.


def _write(path: Path, payload: bytes) -> Path:
    path.write_bytes(payload)
    return path


def _launch_files(tmp_path: Path) -> tuple[Path, Path]:
    executable = _write(tmp_path / "llama-server", b"pinned runtime")
    model = _write(tmp_path / "model.gguf", b"model bytes")
    return executable, model


def _explicit_command(executable: Path, model: Path, *extra: str) -> tuple[str, ...]:
    return (
        str(executable),
        "--model",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
        "--ctx-size",
        "4096",
        "--parallel",
        "1",
        "--flash-attn",
        "off",
        "--fit",
        "off",
        "--device",
        "none",
        "--n-gpu-layers",
        "0",
        "--no-mmproj",
        *extra,
    )


def _claim() -> ServerLaunchClaim:
    return ServerLaunchClaim(provider="llamacpp", authority="External GGUF")


@pytest.mark.parametrize("option", ["--cache-ram", "-cram", "--cache-ram=0"])
def test_ram_cache_budget_is_performance_only_and_preserves_option_scan(
    tmp_path, option
):
    from tldw_chatbook.LLM_Management.snapshot_admission import has_owned_slot_options

    runtime, model = _launch_files(tmp_path)
    baseline = prepare_launch(
        _explicit_command(runtime, model), {}, _claim(), "baseline"
    )
    extra = (option,) if "=" in option else (option, "0")
    command = _explicit_command(runtime, model, *extra)
    admitted = prepare_launch(command, {}, _claim(), "ram-disabled")
    assert admitted.disabled_reason is None
    expected = finalize_launch(baseline, _ready(model)).compatibility
    assert expected is not None
    assert finalize_launch(admitted, _ready(model)).compatibility == expected
    assert has_owned_slot_options((*command, "--slots"), {})
    if "=" not in option:
        assert not has_owned_slot_options((str(runtime), option, "--slots"), {})


def test_ram_cache_environment_does_not_change_compatibility(tmp_path):
    runtime, model = _launch_files(tmp_path)
    command = _explicit_command(runtime, model)
    baseline = prepare_launch(command, {}, _claim(), "baseline")
    admitted = prepare_launch(
        command, {"LLAMA_ARG_CACHE_RAM": "0"}, _claim(), "ram-disabled"
    )
    assert admitted.disabled_reason is None
    expected = finalize_launch(baseline, _ready(model)).compatibility
    assert expected is not None
    assert finalize_launch(admitted, _ready(model)).compatibility == expected


@pytest.mark.parametrize(
    "arguments,expected",
    [
        (("--api-key", "--slots"), False),
        (("--api-key=--slots",), False),
        (("--reverse-prompt", "--slot-save-path=x"), False),
        (("--reverse-prompt=--slots",), False),
        (("--api-key", "--slots", "--no-slots"), True),
        (("--ssl-key-file", "--slots"), False),
        (("--ssl-key-file=--slots", "--slot-save-path=x"), True),
        (("--ssl-key-file", "key", "--api-key", "--slots", "--slots"), True),
        (("--flash-attn", "--slots"), True),
        (("--fit", "off", "--no-slots"), True),
        (("--control-vector-layer-range", "--slots", "--no-slots"), False),
        (("--control-vector-layer-range", "1", "2", "--slots"), True),
        (("--future-option", "--slots"), False),
    ],
)
def test_owned_slot_scan_consumes_pinned_option_values(arguments, expected):
    from tldw_chatbook.LLM_Management.snapshot_admission import has_owned_slot_options

    assert has_owned_slot_options(("llama-server", *arguments), {}) is expected


def test_owned_slot_environment_conflict_precedes_unknown_arity():
    from tldw_chatbook.LLM_Management.snapshot_admission import has_owned_slot_options

    assert has_owned_slot_options(
        ("llama-server", "--future-option", "--slots"),
        {"LLAMA_ARG_ENDPOINT_SLOTS": "0"},
    )


def _ready(model: Path, *runtime_values: tuple[str, str]) -> ReadinessObservation:
    return ReadinessObservation(
        slots=(
            SlotObservation(
                slot_id=0,
                busy=False,
                tokens=7,
                context_size=4096,
                observed_at=12.5,
            ),
        ),
        build_info="427291b5b34c",
        model_path=str(model.resolve()),
        runtime_values=tuple(runtime_values),
    )


def _finalized(tmp_path: Path, *extra: str):
    executable, model = _launch_files(tmp_path)
    prepared = prepare_launch(
        _explicit_command(executable, model, *extra),
        {},
        _claim(),
        "launch-1",
    )
    return finalize_launch(prepared, _ready(model))


@pytest.mark.parametrize("invalid", ["identity", "no_revalidation"])
def test_missing_or_invalid_registered_runtime_evidence_disables_snapshots(
    tmp_path, invalid
):
    executable, model = _launch_files(tmp_path)
    claim = _claim()
    claim._runtime_ref = (
        SimpleNamespace(runtime_id="invalid")
        if invalid == "identity"
        else RuntimeRef(
            runtime_id=str(uuid4()),
            fingerprint=hashlib.sha256(executable.read_bytes()).hexdigest(),
        )
    )
    claim._runtime_revalidate = None if invalid == "no_revalidation" else lambda: None

    descriptor = prepare_launch(
        _explicit_command(executable, model), {}, claim, "registered"
    )

    assert (
        descriptor.disabled_reason
        == "The llama.cpp runtime identity could not be verified."
    )
    assert finalize_launch(descriptor, _ready(model)).compatibility is None


def test_late_runtime_registration_cannot_relabel_an_admitted_manual_launch(tmp_path):
    executable, model = _launch_files(tmp_path)
    claim = _claim()
    prepared = prepare_launch(_explicit_command(executable, model), {}, claim, "manual")
    assert revalidate_files(prepared)

    claim._runtime_ref = RuntimeRef(
        runtime_id=str(uuid4()),
        fingerprint=hashlib.sha256(executable.read_bytes()).hexdigest(),
    )
    claim._runtime_revalidate = lambda: None

    assert not revalidate_files(prepared)
    assert finalize_launch(prepared, _ready(model)).compatibility is None


def test_last_host_and_port_arguments_win(tmp_path: Path) -> None:
    """A stale form endpoint must not override later additional arguments."""
    executable, model = _launch_files(tmp_path)
    command = _explicit_command(
        executable,
        model,
        "--host",
        "192.0.2.2",
        "--host=127.0.0.2",
        "--port",
        "9000",
        "--port=8123",
    )

    descriptor = prepare_launch(command, {}, _claim(), "launch-last-wins")

    assert descriptor.disabled_reason is None
    assert descriptor.base_url == "http://127.0.0.2:8123"


def test_equals_syntax_and_pinned_aliases_are_canonicalized(tmp_path: Path) -> None:
    """Pinned aliases must produce one semantic launch identity."""
    executable, model = _launch_files(tmp_path)
    command = (
        str(executable),
        "-m=" + str(model),
        "--host=127.0.0.1",
        "--port=8081",
        "-c=2048",
        "-np=2",
        "-fa=off",
        "-fit=off",
        "-dev=none",
        "-ngl=0",
        "--no-mmproj",
        "-ctk=q8_0",
        "-ctv=f16",
        "-cb",
        "--context-shift",
    )

    prepared = prepare_launch(command, {}, _claim(), "launch-aliases")
    finalized = finalize_launch(
        prepared,
        ReadinessObservation(
            slots=(
                SlotObservation(
                    slot_id=0,
                    busy=False,
                    tokens=None,
                    context_size=1024,
                    observed_at=1.0,
                ),
                SlotObservation(
                    slot_id=1,
                    busy=False,
                    tokens=None,
                    context_size=1024,
                    observed_at=1.0,
                ),
            ),
            build_info="427291b5b34c",
            model_path=str(model.resolve()),
            runtime_values=(),
        ),
    )

    assert finalized.disabled_reason is None
    settings = dict(finalized.compatibility.state_settings)
    assert settings["ctx-size"] == "2048"
    assert settings["parallel"] == "2"
    assert settings["flash-attn"] == "off"
    assert settings["fit"] == "off"
    assert settings["device"] == "none"
    assert settings["gpu-layers"] == "0"
    assert settings["cache-type-k"] == "q8_0"
    assert settings["cache-type-v"] == "f16"
    assert settings["cont-batching"] == "on"
    assert settings["context-shift"] == "on"
    assert settings["effective-slot-contexts"] == "0:1024,1:1024"
    assert set(settings) == {
        "batch-size",
        "cache-type-k",
        "cache-type-v",
        "cont-batching",
        "context-shift",
        "ctx-size",
        "device",
        "effective-slot-contexts",
        "fit",
        "fit-ctx",
        "fit-target",
        "flash-attn",
        "gpu-layers",
        "image-max-tokens",
        "image-min-tokens",
        "keep",
        "kv-offload",
        "main-gpu",
        "mmproj-auto",
        "mmproj-device",
        "mmproj-offload",
        "mtmd-batch-max-tokens",
        "parallel",
        "rope-freq-base",
        "rope-freq-scale",
        "rope-scale",
        "rope-scaling",
        "split-mode",
        "swa-full",
        "tensor-split",
        "ubatch-size",
        "yarn-attn-factor",
        "yarn-beta-fast",
        "yarn-beta-slow",
        "yarn-ext-factor",
        "yarn-orig-ctx",
    }
    assert settings["swa-full"] == "off"
    assert settings["rope-freq-base"] == "@model"
    assert settings["image-max-tokens"] == "@model"


def test_cli_values_override_recognized_environment_values(tmp_path: Path) -> None:
    """The child environment is fallback state, never authority over argv."""
    executable, model = _launch_files(tmp_path)
    env = {
        "LLAMA_ARG_HOST": "192.0.2.40",
        "LLAMA_ARG_PORT": "9000",
        "LLAMA_ARG_CTX_SIZE": "2048",
        "LLAMA_ARG_N_PARALLEL": "2",
        "LLAMA_ARG_FLASH_ATTN": "on",
        "LLAMA_ARG_FIT": "on",
        "LLAMA_ARG_DEVICE": "Metal0",
        "LLAMA_ARG_N_GPU_LAYERS": "99",
        "LLAMA_ARG_MMPROJ_AUTO": "true",
    }

    descriptor = prepare_launch(
        _explicit_command(executable, model), env, _claim(), "launch-cli-env"
    )

    assert descriptor.disabled_reason is None
    assert descriptor.base_url == "http://127.0.0.1:8080"
    with pytest.raises(TypeError):
        descriptor.child_env["LLAMA_ARG_PORT"] = "7777"


def test_recognized_environment_fallback_is_captured(tmp_path: Path) -> None:
    """A launch configured only through upstream env names remains identifiable."""
    executable, model = _launch_files(tmp_path)
    env = {
        "LLAMA_ARG_MODEL": str(model),
        "LLAMA_ARG_HOST": "127.0.0.3",
        "LLAMA_ARG_PORT": "8124",
        "LLAMA_ARG_CTX_SIZE": "4096",
        "LLAMA_ARG_N_PARALLEL": "1",
        "LLAMA_ARG_FLASH_ATTN": "off",
        "LLAMA_ARG_FIT": "off",
        "LLAMA_ARG_DEVICE": "none",
        "LLAMA_ARG_N_GPU_LAYERS": "0",
        "LLAMA_ARG_MMPROJ_AUTO": "false",
        "LLAMA_ARG_CONT_BATCHING": "enabled",
        "LLAMA_ARG_CONTEXT_SHIFT": "0",
        "LLAMA_ARG_KV_OFFLOAD": "on",
        "MTMD_BACKEND_DEVICE": "none",
    }

    prepared = prepare_launch((str(executable),), env, _claim(), "launch-env")
    finalized = finalize_launch(prepared, _ready(model))

    assert finalized.disabled_reason is None
    assert finalized.base_url == "http://127.0.0.3:8124"
    settings = dict(finalized.compatibility.state_settings)
    assert settings["cont-batching"] == "on"
    assert settings["context-shift"] == "off"
    assert settings["kv-offload"] == "on"
    assert settings["mmproj-device"] == "none"


def test_unknown_argument_or_llama_environment_disables_manager(
    tmp_path: Path,
) -> None:
    """Unknown upstream state cannot be misclassified as an unset known option."""
    executable, model = _launch_files(tmp_path)

    unknown_arg = prepare_launch(
        _explicit_command(executable, model, "--future-kv-layout", "x"),
        {},
        _claim(),
        "launch-unknown-arg",
    )
    unknown_env = prepare_launch(
        _explicit_command(executable, model),
        {"LLAMA_ARG_FUTURE_KV_LAYOUT": "x"},
        _claim(),
        "launch-unknown-env",
    )

    assert "unknown" in unknown_arg.disabled_reason.lower()
    assert "LLAMA_ARG_FUTURE_KV_LAYOUT" in unknown_env.disabled_reason


def test_known_non_state_controls_are_consumed_without_affecting_identity(
    tmp_path: Path,
) -> None:
    """A non-state value must not masquerade as the next state-affecting flag."""
    executable, model = _launch_files(tmp_path)
    first = prepare_launch(
        _explicit_command(
            executable,
            model,
            "--threads",
            "7",
            "--temperature=0.25",
            "--metrics",
            "--verbosity",
            "4",
        ),
        {},
        _claim(),
        "launch-controls",
    )
    second = prepare_launch(
        _explicit_command(executable, model),
        {},
        _claim(),
        "launch-controls-2",
    )

    finalized_first = finalize_launch(first, _ready(model))
    finalized_second = finalize_launch(second, _ready(model))
    assert finalized_first.disabled_reason is None
    assert compatibility_matches(
        finalized_first.compatibility, finalized_second.compatibility
    )


@pytest.mark.parametrize(
    "arguments",
    [
        ("--slot-save-path", "/tmp/foreign"),
        ("--slots",),
        ("--no-slots",),
    ],
)
def test_conflicting_owned_slot_flags_fail_snapshot_admission(
    arguments: tuple[str, ...], tmp_path: Path
) -> None:
    """User-owned slot management flags must not collide with app ownership."""
    executable, model = _launch_files(tmp_path)

    descriptor = prepare_launch(
        _explicit_command(executable, model, *arguments),
        {},
        _claim(),
        "launch-owned-conflict",
    )

    assert "slot" in descriptor.disabled_reason.lower()


@pytest.mark.parametrize(
    ("arguments", "reason_fragment"),
    [
        (("--lora", "adapter.gguf"), "lora"),
        (("--lora-scaled", "adapter.gguf:0.5"), "lora"),
        (("--control-vector", "control.gguf"), "control"),
        (("--override-kv", "a=str:b"), "metadata"),
        (("--spec-draft-model", "draft.gguf"), "speculative"),
        (("--rpc", "10.0.0.2:5000"), "rpc"),
        (("--models-dir", "/models"), "router"),
        (("--api-prefix", "/custom"), "prefix"),
        (("--ssl-key-file", "key.pem"), "tls"),
        (("--mmproj-url", "https://example.invalid/mmproj.gguf"), "projector"),
        (("--video-fps", "4"), "video"),
    ],
)
def test_unrepresentable_modes_fail_closed_with_specific_reason(
    arguments: tuple[str, ...], reason_fragment: str, tmp_path: Path
) -> None:
    """A special runtime mode must not be silently stripped from compatibility."""
    executable, model = _launch_files(tmp_path)

    descriptor = prepare_launch(
        _explicit_command(executable, model, *arguments),
        {},
        _claim(),
        "launch-unsupported",
    )

    assert reason_fragment in descriptor.disabled_reason.lower()
    assert not descriptor.disabled_reason.startswith("Unknown llama.cpp")


@pytest.mark.parametrize(
    ("arguments", "environment", "reason_fragment"),
    [
        (("-md", "draft.gguf"), {}, "speculative"),
        (("--model-draft", "draft.gguf"), {}, "speculative"),
        ((), {"LLAMA_ARG_API_PREFIX": "/custom"}, "prefix"),
        ((), {"LLAMA_ARG_SSL_CERT_FILE": "cert.pem"}, "tls"),
    ],
)
def test_alias_and_environment_special_modes_keep_specific_reasons(
    arguments: tuple[str, ...],
    environment: dict[str, str],
    reason_fragment: str,
    tmp_path: Path,
) -> None:
    """Pinned aliases and env forms must not collapse into an unknown-option error."""
    executable, model = _launch_files(tmp_path)

    descriptor = prepare_launch(
        _explicit_command(executable, model, *arguments),
        environment,
        _claim(),
        "launch-special-alias",
    )

    assert reason_fragment in descriptor.disabled_reason.lower()


@pytest.mark.parametrize("port", ["0", "65536", "abc", "1.5", ""])
def test_invalid_port_disables_manager(port: str, tmp_path: Path) -> None:
    """The management destination must be a valid TCP port."""
    executable, model = _launch_files(tmp_path)

    descriptor = prepare_launch(
        _explicit_command(executable, model, "--port", port),
        {},
        _claim(),
        "launch-bad-port",
    )

    assert "port" in descriptor.disabled_reason.lower()


def test_ipv6_loopback_is_frozen_as_a_bracketed_numeric_url(tmp_path: Path) -> None:
    """IPv6 management requests need an unambiguous numeric authority."""
    executable, model = _launch_files(tmp_path)

    descriptor = prepare_launch(
        _explicit_command(executable, model, "--host", "::1", "--port", "8125"),
        {},
        _claim(),
        "launch-v6",
    )

    assert descriptor.disabled_reason is None
    assert descriptor.base_url == "http://[::1]:8125"


def test_non_loopback_literal_disables_manager(tmp_path: Path) -> None:
    """Snapshot credentials must never be sent to a shared-network listener."""
    executable, model = _launch_files(tmp_path)

    descriptor = prepare_launch(
        _explicit_command(executable, model, "--host", "192.0.2.10"),
        {},
        _claim(),
        "launch-public",
    )

    assert "loopback" in descriptor.disabled_reason.lower()


def test_localhost_with_any_non_loopback_resolution_is_rejected(
    tmp_path: Path, monkeypatch
) -> None:
    """A mixed localhost DNS answer must not create a rebinding opportunity."""
    executable, model = _launch_files(tmp_path)

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.9", 0)),
        ],
    )

    descriptor = prepare_launch(
        _explicit_command(executable, model, "--host", "localhost"),
        {},
        _claim(),
        "launch-localhost",
    )

    assert "loopback" in descriptor.disabled_reason.lower()


def test_localhost_resolution_is_frozen_to_one_numeric_address(
    tmp_path: Path, monkeypatch
) -> None:
    """Repeated requests must not resolve localhost after launch admission."""
    executable, model = _launch_files(tmp_path)
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 0, 0, 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0)),
        ],
    )

    descriptor = prepare_launch(
        _explicit_command(executable, model, "--host", "localhost"),
        {},
        _claim(),
        "launch-localhost-safe",
    )

    assert descriptor.disabled_reason is None
    assert descriptor.base_url == "http://[::1]:8080"


def test_explicit_api_key_overrides_environment_and_stays_out_of_repr(
    tmp_path: Path,
) -> None:
    """Launch credentials are memory-only and argv remains authoritative."""
    executable, model = _launch_files(tmp_path)
    secret = "argv-secret-sentinel"

    descriptor = prepare_launch(
        _explicit_command(executable, model, "--api-key", secret),
        {"LLAMA_API_KEY": "env-secret-sentinel"},
        _claim(),
        "launch-auth",
    )

    assert descriptor.bearer_token == secret
    rendered = repr(descriptor)
    assert secret not in rendered
    assert "env-secret-sentinel" not in rendered
    assert str(model) not in rendered
    assert "ServerLaunchClaim" not in rendered


def test_api_key_list_uses_one_server_accepted_key(tmp_path: Path) -> None:
    """A comma-separated server key list must not become one invalid bearer token."""
    executable, model = _launch_files(tmp_path)

    descriptor = prepare_launch(
        _explicit_command(executable, model, "--api-key", "first-key,second-key"),
        {},
        _claim(),
        "launch-key-list",
    )

    assert descriptor.disabled_reason is None
    assert descriptor.bearer_token == "first-key"


def test_explicit_key_file_overrides_environment_api_key(tmp_path: Path) -> None:
    """An explicit argv credential source must outrank environment fallback."""
    executable, model = _launch_files(tmp_path)
    key_file = tmp_path / "server.keys"
    key_file.write_text("file-key\n", encoding="utf-8")

    descriptor = prepare_launch(
        _explicit_command(executable, model, "--api-key-file", str(key_file)),
        {"LLAMA_API_KEY": "environment-key"},
        _claim(),
        "launch-key-file-precedence",
    )

    assert descriptor.disabled_reason is None
    assert descriptor.bearer_token == "file-key"


@pytest.mark.parametrize("source", ["argument", "environment"])
def test_key_file_path_uses_shared_policy_before_reading(tmp_path, source):
    """A real filename rejected by central policy must not yield credentials."""
    executable, model = _launch_files(tmp_path)
    # 94b6cf0713 (TASK-38227) made shell metacharacters such as ";" legal in
    # names the central policy admits, so a traversal spelling of a real file
    # is the rejected name now.
    _write(tmp_path / "private.keys", b"secret-token\n")
    (tmp_path / "a" / "b").mkdir(parents=True)
    key_file = tmp_path / "a" / "b" / ".." / ".." / "private.keys"
    extra = ("--api-key-file", str(key_file)) if source == "argument" else ()
    env = {"LLAMA_ARG_API_KEY_FILE": str(key_file)} if source == "environment" else {}
    descriptor = prepare_launch(
        _explicit_command(executable, model, *extra), env, _claim(), "path-policy"
    )
    assert descriptor.bearer_token is None
    assert "key file" in descriptor.disabled_reason
    assert "secret-token" not in repr(descriptor)
    assert str(key_file) not in repr(descriptor)


@pytest.mark.parametrize("kind", ["symlink", "oversized"])
def test_key_file_policy_preserves_no_follow_and_byte_limit(tmp_path, kind):
    """Central validation must not normalize away a link or relax the read bound."""
    executable, model = _launch_files(tmp_path)
    target = _write(tmp_path / "target.keys", b"secret-token\n")
    key_file = tmp_path / "server.keys"
    if kind == "symlink":
        key_file.symlink_to(target)
    else:
        key_file.write_bytes(b"k" * (1024 * 1024 + 1))
    descriptor = prepare_launch(
        _explicit_command(executable, model, "--api-key-file", str(key_file)),
        {},
        _claim(),
        "key-file-safety",
    )
    assert descriptor.bearer_token is None
    assert "key file" in descriptor.disabled_reason


@pytest.mark.parametrize("invalid", ["env-value", "env-key", "argv-value", "launch-id"])
def test_launch_boundary_rejects_non_string_inputs_without_coercion(tmp_path, invalid):
    """Malformed launch inputs must fail before parsing, without secret values."""
    executable, model = _launch_files(tmp_path)
    command = _explicit_command(executable, model)
    env = {}
    launch_id = "strict-launch"
    if invalid == "env-value":
        env = {"LLAMA_ARG_PORT": 8080}
    elif invalid == "env-key":
        env = {123: "private-environment-value"}
    elif invalid == "argv-value":
        command = (*command, "--port", 8080)
    else:
        launch_id = 123
    with pytest.raises(ValueError, match="^invalid llama.cpp snapshot launch$"):
        prepare_launch(command, env, _claim(), launch_id)


@pytest.mark.parametrize("mapping_type", [UserDict, MappingProxyType])
def test_launch_boundary_captures_string_mapping_without_requiring_dict(
    tmp_path, mapping_type
):
    """The public Mapping contract must preserve valid inputs and capture values."""
    executable, model = _launch_files(tmp_path)
    environment = {"LLAMA_API_KEY": "initial-key"}
    descriptor = prepare_launch(
        _explicit_command(executable, model),
        mapping_type(environment),
        _claim(),
        "mapping-launch",
    )
    environment["LLAMA_API_KEY"] = "later-key"
    assert descriptor.disabled_reason is None
    assert descriptor.bearer_token == "initial-key"
    assert descriptor.child_env["LLAMA_API_KEY"] == "initial-key"


def test_valid_key_file_uses_first_non_comment_key_without_repr_leak(
    tmp_path: Path,
) -> None:
    """A local key file must yield one bounded bearer token without path leakage."""
    executable, model = _launch_files(tmp_path)
    key_file = tmp_path / "server.keys"
    key_file.write_text("# comment\nfirst-key\nsecond-key\n", encoding="utf-8")

    descriptor = prepare_launch(
        _explicit_command(executable, model, "--api-key-file", str(key_file)),
        {},
        _claim(),
        "launch-key-file",
    )

    assert descriptor.disabled_reason is None
    assert descriptor.bearer_token == "first-key"
    assert str(key_file) not in repr(descriptor)
    assert "first-key" not in repr(descriptor)


@pytest.mark.parametrize("kind", ["missing", "empty", "comment-only"])
def test_invalid_or_empty_key_file_disables_manager(kind: str, tmp_path: Path) -> None:
    """A key-file launch must not silently send unauthenticated management calls."""
    executable, model = _launch_files(tmp_path)
    key_file = tmp_path / "server.keys"
    if kind == "empty":
        key_file.write_text("", encoding="utf-8")
    elif kind == "comment-only":
        key_file.write_text("# no key\n", encoding="utf-8")

    descriptor = prepare_launch(
        _explicit_command(executable, model, "--api-key-file", str(key_file)),
        {},
        _claim(),
        "launch-bad-key-file",
    )

    assert "key file" in descriptor.disabled_reason.lower()


def _typed_projector_identity(path: Path) -> FileIdentity:
    info = path.stat()
    return FileIdentity(
        path=path.resolve(),
        device=info.st_dev,
        inode=info.st_ino,
        size_bytes=info.st_size,
        mtime_ns=info.st_mtime_ns,
        ctime_ns=info.st_ctime_ns,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def test_typed_projector_reuses_exact_verified_digest_across_source_modes(
    tmp_path, monkeypatch
):
    from tldw_chatbook.LLM_Management import snapshot_admission

    executable, model = _launch_files(tmp_path)
    first = _write(tmp_path / "managed-projector.gguf", b"same projector")
    second = _write(tmp_path / "external-projector.gguf", first.read_bytes())
    one, two = (_typed_projector_identity(path) for path in (first, second))

    original_hash = snapshot_admission._hash_regular_file

    def hash_runtime_or_model(path):
        assert path in (executable, model), "the verified projector was hashed twice"
        return original_hash(path)

    monkeypatch.setattr(snapshot_admission, "_hash_regular_file", hash_runtime_or_model)
    finalized = []
    for identity in (one, two):
        command = _explicit_command(
            executable,
            model,
            "--mmproj-auto",
            "-mm",
            str(identity.path),
            "--mmproj-device",
            "none",
        )
        prepared = prepare_launch(
            command, {}, _claim(), "typed", projector_identity=identity
        )
        assert prepared.disabled_reason is None
        assert prepared.files[-1] is identity
        finalized.append(finalize_launch(prepared, _ready(model)).compatibility)

    assert all(item is not None for item in finalized)
    assert compatibility_matches(*finalized)
    assert finalized[0].projector_sha256 == one.sha256
    text_only = finalize_launch(
        prepare_launch(_explicit_command(executable, model), {}, _claim(), "text-only"),
        _ready(model),
    ).compatibility
    assert text_only is not None
    assert text_only.projector_sha256 is None
    assert not compatibility_matches(text_only, finalized[0])


@pytest.mark.parametrize(
    "scenario", ["wrong-path", "replaced", "symlink", "disabled", "env-only", "digest"]
)
def test_unverified_typed_identity_cannot_become_text_only_evidence(tmp_path, scenario):
    executable, model = _launch_files(tmp_path)
    projector = _write(tmp_path / "selected.gguf", b"chosen projector")
    other = _write(tmp_path / "different.gguf", b"different projector")
    identity = _typed_projector_identity(projector)
    args = ["--mmproj-auto", "--mmproj-device", "none"]
    environment = {}
    if scenario == "env-only":
        environment["LLAMA_ARG_MMPROJ"] = str(projector)
    else:
        args.extend(("--mmproj", str(other if scenario == "wrong-path" else projector)))
    if scenario == "replaced":
        other.replace(projector)
    elif scenario == "symlink":
        projector.unlink()
        projector.symlink_to(other)
    elif scenario == "disabled":
        args.append("--no-mmproj")
    elif scenario == "digest":
        identity = replace(identity, sha256="not-a-digest")

    prepared = prepare_launch(
        _explicit_command(executable, model, *args),
        environment,
        _claim(),
        "typed",
        projector_identity=identity,
    )

    assert (
        prepared.disabled_reason
        == "The multimodal projector identity could not be verified."
    )
    assert finalize_launch(prepared, _ready(model)).compatibility is None


def test_typed_projector_revalidates_the_exact_path_after_launch(tmp_path):
    executable, model = _launch_files(tmp_path)
    projector = _write(tmp_path / "selected.gguf", b"chosen projector")
    identity = _typed_projector_identity(projector)
    prepared = prepare_launch(
        _explicit_command(
            executable,
            model,
            "--mmproj-auto",
            "--mmproj",
            str(projector),
            "--mmproj-device",
            "none",
        ),
        {},
        _claim(),
        "typed",
        projector_identity=identity,
    )
    assert revalidate_files(prepared)
    current = finalize_launch(prepared, _ready(model))
    assert current.compatibility.projector_sha256 == identity.sha256

    renamed = projector.rename(tmp_path / "same-node.gguf")
    projector.symlink_to(renamed)
    assert not revalidate_files(current)
    assert finalize_launch(current, _ready(model)).compatibility is None


def test_model_and_projector_identity_changes_require_readmission(
    tmp_path: Path,
) -> None:
    """Replacement bytes must invalidate the launch instead of rebinding it."""
    executable, model = _launch_files(tmp_path)
    projector = _write(tmp_path / "mmproj.gguf", b"projector bytes")
    descriptor = prepare_launch(
        _explicit_command(
            executable, model, "--mmproj", str(projector), "--mmproj-auto"
        ),
        {},
        _claim(),
        "launch-files",
    )
    assert revalidate_files(descriptor) is True

    model.write_bytes(b"replacement model bytes")
    assert revalidate_files(descriptor) is False

    descriptor = prepare_launch(
        _explicit_command(
            executable, model, "--mmproj", str(projector), "--mmproj-auto"
        ),
        {},
        _claim(),
        "launch-files-2",
    )
    projector.write_bytes(b"replacement projector bytes")
    assert revalidate_files(descriptor) is False


def test_split_model_digest_uses_ordered_shard_manifest(tmp_path: Path) -> None:
    """Selecting any split requires every numbered shard in canonical order."""
    executable = _write(tmp_path / "llama-server", b"runtime")
    _write(tmp_path / "model-00001-of-00002.gguf", b"first")
    shard_two = _write(tmp_path / "model-00002-of-00002.gguf", b"second shard")
    prepared = prepare_launch(
        _explicit_command(executable, shard_two),
        {},
        _claim(),
        "launch-split",
    )
    finalized = finalize_launch(prepared, _ready(shard_two))
    first_digest = hashlib.sha256(b"first").hexdigest()
    second_digest = hashlib.sha256(b"second shard").hexdigest()
    manifest = (f"1:5:{first_digest}\n2:12:{second_digest}\n").encode("ascii")

    assert finalized.disabled_reason is None
    assert finalized.compatibility.model_sha256 == hashlib.sha256(manifest).hexdigest()
    assert [item.path.name for item in finalized.files[1:]] == [
        "model-00001-of-00002.gguf",
        "model-00002-of-00002.gguf",
    ]


def test_missing_split_shard_leaves_compatibility_unavailable(tmp_path: Path) -> None:
    """An incomplete split cannot yield a model identity."""
    executable = _write(tmp_path / "llama-server", b"runtime")
    shard = _write(tmp_path / "model-00001-of-00002.gguf", b"first")

    descriptor = prepare_launch(
        _explicit_command(executable, shard), {}, _claim(), "launch-missing-shard"
    )

    assert descriptor.compatibility is None
    assert "shard" in descriptor.disabled_reason.lower()


def test_non_gguf_model_file_cannot_supply_model_identity(tmp_path: Path) -> None:
    """An arbitrary regular file must not be admitted as the loaded GGUF model."""
    executable = _write(tmp_path / "llama-server", b"runtime")
    model = _write(tmp_path / "model.bin", b"not a GGUF identity")

    descriptor = prepare_launch(
        _explicit_command(executable, model), {}, _claim(), "launch-not-gguf"
    )

    assert descriptor.compatibility is None
    assert "GGUF" in descriptor.disabled_reason


@pytest.mark.parametrize(
    "observation",
    [
        lambda model: ReadinessObservation(
            slots=(
                SlotObservation(
                    slot_id=0,
                    busy=False,
                    tokens=0,
                    context_size=None,
                    observed_at=1.0,
                ),
            ),
            build_info="build",
            model_path=str(model.resolve()),
            runtime_values=(),
        ),
        lambda model: ReadinessObservation(
            slots=(
                SlotObservation(
                    slot_id=0,
                    busy=False,
                    tokens=0,
                    context_size=4096,
                    observed_at=1.0,
                ),
            ),
            build_info="",
            model_path=str(model.resolve()),
            runtime_values=(),
        ),
        lambda model: ReadinessObservation(
            slots=(
                SlotObservation(
                    slot_id=0,
                    busy=False,
                    tokens=0,
                    context_size=4096,
                    observed_at=1.0,
                ),
            ),
            build_info="build",
            model_path=str(model.with_name("other.gguf")),
            runtime_values=(),
        ),
    ],
)
def test_missing_readiness_evidence_keeps_compatibility_unavailable(
    observation, tmp_path: Path
) -> None:
    """Finalization must fail closed when build, model, or context is unverified."""
    executable, model = _launch_files(tmp_path)
    prepared = prepare_launch(
        _explicit_command(executable, model), {}, _claim(), "launch-incomplete"
    )

    finalized = finalize_launch(prepared, observation(model))

    assert finalized.compatibility is None
    assert finalized.disabled_reason is not None


def test_auto_state_requires_a_matching_runtime_observation(tmp_path: Path) -> None:
    """An effective auto value may not be guessed from its launch spelling."""
    executable, model = _launch_files(tmp_path)
    command = list(_explicit_command(executable, model))
    flash_index = command.index("off", command.index("--flash-attn"))
    command[flash_index] = "auto"
    prepared = prepare_launch(tuple(command), {}, _claim(), "launch-auto")

    missing = finalize_launch(prepared, _ready(model))
    observed = finalize_launch(prepared, _ready(model, ("flash-attn", "on")))

    assert missing.compatibility is None
    assert "flash-attn" in missing.disabled_reason
    assert observed.disabled_reason is None
    assert dict(observed.compatibility.state_settings)["flash-attn"] == "on"


@pytest.mark.parametrize(
    ("option", "original", "runtime_key"),
    [
        ("--flash-attn", "off", "flash-attn"),
        ("--n-gpu-layers", "0", "gpu-layers"),
        ("--device", "none", "device"),
    ],
)
def test_unresolved_auto_runtime_values_do_not_create_compatibility(
    option: str,
    original: str,
    runtime_key: str,
    tmp_path: Path,
) -> None:
    """An observed launch-domain auto value is not effective runtime evidence."""
    executable, model = _launch_files(tmp_path)
    command = list(_explicit_command(executable, model))
    value_index = command.index(original, command.index(option))
    command[value_index] = "auto"
    prepared = prepare_launch(tuple(command), {}, _claim(), "launch-unresolved-auto")

    assert prepared.disabled_reason is None
    finalized = finalize_launch(prepared, _ready(model, (runtime_key, "auto")))

    assert finalized.compatibility is None
    assert runtime_key in finalized.disabled_reason


@pytest.mark.parametrize("source", ["cli", "environment"])
def test_explicit_auto_parallelism_resolves_to_observed_slot_count(
    source: str, tmp_path: Path
) -> None:
    """Pinned -1=auto forms must resolve to the verified positive slot count."""
    executable, model = _launch_files(tmp_path)
    command = list(_explicit_command(executable, model))
    env: dict[str, str] = {}
    if source == "cli":
        command.extend(("--parallel", "-1"))
    else:
        parallel_index = command.index("--parallel")
        del command[parallel_index : parallel_index + 2]
        env["LLAMA_ARG_N_PARALLEL"] = "-1"
    observation = ReadinessObservation(
        slots=tuple(
            SlotObservation(
                slot_id=slot_id,
                busy=False,
                tokens=7,
                context_size=2048,
                observed_at=12.5,
            )
            for slot_id in range(2)
        ),
        build_info="427291b5b34c",
        model_path=str(model.resolve()),
        runtime_values=(),
    )

    finalized = finalize_launch(
        prepare_launch(tuple(command), env, _claim(), f"launch-auto-parallel-{source}"),
        observation,
    )

    assert finalized.disabled_reason is None
    assert dict(finalized.compatibility.state_settings)["parallel"] == "2"


def test_explicit_flash_attention_value_needs_no_auto_observation(
    tmp_path: Path,
) -> None:
    """An explicit on/off value is already effective-state evidence at launch."""
    executable, model = _launch_files(tmp_path)
    command = list(_explicit_command(executable, model))
    flash_index = command.index("off", command.index("--flash-attn"))
    command[flash_index] = "on"

    finalized = finalize_launch(
        prepare_launch(tuple(command), {}, _claim(), "launch-flash-on"),
        _ready(model),
    )

    assert finalized.disabled_reason is None
    assert dict(finalized.compatibility.state_settings)["flash-attn"] == "on"


def test_upstream_truthy_falsey_domains_are_canonicalized(tmp_path: Path) -> None:
    """Pinned bool-like value options accept the same documented spellings."""
    executable, model = _launch_files(tmp_path)
    command = list(_explicit_command(executable, model))
    flash_index = command.index("off", command.index("--flash-attn"))
    fit_index = command.index("off", command.index("--fit"))
    command[flash_index] = "enabled"
    command[fit_index] = "false"

    finalized = finalize_launch(
        prepare_launch(tuple(command), {}, _claim(), "launch-bool-domains"),
        _ready(model),
    )

    assert finalized.disabled_reason is None
    settings = dict(finalized.compatibility.state_settings)
    assert settings["flash-attn"] == "on"
    assert settings["fit"] == "off"


def test_unreviewed_fit_cannot_publish_a_compatibility_fingerprint(tmp_path):
    executable, model = _launch_files(tmp_path)
    command = list(_explicit_command(executable, model))
    command[command.index("--fit") + 1] = "on"

    prepared = prepare_launch(tuple(command), {}, _claim(), "launch-fit")

    finalized = finalize_launch(prepared, _ready(model))
    assert finalized.compatibility is None
    assert "Fit and placement" in finalized.disabled_reason


def test_invalid_observed_runtime_value_fails_closed(tmp_path: Path) -> None:
    """A whitelisted key with an invalid domain is not compatibility evidence."""
    executable, model = _launch_files(tmp_path)
    command = list(_explicit_command(executable, model))
    flash_index = command.index("off", command.index("--flash-attn"))
    command[flash_index] = "auto"
    prepared = prepare_launch(tuple(command), {}, _claim(), "launch-bad-runtime")

    finalized = finalize_launch(prepared, _ready(model, ("flash-attn", "banana")))

    assert finalized.compatibility is None
    assert "flash-attn" in finalized.disabled_reason


def test_compatibility_requires_every_evidence_field_to_match(tmp_path: Path) -> None:
    """A build or state mismatch must never be classified as restorable."""
    current = _finalized(tmp_path)
    assert current.compatibility is not None
    same = current.compatibility.model_copy()
    different = current.compatibility.model_copy(update={"build_info": "other-build"})

    assert compatibility_matches(same, current.compatibility) is True
    assert compatibility_matches(different, current.compatibility) is False


def test_boundary_models_are_frozen_strict_and_path_free(tmp_path: Path) -> None:
    """Disk/HTTP DTOs must reject coercion, extras, and credential fields."""
    evidence = CompatibilityEvidence(
        model_sha256="a" * 64,
        projector_sha256=None,
        runtime_sha256="b" * 64,
        build_info="build",
        state_settings=(("ctx-size", "4096"),),
    )
    record_values = {
        "snapshot_id": "20260904T010203Z-000001",
        "filename": "20260904T010203Z-000001.bin",
        "created_utc": "2026-09-04T01:02:03Z",
        "publication_sequence": 1,
        "source_slot": 0,
        "tokens": 4,
        "bytes": 8,
        "sha256": "c" * 64,
        "model_label": "Local model",
        "compatibility": evidence,
    }

    with pytest.raises(ValidationError):
        SlotReceipt(slot_id=True, filename="x.bin", tokens=1, bytes=1)
    with pytest.raises(ValidationError):
        SnapshotRecord(**record_values, bearer_token="secret")
    with pytest.raises(ValidationError):
        CompatibilityEvidence(
            model_sha256="A" * 64,
            projector_sha256=None,
            runtime_sha256="b" * 64,
            build_info="build",
            state_settings=(("ctx-size", "4096"),),
        )
    with pytest.raises(ValidationError):
        CompatibilityEvidence(
            model_sha256="a" * 64,
            projector_sha256=None,
            runtime_sha256="b" * 64,
            build_info="build",
            state_settings=(("parallel", "1"), ("ctx-size", "4096")),
        )

    record = SnapshotRecord(**record_values)
    with pytest.raises(ValidationError):
        record.tokens = 99
    assert "secret" not in record.model_dump_json()


def test_operation_projection_models_preserve_bounded_typed_state(
    tmp_path: Path,
) -> None:
    """The later store/service tasks receive the exact immutable shared projections."""
    evidence = CompatibilityEvidence(
        model_sha256="a" * 64,
        projector_sha256=None,
        runtime_sha256="b" * 64,
        build_info="build",
        state_settings=(("ctx-size", "4096"),),
    )
    record = SnapshotRecord(
        snapshot_id="20260904T010203Z-000001",
        filename="20260904T010203Z-000001.bin",
        created_utc="2026-09-04T01:02:03Z",
        publication_sequence=1,
        source_slot=0,
        tokens=4,
        bytes=8,
        sha256="c" * 64,
        model_label="Local model",
        compatibility=evidence,
    )
    working = WorkingFile(
        launch_id="launch-1",
        operation_id="operation-1",
        path=tmp_path / "private.bin",
        source_record=record,
    )
    result = SaveResult(record=record, removed_ids=("old",), cleanup_failed_ids=())
    catalog = CatalogPage(
        records=(record,),
        next_offset=None,
        stored_bytes=8,
        residual_bytes=0,
        scan_complete=True,
    )
    view = ManagerView(
        launch_id="launch-1",
        status="idle",
        operation_id=None,
        started_at=None,
        slots=(),
        catalog=catalog,
        disabled_reason=None,
        message=None,
    )
    error = SnapshotError("restore_integrity_failed", submission_possible=False)

    assert working.source_record is record
    assert result.removed_ids == ("old",)
    assert view.catalog.records == (record,)
    assert str(error) == "restore_integrity_failed"
    assert error.code == "restore_integrity_failed"
    assert error.submission_possible is False
    assert str(working.path) not in repr(working)


def test_a_file_changed_after_it_was_created_still_has_an_identity(tmp_path: Path) -> None:
    """A model or key file written to after its creation is accepted.

    On Windows a path's ``st_ctime_ns`` is the creation time and a handle's is
    the last change (CPython 3.12.10), so comparing the two refused every file
    changed after it was created: every downloaded model. TASK-40608 found it
    through ``test_fixture_uses_complete_effective_evidence``, whose model
    file is created and written on either side of a clock tick.
    """
    import os
    import time

    from tldw_chatbook.LLM_Management import snapshot_admission

    model = _write(tmp_path / "model.gguf", b"model")
    key = _write(tmp_path / "key.txt", b"secret")
    # Longer than any Windows clock tick (1 ms to 15.6 ms), so the change
    # below is stamped later than the creation.
    time.sleep(0.05)
    for path in (model, key):
        with path.open("ab") as handle:
            handle.write(b" bytes" if path is model else b"-key")
    if os.name == "nt":
        with model.open("rb") as handle:
            assert os.fstat(handle.fileno()).st_ctime_ns != model.stat().st_ctime_ns

    identity = snapshot_admission._hash_regular_file(model)

    assert identity.sha256 == hashlib.sha256(b"model bytes").hexdigest()
    current = model.stat()
    assert (identity.size_bytes, identity.mtime_ns, identity.ctime_ns) == (
        current.st_size,
        current.st_mtime_ns,
        current.st_ctime_ns,
    )
    assert snapshot_admission._read_key_file(str(key)) == "secret-key"


# --- a file that changes under the read is refused (review of PR #3575) ---
# TASK-40608 stopped comparing a path's ``st_ctime_ns`` with a handle's on
# Windows, where the two mean different things. Nothing tested that the
# comparisons that remained still refuse a replaced or rewritten file.


def _same_size_rewrite_keeping_the_modified_time(path: Path, payload: bytes) -> None:
    """Rewrite ``path`` in place, as another process hiding its change would."""
    import os

    before = path.stat()
    assert len(payload) == before.st_size
    with path.open("r+b") as handle:
        handle.write(payload)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    assert (after.st_ino, after.st_size, after.st_mtime_ns) == (
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    )


def test_a_model_file_rewritten_while_it_is_hashed_is_refused(tmp_path, monkeypatch) -> None:
    """A same-size rewrite that puts the modified time back is still a change.

    On Windows no field of a path stat moves for it (the path's change time
    there is the creation time). The handle's change time does.
    """
    import time

    from tldw_chatbook.LLM_Management import snapshot_admission

    model = _write(tmp_path / "model.gguf", b"model bytes")
    # Longer than any clock tick (15.6 ms on Windows by default, 10 ms on a
    # Linux kernel built at 100 Hz), so the rewrite below is stamped later
    # than the creation.
    time.sleep(0.05)
    real_sha256 = hashlib.sha256

    class RewritingDigest:
        def __init__(self) -> None:
            self.digest = real_sha256()
            self.rewritten = False

        def update(self, chunk: bytes) -> None:
            self.digest.update(chunk)
            if not self.rewritten:
                self.rewritten = True
                _same_size_rewrite_keeping_the_modified_time(model, b"MODEL BYTES")

        def hexdigest(self) -> str:
            return self.digest.hexdigest()

    with monkeypatch.context() as during:
        during.setattr(snapshot_admission.hashlib, "sha256", RewritingDigest)
        with pytest.raises(ValueError, match="file changed"):
            snapshot_admission._hash_regular_file(model)
    assert snapshot_admission._hash_regular_file(model).sha256 == (
        real_sha256(b"MODEL BYTES").hexdigest()
    )


def test_a_model_file_replaced_before_it_is_opened_is_refused(tmp_path) -> None:
    """The file that was stat'ed by name must be the file that was read."""
    from tldw_chatbook.LLM_Management import snapshot_admission

    model = _write(tmp_path / "model.gguf", b"model bytes")
    replacement = _write(tmp_path / "other.gguf", b"other bytes")
    swapped: list[int] = []

    class Swapped(type(model)):
        def stat(self, **options):
            info = super().stat(**options)
            if not swapped:
                swapped.append(1)
                replacement.replace(Path(self))
            return info

    with pytest.raises(ValueError, match="file changed"):
        snapshot_admission._hash_regular_file(Swapped(model))
    assert swapped, "the control: the file was replaced after its first stat"


def test_a_key_file_replaced_before_it_is_opened_is_refused(tmp_path, monkeypatch) -> None:
    from tldw_chatbook.LLM_Management import snapshot_admission

    key = _write(tmp_path / "key.txt", b"secret-key")
    replacement = _write(tmp_path / "other.txt", b"planted-ky")
    real_open = snapshot_admission.os.open
    swapped: list[int] = []

    def swapping_open(path, *arguments, **options):
        if not swapped and Path(path) == key:
            swapped.append(1)
            replacement.replace(key)
        return real_open(path, *arguments, **options)

    with monkeypatch.context() as during:
        during.setattr(snapshot_admission.os, "open", swapping_open)
        with pytest.raises(ValueError, match="key file"):
            snapshot_admission._read_key_file(str(key))
    assert swapped, "the control: the file was replaced after its stat by name"


def test_a_key_file_rewritten_while_it_is_read_is_refused(tmp_path, monkeypatch) -> None:
    import time

    from tldw_chatbook.LLM_Management import snapshot_admission

    key = _write(tmp_path / "key.txt", b"secret-key")
    time.sleep(0.05)  # longer than any clock tick: see the model-file case above
    real_fdopen = snapshot_admission.os.fdopen
    rewritten: list[int] = []

    def rewriting_fdopen(descriptor, *arguments, **options):
        if not rewritten:
            rewritten.append(1)
            _same_size_rewrite_keeping_the_modified_time(key, b"planted-ky")
        return real_fdopen(descriptor, *arguments, **options)

    with monkeypatch.context() as during:
        during.setattr(snapshot_admission.os, "fdopen", rewriting_fdopen)
        with pytest.raises(ValueError, match="key file"):
            snapshot_admission._read_key_file(str(key))
    assert rewritten
    assert snapshot_admission._read_key_file(str(key)) == "planted-ky"
