"""Typed one-launch fit options and path-free requested llama.cpp settings."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from tldw_chatbook.Model_Artifacts.gguf_admission import (
    GGUFMetadata,
    GGUFSourceIdentity,
)

from .llamacpp_profiles import _CACHE_TYPES, _MANAGED_FLAGS, TUNING_OPTION_NAMES
from .llamacpp_runtimes import RuntimeRef

REVIEWED_FIT_BUILD = "b13144 (279ba5e94)"
# The catalog fingerprint covers sibling libraries as well as the launcher stub.
_REVIEWED_BUNDLE_FINGERPRINT = (
    "f77e1f80e91d8d6935f21a3473a582040312ea6ab67f68bc508b67948d4dddd0"
)
FIT_MODE_FLAGS = ("--fit", "-fit")
FIT_TARGET_FLAGS = ("--fit-target", "-fitt")
FIT_CONTEXT_FLAGS = ("--fit-ctx", "-fitc")
FIT_OPTION_NAMES = frozenset((*FIT_MODE_FLAGS, *FIT_TARGET_FLAGS, *FIT_CONTEXT_FLAGS))
_FIT_ENV = frozenset({"LLAMA_ARG_FIT", "LLAMA_ARG_FIT_TARGET", "LLAMA_ARG_FIT_CTX"})
_FIT_PLACEMENT_ENV = frozenset(
    {
        "LLAMA_ARG_SPLIT_MODE",
        "LLAMA_ARG_TENSOR_SPLIT",
        "LLAMA_ARG_MAIN_GPU",
        "LLAMA_ARG_MMPROJ",
        "LLAMA_ARG_MMPROJ_URL",
        "LLAMA_ARG_MMPROJ_AUTO",
        "LLAMA_ARG_MODEL",
        "LLAMA_ARG_MODEL_URL",
        "LLAMA_ARG_HF_REPO",
        "LLAMA_ARG_HF_FILE",
        "LLAMA_ARG_MODELS_DIR",
        "LLAMA_ARG_MODELS_PRESET",
    }
)
# The reviewed one-device lane permits expert choices with known arity and
# effects. Unknown switches could replace the model or redirect its placement.
_NON_TUNING_VALUE_OPTIONS = frozenset(
    {
        "-lv",
        "--verbosity",
        "--log-verbosity",
        "--api-key",
        "--api-key-file",
        "--api-prefix",
        "--ssl-cert-file",
        "--ssl-key-file",
        "-cram",
        "--cache-ram",
    }
)
_FIT_SWITCHES = frozenset(
    {
        "--offline",
        "--metrics",
        "--warmup",
        "--no-warmup",
        "--webui",
        "--no-webui",
        "--context-shift",
        "--no-context-shift",
        "--kv-unified",
        "--no-kv-unified",
        "-kvu",
        "-no-kvu",
    }
)
_OPTION_VALUE = re.compile(r"-?[0-9]{1,10}\Z")
_DEVICE = re.compile(
    r"(?:CUDA|HIP|ROCm|Vulkan|SYCL|OpenCL|Metal|MTL|MUSA|CANN|OpenVINO)[0-9]{0,4}"
    r"|BLAS|none"
)
_METAL_DEVICE = re.compile(r"(?:MTL|Metal)[0-9]{0,4}\Z")
_MAX_CONTEXT = 2**31 - 1
_MAX_HEADROOM_MIB = 1_048_576

FitMode = Literal["manual", "fit"]


class FitLaunchError(ValueError):
    """A path-free refusal for the current fit launch draft."""


@dataclass(frozen=True, slots=True)
class FitCapability:
    """Positive fit option forms observed for one exact runtime generation."""

    ref: RuntimeRef
    build: str
    flag: str
    target_flag: str | None = None
    context_flag: str | None = None
    metal_devices: tuple[str, ...] = field(default=(), repr=False)

    @property
    def reviewed_bundle(self) -> bool:
        return (
            self.build == REVIEWED_FIT_BUILD
            and self.ref.fingerprint == _REVIEWED_BUNDLE_FINGERPRINT
        )

    @property
    def default_on(self) -> bool | None:
        return True if self.reviewed_bundle else None

    def supports_fit(self, device: str | None) -> bool:
        """Return whether the exact checked bundle can fit on one selected device."""
        return bool(
            self.reviewed_bundle
            and device is not None
            and device in self.metal_devices
            and _METAL_DEVICE.fullmatch(device)
        )


@dataclass(frozen=True, slots=True)
class FitLaunchDraft:
    """An explicit policy for one Start, attached to the selected generation."""

    ref: RuntimeRef
    mode: FitMode
    minimum_context: int | None = None
    headroom_mib: int | None = None
    model_identity: GGUFSourceIdentity | None = field(default=None, repr=False)
    selection_revision: int = 0


@dataclass(frozen=True, slots=True)
class RequestedLaunchSettings:
    """Safe requested values from the admitted command and effective environment."""

    context_total: int | None = None
    slots: int | None = None
    batch_size: int | None = None
    ubatch_size: int | None = None
    threads: int | None = None
    threads_batch: int | None = None
    gpu_layers: int | str | None = None
    cache_type_k: str | None = None
    cache_type_v: str | None = None
    flash_attention: str | None = None
    device: str | None = None
    fit: Literal["on", "off"] | None = None


_REQUESTED_OPTIONS = {
    "context_total": (_MANAGED_FLAGS["context_size"], "LLAMA_ARG_CTX_SIZE"),
    "slots": (_MANAGED_FLAGS["parallel"], "LLAMA_ARG_N_PARALLEL"),
    "batch_size": (_MANAGED_FLAGS["batch_size"], "LLAMA_ARG_BATCH"),
    "ubatch_size": (_MANAGED_FLAGS["ubatch_size"], "LLAMA_ARG_UBATCH"),
    "threads": (_MANAGED_FLAGS["threads"], "LLAMA_ARG_THREADS"),
    "threads_batch": (("-tb", "--threads-batch"), None),
    "gpu_layers": (_MANAGED_FLAGS["gpu_layers"], "LLAMA_ARG_N_GPU_LAYERS"),
    "cache_type_k": (_MANAGED_FLAGS["cache_type_k"], "LLAMA_ARG_CACHE_TYPE_K"),
    "cache_type_v": (_MANAGED_FLAGS["cache_type_v"], "LLAMA_ARG_CACHE_TYPE_V"),
    "flash_attention": (
        _MANAGED_FLAGS["flash_attention"],
        "LLAMA_ARG_FLASH_ATTN",
    ),
    "device": (("-dev", "--device"), "LLAMA_ARG_DEVICE"),
    "fit": (FIT_MODE_FLAGS, "LLAMA_ARG_FIT"),
}
_REQUESTED_FLAGS = {
    flag: field_name
    for field_name, (flags, _) in _REQUESTED_OPTIONS.items()
    for flag in flags
}
_OTHER_VALUE_OPTIONS = _NON_TUNING_VALUE_OPTIONS | {
    *FIT_TARGET_FLAGS,
    *FIT_CONTEXT_FLAGS,
    "-a",
    "--alias",
    "-m",
    "--model",
    "--host",
    "--port",
}
_FIT_VALUE_OPTIONS = (
    TUNING_OPTION_NAMES
    | _NON_TUNING_VALUE_OPTIONS
    | {
        "-tb",
        "--threads-batch",
    }
)


def is_reviewed_fit_model(metadata: GGUFMetadata) -> bool:
    """Recognize the reviewed text architecture for a one-device fit."""
    return (
        metadata.architecture == "llama"
        and metadata.audio_encoder is not True
        and metadata.vision_encoder is not True
    )


def reviewed_metal_devices(devices: tuple[str, ...] | None) -> tuple[str, ...]:
    """Project only native Metal selectors already returned by the exact probe."""
    return tuple(device for device in devices or () if _METAL_DEVICE.fullmatch(device))


def _number(value: str, *, minimum: int = 1) -> int | None:
    if _OPTION_VALUE.fullmatch(value):
        number = int(value)
        if minimum <= number <= _MAX_CONTEXT:
            return number
    return None


def _requested_device(value: str) -> str | None:
    if len(value) > 128:
        return None
    devices = value.split(",")
    return value if all(_DEVICE.fullmatch(device) for device in devices) else None


def requested_launch_settings(
    arguments: tuple[str, ...],
    environment: Mapping[str, str],
    *,
    runtime_default_on: bool | None = None,
) -> RequestedLaunchSettings:
    """Project requested values, suppressing ambiguous or unrecognized input."""
    explicit: dict[str, str] = {}
    repeated: set[str] = set()
    remaining = iter(arguments)
    for argument in remaining:
        name, inline, value = argument.partition("=")
        name = name.replace("_", "-")
        field_name = _REQUESTED_FLAGS.get(name)
        if field_name is not None or name in _OTHER_VALUE_OPTIONS:
            if not inline:
                value = next(remaining, "")
        if field_name is not None:
            if field_name in explicit:
                repeated.add(field_name)
            explicit[field_name] = value

    settings = {}
    for field_name, (_, env_name) in _REQUESTED_OPTIONS.items():
        inherited = environment.get(env_name) if env_name is not None else None
        value = explicit.get(field_name, inherited)
        if field_name in repeated:
            continue
        if value is None:
            if field_name == "fit" and runtime_default_on is not None:
                settings[field_name] = "on" if runtime_default_on else "off"
            continue
        if field_name == "device":
            normalized = _requested_device(value)
        elif field_name == "fit":
            normalized = value if value in {"on", "off"} else None
        elif field_name == "flash_attention":
            normalized = value if value in {"on", "off", "auto"} else None
        elif field_name in {"cache_type_k", "cache_type_v"}:
            normalized = value if value in _CACHE_TYPES else None
        elif field_name == "gpu_layers":
            normalized = (
                value if value in {"auto", "all"} else _number(value, minimum=-1)
            )
        else:
            normalized = _number(value)
        settings[field_name] = normalized
    return RequestedLaunchSettings(**settings)


def _expert_fit_compatible(arguments: tuple[str, ...]) -> bool:
    remaining = iter(arguments)
    for argument in remaining:
        name, equals, value = argument.partition("=")
        if name in _FIT_SWITCHES and not equals:
            continue
        if name not in _FIT_VALUE_OPTIONS:
            return False
        if equals:
            return False
        value = next(remaining, "")
        if not value or (value.startswith("-") and not _OPTION_VALUE.fullmatch(value)):
            return False
    return True


def fit_launch_args(
    draft: FitLaunchDraft,
    capability: FitCapability | None,
    arguments: tuple[str, ...],
    environment: Mapping[str, str],
    *,
    device: str | None,
    projector_selected: bool,
    expert: tuple[str, ...],
) -> tuple[str, ...]:
    """Validate the explicit one-shot policy and return only generated options."""
    if (
        type(draft) is not FitLaunchDraft
        or capability is None
        or draft.ref != capability.ref
        or capability.flag not in FIT_MODE_FLAGS
        or draft.mode not in {"manual", "fit"}
    ):
        raise FitLaunchError("Check the selected runtime again before choosing fit.")
    names = {argument.partition("=")[0].replace("_", "-") for argument in expert}
    if FIT_OPTION_NAMES.intersection(names) or _FIT_ENV.intersection(environment):
        raise FitLaunchError(
            "Remove conflicting fit options from Additional Arguments or the launch environment."
        )
    if draft.mode == "manual":
        if draft.minimum_context is not None or draft.headroom_mib is not None:
            raise FitLaunchError("Fit limits apply only to Fit on next Start.")
        return capability.flag, "off"

    if (
        not capability.supports_fit(device)
        or projector_selected
        or type(draft.model_identity) is not GGUFSourceIdentity
    ):
        raise FitLaunchError(
            "Choose a checked Metal device and a reviewed text GGUF with no projector."
        )
    if _FIT_PLACEMENT_ENV.intersection(environment) or not _expert_fit_compatible(
        expert
    ):
        raise FitLaunchError(
            "Fit on next Start needs a single-device text launch. "
            "Remove unsupported expert options or choose Runtime default."
        )
    minimum, headroom = draft.minimum_context, draft.headroom_mib
    requested = requested_launch_settings(arguments, environment)
    if (
        requested.gpu_layers == 0
        or _number(environment.get("LLAMA_ARG_N_GPU_LAYERS", ""), minimum=0) == 0
    ):
        raise FitLaunchError(
            "Choose automatic or positive GPU layers to fit on the selected Metal device."
        )
    result = (capability.flag, "on", "--no-mmproj")
    if minimum is not None:
        if capability.context_flag not in FIT_CONTEXT_FLAGS:
            raise FitLaunchError("This runtime did not verify a minimum fit context.")
        if type(minimum) is not int or not 1 <= minimum <= _MAX_CONTEXT:
            raise FitLaunchError(
                "Use a minimum fit context between 1 and 2,147,483,647."
            )
        limits = [requested.context_total]
        if "LLAMA_ARG_CTX_SIZE" in environment:
            limits.append(_number(environment["LLAMA_ARG_CTX_SIZE"]))
        if any(size is not None and minimum > size for size in limits):
            raise FitLaunchError("Minimum fit context exceeds the requested context.")
        result += capability.context_flag, str(minimum)
    if headroom is not None:
        if capability.target_flag not in FIT_TARGET_FLAGS:
            raise FitLaunchError("This runtime did not verify a fit headroom option.")
        if type(headroom) is not int or not 1 <= headroom <= _MAX_HEADROOM_MIB:
            raise FitLaunchError("Use a fit headroom between 1 and 1,048,576 MiB.")
        result += capability.target_flag, str(headroom)
    return result
