"""Pure launch validation and privacy-safe llama.cpp launch summaries."""

from __future__ import annotations

import shlex
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import TYPE_CHECKING

from tldw_chatbook.LLM_Management.llamacpp_connection import local_launch_url
from tldw_chatbook.LLM_Management.llamacpp_fit import (
    FitCapability,
    FitLaunchDraft,
    FitLaunchError,
    RequestedLaunchSettings,
    fit_launch_args,
    requested_launch_settings,
)
from tldw_chatbook.LLM_Management.llamacpp_profiles import (
    _MANAGED_FLAGS,
    LlamaCppTuning,
    LlamaCppTuningCapabilityError,
    build_tuning_arguments,
)
from tldw_chatbook.LLM_Management.llamacpp_runtime_probe import (
    DEVICE_OPTIONS,
    ProbeEvidence,
)
from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRef, RuntimeView

if TYPE_CHECKING:
    from tldw_chatbook.Event_Handlers.LLM_Management_Events.llamacpp_projector_sources import (
        ProjectorSelection,
    )

INVALID_TUNING_MESSAGE = (
    "Invalid tuning or conflicting expert arguments. Use one value per "
    "tuning option; model, alias, host and port belong to the launch controls."
)
_INVALID_ENDPOINT_MESSAGE = (
    "Use localhost or a numeric IP address and a port between 1 and 65535."
)
_INVALID_QUOTING_MESSAGE = (
    "Expert arguments have incomplete quoting. Close each quote and try again."
)
_SNAPSHOT_CONFLICT_MESSAGE = (
    "Snapshot launch options belong to Chatbook. Remove slot options from expert "
    "arguments and the launch environment, or disable prompt-cache snapshots."
)
_EXPERT_LIMIT_MESSAGE = "Expert arguments are too long. Shorten them and try again."
_MAX_EXPERT_TEXT_LENGTH = 16384
_MAX_TYPED_ARGS_LENGTH = 1024
_SNAPSHOT_LINE_PREFIX = "Snapshot launch options: "
_PROJECTOR_CONFLICT_MESSAGE = (
    "Projector selection conflicts with a source option in Additional Arguments "
    "or the launch environment. Remove the option or clear the projector."
)
PROJECTOR_FILE_FLAGS = ("--mmproj", "-mm")
_PROJECTOR_SOURCE_ARGUMENTS = frozenset(
    {
        *PROJECTOR_FILE_FLAGS,
        "-mmu",
        "--mmproj-url",
        "--mmproj-auto",
        "--no-mmproj",
        "--no-mmproj-auto",
    }
)
_PROJECTOR_SOURCE_ENV = frozenset(
    {
        "LLAMA_ARG_MMPROJ",
        "LLAMA_ARG_MMPROJ_URL",
        "LLAMA_ARG_MMPROJ_AUTO",
        "LLAMA_ARG_MODEL",
        "LLAMA_ARG_MODEL_URL",
        "LLAMA_ARG_DOCKER_REPO",
        "LLAMA_ARG_HF_REPO",
        "LLAMA_ARG_HF_FILE",
        "LLAMA_ARG_MODELS_DIR",
        "LLAMA_ARG_MODELS_PRESET",
    }
)


# The fixed device check has a minimal environment. Refuse overrides that can
# change device numbering or load a different backend in the server process.
_DEVICE_ENV_OPTIONS = frozenset(
    {
        "LLAMA_ARG_DEVICE",
        "LLAMA_ARG_MAIN_GPU",
        "LLAMA_ARG_RPC",
        "LLAMA_ARG_OVERRIDE_TENSOR",
        "GGML_BACKEND_PATH",
        "GGML_OPENCL_PLATFORM",
        "GGML_OPENCL_DEVICE",
        "ONEAPI_DEVICE_SELECTOR",
        "SYCL_DEVICE_FILTER",
        "ZE_AFFINITY_MASK",
        "OCL_ICD_VENDORS",
        "VK_DRIVER_FILES",
        "VK_ICD_FILENAMES",
        "VK_ADD_DRIVER_FILES",
        "VK_LOADER_DRIVERS_SELECT",
        "VK_LOADER_DRIVERS_DISABLE",
    }
)
_DEVICE_ENV_PREFIXES = ("LD_", "DYLD_")
_DEVICE_ARG_CONFLICTS = frozenset(
    {
        *DEVICE_OPTIONS,
        "--list-devices",
        "--rpc",
        "-mg",
        "--main-gpu",
        "-ot",
        "--override-tensor",
    }
)


class LlamaCppLaunchValidationError(ValueError):
    """A bounded recovery message with no original input or runtime payload."""


@dataclass(frozen=True, slots=True)
class RuntimeLaunchDraft:
    """Current registered generation and its session-local device choice."""

    runtime: RuntimeView
    observation: ProbeEvidence | None = None
    device: str | None = field(default=None, repr=False)

    @property
    def fit_capability(self) -> FitCapability | None:
        observation = self.observation
        if (
            self.runtime.status == "executable"
            and observation is not None
            and not observation.cancelled
            and observation.ref == self.runtime.ref
            and observation.build == self.runtime.build
            and observation.fit is not None
            and observation.fit.ref == self.runtime.ref
            and observation.fit.build == self.runtime.build
        ):
            return observation.fit
        return None


@dataclass(frozen=True, slots=True)
class LlamaCppLaunchOptions:
    """Validated process arguments paired with an independently safe projection."""

    host: str
    port: str
    additional_args: tuple[str, ...] = field(repr=False)
    preview: str
    runtime_ref: RuntimeRef | None = None
    device: str | None = field(default=None, repr=False)
    projector: ProjectorSelection | None = field(default=None, repr=False)
    projector_flag: str | None = None
    requested_settings: RequestedLaunchSettings = field(
        default_factory=RequestedLaunchSettings
    )


def configured_context_size(
    argv: tuple[str, ...], environment: Mapping[str, str]
) -> int | None:
    """Project an explicit context request from the admitted launch inputs."""
    from tldw_chatbook.Utils.token_counter import positive_window

    values = []
    for index, token in enumerate(argv):
        flag, inline, value = token.partition("=")
        if flag in _MANAGED_FLAGS["context_size"]:
            following = argv[index + 1] if index + 1 < len(argv) else ""
            values.append(value if inline else following)
    if len(values) > 1:
        return None
    value = values[0] if values else environment.get("LLAMA_ARG_CTX_SIZE", "")
    if not (value.isascii() and value.isdecimal() and len(value) <= 10):
        return None
    return positive_window(int(value))


_GGUF_PRIMARY_SOURCE_ARGUMENTS = frozenset(
    {
        "-m",
        "--model",
        "-mu",
        "--model-url",
        "-dr",
        "--docker-repo",
        "-hf",
        "-hfr",
        "--hf-repo",
        "-hff",
        "--hf-file",
        "--models-dir",
        "--models-preset",
        "--embd-gemma-default",
        "--fim-qwen-1.5b-default",
        "--fim-qwen-3b-default",
        "--fim-qwen-7b-default",
        "--fim-qwen-7b-spec",
        "--fim-qwen-14b-spec",
        "--fim-qwen-30b-default",
        "--gpt-oss-20b-default",
        "--gpt-oss-120b-default",
        "--vision-gemma-4b-default",
        "--vision-gemma-12b-default",
    }
)


_MANAGED_PATH_OPTIONS = frozenset(
    {
        "-mm",
        "--mmproj",
        "--api-key-file",
        "--ssl-key-file",
        "--ssl-cert-file",
        "--chat-template-file",
        "--ui-config-file",
        "--webui-config-file",
        "--grammar-file",
        "--slot-save-path",
        "--path",
        "-md",
        "--model-draft",
        "--spec-draft-model",
        "--lora",
        "--lora-scaled",
        "--control-vector",
        "--control-vector-scaled",
    }
)
_MANAGED_EXTERNAL_RUNTIME_OPTIONS = frozenset(
    {
        "--video-ffmpeg-dir",
        "--mcp-servers-config",
        "--mcp-servers-json",
        "--tools",
        "--tools-runtime",
        "-ag",
        "--agent",
        "--connect",
    }
)

_MANAGED_PATH_ENV = (
    "LLAMA_ARG_API_KEY_FILE",
    "LLAMA_ARG_SSL_KEY_FILE",
    "LLAMA_ARG_SSL_CERT_FILE",
    "LLAMA_ARG_MMPROJ",
)


def validate_managed_launch_arguments(
    arguments: tuple[str, ...], environment: Mapping[str, str]
) -> None:
    """Keep managed launches within the reviewed native bundle and OS runtime."""
    paths = [environment[key] for key in _MANAGED_PATH_ENV if environment.get(key)]
    for index, argument in enumerate(arguments):
        name, equals, value = argument.partition("=")
        normalized = name.replace("_", "-")
        if normalized in _MANAGED_EXTERNAL_RUNTIME_OPTIONS:
            raise LlamaCppLaunchValidationError(
                f"{normalized} requires an external runtime. Choose a manual or custom executable to use it."
            )
        if normalized not in _MANAGED_PATH_OPTIONS:
            continue
        if not equals:
            value = arguments[index + 1] if index + 1 < len(arguments) else ""
        # The upstream parser accepts comma-separated path lists for adapters.
        paths.extend(
            value.split(",")
            if normalized in {"--lora", "--control-vector"}
            else (value,)
        )
    if any(not PurePath(value).is_absolute() for value in paths):
        raise LlamaCppLaunchValidationError(
            "Use absolute paths for files passed to an installed llama.cpp runtime."
        )


def validate_gguf_additional_args(arguments: tuple[str, ...]) -> None:
    """Reject primary source selectors while preserving accepted arguments exactly."""
    if any(
        argument.partition("=")[0] in _GGUF_PRIMARY_SOURCE_ARGUMENTS
        for argument in arguments
    ):
        raise ValueError("additional arguments cannot select a model source")


def validate_projector_launch_arguments(
    arguments: tuple[str, ...], environment: Mapping[str, str]
) -> None:
    """Refuse expert sources that can supersede a typed model or projector."""
    options = {token.partition("=")[0].replace("_", "-") for token in arguments}
    if options & (
        _PROJECTOR_SOURCE_ARGUMENTS | _GGUF_PRIMARY_SOURCE_ARGUMENTS
    ) or _PROJECTOR_SOURCE_ENV.intersection(environment):
        raise LlamaCppLaunchValidationError(_PROJECTOR_CONFLICT_MESSAGE)


def _projector_flag(
    projector: ProjectorSelection | None,
    runtime: RuntimeLaunchDraft | None,
    arguments: tuple[str, ...],
    environment: Mapping[str, str],
) -> str | None:
    if projector is None:
        return None
    from tldw_chatbook.Event_Handlers.LLM_Management_Events.llamacpp_projector_sources import (
        ProjectorMode,
        ProjectorSelection,
    )

    if type(projector) is not ProjectorSelection:
        raise LlamaCppLaunchValidationError("Choose a projector in the Lab.")
    if projector.mode is ProjectorMode.UNSET:
        return None
    validate_projector_launch_arguments(arguments, environment)
    if runtime is not None:
        flags = runtime.runtime.flags or ()
        selected = next((flag for flag in PROJECTOR_FILE_FLAGS if flag in flags), None)
        if selected is not None:
            return selected
        if runtime.runtime.flags_complete:
            raise LlamaCppLaunchValidationError(
                "The selected runtime does not advertise a local projector option. "
                "Choose a different runtime or clear the projector."
            )
    return PROJECTOR_FILE_FLAGS[0]


def _device_flag(
    draft: RuntimeLaunchDraft | None,
    expert_args: tuple[str, ...],
    environment: Mapping[str, str],
) -> str | None:
    if draft is None:
        return None
    options = {arg.partition("=")[0].replace("_", "-") for arg in expert_args}
    if draft.device is None:
        if draft.runtime.flags_complete:
            flags = draft.runtime.flags or ()
            for option in DEVICE_OPTIONS:
                if option in options and option not in flags:
                    raise LlamaCppLaunchValidationError(
                        f"The selected runtime does not advertise {option}. "
                        "Remove that expert option or select another runtime."
                    )
        return None
    observation = draft.observation
    flag = next(
        (name for name in DEVICE_OPTIONS if name in (draft.runtime.flags or ())), None
    )
    if (
        flag is None
        or observation is None
        or observation.cancelled
        or observation.ref != draft.runtime.ref
        or draft.device not in (observation.devices or ())
    ):
        raise LlamaCppLaunchValidationError(
            "The chosen device is no longer available to this runtime. Check the executable again."
        )
    if options & _DEVICE_ARG_CONFLICTS or any(
        name in _DEVICE_ENV_OPTIONS
        or name.endswith("_VISIBLE_DEVICES")
        or name.startswith(_DEVICE_ENV_PREFIXES)
        for name in environment
    ):
        raise LlamaCppLaunchValidationError(
            "The device selection conflicts with an expert argument or launch environment setting. "
            "Choose Runtime default or remove the conflicting setting."
        )
    return flag


def prepare_launch_options(
    host: str,
    port: str,
    expert_text: str,
    tuning: LlamaCppTuning,
    *,
    snapshots_enabled: bool,
    environment: Mapping[str, str],
    runtime: RuntimeLaunchDraft | None = None,
    projector: ProjectorSelection | None = None,
    fit: FitLaunchDraft | None = None,
) -> LlamaCppLaunchOptions:
    """Validate shared Preview/Start values without any external side effects.

    Args:
        host: Explicit numeric bind address or localhost; blank uses loopback.
        port: Explicit port; blank uses 8080.
        expert_text: Session-local, quote-aware expert arguments.
        tuning: Validated structured tuning; omitted values use runtime defaults.
        snapshots_enabled: Whether the snapshot owner reserves slot options.
        environment: Launch environment used to check option ownership.
        runtime: A registered runtime draft. Manual launches use the existing argv.
        projector: An explicit session-local companion choice, if present.
        fit: An optional typed fit policy already captured for the next Start.

    Returns:
        Validated argv values and a redacted, non-executable display summary.

    Raises:
        LlamaCppLaunchValidationError: A fixed recovery message for invalid input.
    """
    try:
        host = host.strip() or "127.0.0.1"
        port = port.strip() or "8080"
        # Scoped IPv6 identifiers can contain arbitrary user text. They are not
        # safe typed display values or supported snapshot bind addresses.
        if len(host) > 45 or "%" in host or len(port) > 16:
            raise ValueError
        local_launch_url(host, port)
        port = str(int(port))
    except (AttributeError, TypeError, ValueError):
        raise LlamaCppLaunchValidationError(_INVALID_ENDPOINT_MESSAGE) from None
    if type(expert_text) is not str or len(expert_text) > _MAX_EXPERT_TEXT_LENGTH:
        raise LlamaCppLaunchValidationError(_EXPERT_LIMIT_MESSAGE)
    try:
        raw_args = tuple(shlex.split(expert_text))
    except ValueError:
        raise LlamaCppLaunchValidationError(_INVALID_QUOTING_MESSAGE) from None
    projector_flag = _projector_flag(projector, runtime, raw_args, environment)
    observed_flags = None
    flags_complete = False
    flash_attention_values = None
    if runtime is not None:
        if runtime.runtime.status not in {"registered", "executable"}:
            recovery = (
                "Install the release again."
                if runtime.runtime.release_tag is not None
                else "Register the current file."
            )
            raise LlamaCppLaunchValidationError(
                f"The selected executable changed or is unavailable. {recovery}"
            )
        observed_flags = runtime.runtime.flags or ()
        flags_complete = runtime.runtime.flags_complete
        flash_attention_values = runtime.runtime.flash_attention_values
    try:
        validate_gguf_additional_args(raw_args)
        additional_args = build_tuning_arguments(
            tuning,
            raw_args,
            observed_flags=observed_flags,
            flags_complete=flags_complete,
            flash_attention_values=flash_attention_values,
        )
        typed_args = additional_args[: len(additional_args) - len(raw_args)]
        if sum(map(len, typed_args)) > _MAX_TYPED_ARGS_LENGTH:
            raise ValueError
    except LlamaCppTuningCapabilityError as error:
        raise LlamaCppLaunchValidationError(str(error)) from None
    except (TypeError, ValueError):
        raise LlamaCppLaunchValidationError(INVALID_TUNING_MESSAGE) from None
    if runtime is not None and runtime.runtime.release_tag is not None:
        validate_managed_launch_arguments(raw_args, environment)
    device_flag = _device_flag(runtime, raw_args, environment)
    device = runtime.device if runtime is not None else None
    capability = runtime.fit_capability if runtime is not None else None
    fit_args = ()
    if fit is not None:
        try:
            fit_args = fit_launch_args(
                fit,
                capability,
                additional_args,
                environment,
                device=device if device_flag else None,
                projector_selected=projector_flag is not None,
                expert=raw_args,
            )
        except FitLaunchError as error:
            raise LlamaCppLaunchValidationError(str(error)) from None
    device_args = ()
    if device_flag and device is not None:
        device_args = (device_flag, device)
    additional_args = (*typed_args, *device_args, *fit_args, *raw_args)
    requested = requested_launch_settings(
        additional_args,
        environment,
        runtime_default_on=capability.default_on if capability is not None else None,
    )
    if snapshots_enabled:
        from tldw_chatbook.LLM_Management.snapshot_admission import (
            has_owned_slot_options,
        )

        if has_owned_slot_options(("<executable>", *additional_args), environment):
            raise LlamaCppLaunchValidationError(_SNAPSHOT_CONFLICT_MESSAGE)
    command = (
        f"<executable> --model <model> --alias chatbook-llamacpp "
        f"--host {host} --port {port}"
    )
    if typed_args:
        command += " " + " ".join(typed_args)
    if device_flag:
        command += f" {device_flag} <selected device>"
    if fit_args:
        command += " " + " ".join(fit_args)
    projector_summary = ()
    if projector_flag is not None and projector is not None:
        command += f" {projector_flag} <projector>"
        authority = (
            "Managed GGUF" if projector.managed_ref is not None else "External GGUF"
        )
        projector_summary = (f"Projector: {authority}.",)
    snapshot_options = (
        "conditional on Start admission: --slots --slot-save-path <private directory>."
        if snapshots_enabled
        else "disabled."
    )
    preview = "\n".join(
        (
            "Launch settings (redacted; not a shell command)",
            command,
            *projector_summary,
            "Omitted tuning flags use runtime defaults.",
            "Expert options: <hidden>." if raw_args else "Expert options: none.",
            _SNAPSHOT_LINE_PREFIX + snapshot_options,
            "Executable and source files are checked at Start.",
        )
    )
    return LlamaCppLaunchOptions(
        host,
        port,
        additional_args,
        preview,
        runtime.runtime.ref if runtime is not None else None,
        device,
        projector if projector_flag is not None else None,
        projector_flag,
        requested,
    )


def finalize_launch_preview(preview: str, *, snapshots_active: bool) -> str:
    """Freeze actual snapshot flag admission without exposing paths or errors."""
    snapshot_options = (
        "added: --slots --slot-save-path <private directory>; "
        "snapshot readiness still requires verification."
        if snapshots_active
        else "disabled for this launch."
    )
    return "\n".join(
        _SNAPSHOT_LINE_PREFIX + snapshot_options
        if line.startswith(_SNAPSHOT_LINE_PREFIX)
        else line
        for line in preview.splitlines()
    )
