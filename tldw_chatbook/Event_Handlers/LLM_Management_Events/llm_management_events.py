# /tldw_chatbook/Event_Handlers/LLM_Management_Events/llm_management_events.py
#
#
# Imports
from __future__ import annotations

#
import asyncio
import functools
import ipaddress
import os
import shlex
import socket
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Optional
from urllib.parse import urlsplit
from uuid import uuid4

from loguru import logger as _loguru_fallback_logger

#
# Third-party Imports
from textual.widgets import Button, Input, RichLog, TextArea

#
# Local Imports
if TYPE_CHECKING:
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
        RuntimeRepository,
        RuntimeUse,
    )
    from tldw_chatbook.LLM_Management.snapshot_models import FileIdentity
    from tldw_chatbook.Utils.local_process_pins import ProcessPin

    from tldw_chatbook.LLM_Management.llamacpp_projector_sources import ProjectorSelection
    from tldw_chatbook.Model_Artifacts.local_server_pins import LocalServerArtifactPin
    from tldw_chatbook.Model_Artifacts.service import (
        LeasedArtifactHandle,
        LeasedLlamaCppArtifacts,
        ModelArtifactService,
    )
    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.UI.LLM_Management_Window import LLMManagementWindow
from tldw_chatbook.Model_Artifacts.gguf_admission import (
    GGUFPathError,
    GGUFSourceChangedError,
    GGUFSourceIdentity,
    inspect_gguf_structure,
    open_local_gguf,
)
from tldw_chatbook.Model_Artifacts.service import (
    ArtifactError,
    ArtifactIntegrityError,
    ArtifactNotInstalledError,
    ArtifactNotReadyError,
    ArtifactPathError,
    ManagedProjectorPathError,
)
from tldw_chatbook.Model_Artifacts.store import managed_service
from tldw_chatbook.Third_Party.textual_fspicker import Filters
from tldw_chatbook.Widgets.enhanced_file_picker import EnhancedFileOpen as FileOpen

from .gguf_source_modes import (
    GGUFSourceMode,
    GGUFSourceSelection,
    acquire_managed_gguf,
    gguf_source_failure_message,
    initial_gguf_selection,
    selected_gguf_identity,
)
from .server_lifecycle import (
    ServerLaunchClaim,
    SnapshotLaunchContext,
    attach_server_claim_resource,
    attach_serving_interlock,
    claim_is_current,
    current_llm_destination,
    release_server_claim,
    reserve_server_launch,
    run_server_subprocess,
    stop_server_process,
    sync_current_llm_destination,
)

#
########################################################################################################################
#
# Constants:

_GGUF_RUNTIME_LOAD_FAILURE = (
    "The runtime could not load this GGUF. Check that its architecture and "
    "quantization are supported."
)
_FIT_MODEL_ERROR = (
    "The selected GGUF changed or cannot be fitted. Check its model details again."
)


def _validate_gguf_additional_args(arguments: tuple[str, ...]) -> None:
    """Keep the shared primary-source validator available to legacy callers."""
    from tldw_chatbook.LLM_Management.llamacpp_launch_preview import (
        validate_gguf_additional_args,
    )

    validate_gguf_additional_args(arguments)


__all__ = [
    # Generic Helpers (Exported for other modules to use)
    "_make_path_update_callback",
    # Llamafile Handlers
    "handle_llamafile_browse_exec_button_pressed",
    "handle_llamafile_browse_model_button_pressed",
    "handle_start_llamafile_server_button_pressed",
    "handle_stop_llamafile_server_button_pressed",
    # Llama.cpp Handlers
    "handle_llamacpp_browse_exec_button_pressed",
    "handle_llamacpp_browse_model_button_pressed",
    "handle_start_llamacpp_server_button_pressed",
    "handle_stop_llamacpp_server_button_pressed",
]

# --- Generic Helpers ---


def _make_path_update_callback(
    window: "LLMManagementWindow",
    app: "TldwCli",
    input_widget_id: str,
    is_directory: bool = False,
):
    """
    Return a callback that sets an input widget's value to a picked path.
    If is_directory is True, it uses the parent directory of the selected file.
    """
    logger = getattr(app, "loguru_logger", _loguru_fallback_logger)

    async def _callback(selected_path: Optional[Path]) -> None:
        if selected_path:
            if current_llm_destination(app) is not window:
                return
            try:
                final_path = selected_path.parent if is_directory else selected_path
                input_widget = window.query_one(f"#{input_widget_id}", Input)
                input_widget.value = str(final_path)
                logger.info(f"Updated local path input (field={input_widget_id}).")
            except Exception as err:
                logger.error(
                    "Local path update failed (field={}, category={}).",
                    input_widget_id,
                    type(err).__name__,
                )
                app.notify(
                    f"Error setting path for {input_widget_id}.", severity="error"
                )
        else:
            logger.info("File/Directory selection cancelled for #{}.", input_widget_id)

    return _callback


###############################################################################
# ─── Llamafile helpers ───────────────────────────────────────────────────────
###############################################################################


async def handle_llamafile_browse_exec_button_pressed(
    window: "LLMManagementWindow", app: "TldwCli", event: Button.Pressed
) -> None:
    logger = getattr(app, "loguru_logger", _loguru_fallback_logger)
    logger.debug("Llamafile browse executable button pressed.")

    Filters(("Executables", lambda p: p.is_file()))
    await app.push_screen(
        FileOpen(
            location=str(Path.home()),
            title="Select Llamafile Executable",
            context="llm_models",
        ),
        callback=_make_path_update_callback(window, app, "llamafile-exec-path"),
    )


async def handle_llamafile_browse_model_button_pressed(
    window: "LLMManagementWindow", app: "TldwCli", event: Button.Pressed
) -> None:
    logger = getattr(app, "loguru_logger", _loguru_fallback_logger)
    logger.debug("Llamafile browse model button pressed.")

    gguf_filters = Filters(
        ("GGUF Models (*.gguf)", lambda p: p.suffix.lower() == ".gguf"),
        ("All files (*.*)", lambda p: True),
    )
    await app.push_screen(
        FileOpen(
            location=str(Path.home()),
            title="Select Llamafile Model (.gguf)",
            filters=gguf_filters,
            context="llm_models",
        ),
        callback=_make_path_update_callback(window, app, "llamafile-model-path"),
    )


###############################################################################
# ─── Worker functions
###############################################################################


def _settle_source_preparation(
    app: "TldwCli",
    provider: str,
    claim: ServerLaunchClaim,
    status: str | None = None,
) -> bool:
    """Release one exact pre-spawn claim and update only its current destination."""

    def settle() -> bool:
        if not release_server_claim(app, provider, claim):
            return False
        sync_current_llm_destination(app, provider, status)
        return True

    if claim._serving_interlock is not None:
        settled = release_server_claim(app, provider, claim)
        if settled:
            try:
                app.call_from_thread(
                    sync_current_llm_destination, app, provider, status
                )
            except Exception:
                pass
        return settled
    try:
        return bool(app.call_from_thread(settle))
    except Exception:
        try:
            return release_server_claim(app, provider, claim)
        except Exception:
            return False


def _gguf_server_source_failure_message(error: BaseException) -> str:
    """Map ordered external failures before the shared managed taxonomy."""
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRegistryError

    from tldw_chatbook.LLM_Management.snapshot_models import SnapshotError

    from tldw_chatbook.LLM_Management.llamacpp_projector_sources import ProjectorSourceError

    if isinstance(error, (RuntimeRegistryError, ProjectorSourceError)):
        return str(error)
    if isinstance(error, SnapshotError) and error.code == "snapshot_owned_options":
        return (
            "Snapshot management owns the slot options. Remove custom slot flags "
            "and slot environment settings, or disable snapshots for this launch."
        )
    if isinstance(error, OSError) and error.errno in {48, 98, 10048, 49, 99, 10049}:
        return "Host or port is unavailable. Choose an unused local listener and retry."
    if isinstance(error, GGUFSourceChangedError):
        return "The selected external GGUF changed during validation. Retry."
    if isinstance(error, GGUFPathError):
        return "The selected external GGUF is unavailable. Browse for another file."
    return gguf_source_failure_message(error)


def _close_worker_lease(app: "TldwCli", provider: str, leased: object) -> None:
    """Close a lease that was not transferred without exposing private details."""
    try:
        leased.close()  # type: ignore[attr-defined]
    except BaseException:
        logger = getattr(app, "loguru_logger", _loguru_fallback_logger)
        logger.error(
            f"GGUF launch lease close failed (provider={provider}, category=resource_close_failed)."
        )


def _build_gguf_server_command(
    provider: str,
    executable: str,
    model_path: Path | None,
    host: str,
    port: str,
    additional_args: tuple[str, ...],
) -> list[str]:
    command = [executable]
    if provider == "llamacpp":
        from tldw_chatbook.LLM_Management.llamacpp_profiles import (
            LlamaCppTuning,
            build_tuning_arguments,
        )

        _validate_gguf_additional_args(additional_args)
        build_tuning_arguments(LlamaCppTuning(), additional_args)
    if model_path is not None:
        command.extend(["--model" if provider == "llamacpp" else "-m", str(model_path)])
    if provider == "llamacpp":
        command.extend(("--alias", "chatbook-llamacpp"))
    command.extend(("--host", host, "--port", port, *additional_args))
    return command


def _preflight_llamacpp_listener(host: str, port: str) -> None:
    """Refuse a occupied local listener before starting a model process."""
    from tldw_chatbook.LLM_Management.llamacpp_connection import local_launch_url

    local_launch_url(host, port)
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as probe:
        probe.bind((host, int(port)))


def _snapshot_listener_exists(base_url: str) -> bool:
    """Probe only the admission-validated numeric endpoint from the launch worker."""
    target = urlsplit(base_url)
    try:
        with socket.create_connection((target.hostname, target.port), timeout=5):
            return True
    except ConnectionRefusedError:
        return False
    # Ambiguous network failures are preflight failures, never proof of ownership.


def _prepare_snapshot_launch(app, command, claim, environment=None):
    owner = getattr(app, "llamacpp_snapshot_service", None)
    if claim.provider != "llamacpp" or owner is None:
        return command, {}
    from tldw_chatbook.LLM_Management.snapshot_admission import (
        has_owned_slot_options,
        prepare_launch,
    )
    from tldw_chatbook.LLM_Management.snapshot_models import SnapshotError
    from tldw_chatbook.LLM_Management.snapshot_settings import load_snapshot_preferences

    if not load_snapshot_preferences().enabled:
        return command, {}
    environment = dict(os.environ) if environment is None else environment
    if has_owned_slot_options(tuple(command), environment):
        raise SnapshotError("snapshot_owned_options", submission_possible=False)
    descriptor = prepare_launch(
        tuple(command),
        environment,
        claim,
        uuid4().hex,
        projector_identity=claim._projector_identity,
    )
    if descriptor.disabled_reason:
        # Retain safe guidance, but leave the ordinary child and its transport alone.
        claim._snapshot_context = SnapshotLaunchContext(descriptor, None)
        return command, {}
    if owner.store is None:
        raise SnapshotError("snapshot_storage_preparing", submission_possible=False)
    if _snapshot_listener_exists(descriptor.base_url):
        raise SnapshotError("snapshot_endpoint_in_use", submission_possible=False)
    directory = owner.store.prepare_launch_directory(descriptor.launch_id)
    claim._snapshot_context = SnapshotLaunchContext(descriptor, directory)
    return [*command, "--slots", "--slot-save-path", str(directory) + os.sep], {
        "env": descriptor.child_env,
        "private_umask": 0o077,
    }


class _LlamaCppResources:
    """Own managed artifacts and any registered runtime for one process group."""

    def __init__(self, runtime: RuntimeUse | None) -> None:
        self.runtime = runtime
        self._artifacts: LeasedArtifactHandle | LeasedLlamaCppArtifacts | None = None
        self._artifact_pin: LocalServerArtifactPin | None = None
        self._manual_marker: ProcessPin | None = None

    @property
    def process_pin(self) -> ProcessPin | None:
        return self.runtime.marker if self.runtime is not None else self._manual_marker

    def hold_artifacts(
        self,
        service: ModelArtifactService,
        artifacts: LeasedArtifactHandle | LeasedLlamaCppArtifacts,
        *,
        require_process_identity: bool = False,
    ) -> None:
        from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRegistryError

        from tldw_chatbook.Utils.local_process_pins import ProcessPin

        self._artifacts = artifacts
        marker = self.runtime.marker if self.runtime is not None else ProcessPin.begin()
        # A successful device probe can have left a retired child in the marker.
        if marker.child_pid is not None:
            if not self.group_gone():
                raise RuntimeRegistryError("The runtime device check is still in use.")
            marker = marker.model_copy(update={"child_pid": None, "child_birth": None})
        if require_process_identity and (
            os.name != "posix"
            or None
            in (
                marker.machine_id,
                marker.boot_id,
                marker.owner_birth,
                marker.pid_namespace,
            )
        ):
            raise RuntimeRegistryError(
                "This launch needs verifiable process ownership for its managed files."
            )
        if self.runtime is None:
            self._manual_marker = marker
        self._artifact_pin = service.pin_local_server_artifacts(artifacts, marker)

    def prepare_spawn(self) -> None:
        if self.runtime is not None:
            references = (
                [list(ref.to_dict().values()) for ref in self._artifacts.handle.closure]
                if self._artifacts is not None
                else []
            )
            self.runtime.prepare_spawn(references)

    def record_child(self, pid: int) -> None:
        if self.runtime is not None:
            try:
                self.runtime.record_child(pid)
            finally:
                if self._artifact_pin is not None:
                    self._artifact_pin.record_child(self.runtime.marker)
        else:
            assert self._manual_marker is not None and self._artifact_pin is not None
            marker = self._manual_marker.with_child(pid)
            # Hold the child even when the durable update reports failure.
            self._manual_marker = marker
            self._artifact_pin.record_child(marker)

    def group_gone(self) -> bool:
        if self.runtime is not None:
            return self.runtime.child_group_gone()
        from tldw_chatbook.Utils.local_process_pins import child_group_absent

        pid = self._manual_marker.child_pid if self._manual_marker is not None else None
        return pid is None or child_group_absent(pid)

    def close(self) -> None:
        from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRegistryError

        if not self.group_gone():
            raise RuntimeRegistryError("The server process group is still in use.")
        if self._artifact_pin is not None:
            self._artifact_pin.close()
            self._artifact_pin = None
        if self._artifacts is not None:
            self._artifacts.close()
            self._artifacts = None
        if self.runtime is not None:
            self.runtime.close()


def _report_projector_unavailable(
    app: TldwCli,
    claim: ServerLaunchClaim,
    selection: GGUFSourceSelection,
    projector: ProjectorSelection,
    projector_model_stamp: GGUFSourceIdentity | None,
) -> None:
    """Invalidate only the exact draft that supplied the failed selection."""

    def report() -> None:
        if not claim_is_current(app, "llamacpp", claim) or claim.cancel_event.is_set():
            return
        window = current_llm_destination(app)
        unavailable = getattr(window, "llamacpp_projector_unavailable", None)
        if callable(unavailable):
            unavailable(selection, projector, projector_model_stamp)

    try:
        app.call_from_thread(report)
    except Exception:
        return


def _inspect_launch_projector(
    service: ModelArtifactService,
    projector: ProjectorSelection,
    artifacts: LeasedLlamaCppArtifacts | None,
    cancelled: Callable[[], bool],
) -> FileIdentity:
    from tldw_chatbook.LLM_Management.llamacpp_projector_sources import ProjectorSourceError, inspect_projector

    if projector.managed_ref is not None:
        assert artifacts is not None and artifacts.handle.projector_path is not None
        return inspect_projector(
            artifacts.handle.projector_path,
            expected_stamp=projector.managed_stamp,
            expected_sha256=artifacts.handle.projector_sha256,
            expected_size_bytes=artifacts.handle.projector_size_bytes,
            cancelled=cancelled,
        )
    assert projector.external_path is not None
    try:
        service.refuse_managed_projector_path(projector.external_path)
        identity = inspect_projector(
            projector.external_path,
            expected_stamp=projector.external_stamp,
            cancelled=cancelled,
        )
        service.refuse_managed_projector_path(identity.path)
    except ManagedProjectorPathError:
        raise ProjectorSourceError(
            "Choose managed projector mode for files in the managed store."
        ) from None
    except ArtifactPathError:
        raise ProjectorSourceError(
            "The selected external projector is unavailable. Choose it again."
        ) from None
    return identity


def _check_projector_model(
    selection: GGUFSourceSelection, expected: GGUFSourceIdentity | None
) -> None:
    if selection.mode is GGUFSourceMode.EXTERNAL:
        from tldw_chatbook.LLM_Management.llamacpp_projector_sources import ProjectorSourceError

        try:
            observed = selected_gguf_identity(selection, managed_service)
        except (GGUFPathError, OSError):
            observed = None
        if expected is None or observed != expected:
            raise ProjectorSourceError(
                "The external model changed. Choose its projector again."
            )


def _recheck_launch_projector(
    app: TldwCli,
    claim: ServerLaunchClaim,
    selection: GGUFSourceSelection,
    projector: ProjectorSelection,
    projector_model_stamp: GGUFSourceIdentity | None,
    identity: FileIdentity,
    service: ModelArtifactService,
) -> None:
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRegistryError

    from tldw_chatbook.LLM_Management.llamacpp_projector_sources import (
        ProjectorSourceError,
        projector_identity_is_current,
    )

    try:
        _check_projector_model(selection, projector_model_stamp)
        if projector.external_path is not None:
            service.refuse_managed_projector_path(identity.path)
        if not projector_identity_is_current(identity):
            raise ProjectorSourceError(
                "The selected projector changed or is unavailable. Choose it again."
            )
    except (ProjectorSourceError, ArtifactPathError):
        _report_projector_unavailable(
            app, claim, selection, projector, projector_model_stamp
        )
        raise RuntimeRegistryError(
            "The selected model or projector changed. Choose the projector again."
        ) from None


def _check_launch_fit_model(model_path: Path, expected: GGUFSourceIdentity) -> None:
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRegistryError

    from tldw_chatbook.LLM_Management.llamacpp_fit import is_reviewed_fit_model
    from tldw_chatbook.Model_Artifacts.gguf_admission import model_part_paths

    try:
        if tuple(model_part_paths(model_path, max_parts=256)) != (model_path,):
            raise ValueError
        with open_local_gguf(model_path) as opened:
            if opened.identity != expected:
                raise ValueError
            metadata = inspect_gguf_structure(
                opened.handle, file_size=opened.identity.size_bytes
            )
            if not is_reviewed_fit_model(metadata):
                raise ValueError
    except (OSError, ValueError):
        raise RuntimeRegistryError(_FIT_MODEL_ERROR) from None


def _recheck_launch_fit_model(model_path: Path, expected: GGUFSourceIdentity) -> None:
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRegistryError

    try:
        with open_local_gguf(model_path) as opened:
            if opened.identity != expected:
                raise GGUFSourceChangedError()
    except (OSError, GGUFPathError):
        raise RuntimeRegistryError(_FIT_MODEL_ERROR) from None


def _run_gguf_server_worker(
    app: "TldwCli",
    provider: str,
    executable: str,
    host: str,
    port: str,
    additional_args: tuple[str, ...],
    selection: GGUFSourceSelection,
    claim: ServerLaunchClaim,
    environment: Mapping[str, str] | None = None,
    runtime_repository: RuntimeRepository | None = None,
    device: str | None = None,
    *,
    projector: ProjectorSelection | None = None,
    projector_model_stamp: GGUFSourceIdentity | None = None,
    projector_flag: str | None = None,
) -> str:
    """Prepare authoritative GGUF inputs, then delegate process ownership."""
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
        RuntimeRegistryError,
        RuntimeRepository,
    )

    logger = getattr(app, "loguru_logger", _loguru_fallback_logger)
    leased: LeasedArtifactHandle | _LlamaCppResources | None = None
    resources = None
    working_directory = Path(executable).parent if provider == "llamafile" else None
    try:
        selection.validate_for(provider)
        if claim.cancel_event.is_set():
            _settle_source_preparation(app, provider, claim)
            return f"{provider} launch cancelled"

        if provider == "llamacpp":
            from tldw_chatbook.LLM_Management.llamacpp_comparison_lock import (
                ComparisonLockError,
                ComparisonRunLock,
                comparison_host_supported,
            )

            repository = (
                runtime_repository
                if runtime_repository is not None
                else RuntimeRepository()
            )
            if comparison_host_supported():
                try:
                    interlock = ComparisonRunLock.acquire(exclusive=False)
                except ComparisonLockError as error:
                    message = (
                        "A llama.cpp comparison is active in this profile."
                        if str(error) == "busy"
                        else "The llama.cpp profile launch lock is unavailable."
                    )
                    raise RuntimeRegistryError(message) from None
                if not attach_serving_interlock(app, claim, interlock):
                    interlock.close()
                    _settle_source_preparation(app, provider, claim)
                    return f"{provider} launch cancelled"
                if repository.has_retained_server(include_serving=False):
                    raise RuntimeRegistryError(
                        "A previous llama.cpp comparison still owns a process."
                    )
            if claim._runtime_ref is None:
                repository.refuse_owned_path(Path(executable))
            else:
                runtime = repository.resolve_for_launch(
                    claim._runtime_ref, require_selected=True
                )
                resources = _LlamaCppResources(runtime)
                leased = resources
                executable = str(runtime.executable)
                working_directory = runtime.working_directory
                environment = runtime.launch_environment(
                    os.environ if environment is None else environment
                )
        if fit := claim._fit_request:
            from tldw_chatbook.LLM_Management.llamacpp_runtime_probe import (
                verify_runtime_fit,
            )

            capability = claim._fit_capability
            if resources is None or resources.runtime is None or capability is None:
                raise RuntimeRegistryError(
                    "Check the selected runtime again before choosing fit."
                )
            if fit.mode == "fit" and working_directory is None:
                raise RuntimeRegistryError(
                    "Fit on next Start needs the reviewed installed llama.cpp release."
                )
            verify_runtime_fit(resources.runtime, capability, claim.cancel_event)
            if claim.cancel_event.is_set():
                _settle_source_preparation(app, provider, claim)
                return f"{provider} launch cancelled"
        if projector is not None:
            from tldw_chatbook.LLM_Management.llamacpp_launch_preview import (
                PROJECTOR_FILE_FLAGS,
                LlamaCppLaunchValidationError,
                validate_projector_launch_arguments,
            )

            from tldw_chatbook.LLM_Management.llamacpp_projector_sources import ProjectorMode, ProjectorSelection

            if provider != "llamacpp" or type(projector) is not ProjectorSelection:
                raise RuntimeRegistryError("Choose a projector in the llama.cpp Lab.")
            if projector.mode is ProjectorMode.UNSET:
                projector = None
            else:
                environment = dict(os.environ if environment is None else environment)
                try:
                    validate_projector_launch_arguments(additional_args, environment)
                except LlamaCppLaunchValidationError as error:
                    raise RuntimeRegistryError(str(error)) from None
                projector_flag = projector_flag or PROJECTOR_FILE_FLAGS[0]
                if projector_flag not in PROJECTOR_FILE_FLAGS:
                    raise RuntimeRegistryError(
                        "The selected projector option is unavailable."
                    )

        if provider == "llamacpp" and working_directory is not None:
            from tldw_chatbook.LLM_Management.llamacpp_launch_preview import (
                LlamaCppLaunchValidationError,
                validate_managed_launch_arguments,
            )

            try:
                validate_managed_launch_arguments(additional_args, environment)
            except LlamaCppLaunchValidationError as error:
                raise RuntimeRegistryError(str(error)) from None

        if device is not None:
            from tldw_chatbook.LLM_Management.llamacpp_runtime_probe import (
                verify_runtime_device,
            )

            if resources is None or resources.runtime is None:
                raise RuntimeRegistryError(
                    "Device selection requires a checked registered runtime."
                )
            verify_runtime_device(resources.runtime, device, claim.cancel_event)
            if claim.cancel_event.is_set():
                _settle_source_preparation(app, provider, claim)
                return f"{provider} launch cancelled"

        artifacts = None
        service = None
        if projector is not None:
            service = managed_service()
            model_ref = (
                selection.managed_ref
                if selection.mode is GGUFSourceMode.MANAGED
                else None
            )
            if selection.mode is GGUFSourceMode.MANAGED and model_ref is None:
                raise RuntimeRegistryError("Choose a managed GGUF model before Start.")
            if model_ref is not None or projector.managed_ref is not None:
                if resources is None:
                    resources = _LlamaCppResources(None)
                    leased = resources
                try:
                    artifacts = service.acquire_llamacpp_artifacts(
                        model_ref,
                        projector.managed_ref,
                        cancelled=claim.cancel_event.is_set,
                    )
                except ArtifactError as error:
                    from tldw_chatbook.LLM_Management.llamacpp_projector_sources import ProjectorSourceError

                    if isinstance(
                        error,
                        (
                            ArtifactNotInstalledError,
                            ArtifactNotReadyError,
                            ArtifactIntegrityError,
                            ArtifactPathError,
                        ),
                    ):
                        _report_projector_unavailable(
                            app, claim, selection, projector, projector_model_stamp
                        )
                    raise ProjectorSourceError(
                        "Managed launch files are unavailable. Check the model and projector selections."
                    ) from None
                resources.hold_artifacts(
                    service, artifacts, require_process_identity=True
                )

        model_path: Path | None
        if selection.mode is GGUFSourceMode.EMBEDDED:
            model_path = None
        elif selection.mode is GGUFSourceMode.EXTERNAL:
            try:
                with open_local_gguf(selection.external_path) as opened:
                    if (
                        projector is not None
                        and opened.identity != projector_model_stamp
                    ):
                        raise GGUFSourceChangedError("Selected external model changed")
                    inspect_gguf_structure(
                        opened.handle,
                        file_size=opened.identity.size_bytes,
                    )
                    if claim.cancel_event.is_set():
                        _settle_source_preparation(app, provider, claim)
                        return f"{provider} launch cancelled"
                    model_path = opened.path
            except GGUFPathError:
                if projector is None:
                    raise
                from tldw_chatbook.LLM_Management.llamacpp_projector_sources import ProjectorSourceError

                _report_projector_unavailable(
                    app, claim, selection, projector, projector_model_stamp
                )
                raise ProjectorSourceError(
                    "The external model changed or is unavailable. Choose its projector again."
                ) from None
        elif artifacts is not None:
            model_path = artifacts.handle.model_paths[0]
        else:
            service = managed_service()
            model_path, model_lease = acquire_managed_gguf(
                service,
                selection.managed_ref,  # type: ignore[arg-type]
            )
            if resources is None:
                leased = model_lease
            else:
                resources.hold_artifacts(service, model_lease)
        if resources is not None and resources.runtime is not None:
            claim._runtime_revalidate = resources.runtime.revalidate
        if fit is not None and fit.mode == "fit":
            if model_path is None or fit.model_identity is None:
                raise RuntimeRegistryError("Check the selected GGUF model details.")
            _check_launch_fit_model(model_path, fit.model_identity)
            claim._fit_model_revalidate = functools.partial(
                _recheck_launch_fit_model, model_path, fit.model_identity
            )
        if projector is not None:
            from tldw_chatbook.LLM_Management.llamacpp_projector_sources import ProjectorSourceError

            assert service is not None and projector_flag is not None
            try:
                projector_identity = _inspect_launch_projector(
                    service, projector, artifacts, claim.cancel_event.is_set
                )
            except ProjectorSourceError:
                _report_projector_unavailable(
                    app, claim, selection, projector, projector_model_stamp
                )
                raise
            claim._projector_identity = projector_identity
            claim._projector_revalidate = functools.partial(
                _recheck_launch_projector,
                app,
                claim,
                selection,
                projector,
                projector_model_stamp,
                projector_identity,
                service,
            )
            additional_args = (
                *additional_args,
                projector_flag,
                str(projector_identity.path),
            )
        command = _build_gguf_server_command(
            provider,
            executable,
            model_path,
            host,
            port,
            additional_args,
        )
        if provider == "llamacpp":
            _preflight_llamacpp_listener(host, port)
            if (
                claim._runtime_ref is not None
                and projector is None
                and model_path is not None
            ):
                from tldw_chatbook.LLM_Management.llamacpp_diagnostics import (
                    DiagnosticSink,
                )
                from tldw_chatbook.Event_Handlers.LLM_Management_Events.llamacpp_runtime_qualification import (
                    QUALIFICATION_VERBOSITY,
                    capture_qualification_launch,
                )

                claim._qualification_launch = capture_qualification_launch(
                    model_path,
                    additional_args,
                    os.environ if environment is None else environment,
                )
                if claim._qualification_launch is not None:
                    if (
                        working_directory is not None
                        and claim._qualification_launch.set_verbosity
                    ):
                        # The reviewed server hides model/context facts at its
                        # default verbosity. This env value does not alter argv.
                        environment = dict(
                            os.environ if environment is None else environment
                        )
                        environment["LLAMA_ARG_LOG_VERBOSITY"] = QUALIFICATION_VERBOSITY
                    if claim._diagnostics is None:
                        claim._diagnostics = DiagnosticSink()
                else:
                    claim._qualification_notice = (
                        "Qualification needs a CPU launch with GPU layers 0, "
                        "Flash attention off and verifiable tuning."
                    )
            if (
                claim._fit_capability is not None
                and claim._fit_capability.reviewed_bundle
            ):
                # The reviewed build can hide typed startup facts at its
                # default level. Explicit verbosity arguments keep precedence.
                environment = {
                    **(os.environ if environment is None else environment),
                    "LLAMA_ARG_LOG_VERBOSITY": "4",
                }
        command, snapshot_options = _prepare_snapshot_launch(
            app, command, claim, environment
        )
        if environment is not None:
            snapshot_options.setdefault("env", environment)
        if claim._launch_preview is not None:
            from tldw_chatbook.LLM_Management.llamacpp_launch_preview import (
                finalize_launch_preview,
            )

            context = claim._snapshot_context
            claim._launch_preview = finalize_launch_preview(
                claim._launch_preview,
                snapshots_active=context is not None and context.directory is not None,
            )
        diagnostics = getattr(claim, "_diagnostics", None)
        if diagnostics is not None:
            snapshot_options["diagnostics"] = diagnostics
        if claim.cancel_event.is_set():
            _settle_source_preparation(app, provider, claim)
            return f"{provider} launch cancelled"
        if leased is not None:
            attached = (
                attach_server_claim_resource(
                    app, provider, claim, leased, process_resources=resources
                )
                if resources is not None
                else attach_server_claim_resource(app, provider, claim, leased)
            )
            if not attached:
                _settle_source_preparation(app, provider, claim)
                return f"{provider} launch cancelled"
            leased = None
        return run_server_subprocess(
            app,
            provider,
            command,
            claim,
            subprocess,
            cwd=working_directory,
            nonzero_status=_GGUF_RUNTIME_LOAD_FAILURE,
            **snapshot_options,
        )
    except Exception as error:
        if claim.cancel_event.is_set():
            _settle_source_preparation(app, provider, claim)
            return f"{provider} launch cancelled"
        logger.error(
            f"GGUF source preparation failed (provider={provider}, category=source_preparation_failed)."
        )
        _settle_source_preparation(
            app,
            provider,
            claim,
            _gguf_server_source_failure_message(error),
        )
        return f"{provider} source preparation failed"
    finally:
        if leased is not None:
            _close_worker_lease(app, provider, leased)


def run_llamafile_server_worker(
    app_instance: "TldwCli",
    executable: str,
    host: str,
    port: str,
    additional_args: tuple[str, ...],
    selection: GGUFSourceSelection,
    claim: ServerLaunchClaim,
) -> str:
    return _run_gguf_server_worker(
        app_instance,
        "llamafile",
        executable,
        host,
        port,
        additional_args,
        selection,
        claim,
    )


def run_llamacpp_server_worker(
    app_instance: "TldwCli",
    executable: str,
    host: str,
    port: str,
    additional_args: tuple[str, ...],
    selection: GGUFSourceSelection,
    claim: ServerLaunchClaim,
    environment: Mapping[str, str] | None = None,
    runtime_repository: RuntimeRepository | None = None,
    device: str | None = None,
    *,
    projector: ProjectorSelection | None = None,
    projector_model_stamp: GGUFSourceIdentity | None = None,
    projector_flag: str | None = None,
) -> str | None:
    return _run_gguf_server_worker(
        app_instance,
        "llamacpp",
        executable,
        host,
        port,
        additional_args,
        selection,
        claim,
        environment,
        runtime_repository,
        device,
        projector=projector,
        projector_model_stamp=projector_model_stamp,
        projector_flag=projector_flag,
    )


def _source_snapshot(
    window: "LLMManagementWindow",
    provider: str,
    legacy_input_id: str,
) -> GGUFSourceSelection:
    snapshot = getattr(window, "gguf_source_snapshot", None)
    if callable(snapshot):
        return snapshot(provider).validate_for(provider)
    model_path = window.query_one(f"#{legacy_input_id}", Input).value
    return initial_gguf_selection(provider, model_path).validate_for(provider)


async def handle_start_llamafile_server_button_pressed(
    window: "LLMManagementWindow", app: "TldwCli", event: Button.Pressed
) -> None:
    logger = getattr(app, "loguru_logger", _loguru_fallback_logger)
    logger.info("User requested to start Llamafile server.")

    try:
        exec_path_input = window.query_one("#llamafile-exec-path", Input)
        host_input = window.query_one("#llamafile-host", Input)
        port_input = window.query_one("#llamafile-port", Input)
        additional_args_input = window.query_one("#llamafile-additional-args", TextArea)
        log_output_widget = window.query_one("#llamafile-log-output", RichLog)

        exec_path = exec_path_input.value.strip()
        host = host_input.value.strip() or "127.0.0.1"
        port = port_input.value.strip() or "8000"
        additional_args_str = additional_args_input.text.strip()  # .text for TextArea
        selection = _source_snapshot(window, "llamafile", "llamafile-model-path")

        if not exec_path:
            app.notify("Llamafile executable path is required.", severity="error")
            exec_path_input.focus()
            return
        if not await asyncio.to_thread(Path(exec_path).is_file):
            app.notify("Llamafile executable was not found.", severity="error")
            exec_path_input.focus()
            return
        additional_args = tuple(shlex.split(additional_args_str))
        try:
            _validate_gguf_additional_args(additional_args)
        except ValueError:
            app.notify(
                "Additional arguments cannot select another model source. "
                "Remove the model source option and try again.",
                severity="error",
            )
            return
        claim = reserve_server_launch(
            app,
            "llamafile",
            authority=selection.authority,
        )
        if claim is None:
            window._sync_process_controls("llamafile")
            app.notify(
                "Llamafile server is already starting or running.", severity="warning"
            )
            return
        window._sync_process_controls("llamafile")
        log_output_widget.clear()
        log_output_widget.write("Starting Llamafile server.\n")

        worker_callable = functools.partial(
            run_llamafile_server_worker,
            app,
            exec_path,
            host,
            port,
            additional_args,
            selection,
            claim,
        )

        app.run_worker(
            worker_callable,
            group="llamafile_server",
            description="Running Llamafile server process",
            exclusive=True,  # Typically one server instance
            thread=True,
            # NO 'args' or 'done' parameters
        )
        app.notify(
            f"Llamafile server starting… — endpoint will be "
            f"http://{host}:{port} once the chip shows 'running'."
        )
    except Exception as err:
        if "claim" in locals():
            release_server_claim(app, "llamafile", claim)
        window._sync_process_controls("llamafile")
        logger.error("Llamafile start failed (category={}).", type(err).__name__)
        app.notify("Error setting up Llamafile server start.", severity="error")


async def handle_stop_llamafile_server_button_pressed(
    window: "LLMManagementWindow", app: "TldwCli", event: Button.Pressed
) -> None:
    await stop_server_process(app, "llamafile", "Llamafile server")


###############################################################################
# ─── Llama.cpp UI helpers ────────────────────────────────────────────────────
###############################################################################


async def handle_llamacpp_browse_exec_button_pressed(
    window: "LLMManagementWindow", app: "TldwCli", event: Button.Pressed
) -> None:
    logger = getattr(app, "loguru_logger", _loguru_fallback_logger)
    logger.debug("Llama.cpp browse executable button pressed.")

    exec_filters = Filters(("Executables", lambda p: p.is_file()))
    await app.push_screen(
        FileOpen(
            location=str(Path.home()),
            title="Select Llama.cpp executable (e.g. main, server.py)",
            filters=exec_filters,
            context="llm_models",
            remember_location=False,
        ),
        callback=_make_path_update_callback(window, app, "llamacpp-exec-path"),
    )


async def handle_llamacpp_browse_model_button_pressed(
    window: "LLMManagementWindow", app: "TldwCli", event: Button.Pressed
) -> None:
    gguf_filters = Filters(
        ("GGUF Models (*.gguf)", lambda p: p.suffix.lower() == ".gguf"),
        ("All files (*.*)", lambda p: True),
    )
    await app.push_screen(
        FileOpen(
            location=str(Path.home()),
            title="Select Llama.cpp Model (.gguf)",
            filters=gguf_filters,
            context="llm_models",
        ),
        callback=_make_path_update_callback(window, app, "llamacpp-model-path"),
    )


async def handle_start_llamacpp_server_button_pressed(
    window: "LLMManagementWindow", app: "TldwCli", event: Button.Pressed
) -> None:
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
        RuntimeRegistryError,
        managed_launch_environment,
    )

    logger = getattr(app, "loguru_logger", _loguru_fallback_logger)
    logger.info("User requested to start Llama.cpp server.")

    try:
        exec_path_input = window.query_one("#llamacpp-exec-path", Input)
        host_input = window.query_one("#llamacpp-host", Input)
        port_input = window.query_one("#llamacpp-port", Input)
        additional_args_input = window.query_one("#llamacpp-additional-args", Input)
        log_output_widget = window.query_one("#llamacpp-log-output", RichLog)

        from tldw_chatbook.LLM_Management.llamacpp_connection import local_launch_target
        from tldw_chatbook.LLM_Management.llamacpp_launch_preview import (
            INVALID_TUNING_MESSAGE,
            LlamaCppLaunchValidationError,
            configured_context_size,
            prepare_launch_options,
        )
        from tldw_chatbook.LLM_Management.llamacpp_profiles import LlamaCppTuning
        from tldw_chatbook.LLM_Management.snapshot_settings import (
            load_snapshot_preferences,
        )

        runtime_controls = None
        get_runtime_controls = getattr(window, "llamacpp_runtime_controls", None)
        if callable(get_runtime_controls):
            runtime_controls = get_runtime_controls()
        selection = None
        projector = None
        projector_model_stamp = None
        try:
            projector_draft = getattr(window, "llamacpp_projector_draft", None)
            if callable(projector_draft):
                selection = _source_snapshot(window, "llamacpp", "llamacpp-model-path")
                projector, projector_model_stamp = projector_draft(selection)
            get_tuning = getattr(window, "llamacpp_tuning", None)
            tuning = get_tuning() if callable(get_tuning) else LlamaCppTuning()
            get_fit = getattr(window, "llamacpp_fit_draft", None)
            fit = get_fit() if callable(get_fit) else None
            runtime = (
                runtime_controls.launch_draft()
                if runtime_controls is not None
                else None
            )
            environment = (
                managed_launch_environment(os.environ)
                if runtime is not None and runtime.runtime.release_tag is not None
                else dict(os.environ)
            )
            options = prepare_launch_options(
                host_input.value,
                port_input.value,
                additional_args_input.value,
                tuning,
                snapshots_enabled=load_snapshot_preferences().enabled,
                environment=environment,
                runtime=runtime,
                projector=projector,
                fit=fit,
            )
        except RuntimeRegistryError as error:
            app.notify(str(error), severity="warning")
            return
        except LlamaCppLaunchValidationError as error:
            app.notify(str(error), severity="error")
            return
        except (TypeError, ValueError):
            app.notify(INVALID_TUNING_MESSAGE, severity="error")
            return

        host, port = options.host, options.port
        additional_args = options.additional_args
        runtime_ref = options.runtime_ref
        exec_path = exec_path_input.value.strip() if runtime_ref is None else ""
        if runtime_ref is None and not exec_path:
            app.notify("Executable path is required.", severity="error")
            exec_path_input.focus()
            return
        if runtime_ref is None and not await asyncio.to_thread(Path(exec_path).is_file):
            app.notify("Llama.cpp executable was not found.", severity="error")
            exec_path_input.focus()
            return
        if selection is None:
            selection = _source_snapshot(window, "llamacpp", "llamacpp-model-path")
        claim = reserve_server_launch(
            app,
            "llamacpp",
            authority=selection.authority,
        )
        if claim is None:
            window._sync_process_controls("llamacpp")
            app.notify(
                "Llama.cpp server is already starting or running.", severity="warning"
            )
            return
        from tldw_chatbook.LLM_Management.llamacpp_diagnostics import DiagnosticSink

        claim._runtime_ref = runtime_ref
        claim._diagnostics = DiagnosticSink()
        claim._fit_request = fit
        claim._fit_capability = runtime.fit_capability if runtime is not None else None
        claim._requested_settings = options.requested_settings
        claim._configured_context = configured_context_size(
            additional_args, environment
        )
        claim._launch_preview = options.preview
        claim._connection_url = local_launch_target(
            host, port, additional_args, environment
        )
        claim._connection_exposed = (
            host != "localhost" and not ipaddress.ip_address(host).is_loopback
        )
        app._llamacpp_diagnostics_claim = claim
        launch_started = getattr(window, "llamacpp_launch_started", None)
        if callable(launch_started):
            launch_started(host, port, claim)
        window._sync_process_controls("llamacpp")
        log_output_widget.clear()
        log_output_widget.write("Starting Llama.cpp server.\n")

        worker_callable = functools.partial(
            run_llamacpp_server_worker,
            app,
            exec_path,
            host,
            port,
            additional_args,
            selection,
            claim,
            environment,
        )

        if runtime_controls is not None:
            worker_callable = functools.partial(
                worker_callable,
                runtime_repository=runtime_controls.repository,
                device=options.device,
            )
        if options.projector is not None:
            worker_callable = functools.partial(
                worker_callable,
                projector=options.projector,
                projector_model_stamp=projector_model_stamp,
                projector_flag=options.projector_flag,
            )
        app.run_worker(
            worker_callable,
            group="llamacpp_server",
            description="Running Llama.cpp server process",
            exclusive=True,
            thread=True,
        )
        if fit is not None:
            fit_admitted = getattr(window, "llamacpp_fit_admitted", None)
            if callable(fit_admitted):
                fit_admitted(fit)

        app.notify(
            "Llama.cpp is starting. Connection readiness requires a successful API check."
        )
    except Exception as err:
        if "claim" in locals():
            release_server_claim(app, "llamacpp", claim)
        window._sync_process_controls("llamacpp")
        logger.error("Llama.cpp start failed (category={}).", type(err).__name__)
        app.notify("Error setting up Llama.cpp server start.", severity="error")


async def handle_stop_llamacpp_server_button_pressed(
    window: "LLMManagementWindow", app: "TldwCli", event: Button.Pressed
) -> None:
    """Stops the Llama.cpp server process if it is running."""
    await stop_server_process(app, "llamacpp", "Llama.cpp server")
    return


# --- Button Handler Map ---
LLM_MANAGEMENT_BUTTON_HANDLERS = {
    # Llamafile
    "llamafile-browse-exec-button": handle_llamafile_browse_exec_button_pressed,
    "llamafile-browse-model-button": handle_llamafile_browse_model_button_pressed,
    "llamafile-start-server-button": handle_start_llamafile_server_button_pressed,
    "llamafile-stop-server-button": handle_stop_llamafile_server_button_pressed,
    # Llama.cpp
    "llamacpp-browse-exec-button": handle_llamacpp_browse_exec_button_pressed,
    "llamacpp-browse-model-button": handle_llamacpp_browse_model_button_pressed,
    "llamacpp-start-server-button": handle_start_llamacpp_server_button_pressed,
    "llamacpp-stop-server-button": handle_stop_llamacpp_server_button_pressed,
}

#
# End of llm_management_events.py
########################################################################################################################
