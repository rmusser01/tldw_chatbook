"""Qualify a registered launch using model bytes, startup facts and inference."""

from __future__ import annotations

import asyncio
import hashlib
import json
import platform
import stat
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
    ServerLaunchClaim,
    qualification_claim,
    snapshot_claim_is_live,
)
from tldw_chatbook.Model_Artifacts.gguf_admission import (
    GGUFPathError,
    GGUFSourceIdentity,
    open_local_gguf,
)

from tldw_chatbook.LLM_Management.llamacpp_connection import (
    LlamaCppConnectionOwner,
    LlamaCppConnectionTarget,
    RuntimeInferenceError,
    check_runtime_inference,
)
from tldw_chatbook.LLM_Management.llamacpp_observations import owns_llamacpp_listener
from tldw_chatbook.LLM_Management.llamacpp_profiles import LlamaCppTuning, _MANAGED_FLAGS
from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeCatalog, RuntimeRegistryError, RuntimeRepository
from tldw_chatbook.LLM_Management.snapshot_admission import model_part_paths

_EVIDENCE_UNAVAILABLE = (
    "Qualification needs a registered CPU launch with GPU layers 0, Flash attention "
    "off and verifiable tuning. Review the launch settings and Start again."
)
QUALIFICATION_VERBOSITY = "4"
_VERBOSITY_FLAGS = frozenset({"-lv", "--verbosity", "--log-verbosity"})
_LAUNCH_CHANGED = "The verified launch changed. Check the current connection again."
_TRANSPORT_FLAGS = frozenset(
    {"--api-key", "--api-key-file", "--api-prefix", "--ssl-key-file", "--ssl-cert-file"}
)
_TRANSPORT_ENV = frozenset(
    {
        "LLAMA_API_KEY",
        "LLAMA_ARG_API_KEY_FILE",
        "LLAMA_ARG_API_PREFIX",
        "LLAMA_ARG_SSL_KEY_FILE",
        "LLAMA_ARG_SSL_CERT_FILE",
        "LLAMA_ARG_HOST",
        "LLAMA_ARG_PORT",
    }
)
_TUNING_ENV = {
    "LLAMA_ARG_CTX_SIZE": "context_size",
    "LLAMA_ARG_N_GPU_LAYERS": "gpu_layers",
    "LLAMA_ARG_THREADS": "threads",
    "LLAMA_ARG_N_PARALLEL": "parallel",
    "LLAMA_ARG_FLASH_ATTN": "flash_attention",
    "LLAMA_ARG_CACHE_TYPE_K": "cache_type_k",
    "LLAMA_ARG_CACHE_TYPE_V": "cache_type_v",
    "LLAMA_ARG_BATCH": "batch_size",
    "LLAMA_ARG_UBATCH": "ubatch_size",
    "LLAMA_ARG_FIT": "fit",
    "LLAMA_ARG_DEVICE": "device",
}
_TUNING_FLAGS = {
    flag: name for name, aliases in _MANAGED_FLAGS.items() for flag in aliases
} | {"--fit": "fit", "-fit": "fit", "--device": "device", "-dev": "device"}
_UNOBSERVED_OVERRIDE_PREFIXES = (
    "LLAMA_",
    "GGML_",
    "MTMD_",
    "DYLD_",
    "LD_",
    "OMP_",
    "OPENBLAS_",
    "VECLIB_",
    "MKL_",
    "BLIS_",
)


@dataclass(frozen=True, slots=True)
class RuntimeQualificationLaunch:
    """Private evidence fixed before Start, including the exact model file identities."""

    model_path: Path = field(repr=False)
    model_source: Path = field(repr=False)
    model_files: tuple[tuple[Path, GGUFSourceIdentity], ...] = field(repr=False)
    tuning: LlamaCppTuning
    fit_off: bool
    no_projector: bool
    set_verbosity: bool

    def model_is_current(self) -> bool:
        try:
            return self.model_source.resolve(strict=True) == self.model_path and all(
                _stamp(path) == identity for path, identity in self.model_files
            )
        except (OSError, RuntimeError, ValueError):
            return False

    def model_digest(self, current: Callable[[], bool]) -> str:
        digests: list[tuple[int, str]] = []
        try:
            for path, expected in self.model_files:
                with open_local_gguf(path) as opened:
                    if opened.identity != expected:
                        raise ValueError("model identity changed")
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: opened.handle.read(1024 * 1024), b""):
                        if not current():
                            raise RuntimeRegistryError(_LAUNCH_CHANGED)
                        digest.update(chunk)
                    digests.append((expected.size_bytes, digest.hexdigest()))
        except (OSError, ValueError, GGUFPathError):
            raise RuntimeRegistryError(
                "The launched GGUF changed or is unavailable."
            ) from None
        if len(digests) == 1:
            return digests[0][1]
        # Same ordered shard identity as the snapshot compatibility contract.
        manifest = "".join(
            f"{part}:{size}:{digest}\n"
            for part, (size, digest) in enumerate(digests, start=1)
        )
        return hashlib.sha256(manifest.encode("ascii")).hexdigest()


def _stamp(path: Path) -> GGUFSourceIdentity:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("model file is not regular")
    return GGUFSourceIdentity(
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _explicit_tuning(
    args: tuple[str, ...], environment: Mapping[str, str]
) -> tuple[LlamaCppTuning, bool, bool, bool]:
    values = {}
    for name, value in environment.items():
        if name in _TUNING_ENV:
            values[_TUNING_ENV[name]] = value
        elif name not in _TRANSPORT_ENV and name.startswith(
            _UNOBSERVED_OVERRIDE_PREFIXES
        ):
            raise ValueError("unobserved launch environment")
    specified = set()
    no_projector = False
    explicit_verbosity = False
    tokens = iter(args)
    for token in tokens:
        flag, equals, inline = token.partition("=")
        flag = flag.replace("_", "-")
        if flag in {"--no-mmproj", "--no-mmproj-auto"} and not equals:
            no_projector = True
            continue
        if flag in _VERBOSITY_FLAGS:
            value = inline if equals else next(tokens, "")
            if explicit_verbosity or value != QUALIFICATION_VERBOSITY:
                raise ValueError("unsupported evidence verbosity")
            explicit_verbosity = True
            continue
        if flag not in _TUNING_FLAGS and flag not in _TRANSPORT_FLAGS:
            raise ValueError("unobserved launch option")
        name = _TUNING_FLAGS.get(flag, flag)
        value = inline if equals else next(tokens, "")
        if name in specified or not value or value.startswith("-"):
            raise ValueError("ambiguous launch option")
        specified.add(name)
        if flag not in _TRANSPORT_FLAGS:
            values[name] = value
    fit = values.pop("fit", None)
    if values.pop("device", "none") != "none" or fit not in (None, "off"):
        raise ValueError("backend or fit unknown")
    for name, value in values.items():
        if name not in {"cache_type_k", "cache_type_v", "flash_attention"}:
            if not value.isascii() or not value.isdecimal() or len(value) > 9:
                raise ValueError("invalid launch tuning")
            values[name] = int(value)
    tuning = LlamaCppTuning(**values)
    if tuning.gpu_layers != 0 or tuning.flash_attention != "off":
        raise ValueError("explicit CPU tuning required")
    return tuning, fit == "off", no_projector, not explicit_verbosity


def capture_qualification_launch(
    model_path: Path,
    args: tuple[str, ...],
    environment: Mapping[str, str],
) -> RuntimeQualificationLaunch | None:
    """Capture comparable launch settings and file identities without hashing at Start."""
    try:
        tuning, fit_off, no_projector, set_verbosity = _explicit_tuning(
            args, environment
        )
        selected = model_path.absolute()
        resolved = selected.resolve(strict=True)
        parts = model_part_paths(resolved, max_parts=256)
        return RuntimeQualificationLaunch(
            resolved,
            selected,
            tuple((path, _stamp(path)) for path in parts),
            tuning,
            fit_off,
            no_projector,
            set_verbosity,
        )
    except (OSError, RuntimeError, ValueError):
        return None


class QualificationSubmission:
    """Serialize an explicit Cancel with publication of the runtime receipt."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._cancelled = False
        self._published = False

    def is_cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def cancel(self) -> bool:
        """Cancel a pending request, or return false if its receipt was published."""
        with self._lock:
            if self._published:
                return False
            self._cancelled = True
            return True

    @contextmanager
    def publish(self) -> Iterator[None]:
        """Reserve this submission for an atomic publication."""
        with self._lock:
            if self._cancelled or self._published:
                raise RuntimeRegistryError(_LAUNCH_CHANGED)
            yield
            self._published = True


async def qualify_running_runtime(
    app: Any,
    claim: ServerLaunchClaim,
    owner: LlamaCppConnectionOwner,
    target: LlamaCppConnectionTarget,
    repository: RuntimeRepository,
    *,
    expected_revision: int,
    credential: str | None = None,
    is_current: Callable[[], bool] | None = None,
    submission: QualificationSubmission | None = None,
) -> RuntimeCatalog:
    """Persist a receipt only for the exact verified live, registered launch."""
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import QualificationContext, RuntimeQualificationReceipt

    launch = claim._qualification_launch
    resources = claim._runtime_resources
    ref = claim._runtime_ref
    if (
        launch is None
        or resources is None
        or ref is None
        or resources.runtime.ref != ref
        or claim._connection_url != target.base_url
        or target.runtime_owner != "lab_process"
    ):
        raise RuntimeRegistryError(_EVIDENCE_UNAVAILABLE)
    submission = submission if submission is not None else QualificationSubmission()
    marker = resources.runtime.marker

    def current() -> bool:
        return (
            not submission.is_cancelled()
            and (is_current is None or is_current())
            and owner.is_current(target)
            and snapshot_claim_is_live(app, claim)
        )

    @contextmanager
    def publish_receipt() -> Iterator[None]:
        # Match readiness's owner-to-lifecycle lock order. Hold them only for
        # the verdict and rename, after model/process and temp-file I/O.
        with (
            owner.qualification_target(target) as same_target,
            qualification_claim(app, claim) as running,
        ):
            if not same_target or not running:
                raise RuntimeRegistryError(_LAUNCH_CHANGED)
            if is_current is not None and not is_current():
                raise RuntimeRegistryError(_LAUNCH_CHANGED)
            with submission.publish():
                yield

    try:
        if not current():
            raise RuntimeRegistryError(_LAUNCH_CHANGED)
        sink = claim._diagnostics
        observed = sink.cpu_qualification_settings() if sink is not None else None
        if observed is None:
            raise RuntimeRegistryError(
                "The server did not report enough CPU and tuning evidence for qualification."
            )
        model_sha256 = await asyncio.to_thread(launch.model_digest, current)
        if not await asyncio.to_thread(launch.model_is_current):
            raise RuntimeRegistryError("The launched GGUF changed or is unavailable.")
        if not await asyncio.to_thread(owns_llamacpp_listener, marker, target.base_url):
            raise RuntimeRegistryError(
                "The exact runtime's listener could not be verified."
            )
        try:
            inference = await check_runtime_inference(
                target,
                expected_model_path=str(launch.model_source),
                credential=credential,
                current=current,
            )
        except RuntimeInferenceError as error:
            raise RuntimeRegistryError(str(error)) from None
        if not await asyncio.to_thread(owns_llamacpp_listener, marker, target.base_url):
            raise RuntimeRegistryError(
                "The exact runtime's listener changed during qualification."
            )
        settings = dict(observed)
        explicit = launch.tuning
        if (
            explicit.parallel not in (None, inference.slots)
            or any(
                getattr(explicit, name) not in (None, settings[name])
                for name in ("threads", "cache_type_k", "cache_type_v")
            )
            or sink.cpu_qualification_settings() != observed
        ):
            raise RuntimeRegistryError(
                "The server settings differ from the verified launch."
            )
        # Compare the resolved runtime values, as well as the requested inputs
        # whose backend implementation can affect the final context.
        state = {
            "version": 1,
            "host": (
                platform.system(),
                platform.mac_ver()[0] or platform.release(),
                platform.machine(),
            ),
            "backend": "cpu",
            "context_per_slot": inference.context_size,
            "slots": inference.slots,
            "tuning": settings,
            "requested_context": explicit.context_size,
            "requested_batch": explicit.batch_size,
            "requested_ubatch": explicit.ubatch_size,
            "fit_off": launch.fit_off,
            "no_projector": launch.no_projector,
        }
        settings_sha256 = hashlib.sha256(
            json.dumps(state, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        receipt = RuntimeQualificationReceipt(
            ref=ref,
            context=QualificationContext(
                model_sha256=model_sha256, settings_sha256=settings_sha256
            ),
            build=inference.build,
            context_tokens=inference.context_size,
            slots=inference.slots,
            claim_id=marker.claim_id,
        )
        return await asyncio.to_thread(
            repository.record_qualified,
            receipt,
            expected_revision=expected_revision,
            is_current=lambda: current() and launch.model_is_current(),
            publication_scope=publish_receipt,
        )
    except asyncio.CancelledError:
        submission.cancel()
        raise
