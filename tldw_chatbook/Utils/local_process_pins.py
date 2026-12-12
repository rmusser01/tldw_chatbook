"""Path-free identity for a native child that can outlive its launcher."""

from __future__ import annotations

import hashlib
import os
import plistlib
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Annotated
from uuid import UUID, uuid4

import psutil
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_PID = Annotated[int, Field(gt=0)]
_BIRTH = Annotated[float, Field(gt=0, allow_inf_nan=False)]
_TOKEN = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


def canonical_uuid4(value: str) -> str:
    """Admit only a generated, canonical UUID suitable for a private basename."""
    identity = UUID(value)
    if str(identity) != value or identity.version != 4:
        raise ValueError("invalid generated identity")
    return value


@lru_cache(maxsize=1)
def _machine_boot() -> tuple[str | None, str | None]:
    """Read native boot and machine identities, returning unknown on refusal."""
    try:
        if sys.platform == "linux":
            machine = Path("/etc/machine-id").read_text(encoding="ascii").strip()
            boot = (
                Path("/proc/sys/kernel/random/boot_id")
                .read_text(encoding="ascii")
                .strip()
            )
        elif sys.platform == "darwin":
            boot = (
                subprocess.check_output(  # noqa: S603 - fixed native command
                    ("/usr/sbin/sysctl", "-n", "kern.bootsessionuuid"),
                    stderr=subprocess.DEVNULL,
                    timeout=1,
                )
                .decode("ascii")
                .strip()
            )
            platform = subprocess.check_output(  # noqa: S603 - fixed native command
                (
                    "/usr/sbin/ioreg",
                    "-a",
                    "-d",
                    "1",
                    "-r",
                    "-c",
                    "IOPlatformExpertDevice",
                ),
                stderr=subprocess.DEVNULL,
                timeout=1,
            )
            machine = plistlib.loads(platform)[0]["IOPlatformUUID"]
        else:
            return None, None
        if not machine:
            return None, None
        # Hash both native identifiers before recording them in private state.
        return (
            hashlib.sha256(machine.encode("ascii")).hexdigest(),
            hashlib.sha256(UUID(boot).bytes).hexdigest(),
        )
    except (
        OSError,
        subprocess.SubprocessError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
    ):
        return None, None


def _pid_namespace() -> str | None:
    if sys.platform != "linux":
        return "host"
    try:
        identity = Path("/proc/self/ns/pid").stat()
    except OSError:
        return None
    return f"{identity.st_dev}:{identity.st_ino}"


def _birth(pid: int) -> float | None:
    try:
        return psutil.Process(pid).create_time()
    except (psutil.Error, OSError):
        return None


def _identity_gone(pid: int, birth: float | None) -> bool:
    try:
        observed = psutil.Process(pid).create_time()
    except psutil.NoSuchProcess:
        return True
    except (psutil.Error, OSError):
        return False
    return birth is not None and observed != birth


def child_group_absent(pid: int) -> bool:
    """Check whether a POSIX session-leader child's group is gone."""
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:
        return False
    return False


class ProcessPin(BaseModel):
    """Write-ahead spawn intent and the observed birth of the exact child."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    claim_id: str
    boot_id: _TOKEN | None
    owner_pid: _PID
    owner_birth: _BIRTH | None
    child_pid: _PID | None = None
    child_birth: _BIRTH | None = None
    machine_id: _TOKEN | None = None
    pid_namespace: Annotated[str, Field(max_length=64)] | None = None

    _validate_id = field_validator("claim_id")(canonical_uuid4)

    @model_validator(mode="after")
    def _valid_child(self) -> ProcessPin:
        if self.child_pid is None and self.child_birth is not None:
            raise ValueError("child birth requires a process ID")
        return self

    @classmethod
    def begin(cls) -> ProcessPin:
        """Capture the owner before any child can be started."""
        machine_id, boot_id = _machine_boot()
        owner_pid = os.getpid()
        return cls(
            claim_id=str(uuid4()),
            boot_id=boot_id,
            machine_id=machine_id,
            owner_pid=owner_pid,
            owner_birth=_birth(owner_pid),
            pid_namespace=_pid_namespace(),
        )

    def with_child(self, pid: int) -> ProcessPin:
        """Bind a Popen child to the pre-existing intent."""
        return self.model_copy(update={"child_pid": pid, "child_birth": _birth(pid)})

    def can_retire(self) -> bool:
        """Prove absence without treating an unknown spawn outcome as death."""
        machine_id, boot_id = _machine_boot()
        if (
            self.machine_id is None
            or machine_id != self.machine_id
            or self.boot_id is None
            or boot_id is None
        ):
            return False
        if boot_id != self.boot_id:
            return True
        if (
            self.pid_namespace is None
            or self.pid_namespace != _pid_namespace()
            or not _identity_gone(self.owner_pid, self.owner_birth)
        ):
            return False
        return (
            self.child_pid is not None
            and _identity_gone(self.child_pid, self.child_birth)
            and child_group_absent(self.child_pid)
        )
