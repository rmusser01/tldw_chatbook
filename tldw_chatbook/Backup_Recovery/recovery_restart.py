"""A fixed fresh-process handoff to the existing recovery-only interface."""

from __future__ import annotations

import subprocess  # nosec B404 - fixed interpreter and separate argument values.
import sys
from dataclasses import dataclass
from pathlib import Path

from tldw_chatbook.Utils.platform_files import os


@dataclass(frozen=True)
class RecoveryRestart:
    """Nonsecret convenience hints; the child must inspect and review again."""

    archive: Path | None
    target_config: Path
    recovery_copies: bool = False

    def __post_init__(self) -> None:
        if type(self.recovery_copies) is not bool:
            raise ValueError("invalid_recovery_restart")
        paths = (self.target_config,) + ((self.archive,) if self.archive else ())
        if any(
            not isinstance(path, Path) or not path.is_absolute() or ".." in path.parts
            for path in paths
        ):
            raise ValueError("invalid_recovery_restart")


_ENTRY = (
    "import sys; from pathlib import Path; "
    "from tldw_chatbook.Backup_Recovery.recovery_restart import RecoveryRestart; "
    "from tldw_chatbook.Backup_Recovery.launcher import minimal_recovery; "
    "\nif sys.argv[3] not in ('inspect', 'copies'): raise ValueError('invalid_recovery_restart')\n"
    "raise SystemExit(minimal_recovery('replacement_requested', "
    "restart_request=RecoveryRestart(Path(sys.argv[1]) if sys.argv[1] else None, "
    "Path(sys.argv[2]), recovery_copies=sys.argv[3]=='copies')))"
)


def restart(request: RecoveryRestart) -> None:
    """Replace the successfully stopped normal app with a clean interpreter."""
    from .isolated_restore import _recovery_launch_environment

    if type(request) is not RecoveryRestart:
        raise ValueError("invalid_recovery_restart")
    if "tldw_chatbook.Utils.shell_quiet_start" in sys.modules or any(
        os.environ.get(k, "").strip()
        for k in (
            "CHATBOOK_SHELL_START_HIDDEN",
            "CHATBOOK_SHELL_START_LOG",
            "CHATBOOK_SHELL_PID",
        )
    ):
        from tldw_chatbook.Utils.shell_quiet_start import (
            EXIT_RECOVERY_RESTART_REQUESTED,
            dispatch_shell_recovery_restart,
        )

        if dispatch_shell_recovery_restart(request):
            # ADR-385 Rule 2: under a parent shell, let the shell launch the fresh
            # recovery process rather than spawning a detached child or exec'ing
            # over the host behind the shell's back.
            raise SystemExit(EXIT_RECOVERY_RESTART_REQUESTED)

    # Fixed interpreter and code; reviewed path hints are separate argv values.
    argv = [
        sys.executable,
        "-P",
        "-c",
        _ENTRY,
        str(request.archive) if request.archive else "",
        str(request.target_config),
        "copies" if request.recovery_copies else "inspect",
    ]
    environment = {
        k: v
        for k, v in _recovery_launch_environment().items()
        if not k.startswith(("CHATBOOK_CANVAS_CONTROL_", "CHATBOOK_SHELL_"))
    }
    if os.name == "nt":
        # CreateProcess supplies argv quoting without UCRT execve's environment
        # construction. Forward only standard handles, then release this
        # process's native leases by exiting rather than waiting on the child.
        _child = subprocess.Popen(  # nosec B603 - fixed interpreter, no shell.
            argv, env=environment, stdin=0, stdout=1, stderr=2, close_fds=True
        )
        os._exit(0)
    os.execve(sys.executable, argv, environment)  # nosec B606
