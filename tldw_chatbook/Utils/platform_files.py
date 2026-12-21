"""Explicitly imported filesystem/lock interface; never alters stdlib modules."""

import os as _os

__all__ = ["fcntl", "os"]

if _os.name == "nt":
    from .windows_files import WindowsLocks, WindowsOS

    os = WindowsOS()
    fcntl = WindowsLocks()
else:
    import fcntl

    os = _os


def supports_native_process_groups() -> bool:
    """Check the platform primitives needed for native process-tree custody.

    Qualifies POSIX process groups (``os.killpg``) and Windows Job Objects
    (``KILL_ON_JOB_CLOSE`` + ``ActiveProcesses == 0`` proof, TASK-48307 / ADR-427).
    """
    if _os.name == "posix" and hasattr(_os, "killpg"):
        return True
    if _os.name == "nt":
        from .process_tree import windows_job_object_available

        return windows_job_object_available()
    return False
