"""Puts a Library probe in the test suite's sandbox profile, never the caller's.

Each probe in ``Helper_Scripts/library_*_probe.py`` imports this module after
it puts the repo root on ``sys.path`` and before any app import (TASK-41761,
TASK-43104). Run by hand without it, a probe opened and wrote the profile
under the caller's HOME.

The app resolves its profile from HOME (USERPROFILE on Windows) and
TLDW_CONFIG_PATH, and ignores XDG_DATA_HOME (Backup_Recovery/profile_paths.py).
The suite's bootstrap (``Tests/conftest.py``) points all of them, and
XDG_CONFIG_HOME/XDG_DATA_HOME, at a fresh sandbox it removes at exit, refuses
writes to the real profile, selects the null keyring and denies network
egress. This module drops what would hand the bootstrap a root that is not
fresh, and the XDG names it leaves; then it refuses to run when a profile path
resolves outside the sandbox.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

for _name in (
    "TLDW_TEST_CONFIG_ROOT",
    "TLDW_TEST_CONFIG_ROOT_OWNER",
    "PYTEST_XDIST_WORKER",
    "TLDW_TEST_REAL_KEYRING",
    "XDG_CACHE_HOME",
    "XDG_STATE_HOME",
):
    os.environ.pop(_name, None)
import Tests.conftest  # noqa: E402,F401
from tldw_chatbook.Backup_Recovery import profile_paths  # noqa: E402

_SANDBOX = Path(os.environ["TLDW_TEST_CONFIG_ROOT"]).resolve()
# The test app's own mkdtemp folders go with the sandbox.
tempfile.tempdir = str(_SANDBOX)
for _path in (
    Path.home(),
    profile_paths.effective_config_path(),
    profile_paths.default_config_path(),
    profile_paths.selected_default_base_data_dir(),
):
    if not _path.resolve().is_relative_to(_SANDBOX):
        raise SystemExit(f"refusing to run: {_path} is outside the probe's sandbox")
