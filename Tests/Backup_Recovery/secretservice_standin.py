"""A stand-in for the OS keyring that a restarted process can load by name.

Select it with ``PYTHON_KEYRING_BACKEND=Tests.Backup_Recovery.secretservice_standin.Keyring``.
Chatbook accepts a backend by its module name, hence this file's name. The entries
are one JSON file in the (scratch) HOME, so every process of a test sees them.
"""

import json
from pathlib import Path

from keyring.backend import KeyringBackend

NAME = f"{__name__}.Keyring"


def entries() -> dict[str, dict[str, str]]:
    """Every stored value, by service and user name."""
    path = Path.home() / "standin-keyring.json"
    return json.loads(path.read_text()) if path.exists() else {}


class Keyring(KeyringBackend):
    priority = 5

    def get_password(self, service, username):
        return entries().get(service, {}).get(username)

    def set_password(self, service, username, password):
        self._write(service, username, password)

    def delete_password(self, service, username):
        self._write(service, username, None)

    def _write(self, service, username, password):
        stored = entries()
        users = stored.setdefault(service, {})
        if password is None:
            users.pop(username, None)
        else:
            users[username] = password
        path = Path.home() / "standin-keyring.json"
        path.write_text(json.dumps(stored))
        path.chmod(0o600)
