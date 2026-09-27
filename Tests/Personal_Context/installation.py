"""Explicit fresh installation setup for existing content-behavior tests.

Purge admission tests use the production constructor directly. This factory
creates a real durable registry first; it never disables owner admission.
"""

from pathlib import Path

from tldw_chatbook.Personal_Context.purge_registry import provision_purge_registry
from tldw_chatbook.Personal_Context.repository import PersonalContextRepository
from tldw_chatbook.Utils.private_paths import secure_private_directory


def receipt_passphrase() -> str:
    return "disposable-test-receipt-passphrase"


def prepare_installation(db_path) -> None:
    """Provision only a new disposable test installation, not existing content."""

    path = Path(db_path)
    if not (path.parent / "tldw_chatbook_sync_state.db").exists():
        secure_private_directory(
            path.parent, create=True, application_owned=True, synchronize_parents=True
        )
        provision_purge_registry(
            data_dir=path.parent,
            canonical_db_path=path,
            passphrase_provider=receipt_passphrase,
        )


class ProvisionedPersonalContextRepository(PersonalContextRepository):
    """Real repository with explicit test-only installation setup before open."""

    def __init__(self, db_path, **kwargs):
        prepare_installation(db_path)
        kwargs.setdefault("receipt_passphrase_provider", receipt_passphrase)
        super().__init__(db_path, **kwargs)
