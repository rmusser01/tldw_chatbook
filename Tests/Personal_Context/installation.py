"""Explicit fresh installation setup for existing content-behavior tests.

Purge admission tests use the production constructor directly. This factory
creates a real durable registry first; it never disables owner admission.
"""

from pathlib import Path

from tldw_chatbook.Personal_Context.interview_draft_repository import (
    InterviewDraftRepository,
)
from tldw_chatbook.Personal_Context.purge_models import PersonalContextOwner
from tldw_chatbook.Personal_Context.purge_registry import (
    open_purge_registry,
    provision_purge_registry,
)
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


class ProvisionedInterviewDraftRepository(InterviewDraftRepository):
    """Content tests use real registry admission with a fixed identity double."""

    def __init__(self, db_path, **kwargs):
        if db_path is not None:
            canonical = Path(db_path).with_name("personal_context.db")
            prepare_installation(canonical)
            registry = open_purge_registry(
                data_dir=canonical.parent,
                canonical_db_path=canonical,
                passphrase_provider=receipt_passphrase,
            )
            kwargs.update(
                owner=PersonalContextOwner(str(canonical), "test-draft-owner"),
                generation=0,
                lifecycle=registry.lifecycle,
                identity_provider=lambda: ("test-draft-owner", 0),
            )
        super().__init__(db_path, **kwargs)
