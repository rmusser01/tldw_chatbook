"""Construct the process-local Personal Context service once at composition."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable

from .key_protector import ProfileKeyProtector, ProfileLockedError
from .lifecycle import (
    PersonalContextLifecycleBusy,
    PersonalContextLifecycleError,
    PersonalContextPurgeFenced,
)
from .paths import get_personal_context_db_path
from .repository import (
    PersonalContextRepository,
    ProfileIntegrityError,
    RepositorySchemaError,
    profile_presence_hint,
)
from .service import PersonalContextService


def _profile_presence_hint(
    db_path: str | os.PathLike[str],
    *,
    receipt_passphrase_provider: Callable[[], str | None] | None = None,
) -> bool:
    """Inspect only unencrypted profile metadata without creating a database."""

    return profile_presence_hint(
        db_path, receipt_passphrase_provider=receipt_passphrase_provider
    )


def bootstrap_personal_context_service(
    *,
    db_path: str | os.PathLike[str] | None = None,
    key_protector: ProfileKeyProtector | None = None,
    recovery_integrity_key: bytes | None = None,
    expected_recovery_profile_id: str | None = None,
    receipt_passphrase_provider: Callable[[], str | None] | None = None,
) -> PersonalContextService:
    """Open an admitted installation or return a locked fail-closed facade.

    Does not provision, upgrade or repair the purge registry. Fresh installation
    setup must explicitly provision its durable namespace before this call.
    Receipt passphrase custody is independent of the content-key protector.
    """

    from .native_compatibility import (
        ProfileCompatibilityError,
        require_native_consumer,
        validate_native_consumers,
    )

    destination = db_path or get_personal_context_db_path()
    try:
        validate_native_consumers()
        require_native_consumer("bootstrap.bootstrap_personal_context_service")
    except ProfileCompatibilityError as exc:
        return PersonalContextService.locked(exc.reason_code, profile_present=False)

    try:
        repository = PersonalContextRepository(
            destination,
            key_protector=key_protector,
            recovery_integrity_key=recovery_integrity_key,
            expected_recovery_profile_id=expected_recovery_profile_id,
            receipt_passphrase_provider=receipt_passphrase_provider,
        )
        with repository._operation():
            if not repository.is_destroyed():
                compatibility = repository.read_compatibility()
                if compatibility is not None and compatibility.state != "legacy_v1":
                    raise ProfileCompatibilityError()
    except (
        PersonalContextLifecycleBusy,
        PersonalContextLifecycleError,
        PersonalContextPurgeFenced,
    ) as exc:
        # Admission failed: even a content-free canonical SQL probe is forbidden.
        return PersonalContextService.locked(exc.reason_code, profile_present=False)
    except ProfileLockedError as exc:
        return PersonalContextService.locked(
            getattr(exc, "reason_code", "profile_locked"),
            profile_present=_profile_presence_hint(
                destination, receipt_passphrase_provider=receipt_passphrase_provider
            ),
        )
    except RepositorySchemaError:
        return PersonalContextService.locked(
            "repository_schema_invalid",
            profile_present=_profile_presence_hint(
                destination, receipt_passphrase_provider=receipt_passphrase_provider
            ),
        )
    except ProfileIntegrityError:
        return PersonalContextService.locked(
            "profile_integrity_invalid",
            profile_present=_profile_presence_hint(
                destination, receipt_passphrase_provider=receipt_passphrase_provider
            ),
        )
    except (OSError, sqlite3.Error, TypeError, ValueError):
        # Input/path validation can fail before any admission has taken place.
        return PersonalContextService.locked(
            "repository_unavailable",
            profile_present=False,
        )
    return PersonalContextService(repository)


_NATIVE_ORDINARY_BOOTSTRAP = (
    bootstrap_personal_context_service,
    bootstrap_personal_context_service.__code__,
    bootstrap_personal_context_service.__defaults__,
    tuple((bootstrap_personal_context_service.__kwdefaults__ or {}).items()),
)

_NATIVE_ORDINARY_BOOTSTRAP_SOURCES = tuple(
    (name, globals()[name])
    for name in (
        "PersonalContextService",
        "PersonalContextRepository",
        "get_personal_context_db_path",
        "_profile_presence_hint",
    )
)
