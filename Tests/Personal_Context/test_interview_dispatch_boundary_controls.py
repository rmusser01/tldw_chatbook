"""Capture and configured-adapter malformed-source refusals remain bounded."""

from __future__ import annotations

from dataclasses import replace

import pytest

from Tests.Personal_Context.test_interview_dispatch_authority import (
    canonical as _canonical,
)
from Tests.Personal_Context.test_interview_dispatch_authority import (
    installation as _installation,
)
from Tests.Personal_Context.test_interview_dispatch_authority import (
    record_factory as _record_factory,
)
from Tests.Personal_Context.test_interview_dispatch_authority import (
    selected,
)
from Tests.Personal_Context.test_purge_interview_dispatch import answer, provider
from Tests.Personal_Context.test_purge_snapshot_identity import reference
from tldw_chatbook.Personal_Context.interview_provider import InterviewProviderError
from tldw_chatbook.Personal_Context.key_protector import ProfileLockedError

canonical = _canonical
installation = _installation
record_factory = _record_factory
pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.parametrize("change", ["profile", "path"])
def test_capture_does_not_replace_original_foreign_owner(canonical, change):
    repository, service, _registry, _protector, record = canonical
    identity = reference(repository)
    owner = replace(
        identity.owner,
        **(
            {"profile_id": "foreign-profile"}
            if change == "profile"
            else {"canonical_db_path": str(repository.db_path.with_name("foreign.db"))}
        ),
    )
    with pytest.raises(
        ProfileLockedError, match="personal_context_dispatch_owner_invalid"
    ):
        service.capture_interview_dispatch_reference(
            scope_id=record.scope_id,
            audience="personal",
            owner=owner,
            generation=identity.generation,
            existing_records=(record,),
        )


@pytest.mark.parametrize("change", ["mutable", "untyped", "profile", "scope"])
def test_capture_rejects_noncanonical_selected_source(canonical, change):
    repository, service, _registry, _protector, record = canonical
    identity = reference(repository)
    source = {
        "mutable": [record],
        "untyped": (object(),),
        "profile": (record.model_copy(update={"profile_id": "foreign-profile"}),),
        "scope": (record.model_copy(update={"scope_id": "foreign-scope"}),),
    }[change]
    with pytest.raises(ValueError, match="personal_context_dispatch_records_invalid"):
        service.capture_interview_dispatch_reference(
            scope_id=record.scope_id,
            audience="personal",
            owner=identity.owner,
            generation=identity.generation,
            existing_records=source,
        )


def test_configured_adapter_refuses_malformed_expiry_before_serialization(
    canonical, monkeypatch
):
    captured, calls, serialized = selected(canonical), [], []
    malformed = captured.existing_records[0].model_copy(
        update={"expires_at": "bad-expiry"}
    )
    original_dump = type(malformed).model_dump

    def tracked_dump(record, *args, **kwargs):
        serialized.append(record.record_id)
        return original_dump(record, *args, **kwargs)

    monkeypatch.setattr(type(malformed), "model_dump", tracked_dump)
    with pytest.raises(InterviewProviderError, match="personal_context_unavailable"):
        provider(canonical[0], lambda **kw: calls.append(kw) or answer()).next_question(
            replace(captured, existing_records=(malformed,))
        )
    assert calls == []
    assert serialized == []
