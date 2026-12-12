"""Validation helpers for Sync v2 transport boundaries."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from tldw_chatbook.tldw_api import SyncV2Envelope


def is_valid_notes_note_payload(payload: dict[str, Any]) -> bool:
    """Check the companion server's version-1 note contract without rewriting Markdown."""
    if payload.keys() - {"title", "content", "conversation_id", "message_id"}:
        return False
    title = payload.get("title")
    content = payload.get("content")
    if not isinstance(title, str) or len(title) > 255 or not title.strip():
        return False
    if not isinstance(content, str) or not 0 < len(content) <= 5_000_000:
        return False
    return all(
        payload.get(field) is None or isinstance(payload[field], str)
        for field in ("conversation_id", "message_id")
    )


def normalize_pulled_notes_payload(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Read canonical Notes or the historical body alias without mutating hashed wire data."""
    if "body" in payload and "content" not in payload:
        payload = dict(payload)
        payload["content"] = payload.pop("body")
    return payload if is_valid_notes_note_payload(payload) else None


def validate_response_dataset_identity(
    *,
    dataset_id: str,
    response_dataset_id: Any,
    response_label: str,
) -> None:
    """Reject server responses whose dataset identity does not match the request."""

    if response_dataset_id is None:
        raise ValueError(f"Sync v2 {response_label} dataset_id is required")
    if str(response_dataset_id) != dataset_id:
        raise ValueError(
            f"Sync v2 {response_label} dataset_id must match requested dataset_id"
        )


def validate_pulled_response_scope(
    *,
    dataset_id: str,
    response_dataset_id: Any,
    envelopes: Iterable[SyncV2Envelope],
    domains: Iterable[str] | None = None,
    excluded_device_id: str | None = None,
) -> None:
    """Reject pulled Sync v2 data outside the requested dataset or domains."""

    validate_response_dataset_identity(
        dataset_id=dataset_id,
        response_dataset_id=response_dataset_id,
        response_label="pull response",
    )
    domain_set = {str(domain) for domain in domains or []}
    seen_ids: set[str] = set()
    for envelope in envelopes:
        if envelope.dataset_id != dataset_id:
            raise ValueError(
                "pulled Sync v2 envelope dataset_id must match requested dataset_id"
            )
        if excluded_device_id is not None and envelope.device_id == excluded_device_id:
            raise ValueError(
                "pulled Sync v2 envelope from own device is not allowed in incremental sync"
            )
        if domain_set and str(envelope.domain) not in domain_set:
            raise ValueError(
                "pulled Sync v2 envelope domain must be included in requested domains"
            )
        response_id = str(envelope.client_envelope_id)
        if response_id in seen_ids:
            raise ValueError(
                "pulled Sync v2 response contained duplicate client_envelope_id"
            )
        seen_ids.add(response_id)


def validate_pull_pagination_state(
    *,
    has_more: Any,
    next_cursor: Any,
    envelope_count: int = 0,
) -> None:
    """Reject pull pages that cannot be continued safely."""

    if bool(has_more) and not next_cursor:
        raise ValueError("Sync v2 pull response has_more requires next_cursor")
    if envelope_count > 0 and not next_cursor:
        raise ValueError("Sync v2 pull response with envelopes requires next_cursor")


def validate_push_response_scope(
    *,
    dataset_id: str,
    response_dataset_id: Any,
    submitted_client_envelope_ids: Iterable[str],
    accepted: Iterable[dict[str, Any]],
    rejected: Iterable[dict[str, Any]],
    conflicts: Iterable[dict[str, Any]],
) -> None:
    """Reject Sync v2 push responses that do not correspond to the submitted batch."""

    validate_response_dataset_identity(
        dataset_id=dataset_id,
        response_dataset_id=response_dataset_id,
        response_label="push response",
    )
    submitted_ids = {
        str(client_envelope_id) for client_envelope_id in submitted_client_envelope_ids
    }
    seen_ids: set[str] = set()
    for item in [*accepted, *rejected, *conflicts]:
        client_envelope_id = item.get("client_envelope_id")
        if not client_envelope_id or str(client_envelope_id) not in submitted_ids:
            raise ValueError(
                "Sync v2 push response referenced unknown client_envelope_id"
            )
        response_id = str(client_envelope_id)
        if response_id in seen_ids:
            raise ValueError(
                "Sync v2 push response contained duplicate client_envelope_id"
            )
        seen_ids.add(response_id)
    if seen_ids != submitted_ids:
        raise ValueError("Sync v2 push response omitted submitted client_envelope_id")


def validate_outgoing_envelope_scope(
    *,
    dataset_id: str,
    device_id: str,
    envelopes: Iterable[SyncV2Envelope],
    domains: Iterable[str],
) -> None:
    """Reject outgoing Sync v2 envelopes outside the active profile scope."""

    domain_set = {str(domain) for domain in domains}
    seen_ids: set[str] = set()
    for envelope in envelopes:
        if envelope.dataset_id != dataset_id:
            raise ValueError(
                "outgoing Sync v2 envelope dataset_id must match profile dataset_id"
            )
        if envelope.device_id != device_id:
            raise ValueError(
                "outgoing Sync v2 envelope device_id must match profile device_id"
            )
        if domain_set and str(envelope.domain) not in domain_set:
            raise ValueError(
                "outgoing Sync v2 envelope domain must be included in requested domains"
            )
        outgoing_id = str(envelope.client_envelope_id)
        if outgoing_id in seen_ids:
            raise ValueError(
                "outgoing Sync v2 batch contained duplicate client_envelope_id"
            )
        seen_ids.add(outgoing_id)
