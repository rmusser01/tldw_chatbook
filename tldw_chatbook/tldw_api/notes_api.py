"""Canonical Notes writes and authenticated language negotiation for the client."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

import httpx

from .exceptions import APIConnectionError, APIResponseError, AuthenticationError
from .notes_workspace_schemas import NoteCreateRequest, NoteUpdateRequest

if TYPE_CHECKING:
    from .client import TLDWAPIClient


async def create_server_note(
    self: TLDWAPIClient, request_data: NoteCreateRequest
) -> Dict[str, Any]:
    payload = request_data.model_dump(
        exclude_none=True, exclude_defaults=True, mode="json"
    )
    if "content_language" in request_data.model_fields_set:
        payload["content_language"] = request_data.content_language
    return await self._request(
        "POST",
        "/api/v1/notes/",
        json_data=payload,
    )

async def update_server_note(
    self: TLDWAPIClient,
    note_id: str,
    request_data: NoteUpdateRequest,
    expected_version: int,
) -> Dict[str, Any]:
    return await self._request(
        "PUT",
        f"/api/v1/notes/{note_id}",
        json_data=request_data.model_dump(exclude_unset=True, mode="json"),
        headers={"expected-version": str(expected_version)},
    )

async def get_notes_language_capability(self: TLDWAPIClient) -> Any:
    """Fetch explicit authenticated portable-language support without stale caching."""
    from tldw_chatbook.Sync_Interop.sync_state import NotesLanguageCapability

    try:
        response = await self._request("GET", "/api/v1/notes/capabilities")
    except (
        APIConnectionError,
        APIResponseError,
        AuthenticationError,
        httpx.HTTPError,
    ) as exc:
        status = getattr(exc, "status_code", None)
        if status is None:
            status = getattr(getattr(exc, "response", None), "status_code", None)
        reason = (
            "authentication_required"
            if isinstance(exc, AuthenticationError)
            else (
                "unsupported_server"
                if status == 404
                else (
                    "authentication_required"
                    if status in {401, 403}
                    else "transport_unavailable"
                )
            )
        )
        return NotesLanguageCapability(False, reason)
    return NotesLanguageCapability.from_response(response)
