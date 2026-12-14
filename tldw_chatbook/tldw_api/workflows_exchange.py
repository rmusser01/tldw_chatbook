"""Private workflow definition HTTP exchange helpers for TldwAPIClient."""

from __future__ import annotations

import json
from typing import Any

import httpx

from .exceptions import APIConnectionError, APIResponseError


async def workflow_definition_response(
    api_client: Any,
    *,
    expected_user: str | None = None,
    definition_id: int | None = None,
    publication: str | None = None,
) -> bytes:
    """Read identity, list, detail, or create a private definition.

    Returns bounded JSON bytes so the caller can retain exact JSON numbers.
    """
    endpoint = "/api/v1/workflows"
    if expected_user is None:
        if definition_id is not None or publication is not None:
            raise ValueError("Workflow exchange requires an authenticated user")
        endpoint += "/auth/check"
    elif definition_id is not None:
        if (
            type(definition_id) is not int
            or definition_id < 1
            or publication is not None
        ):
            raise ValueError("Invalid workflow detail request")
        endpoint += f"/{definition_id}"
    headers = {"Accept-Encoding": "identity"}
    if expected_user is not None:
        headers["X-TLDW-Expected-User-ID"] = expected_user
    if publication is not None:
        headers["Content-Type"] = "application/json"
    client = await api_client._get_client()
    try:
        async with client.stream(
            "POST" if publication is not None else "GET",
            endpoint,
            headers=headers,
            content=publication,
        ) as response:
            await api_client._raise_if_redirected(response, endpoint)
            if (
                response.is_success
                and publication is not None
                and response.status_code != 201
            ):
                raise APIResponseError(
                    response.status_code, "Missing workflow create receipt"
                )
            if (
                response.headers.get("Content-Encoding", "identity").lower()
                != "identity"
            ):
                raise APIResponseError(
                    response.status_code, "Unexpected workflow response encoding"
                )
            body = bytearray()
            async for chunk in response.aiter_bytes(chunk_size=65536):
                body.extend(chunk)
                if len(body) > 2 * 1024 * 1024:
                    raise APIResponseError(
                        response.status_code, "Workflow response is too large"
                    )
            if not response.is_success:
                # The exchange only consumes the status and known collision detail.
                try:
                    error = json.loads(body)
                    detail = (
                        error.get("detail") if isinstance(error, dict) else None
                    )
                except (ValueError, RecursionError):
                    detail = None
                raise APIResponseError(
                    response.status_code,
                    "Workflow request refused",
                    {"detail": detail},
                )
            return bytes(body)
    except httpx.RequestError:
        raise APIConnectionError("Workflow server connection failed") from None
