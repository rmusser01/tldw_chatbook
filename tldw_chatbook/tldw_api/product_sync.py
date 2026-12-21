"""Client operations for first-link capture, restore and product-owned files."""

from __future__ import annotations

import re
from collections.abc import AsyncIterable, Callable
from typing import Any
from urllib.parse import quote

import httpx

from .exceptions import APIConnectionError, APIResponseError
from .sync_schemas import (
    SyncV2AttachmentUploadRequest,
    SyncV2AttachmentUploadResponse,
    SyncV2ChatCapturePage,
    SyncV2ChatFrontier,
    SyncV2NotesFirstLinkCapturePage,
    SyncV2NotesFirstLinkCaptureRequest,
    SyncV2NotesFirstLinkInventoryPage,
    SyncV2ProfileBootstrapRequest,
    SyncV2RestoreManifestResponse,
)


_ORIGINALS = "/api/v1/sync/media/originals"
_UPLOADS = "/api/v1/sync/blob-uploads"
_LIBRARY_ROUTE = (
    r"/api/v1/sync/(?:reading(?:/content)?|personal-collections|prompts|owned-workspaces"
    r"|research-workspace-(?:sources|quick-notes|chat|chat-details|studio|studio-files))"
)
_LIBRARY_OPERATIONS = {
    "GET": _LIBRARY_ROUTE + r"/readiness",
    "PUT": _LIBRARY_ROUTE + r"/items/[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}",
    "POST": (
        _LIBRARY_ROUTE + r"/(?:enable|scan|ancestry)"
        r"|/api/v1/sync/research-workspace-(?:studio-files|chat-details)/(?:upload|download)"
    ),
}


def _upload_segment(value: str) -> str:
    """Keep the server's upload ID within a single non-navigation path segment."""
    if not isinstance(value, str) or value in ("", ".", "..") or "/" in value or "\\" in value:
        raise ValueError("Invalid upload ID")
    return quote(value, safe="")


class ProductSyncAPI:
    """Native product sync operations on an authenticated home connection."""

    async def get_sync_v2_notes_first_link_inventory(
        self, *, dataset_id: str, device_id: str, offset: int = 0, limit: int = 100
    ) -> SyncV2NotesFirstLinkInventoryPage:
        """Observe one page of Notes counts at the companion's Notes-only frontier."""
        if not dataset_id or not device_id or type(offset) is not int or offset < 0:
            raise ValueError(
                "Notes inventory requires an enrolled scope and a nonnegative offset"
            )
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Notes inventory page size must be between 1 and 100")
        response = await self._request(
            "GET",
            "/api/v1/sync/notes/first-link-inventory",
            params={
                "dataset_id": dataset_id,
                "device_id": device_id,
                "offset": offset,
                "limit": limit,
                "include_retired_cursor": True,
            },
        )
        return SyncV2NotesFirstLinkInventoryPage.model_validate(response)

    async def enable_sync_v2_chat_attachment_version(
        self, *, device_id: str, server_owner_user_id: str, dataset_id: str | None = None,
    ) -> None:
        """Approve the attachment adapter on the selected home or refresh an earlier device enrollment."""
        if (
            not isinstance(device_id, str)
            or not device_id
            or device_id in {".", ".."}
            or "/" in device_id
            or "\\" in device_id
            or not isinstance(server_owner_user_id, str)
            or not server_owner_user_id
        ):
            raise ValueError("Invalid enrolled device")
        if dataset_id is not None:
            profile = await self.bootstrap_sync_v2_profile(SyncV2ProfileBootstrapRequest(
                device_id=device_id, requested_domains=["chat.conversation", "chat.message"],
                supported_adapter_versions={"chat.message": [1, 2]},
                client_instance={"manual_product_dataset_id": dataset_id},
            ))
            if (
                profile.user_id != server_owner_user_id or profile.active_dataset_id != dataset_id
                or profile.device is None or profile.device.device_id != device_id or not profile.device.registered
                or profile.dataset is None or not profile.dataset.default_personal
                or profile.dataset.dataset_id != dataset_id or profile.dataset.encryption_policy != "server_trusted_v1"
            ):
                raise ValueError("Chat attachment enrollment could not be confirmed")
            return
        device = await self._request(
            "PATCH",
            f"/api/v1/sync/devices/{quote(device_id, safe='')}",
            json_data={
                "capabilities": {
                    "requested_domains": ["chat.conversation", "chat.message"],
                    "supported_adapter_versions": {"chat.message": [1, 2]},
                }
            },
        )
        if not isinstance(device, dict) or (
            device.get("device_id") != device_id
            or device.get("user_id") != server_owner_user_id
            or device.get("status") != "active"
        ):
            raise ValueError("Chat device registration could not be confirmed")
        capabilities = device.get("capabilities")
        versions = (
            capabilities.get("supported_adapter_versions")
            if isinstance(capabilities, dict)
            else None
        )
        supported = versions.get("chat.message") if isinstance(versions, dict) else None
        if not isinstance(supported, list) or not any(
            type(v) is int and v == 2 for v in supported
        ):
            raise ValueError("Chat attachment support could not be confirmed")

    async def get_sync_v2_chat_frontier(
        self, *, dataset_id: str, device_id: str, witness_cursor: int | None = None
    ) -> SyncV2ChatFrontier:
        """Observe the last accepted Chat change that this device must receive."""
        params: dict[str, Any] = {"dataset_id": dataset_id, "device_id": device_id}
        if witness_cursor is not None:
            params["witness_cursor"] = witness_cursor
        response = await self._request(
            "GET", "/api/v1/sync/chat/frontier", params=params
        )
        frontier = SyncV2ChatFrontier.model_validate(response)
        if (frontier.dataset_id, frontier.device_id) != (dataset_id, device_id):
            raise ValueError("Chat frontier returned a different home or device")
        return frontier

    async def capture_sync_v2_chat_first_link(
        self,
        *,
        dataset_id: str,
        device_id: str,
        phase: str,
        after_id: str | None = None,
        limit: int = 50,
    ) -> SyncV2ChatCapturePage:
        """Capture one page from the account's existing native Chat history."""
        if (
            phase not in ("conversations", "messages")
            or type(limit) is not int
            or not 1 <= limit <= 100
        ):
            raise ValueError("Invalid Chat capture page")
        response = await self._request(
            "POST",
            "/api/v1/sync/chat/first-link-capture",
            json_data=dict(
                dataset_id=dataset_id,
                device_id=device_id,
                phase=phase,
                after_id=after_id,
                limit=limit,
            ),
        )
        page = SyncV2ChatCapturePage.model_validate(response)
        if (
            (page.dataset_id, page.device_id) != (dataset_id, device_id)
            or sum(page.counts.model_dump().values()) > limit
            or page.scan_complete != (page.next_phase is None)
            or page.next_phase is None
            and page.next_after_id is not None
            or phase == "messages"
            and page.next_phase == "conversations"
            or page.next_phase == phase
            and (page.next_after_id is None or page.next_after_id == after_id)
        ):
            raise ValueError("Invalid continuation from the Chat home")
        return page

    async def capture_sync_v2_notes_first_link(
        self,
        *,
        dataset_id: str,
        device_id: str,
        after_note_id: str | None = None,
        limit: int = 50,
    ) -> SyncV2NotesFirstLinkCapturePage:
        """Publish one page of existing server Notes and return its capture outcomes."""
        request = SyncV2NotesFirstLinkCaptureRequest(
            dataset_id=dataset_id,
            device_id=device_id,
            after_note_id=after_note_id,
            limit=limit,
        )
        response = await self._request(
            "POST",
            "/api/v1/sync/notes/first-link-capture",
            params={"include_retired_cursor": True},
            json_data=request.model_dump(exclude_none=True),
        )
        page = SyncV2NotesFirstLinkCapturePage.model_validate(response)
        if (page.dataset_id, page.device_id) != (dataset_id, device_id):
            raise ValueError("Notes capture returned a different dataset or device")
        if page.counts.total > limit or (
            not page.scan_complete and page.counts.total != limit
        ):
            raise ValueError(
                "Notes capture row count does not match the requested page size"
            )
        # The product database orders these opaque IDs using its own collation.
        if not page.scan_complete and page.next_after_note_id == after_note_id:
            raise ValueError("Notes capture returned the same continuation key")
        return page

    async def get_sync_v2_restore_manifest(
        self,
        *,
        dataset_ids: list[str] | None = None,
        domains: list[str] | None = None,
    ) -> SyncV2RestoreManifestResponse:
        """Fetch metadata-only Sync v2 restore manifest records.

        Args:
            dataset_ids: Optional dataset IDs to include.
            domains: Optional domains to include.

        Returns:
            Parsed restore manifest response containing datasets, devices, counts, and filters.

        Raises:
            Exception: Propagates request failures and response validation errors.
        """

        response = await self._request(
            "GET",
            "/api/v1/sync/restore-manifest",
            params={"dataset_id": dataset_ids, "domain": domains},
        )
        return SyncV2RestoreManifestResponse.model_validate(response)

    async def exchange_sync_library(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Exchange JSON on the shared personal-library protocol only."""
        operation = _LIBRARY_OPERATIONS.get(method)
        if operation is None or not re.fullmatch(operation, path):
            raise ValueError("Unknown library sync operation")
        return await self._request(method, path, params=params, json_data=json_data)

    async def upload_sync_reading_copy(
        self,
        item_id: str,
        *,
        params: dict[str, Any],
        content: AsyncIterable[bytes],
        size: int,
    ) -> dict[str, Any]:
        """Stream a retained copy against the selected bookmark revision."""
        return await self._request(
            "PUT",
            f"/api/v1/sync/reading/content/items/{quote(item_id, safe='')}/bytes",
            params=params,
            raw_content=content,
            headers={
                "Content-Type": "application/octet-stream",
                "Content-Length": str(size),
            },
        )

    async def read_sync_reading_copy(
        self,
        item_id: str,
        *,
        params: dict[str, Any],
        size: int,
        check: Callable[[], None],
    ) -> bytes:
        """Bound a kept-copy download by the accepted descriptor's byte length."""
        return await self._read_sync_bytes(
            f"/api/v1/sync/reading/content/items/{quote(item_id, safe='')}/bytes",
            params=params,
            size=size,
            check=check,
        )

    async def get_sync_media_readiness(self, scope: dict[str, str]) -> dict[str, Any]:
        """Check the device selection and transfer limit without enabling sync."""
        return await self._request("GET", _ORIGINALS + "/readiness", params=scope)

    async def enable_sync_media_originals(
        self, scope: dict[str, str]
    ) -> dict[str, Any]:
        """Record the device's explicit consent to sync managed originals."""
        return await self._request("POST", _ORIGINALS + "/enable", json_data=scope)

    async def list_sync_media_originals(
        self,
        scope: dict[str, str],
        *,
        after: int,
        limit: int,
    ) -> dict[str, Any]:
        """Fetch one page of the managed media inventory."""
        return await self._request(
            "GET", _ORIGINALS, params={**scope, "after": after, "limit": limit}
        )

    async def put_sync_media_original(
        self,
        media_uuid: str,
        body: dict[str, Any],
    ) -> dict[str, Any]:
        """Publish a conditional update to one managed original."""
        return await self._request(
            "PUT", f"{_ORIGINALS}/{quote(media_uuid, safe='')}", json_data=body
        )

    async def capture_sync_media_original(self, body: dict[str, Any]) -> dict[str, Any]:
        """Capture the selected version of a managed original."""
        return await self._request("POST", _ORIGINALS + "/capture", json_data=body)

    async def start_sync_blob_upload(self, body: dict[str, Any]) -> dict[str, Any]:
        """Open or resume a product-owned blob upload."""
        return await self._request("POST", _UPLOADS, json_data=body)

    async def put_sync_blob_chunk(
        self,
        upload_id: str,
        index: int,
        content: bytes,
        *,
        dataset_id: str,
        offset_bytes: int,
        chunk_hash: str,
    ) -> dict[str, Any]:
        """Send a single missing chunk at the declared offset."""
        if type(index) is not int or index < 0:
            raise ValueError("Invalid chunk index")
        return await self._request(
            "PUT",
            f"{_UPLOADS}/{_upload_segment(upload_id)}/chunks/{index}",
            raw_content=content,
            headers={"Content-Type": "application/octet-stream"},
            params={
                "dataset_id": dataset_id,
                "offset_bytes": offset_bytes,
                "chunk_hash": chunk_hash,
            },
        )

    async def complete_sync_blob_upload(
        self,
        upload_id: str,
        *,
        dataset_id: str,
    ) -> dict[str, Any]:
        """Finalize a resumable upload in its enrolled dataset."""
        return await self._request(
            "POST",
            f"{_UPLOADS}/{_upload_segment(upload_id)}/complete",
            params={"dataset_id": dataset_id},
        )

    async def get_sync_blob_manifest(
        self,
        attachment_id: str,
        *,
        dataset_id: str,
        chunk_size: int,
    ) -> dict[str, Any]:
        """Request the chunk manifest for a product-owned file."""
        return await self._request(
            "GET",
            f"/api/v1/sync/attachments/{quote(attachment_id, safe='')}/manifest",
            params={"dataset_id": dataset_id, "chunk_size": chunk_size},
        )

    async def read_sync_blob_chunk(
        self, attachment_id: str, *, dataset_id: str, offset: int, size: int
    ) -> bytes:
        """Read at most one verified manifest range from the selected home."""
        endpoint = f"/api/v1/sync/attachments/{quote(attachment_id, safe='')}"
        if type(offset) is not int or offset < 0 or type(size) is not int or size <= 0:
            raise ValueError("Invalid attachment range")
        params = {"dataset_id": dataset_id, "offset": offset, "size": size}
        return await self._read_sync_bytes(endpoint, params=params, size=size)

    async def _read_sync_bytes(
        self, endpoint: str, *, params: dict, size: int, check=None
    ) -> bytes:
        """Stream at most the authenticated owner's declared length."""
        from .client import _reject_unsafe_endpoint

        endpoint = _reject_unsafe_endpoint(endpoint)
        client = await self._get_client()
        try:
            async with client.stream(
                "GET", endpoint, params=params, headers={"Accept-Encoding": "identity"}
            ) as response:
                await self._raise_if_redirected(response, endpoint)
                if response.is_error:
                    raise APIResponseError(
                        response.status_code, "Attachment range unavailable"
                    )
                response.raise_for_status()
                if (
                    response.headers.get("content-encoding", "identity").lower()
                    != "identity"
                ):
                    raise ValueError("The home encoded a raw attachment range")
                data = bytearray()
                async for block in response.aiter_bytes(
                    chunk_size=min(64 * 1024, max(1, size))
                ):
                    if check is not None:
                        check()
                    if len(data) + len(block) > size:
                        raise ValueError(
                            "Attachment range exceeded its declared length"
                        )
                    data.extend(block)
                if len(data) != size:
                    raise ValueError("Incomplete attachment range")
                return bytes(data)
        except httpx.RequestError as error:
            raise APIConnectionError("Could not read the attachment range") from error

    async def upload_sync_v2_attachment(
        self,
        request_data: SyncV2AttachmentUploadRequest,
    ) -> SyncV2AttachmentUploadResponse:
        """Upload encrypted Sync v2 attachment metadata to the server.

        Args:
            request_data: Attachment upload request containing dataset, domain,
                entity, encrypted payload, size, and hash metadata.

        Returns:
            Parsed attachment upload response with storage/deduplication status.

        Raises:
            Exception: Propagates request failures and response validation errors.
        """

        response = await self._request(
            "POST",
            "/api/v1/sync/attachments",
            json_data=request_data.model_dump(mode="json", exclude_none=True),
        )
        return SyncV2AttachmentUploadResponse.model_validate(response)
