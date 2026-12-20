"""Client operations for first-link capture, restore and product-owned files."""

from __future__ import annotations

from collections.abc import AsyncIterable
from typing import Any, Literal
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


class ProductSyncAPI:
    """Native product sync operations on an authenticated home connection."""

    async def request_product_sync(
        self,
        method: Literal["GET", "POST", "PUT"],
        endpoint: str,
        *,
        params: dict[str, Any] | None = None,
        json_data: dict[str, Any] | None = None,
        raw_content: bytes | AsyncIterable[bytes] | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Exchange product metadata or upload bytes within the Sync API."""
        if method not in ("GET", "POST", "PUT") or not endpoint.startswith("/api/v1/sync/"):
            raise ValueError("Invalid product sync operation")
        return await self._request(
            method, endpoint, params=params, json_data=json_data,
            raw_content=raw_content, headers=headers,
        )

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
