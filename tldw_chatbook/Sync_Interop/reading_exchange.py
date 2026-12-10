"""Manual exchange between two bound native Reading List owners."""

from __future__ import annotations

from dataclasses import dataclass

from .reading_contract import (
    ROUTE,
    ReadingBookmarkHold,
    bookmark_hash,
    check_scope,
    portable_id,
    read_item,
    read_page,
)


class ReadingConflict(RuntimeError):
    """The home declined one conditional bookmark write."""


@dataclass
class ReadingResult:
    sent: int = 0
    received: int = 0
    held: int = 0
    home_local_only: int = 0


class ReadingTransport:
    def __init__(self, api_client):
        self.client = api_client

    async def request(self, method, path, *, params=None, json=None):
        from ..tldw_api.exceptions import APIResponseError

        try:
            return await self.client._request(
                method, path, params=params, json_data=json
            )
        except APIResponseError as exc:
            if exc.status_code == 409:
                raise ReadingConflict() from None
            raise


async def exchange(
    owner, transport, *, dataset_id: str, device_id: str, owner_epoch: str, check
):
    """Replay frozen writes, then scan the complete home. SQLite receipts survive restarts."""
    identity = {"dataset_id": dataset_id, "device_id": device_id}
    scope = {**identity, "owner_epoch": portable_id(owner_epoch)}
    result = ReadingResult()
    held_ids = set()
    after = ""
    while True:
        check()
        local_ids = owner.local_page(after, 100)
        if not local_ids:
            break
        if (
            len(local_ids) > 100
            or local_ids != sorted(set(local_ids))
            or local_ids[0] <= after
        ):
            raise ValueError("Invalid local Reading List page")
        for local_id in local_ids:
            check()
            try:
                request = owner.outgoing(local_id)
                if request is None:
                    continue
                obj = portable_id(request["id"])
                payload = {
                    key: request[key]
                    for key in ("expected_head", "mutation_id", "record")
                }
                expected_hash = bookmark_hash(payload["record"])
                check()
                reply = await transport.request(
                    "PUT", f"{ROUTE}/items/{obj}", json={**scope, **payload}
                )
                check()
                check_scope(reply, scope)
                returned, head, record = read_item(reply)
                if (
                    returned != obj
                    or record is None
                    or bookmark_hash(record) != expected_hash
                ):
                    raise ValueError("Home did not acknowledge the staged bookmark")
                owner.acknowledge(request, head)
                result.sent += 1
            except ReadingBookmarkHold as hold:
                if hold.portable_id is not None:
                    held_ids.add(hold.portable_id)
                result.held += 1
            except ReadingConflict:
                # A changed or deselected home also revokes authority to continue.
                check()
                readiness = await transport.request(
                    "GET", ROUTE + "/readiness", params=identity
                )
                check()
                check_scope(readiness, scope)
                if readiness.get("selected") is not True:
                    raise ValueError("Reading List selection has changed") from None
                held_ids.add(obj)
                result.held += 1
        after = local_ids[-1]

    cursor = None
    cursors = set()
    scanned = set()
    while True:
        check()
        page = await transport.request(
            "POST", ROUTE + "/scan", json={**identity, "after": cursor, "limit": 100}
        )
        check()
        items, cursor, held = read_page(page, scope, after=cursor, limit=100)
        if (
            cursor is not None
            and cursor in cursors
            or any(obj in scanned for obj, _, _ in items)
        ):
            raise ValueError("Home repeated a Reading List page")
        result.home_local_only += held
        for obj, head, record in items:
            scanned.add(obj)
            if obj in held_ids and record is not None:
                continue
            check()
            try:
                status = owner.apply(obj, head, record)
            except ReadingBookmarkHold:
                status = "held"
            if status == "applied":
                result.received += 1
            elif status == "held":
                result.held += int(obj not in held_ids)
            elif status != "unchanged":
                raise ValueError("Unknown Reading List apply result")
        if cursor is None:
            check()
            return result
        cursors.add(cursor)
