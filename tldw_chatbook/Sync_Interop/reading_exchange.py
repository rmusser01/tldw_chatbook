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
    validate_bookmark,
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
            return await self.client.exchange_sync_library(
                method, path, params=params, json_data=json
            )
        except APIResponseError as exc:
            if exc.status_code == 409:
                raise ReadingConflict() from None
            raise


async def _apply_versioned_record(
    owner, transport, protocol, scope, obj, head, record, check
):
    """A restored home can advance down a different history before this device reconnects."""
    route = protocol.ROUTE
    prior = owner.acknowledged_head(obj)
    descends = False
    if prior is not None and prior != head:
        expected = {"id": obj, "head": head, "ancestor": prior}
        check()
        proof = await transport.request(
            "POST", route + "/ancestry", json={**scope, **expected}
        )
        check()
        check_scope(proof, scope)
        if (
            any(proof.get(k) != v for k, v in expected.items())
            or type(proof.get("descends")) is not bool
        ):
            raise ValueError(
                "The collection history reply did not match the scanned version"
            )
        descends = proof["descends"]
    kwargs = {}
    if prior != head and record and hasattr(protocol, "download_files"):
        kwargs["files"] = await protocol.download_files(
            transport, scope, obj, head, record, check
        )
    return owner.apply(obj, head, record, lineage=(prior, descends), **kwargs)


async def exchange(
    owner,
    transport,
    *,
    dataset_id: str,
    device_id: str,
    owner_epoch: str,
    check,
    content: bool = False,
    review_bookmarks: bool = False,
    protocol=None,
):
    """Replay immutable writes, then scan the home, including conflicted rows for review."""
    route, validate, fingerprint = ROUTE, validate_bookmark, bookmark_hash
    if protocol is not None:
        route, validate, fingerprint = (
            protocol.ROUTE,
            protocol.validate_record,
            protocol.fingerprint,
        )
    elif content:
        from .reading_content_contract import (
            ROUTE as content_route,
            content_hash,
            validate_content,
        )

        route, validate, fingerprint = content_route, validate_content, content_hash
    identity = {"dataset_id": dataset_id, "device_id": device_id}
    scope = {**identity, "owner_epoch": portable_id(owner_epoch)}
    result = ReadingResult()
    held_ids = set()
    untransferred = {}
    unchanged_page = getattr(owner, "unchanged_page", None)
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
        unchanged = (
            unchanged_page([(uid, None, None) for uid in local_ids])
            if unchanged_page
            else set()
        )
        for local_id in local_ids:
            if local_id in unchanged:
                continue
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
                expected_hash = fingerprint(payload["record"])
                if hasattr(protocol, "upload_files"):
                    await protocol.upload_files(owner, transport, scope, request, check)
                check()
                reply = await transport.request(
                    "PUT", f"{route}/items/{obj}", json={**scope, **payload}
                )
                check()
                check_scope(reply, scope)
                returned, head, record = read_item(reply, validate=validate)
                if (
                    returned != obj
                    or record is None
                    or fingerprint(record) != expected_hash
                ):
                    raise ValueError(
                        "Home did not acknowledge the staged Reading List item"
                    )
                if content and record["kind"] == "kept_copy":
                    from .reading_copies import ReadingCopyChanged, upload_kept_copy

                    try:
                        await upload_kept_copy(
                            owner, transport.client, scope, obj, head, record, check
                        )
                    except ReadingBookmarkHold as hold:
                        # The home retained this descriptor. Its echo must not turn
                        # a retryable byte transfer into an independent-edit decision.
                        untransferred[obj] = (head, expected_hash)
                        held_ids.add(obj)
                        if isinstance(hold, ReadingCopyChanged):
                            # Metadata was accepted but the native store now owns a
                            # verified replacement. Its next write is based on this
                            # accepted head. This attempt does not count as sent.
                            owner.acknowledge(request, head)
                        raise
                    check()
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
                    "GET", route + "/readiness", params=identity
                )
                check()
                check_scope(readiness, scope)
                if readiness.get("selected") is not True:
                    raise ValueError("Reading List selection has changed") from None
                rejected = getattr(owner, "rejected", None)
                if rejected is not None:
                    rejected(request)
                held_ids.add(obj)
                result.held += 1
        after = local_ids[-1]

    cursor = None
    cursors = set()
    scanned = set()
    while True:
        check()
        page = await transport.request(
            "POST",
            route + "/scan",
            json={
                **(scope if content or protocol is not None else identity),
                "after": cursor,
                "limit": 100,
            },
        )
        check()
        items, cursor, held = read_page(
            page, scope, after=cursor, limit=100, validate=validate
        )
        if (
            cursor is not None
            and cursor in cursors
            or any(obj in scanned for obj, _, _ in items)
        ):
            raise ValueError("Home repeated a Reading List page")
        result.home_local_only += held
        unchanged = unchanged_page(items) if unchanged_page and items else set()
        for obj, head, record in items:
            scanned.add(obj)
            if obj in unchanged:
                continue
            if (
                obj in untransferred
                and record is not None
                and untransferred[obj] == (head, fingerprint(record))
            ):
                continue
            if (
                obj in held_ids
                and record is not None
                and not (content or review_bookmarks or protocol is not None)
            ):
                continue
            check()
            try:
                if protocol is not None:
                    status = await _apply_versioned_record(
                        owner, transport, protocol, scope, obj, head, record, check
                    )
                else:
                    status = owner.apply(obj, head, record)
                if content and status == "needs_bytes":
                    from .reading_copies import receive_kept_copy

                    status = await receive_kept_copy(
                        owner, transport.client, scope, obj, head, record, check
                    )
                    check()
                if review_bookmarks and status == "held" and record is not None:
                    owner.remember_review(obj, head, record)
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
            if protocol is not None and not result.home_local_only:
                missing = owner.review_missing(scanned)
                result.held += len(missing - held_ids)
            return result
        cursors.add(cursor)
