"""Private, bounded wire records for the Notes permanent-deletion protocol."""

from __future__ import annotations

from typing import Annotated, Literal
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field, model_validator

Identifier = Annotated[str, Field(min_length=1, max_length=256)]
Sequence = Annotated[int, Field(ge=0)]
Positive = Annotated[int, Field(gt=0)]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class PurgeScope(_Record):
    authority_id: Identifier
    owner_id: Identifier
    dataset_id: Identifier
    dataset_generation: Identifier


class Identity(_Record):
    note_id: Identifier
    incarnation_id: Identifier


class Head(_Record):
    server_cursor: Positive
    object_revision: Positive
    object_hash: Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]


class Selection(Identity):
    expected_head: Head
    include_active_copies: bool


class BackupRetention(_Record):
    kind: Identifier = Field(alias="class")
    state: Identifier
    expires_by: Identifier | None


class PreviewRequest(_Record):
    scope: PurgeScope
    origin_device_id: Identifier
    items: list[Selection] = Field(min_length=1, max_length=100)


class Preview(PreviewRequest):
    plan_id: Identifier
    consent_id: Identifier
    expires_at: Identifier
    membership_revision: Sequence
    retention_revision: Sequence
    dependent_counts: dict[Identifier, Sequence] = Field(max_length=100)
    backups: list[BackupRetention] = Field(min_length=1, max_length=100)


class Barrier(_Record):
    scope: PurgeScope
    purge_id: Identifier
    barrier_sequence: Positive
    items: list[Identity] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def unique_identities(self):
        if len({item.note_id for item in self.items}) != len(self.items):
            raise ValueError("Repeated Notes deletion identity")
        return self


class CommitRequest(_Record):
    dataset_id: Identifier
    device_id: Identifier
    plan_id: Identifier
    consent_id: Identifier
    confirmed: bool


class Receipt(_Record):
    purge_id: Identifier
    barrier_sequence: Positive
    barrier_state: Literal["accepted"]
    barrier: Barrier


class Page(_Record):
    barriers: list[Barrier] = Field(max_length=100)
    next_after: Sequence
    through: Sequence
    has_more: bool
    acknowledged_through: Sequence | None = None


class Acknowledgment(_Record):
    scope: PurgeScope
    device_id: Identifier
    device_incarnation: Identifier
    purge_id: Identifier
    barrier_sequence: Positive
    result: Literal["owner_applied"]


class Peer(_Record):
    device_id: Identifier
    state: Identifier


class Status(_Record):
    purge_id: Identifier
    scope: PurgeScope | None = None
    barrier_sequence: Positive | None = None
    membership_recovered: bool | None = None
    barrier_state: Literal["accepted"]
    server_cleanup: Identifier
    managed_bytes: Identifier
    peers: list[Peer]
    backups: list[BackupRetention] = Field(min_length=1, max_length=100)
    items: list[Identity] = Field(min_length=1, max_length=100)


def _headers(proof: str) -> dict[str, str]:
    if (
        not isinstance(proof, str)
        or len(proof) != 64
        or any(c not in "0123456789abcdef" for c in proof)
    ):
        raise ValueError("Notes deletion requires the enrolled replica credential")
    return {"X-Notes-Replica-Proof": proof}


def _path(purge_id: str) -> str:
    if (
        not purge_id
        or purge_id in {".", ".."}
        or "/" in purge_id
        or len(purge_id) > 256
    ):
        raise ValueError("Invalid Notes deletion receipt ID")
    return "/api/v1/sync/notes/purges/" + quote(purge_id, safe="")


class NotesPurgeAPI:
    """Authenticated Notes deletion routes shared by the HTTP client and its transports."""

    async def preview_notes_purge(self, *, body: dict, proof: str) -> dict:
        requested = PreviewRequest.model_validate(body)
        raw = await self._request(
            "POST",
            "/api/v1/sync/notes/purges/preview",
            json_data=body,
            headers=_headers(proof),
        )
        plan = Preview.model_validate(raw)
        if (
            plan.scope != requested.scope
            or plan.origin_device_id != requested.origin_device_id
            or sorted(plan.items, key=lambda i: i.note_id)
            != sorted(requested.items, key=lambda i: i.note_id)
            or len({item.note_id for item in plan.items}) != len(plan.items)
        ):
            raise ValueError("Home returned a different Notes deletion selection")
        return plan.model_dump(by_alias=True)

    async def commit_notes_purge(
        self,
        *,
        body: dict,
        proof: str,
        idempotency_key: str,
        scope: dict,
        selected: list[dict],
    ) -> dict:
        request = CommitRequest.model_validate(body)
        expected = PurgeScope.model_validate(scope)
        if (
            request.dataset_id != expected.dataset_id
            or not request.confirmed
            or not idempotency_key
        ):
            raise ValueError("An exact confirmed Notes deletion plan is required")
        headers = {**_headers(proof), "Idempotency-Key": idempotency_key}
        raw = await self._request(
            "POST", "/api/v1/sync/notes/purges/commit", json_data=body, headers=headers
        )
        receipt = Receipt.model_validate(raw)
        barrier = receipt.barrier
        if (
            barrier.scope != expected
            or receipt.purge_id != barrier.purge_id
            or receipt.barrier_sequence != barrier.barrier_sequence
            or sorted((i.note_id, i.incarnation_id) for i in barrier.items)
            != sorted((i["note_id"], i["incarnation_id"]) for i in selected)
        ):
            raise ValueError("Home receipt does not match the confirmed Notes")
        return receipt.model_dump()

    async def get_notes_purge_barriers(
        self,
        *,
        scope: dict,
        device_id: str,
        proof: str,
        after: int,
        limit: int = 100,
        through: int | None = None,
    ) -> dict:
        expected = PurgeScope.model_validate(scope)
        if (
            type(limit) is not int
            or not 1 <= limit <= 100
            or type(after) is not int
            or after < 0
            or (through is not None and (type(through) is not int or through < after))
        ):
            raise ValueError("Invalid Notes deletion feed bounds")
        params = {
            "dataset_id": expected.dataset_id,
            "dataset_generation": expected.dataset_generation,
            "device_id": device_id,
            "after": after,
            "limit": limit,
        }
        if through is not None:
            params["through"] = through
        raw = await self._request(
            "GET",
            "/api/v1/sync/notes/purges/barriers",
            params=params,
            headers=_headers(proof),
        )
        page = Page.model_validate(raw)
        previous = after
        for barrier in page.barriers:
            if (
                barrier.scope != expected
                or not previous < barrier.barrier_sequence <= page.through
            ):
                raise ValueError("Notes deletion feed crossed its scope or sequence")
            previous = barrier.barrier_sequence
        if (
            len(page.barriers) > limit
            or page.through < after
            or (
                page.acknowledged_through is not None
                and page.acknowledged_through > page.through
            )
            or (through is not None and page.through != through)
            or (
                page.has_more
                and (
                    previous == after
                    or page.next_after != previous
                    or previous >= page.through
                )
            )
            or (not page.has_more and page.next_after != page.through)
        ):
            raise ValueError("Notes deletion feed returned an invalid continuation")
        return page.model_dump(exclude_none=True)

    async def ack_notes_purge(self, *, body: dict, proof: str) -> None:
        request = Acknowledgment.model_validate(body)
        raw = await self._request(
            "POST",
            _path(request.purge_id) + "/ack",
            json_data=body,
            headers=_headers(proof),
        )
        if Acknowledgment.model_validate(raw) != request:
            raise ValueError("Home acknowledged a different Notes deletion receipt")

    async def get_notes_purge_status(
        self, *, purge_id: str, dataset_id: str, device_id: str, proof: str
    ) -> dict:
        raw = await self._request(
            "GET",
            _path(purge_id),
            params={"dataset_id": dataset_id, "device_id": device_id},
            headers=_headers(proof),
        )
        status = Status.model_validate(raw)
        if status.purge_id != purge_id or (
            status.scope and status.scope.dataset_id != dataset_id
        ):
            raise ValueError("Home returned a different Notes deletion receipt")
        return status.model_dump(by_alias=True)
