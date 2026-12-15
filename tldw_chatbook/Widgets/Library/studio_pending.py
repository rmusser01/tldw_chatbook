"""One private, recoverable launch per local profile, server account and project."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from collections.abc import Iterator
from dataclasses import dataclass
from uuid import UUID

import portalocker

from ...Utils import paths
from ...Utils.private_paths import (
    open_private_lock_stream,
    atomic_private_write_text,
    open_private_binary,
    unlink_private_file,
)


@dataclass(frozen=True)
class PendingLaunch:
    """The approved request, never the displayed demonstrations or auth material."""

    request: dict
    key: str
    optimization_id: int | None = None


class PendingStore:
    """Keep one idempotency key until the user confirms recovery or discards it."""

    def __init__(self, server: str, account: int, project_id: int):
        if not server or type(account) is not int or account < 1:
            raise ValueError("Unknown Studio account")
        scope = json.dumps([server.rstrip("/"), account, project_id]).encode()
        name = hashlib.sha256(scope).hexdigest()
        self.path = paths.get_user_data_dir() / "studio-pending" / f"{name}.json"
        self.project_id = project_id

    def _checked(
        self, request: dict, key: str, optimization_id: int | None
    ) -> PendingLaunch:
        from ...tldw_api.prompt_studio_schemas import PromptStudioAblationCreateRequest

        body = PromptStudioAblationCreateRequest.model_validate(request)
        if body.project_id != self.project_id or str(UUID(key)) != key:
            raise ValueError("Unexpected pending launch")
        if optimization_id is not None and (
            type(optimization_id) is not int or optimization_id < 1
        ):
            raise ValueError("Invalid pending optimization")
        return PendingLaunch(
            body.model_dump(by_alias=True, mode="json", exclude_none=True),
            key,
            optimization_id,
        )

    @contextmanager
    def _writer(self) -> Iterator[None]:
        """Serialize the key check and mutation on the same persistent lock inode."""
        with open_private_lock_stream(
            self.path.with_suffix(".lock"), application_owned_directory=self.path.parent
        ) as stream:
            try:
                portalocker.lock(
                    stream,
                    portalocker.LockFlags.EXCLUSIVE
                    | portalocker.LockFlags.NON_BLOCKING,
                )
            except portalocker.exceptions.LockException as exc:
                raise OSError("Another Studio window is updating this launch") from exc
            try:
                yield
            finally:
                portalocker.unlock(stream)

    def read(self) -> PendingLaunch | None:
        """Read a complete atomic receipt without creating profile state on preview."""
        try:
            self.path.parent.lstat()
            with open_private_binary(self.path) as opened:
                raw = json.load(opened.stream)
        except FileNotFoundError:
            return None
        if not isinstance(raw, dict) or set(raw) != {
            "request",
            "key",
            "optimization_id",
        }:
            raise ValueError("Invalid Studio receipt")
        return self._checked(**raw)

    def save(
        self, request: dict, key: str, optimization_id: int | None = None
    ) -> PendingLaunch:
        """Reserve the slot before transport, or record the same job's dispatch ID."""
        pending = self._checked(request, key, optimization_id)
        with self._writer():
            prior = self.read()
            if prior and (
                prior.key != key
                or prior.request != pending.request
                or prior.optimization_id not in (None, optimization_id)
            ):
                raise ValueError("A different submission is still pending")
            atomic_private_write_text(
                self.path,
                json.dumps(vars(pending), allow_nan=False),
                application_owned_directory=self.path.parent,
            )
        return pending

    def clear(self, key: str) -> None:
        """A stale confirmation must not remove a newer launch."""
        with self._writer():
            current = self.read()
            if current and current.key == key:
                unlink_private_file(
                    self.path, application_owned_directory=self.path.parent
                )
