"""Operational mix-in contribution to existing Console transaction owners."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any
from weakref import ref

from tldw_chatbook.Chat.console_prompt_mixins import MixinAttemptWrite, MixinForkState
from tldw_chatbook.Chat.console_transaction_contribution import (
    ConsoleExactNativeIdTransactionContribution,
    ConsoleTransactionWriter,
)

from .console_prompt_mixins import (
    MixinAttemptSnapshot,
    MixinPreferences,
    MixinSourceRef,
)
from .message_metadata import MessageMetadata

if TYPE_CHECKING:
    from .console_chat_models import ConsoleChatMessage
    from .console_chat_store import (
        ConsoleChatSession,
        ConsoleChatStore,
        ConsoleDurableTurnCommit,
    )


@dataclass(frozen=True)
class MixinCaptureWitness:
    """Current capture provenance; frozen execution snapshots carry no such authority."""

    revision: int
    require_current: Callable[[], None] = field(repr=False)

    def __call__(self) -> None:
        self.require_current()


@dataclass(frozen=True)
class MixinAttemptContribution(ConsoleExactNativeIdTransactionContribution):
    """An immutable write plan; its frozen fields participate in acceptance identity."""

    batch: MixinAttemptWrite = field(repr=False)

    def __post_init__(self) -> None:
        if type(self.batch) is not MixinAttemptWrite:
            raise ValueError("mixin_invalid_attempt")

    def durable_acceptance_fingerprint(self) -> str:
        """Hash the entire immutable batch without exposing body-bearing values."""
        import hashlib
        import json
        from dataclasses import asdict

        return hashlib.sha256(
            json.dumps(asdict(self.batch), sort_keys=True, ensure_ascii=False).encode(
                "utf-8"
            )
        ).hexdigest()

    def write(
        self,
        *,
        writer: ConsoleTransactionWriter,
        conversation_id: str,
        message_ids: Mapping[str, str],
    ) -> None:
        """Use only explicitly supplied native identities, never role aliases."""
        self.write_exact(
            writer=writer,
            conversation_id=conversation_id,
            native_message_ids=message_ids,
        )

    def write_exact(
        self,
        *,
        writer: ConsoleTransactionWriter,
        conversation_id: str,
        native_message_ids: Mapping[str, str],
    ) -> None:
        """Append through the capability bound to the accepted conversation."""
        writer.append_mixin_attempt(
            batch=self.batch, native_message_ids=native_message_ids
        )


def committed_mixin_count(contributions: Sequence[object]) -> int | None:
    """Count the mix-ins of the attempt a turn's acceptance saves.

    Args:
        contributions: What the acceptance writes in the turn's commit.

    Returns:
        The number of mix-ins, or None when no attempt is saved.
    """
    for contribution in contributions:
        if isinstance(contribution, MixinAttemptContribution):
            return len(contribution.batch.snapshot.items)
    return None


def mark_mixin_attempt(
    message: ConsoleChatMessage, attempt_id: str, item_count: int | None
) -> None:
    """Mirror a saved attempt's marker onto its live reply.

    Args:
        message: The live reply to mark.
        attempt_id: The saved attempt.
        item_count: How many mix-ins the attempt used, or None if unknown.
    """
    message.mixin_usage_count = item_count
    message.mixin_replay_status = "recorded"
    message.metadata = replace(
        message.metadata or MessageMetadata(),
        mixin_attempt_id=attempt_id,
        mixin_snapshot_schema_version=1,
    )


def mark_committed_mixin_attempt(
    session: ConsoleChatSession,
    reply: ConsoleChatMessage,
    commit: ConsoleDurableTurnCommit,
) -> None:
    """Mirror the marker a turn's commit wrote to its saved reply (TASK-49873).

    Without it, a retry of a turn that never streamed names no earlier attempt
    and the database refuses it. A later attempt's own marker stays. A chat that
    never learned its saved id stays unmarked: it cannot look the attempt up.

    Args:
        session: The chat the turn belongs to.
        reply: The turn's live reply.
        commit: What the turn's commit saved.
    """
    if (
        commit.checkpoint.mixin_snapshot_schema_version is not None
        and getattr(reply.metadata, "mixin_attempt_id", None) is None
        and session.persisted_conversation_id is not None
    ):
        mark_mixin_attempt(reply, commit.checkpoint.attempt_id, commit.mixin_item_count)


def publish_mixin_attempt(
    store: ConsoleChatStore, session_id: str, batch: MixinAttemptWrite
) -> None:
    """Show a confirmed attempt in its chat.

    Args:
        store: The store that owns the chat. It calls this inside the reply's
            generation owner scope.
        session_id: The chat the attempt's reply belongs to.
        batch: The confirmed attempt.

    Raises:
        ValueError: The reply belongs to another chat.
    """
    session = store._sessions[session_id]
    message = store._message_or_raise(batch.assistant_message_id)
    if store.session_id_for_message(message.id) != session_id:
        raise ValueError("mixin_attempt_owner_changed")
    if session.ephemeral or session.persisted_conversation_id is None:
        session.prompt_mixin_attempts[batch.attempt_id] = batch
    else:
        store._adopt_saved_pending_assistant(message)
    mark_mixin_attempt(message, batch.attempt_id, len(batch.snapshot.items))


@dataclass(frozen=True)
class MixinHistoryContribution(ConsoleExactNativeIdTransactionContribution):
    """Promotion imports fork-owned history before appending fresh live attempts."""

    state: MixinForkState = field(repr=False)

    def __post_init__(self) -> None:
        if type(self.state) is not MixinForkState:
            raise ValueError("mixin_invalid_fork_state")

    def durable_acceptance_fingerprint(self) -> str:
        import hashlib
        import json
        from dataclasses import asdict

        return hashlib.sha256(
            json.dumps(asdict(self.state), sort_keys=True).encode()
        ).hexdigest()

    def write(self, *, writer, conversation_id, message_ids) -> None:
        self.write_exact(
            writer=writer,
            conversation_id=conversation_id,
            native_message_ids=message_ids,
        )

    def write_exact(self, *, writer, conversation_id, native_message_ids) -> None:
        writer.append_mixin_history(
            state=self.state, native_message_ids=native_message_ids
        )


def saved_attempt_contributions(
    session: Any, live_ids: Collection[str]
) -> tuple[MixinHistoryContribution | MixinAttemptContribution, ...]:
    """Plan the attempt writes of a temporary chat that is being saved.

    A deleted message is not saved, so an attempt that names one is left out,
    and so is a link to it. The session itself keeps both, because until the
    save an Undo can bring the message back.

    Args:
        session: The temporary Console session.
        live_ids: Native ids of the messages still in its tree.

    Returns:
        The fork history, if any, then the live attempts in recorded order.
    """
    from dataclasses import replace

    history = session.prompt_mixin_history
    if history is not None:
        history = history.remap({key: key for key in live_ids})
    kept = [
        batch
        for batch in session.prompt_mixin_attempts.values()
        if batch.user_message_id in live_ids and batch.assistant_message_id in live_ids
    ]
    saved = {row.attempt_id for row in (*(history.attempts if history else ()), *kept)}

    def link(attempt_id: str | None) -> str | None:
        return attempt_id if attempt_id in saved else None

    return (
        *((MixinHistoryContribution(history),) if history is not None else ()),
        *(
            MixinAttemptContribution(
                replace(
                    batch,
                    retry_of_attempt_id=link(batch.retry_of_attempt_id),
                    replaces_attempt_id=link(batch.replaces_attempt_id),
                )
            )
            for batch in kept
        ),
    )


class ConsolePromptMixinService:
    """Chat-owned choices and exact-source admission; creates no worker owner."""

    def __init__(
        self,
        *,
        store: Any,
        prompt_scope_service: Any,
        persistence: Any,
        preparation_owner: Any = None,
        settings_durability_owner: Any = None,
        app: Any = None,
    ) -> None:
        self.store = store
        self.prompt_scope_service = prompt_scope_service
        self.persistence = persistence
        self.preparation_owner = preparation_owner
        self.settings_durability_owner = settings_durability_owner
        self._app = app
        self._origins: dict[str, tuple[Any, str, int]] = {}

    def _session(self, session_id: str):
        from .console_prompt_mixins import MixinPreferenceConflictError

        session = self.store._sessions.get(session_id)
        if session is None:
            raise MixinPreferenceConflictError("mixin_session_changed")
        origin = self._origins.setdefault(
            session_id,
            (
                ref(session),
                session.incarnation_id,
                session.conversation_binding_revision,
            ),
        )
        if (
            origin[0]() is not session
            or origin[1] != session.incarnation_id
            or origin[2] != session.conversation_binding_revision
        ):
            raise MixinPreferenceConflictError("mixin_session_changed")
        return session

    def _closing(self, session_id: str) -> bool:
        """Whether Close has fenced the session, so no new native read may start."""
        closing = getattr(self.preparation_owner, "_session_close_generations", ())
        return session_id in closing

    def preferences(self, session_id: str) -> MixinPreferences:
        """Return understood live choices; preserve unavailable formats."""
        from .console_prompt_mixins import MixinPreferenceConflictError

        preferences = self._session(session_id).prompt_mixin_preferences.preferences
        if preferences is None:
            raise MixinPreferenceConflictError("mixin_preferences_unavailable")
        return preferences

    def replace_preferences(
        self, session_id: str, *, expected_revision: int, value: MixinPreferences
    ) -> MixinPreferences:
        """Commit an exact live intent and join the existing settings save owner."""
        from .console_prompt_mixins import (
            MixinPreferenceConflictError,
            MixinSnapshotUnavailableError,
            MixinSourceChangedError,
        )

        preferences = self.preferences(session_id)
        if (
            type(value) is not MixinPreferences
            or type(expected_revision) is not int
            or preferences.revision != expected_revision
        ):
            raise MixinPreferenceConflictError("mixin_preference_conflict")
        prior = {row.source: row.enabled for row in preferences.entries}
        for row in value.entries:
            if row.enabled and not prior.get(row.source):
                try:
                    identity = self.prompt_scope_service.mixin_source_identity(
                        mode=row.source.backend
                    )
                except Exception:  # noqa: BLE001 - source uncertainty must refuse exact capture.
                    raise MixinSnapshotUnavailableError(
                        "mixin_source_unsupported"
                    ) from None
                if identity[0] != row.source.authority_key:
                    raise MixinSourceChangedError("mixin_source_changed")
        from .console_prompt_mixins import MixinPreferenceConflictError

        owner = self.settings_durability_owner
        session = self._session(session_id)
        needs_save = (
            not session.ephemeral and session.persisted_conversation_id is not None
        )
        lease = owner.try_acquire() if needs_save and owner is not None else None
        if needs_save and owner is not None and lease is None:
            raise MixinPreferenceConflictError("mixin_save_admission_closed")
        try:
            updated = self.store.replace_prompt_mixin_preferences(
                session_id,
                expected_revision=expected_revision,
                value=value,
                _origin=self._origins[session_id],
            )
            self.store.schedule_prompt_mixin_preferences_save(
                session_id, owner=owner, lease=lease
            )
        except BaseException:
            if lease is not None:
                lease.release()
            raise
        return updated

    async def enable_reference(
        self,
        session_id: str,
        *,
        source: MixinSourceRef,
        target_incarnation_id: str,
        expected_revision: int,
        is_current: Callable[[], bool] = lambda: True,
        expected_source_fences: tuple[object, object, object] | None = None,
    ) -> MixinPreferences:
        """Resolve one exact source, then enable via the existing live CAS."""
        import asyncio
        from dataclasses import replace

        from ..Prompt_Management.prompt_artifact_codec import decode_prompt_artifact
        from .console_prompt_mixins import (
            MixinPreferenceConflictError,
            MixinSelection,
            MixinSnapshot,
            MixinSnapshotUnavailableError,
            MixinSourceChangedError,
        )

        if (
            type(source) is not MixinSourceRef
            or type(expected_revision) is not int
            or expected_revision < 0
        ):
            raise MixinPreferenceConflictError("mixin_invalid_enable")
        current = self._capture_currentness(
            session_id, expected_revision=expected_revision
        )
        scope = self.prompt_scope_service
        session = self._session(session_id)
        if session.incarnation_id != target_incarnation_id or not is_current():
            raise MixinSourceChangedError("mixin_session_changed")
        try:
            identity = scope.mixin_source_identity(mode=source.backend)
            if expected_source_fences is not None and (
                type(expected_source_fences) is not tuple
                or len(expected_source_fences) != 3
                or any(
                    a is not b
                    for a, b in zip((scope, *identity[1:]), expected_source_fences)
                )
            ):
                raise MixinSourceChangedError("mixin_source_changed")
            if identity[0] != source.authority_key:
                raise MixinSourceChangedError("mixin_source_changed")
            async with asyncio.timeout(5.0):
                records = await scope.read_mixin_records(
                    mode=source.backend, record_uuids=(source.record_uuid,)
                )
            current()
            after = scope.mixin_source_identity(mode=source.backend)
            if after[0] != identity[0] or any(
                a is not b for a, b in zip(after[1:], identity[1:])
            ):
                raise MixinSourceChangedError("mixin_source_changed")
            if not is_current() or session.incarnation_id != target_incarnation_id:
                raise MixinSourceChangedError("mixin_session_changed")
            if len(records) != 1 or records[0]["uuid"] != source.record_uuid:
                raise ValueError("mixin_record_unavailable")
            record = records[0]
            decoded = decode_prompt_artifact(record)
            if decoded.state != "supported_v3":
                raise ValueError("mixin_definition_unavailable")
            snapshot = MixinSnapshot(
                source, record["version"], record["name"], decoded.definition
            )
        except (MixinPreferenceConflictError, MixinSourceChangedError):
            raise
        except Exception:  # noqa: BLE001 - source uncertainty must refuse enable.
            raise MixinSnapshotUnavailableError("mixin_source_unavailable") from None
        preferences = self.preferences(session_id)
        entries = list(preferences.entries)
        for index, entry in enumerate(entries):
            if entry.source == source:
                entries[index] = replace(entry, enabled=True)
                break
        else:
            selection = MixinSelection(
                source, True, snapshot.name, snapshot.definition.placement
            )
            index = max(
                (
                    i + 1
                    for i, row in enumerate(entries)
                    if row.placement == selection.placement
                ),
                default=(0 if selection.placement == "before" else len(entries)),
            )
            entries.insert(index, selection)
        if tuple(entries) == preferences.entries:
            return preferences
        return self.replace_preferences(
            session_id,
            expected_revision=expected_revision,
            value=replace(preferences, entries=tuple(entries)),
        )

    def _capture_currentness(self, session_id: str, *, expected_revision: int):
        """Retain body-free source/session fences until direct admission wins."""
        from .console_prompt_mixins import (
            MixinPreferenceConflictError,
            MixinSnapshotUnavailableError,
            MixinSourceChangedError,
        )

        store, scope = self.store, self.prompt_scope_service
        session = self._session(session_id)
        incarnation, binding = (
            session.incarnation_id,
            session.conversation_binding_revision,
        )
        preferences = self.preferences(session_id)
        enabled = tuple(row for row in preferences.entries if row.enabled)
        if preferences.revision != expected_revision:
            raise MixinPreferenceConflictError("mixin_preference_conflict")
        identities = {}
        try:
            for row in enabled:
                identity = scope.mixin_source_identity(mode=row.source.backend)
                if identity[0] != row.source.authority_key:
                    raise MixinSourceChangedError("mixin_source_changed")
                identities[row.source.backend] = identity
        except MixinSourceChangedError:
            raise
        except Exception:  # noqa: BLE001 - source uncertainty must refuse exact capture.
            raise MixinSnapshotUnavailableError("mixin_source_unavailable") from None

        owner_runtime = getattr(self.preparation_owner, "_hooks_v2_runtime", None)
        owner_app = owner_runtime._app if owner_runtime is not None else self._app

        def current():
            if (
                self.store is not store
                or store._sessions.get(session_id) is not session
                or session.incarnation_id != incarnation
                or session.conversation_binding_revision != binding
                or self._closing(session_id)
            ):
                raise MixinSourceChangedError("mixin_session_changed")
            if self.preferences(session_id).revision != expected_revision:
                raise MixinPreferenceConflictError("mixin_preference_conflict")
            if (
                getattr(self.preparation_owner, "_hooks_v2_runtime", None)
                is not owner_runtime
                or (owner_runtime is not None and owner_runtime._app is not owner_app)
                or self.prompt_scope_service is not scope
            ) or (
                owner_app is not None
                and getattr(owner_app, "prompt_scope_service", None) is not scope
            ):
                raise MixinSourceChangedError("mixin_source_changed")
            for backend, identity in identities.items():
                try:
                    now = scope.mixin_source_identity(mode=backend)
                except Exception:  # noqa: BLE001 - source uncertainty must refuse exact capture.
                    raise MixinSourceChangedError("mixin_source_changed") from None
                if now[0] != identity[0] or any(
                    a is not b for a, b in zip(now[1:], identity[1:])
                ):
                    raise MixinSourceChangedError("mixin_source_changed")

        current()
        return MixinCaptureWitness(expected_revision, current)

    async def capture(
        self, session_id: str, *, expected_revision: int
    ) -> MixinAttemptSnapshot:
        """Freeze references before awaiting policy-checked coherent source reads."""
        import asyncio
        from functools import partial

        from tldw_chatbook.Prompt_Management.prompt_artifact_codec import (
            decode_prompt_artifact,
        )
        from tldw_chatbook.Prompt_Management.prompt_scope_service import (
            PromptScopeService,
        )

        from .console_preparation_reads import run_preparation_read
        from .console_prompt_mixins import (
            MixinAttemptSnapshot,
            MixinPreferenceConflictError,
            MixinSnapshot,
            MixinSnapshotUnavailableError,
            MixinSourceChangedError,
            reconcile_mixin_placements,
        )

        current = self._capture_currentness(
            session_id, expected_revision=expected_revision
        )
        scope = self.prompt_scope_service
        preferences = self.preferences(session_id)
        enabled = tuple(row for row in preferences.entries if row.enabled)
        identities = dict.fromkeys(row.source.backend for row in enabled)

        snapshots = []
        try:
            async with asyncio.timeout(5.0):
                for backend in identities:
                    refs = tuple(
                        row.source for row in enabled if row.source.backend == backend
                    )
                    kwargs = {}
                    owner = self.preparation_owner
                    if isinstance(scope, PromptScopeService) and owner is not None:
                        kwargs["_native_runner"] = partial(
                            run_preparation_read,
                            creator=owner,
                            session_id=session_id,
                            reads=owner._preparation_reads,
                            require_current=current,
                        )
                    records = await scope.read_mixin_records(
                        mode=backend,
                        record_uuids=tuple(ref.record_uuid for ref in refs),
                        **kwargs,
                    )
                    current()
                    by_uuid = {record["uuid"]: record for record in records}
                    if len(by_uuid) != len(refs) or set(by_uuid) != {
                        ref.record_uuid for ref in refs
                    }:
                        raise ValueError("mixin_record_set_changed")
                    for ref in refs:
                        record = by_uuid[ref.record_uuid]
                        decoded = decode_prompt_artifact(record)
                        if decoded.state != "supported_v3":
                            raise ValueError("mixin_definition_unavailable")
                        snapshots.append(
                            MixinSnapshot(
                                ref,
                                record["version"],
                                record["name"],
                                decoded.definition,
                            )
                        )
        except (MixinPreferenceConflictError, MixinSourceChangedError):
            raise
        except Exception:  # noqa: BLE001 - source uncertainty must refuse exact capture.
            raise MixinSnapshotUnavailableError("mixin_snapshot_unavailable") from None
        current()
        reconciled = reconcile_mixin_placements(
            self.preferences(session_id), tuple(snapshots)
        )
        indexed = {item.source: item for item in snapshots}
        return MixinAttemptSnapshot(
            tuple(indexed[row.source] for row in reconciled.entries if row.enabled)
        )

    def publish_accepted_usage(
        self,
        session_id: str,
        snapshot: MixinAttemptSnapshot,
        *,
        observed_revision: int | None = None,
    ) -> None:
        """Publish accepted versions for surviving choices without reading sources.

        Unsupported/retired preferences cannot block accepted custody. Only a
        current capture may publish layout, and only while its preference revision
        still owns that layout. Frozen replay publishes versions independently.
        """
        from .console_prompt_mixins import (
            MixinPreferenceConflictError,
            MixinPreferenceRead,
        )

        try:
            session = self._session(session_id)
        except MixinPreferenceConflictError:
            return
        preferences = session.prompt_mixin_preferences.preferences
        if preferences is None:
            return
        from dataclasses import replace

        versions = {item.source: item.record_version for item in snapshot.items}
        reconciled = replace(
            preferences,
            entries=tuple(
                replace(
                    row,
                    last_used_version=versions.get(row.source, row.last_used_version),
                )
                for row in preferences.entries
            ),
        )
        if observed_revision == preferences.revision:
            from .console_prompt_mixins import reconcile_mixin_placements

            observed = reconcile_mixin_placements(reconciled, snapshot.items)
            names = {row.source: row.name for row in preferences.entries}
            # Name presentation remains Workbench-owned. Accepted capture records
            # placement/order so the next newly moved entry appends correctly.
            observed = replace(
                observed,
                entries=tuple(
                    replace(row, name=names[row.source]) for row in observed.entries
                ),
            )
            if observed.entries != reconciled.entries:
                reconciled = replace(observed, revision=preferences.revision + 1)
        if reconciled == preferences:
            return
        session.prompt_mixin_preferences = MixinPreferenceRead(
            "supported", reconciled, None
        )
        try:
            self.store.schedule_prompt_mixin_preferences_save(
                session_id, owner=self.settings_durability_owner
            )
        except Exception:  # noqa: BLE001 - optional facts cannot retract acceptance.
            # Reuse the existing unsaved-settings recovery instead of failing
            # an already accepted turn or acquiring another persistence owner.
            self.store.schedule_prompt_mixin_preferences_save(session_id, owner=None)

    async def accept_attempt(
        self,
        session_id: str,
        batch: MixinAttemptWrite,
        *,
        record_usage: bool = False,
        observed_revision: int | None = None,
        pending_checkpoint: Any = None,
    ) -> Any:
        """Retain the exact operational record before any provider can be entered.

        TASK-33621.195: when this saves the reply row, ``pending_checkpoint``
        (a ``ConsolePendingReplyCheckpoint``) is saved with it as the reply's
        device-local dispatch owner and published in flight to the store
        before anything else can settle the reply. The reply's dispatch lock is
        taken before the save, so no other window reads that checkpoint
        unlocked; a save that publishes no owner releases it.

        Returns:
            The saved ``ConsoleDispatchCheckpoint``, or ``None`` when no reply
            row (or no checkpoint) was saved here.
        """
        import asyncio
        from functools import partial

        from .console_prompt_mixins import MixinSnapshotUnavailableError

        session = self._session(session_id)
        binding = (
            session.incarnation_id,
            session.conversation_binding_revision,
            session.persisted_conversation_id,
        )
        persistence = self.persistence
        assistant = self.store.get_message(batch.assistant_message_id)
        user = self.store.get_message(batch.user_message_id)
        pending_assistant = None
        reserved: bool | None = False  # whether this save took the reply's lock
        callback: Callable[[], None] | None = None
        if not session.ephemeral and session.persisted_conversation_id is not None:
            if (
                persistence is None
                or not callable(
                    getattr(persistence, "save_conversation_mixin_attempt", None)
                )
                or getattr(persistence, "db", None) is None
            ):
                raise MixinSnapshotUnavailableError("mixin_persistence_unavailable")
            pending_assistant = (
                (
                    self.store.durable_parent_for_message(assistant.id),
                    assistant.metadata.to_json()
                    if assistant.metadata is not None
                    else None,
                )
                if assistant.persisted_message_id is None
                else None
            )
            extra = (
                {"pending_checkpoint": pending_checkpoint}
                if pending_assistant is not None and pending_checkpoint is not None
                else {}
            )
            save = partial(
                self.persistence.save_conversation_mixin_attempt,
                session.persisted_conversation_id,
                batch=batch,
                pending_assistant=pending_assistant,
                native_message_ids={
                    user.id: user.persisted_message_id or user.id,
                    assistant.id: assistant.persisted_message_id or assistant.id,
                },
                **extra,
            )
            saved: list[Any] = []

            def callback() -> None:
                saved.append(save())

            if extra:
                from .console_dispatch_repository import reserve_dispatch_lock

                reserved = reserve_dispatch_lock(self.store, assistant.id)
                if reserved is None:  # another window writes this reply id
                    raise MixinSnapshotUnavailableError("mixin_attempt_owner_changed")
        published = False
        try:
            if callback is not None:
                cancelled = await self._run_owned_save(callback)
            else:
                cancelled, saved = False, []
            from .console_dispatch_checkpoint import ConsoleDispatchCheckpoint

            checkpoint = next(
                (item for item in saved if isinstance(item, ConsoleDispatchCheckpoint)),
                None,
            )
            if (
                self.store._sessions.get(session_id) is not session
                or binding
                != (
                    session.incarnation_id,
                    session.conversation_binding_revision,
                    session.persisted_conversation_id,
                )
                or self.store.persistence is not persistence
            ):
                if pending_assistant is not None:
                    await self._discard_refused_reply(
                        assistant.id, persistence=persistence
                    )
                raise MixinSnapshotUnavailableError("mixin_attempt_owner_changed")
            if checkpoint is not None:
                # Published in flight before anything can settle the reply, so a
                # stop, failure or refusal settles the checkpoint with the row.
                try:
                    self.store.publish_durable_dispatch_checkpoint(
                        session_id, checkpoint, in_flight=True
                    )
                except RuntimeError:  # another owner holds the session: refuse
                    await self._discard_refused_reply(
                        assistant.id, persistence=persistence
                    )
                    raise MixinSnapshotUnavailableError(
                        "mixin_attempt_owner_changed"
                    ) from None
                published = True
            else:
                self._end_reply_reservation(reserved, assistant.id)  # no owner saved
                reserved = False
            self.store.publish_prompt_mixin_attempt(session_id, batch)
            if record_usage:
                self.publish_accepted_usage(
                    session_id, batch.snapshot, observed_revision=observed_revision
                )
            if cancelled:
                raise asyncio.CancelledError
            return checkpoint
        except BaseException:
            if published:
                self.store.mark_dispatch_recovery_needed(session_id, assistant.id)
            else:
                self._end_reply_reservation(reserved, assistant.id)
            raise

    def _end_reply_reservation(self, reserved: bool | None, message_id: str) -> None:
        """Release a reply lock this save took when no owner was published."""
        if reserved:
            from .console_dispatch_repository import end_dispatch_lock_reservation

            end_dispatch_lock_reservation(self.store, message_id)

    async def _run_owned_save(
        self, callback: Callable[[], Any], *, persistence: Any | None = None
    ) -> bool:
        """Run one native save to its end on its owner; return whether we were cancelled."""
        import asyncio

        from tldw_chatbook.DB.base_db import run_owned_db_call

        from .console_dispatch_checkpoint import ConsoleDispatchOwnerExistsError
        from .console_prompt_mixins import MixinSnapshotUnavailableError

        owner_persistence = self.persistence if persistence is None else persistence

        async def save_owned():
            # Memory databases have thread-local connections; keep the
            # receipt on the same owner as the native turn commit.
            if getattr(owner_persistence.db, "is_memory_db", False):
                return callback()
            return await run_owned_db_call(owner_persistence.db, callback)

        worker = asyncio.create_task(save_owned())
        cancelled = False
        try:
            while not worker.done():
                try:
                    await asyncio.shield(worker)
                except asyncio.CancelledError:
                    cancelled = True
            worker.result()
        except ConsoleDispatchOwnerExistsError:  # TASK-33621.195: not a save failure
            raise
        except Exception:  # noqa: BLE001 - uncertain persistence refuses dispatch.
            raise MixinSnapshotUnavailableError("mixin_attempt_save_failed") from None
        return cancelled

    async def _discard_refused_reply(
        self, message_id: str, *, persistence: Any | None = None
    ) -> None:
        """Tombstone the reply row a refused turn saved (TASK-40313).

        The owner moved during the save, so nothing adopts the row; left
        ``accepted`` it reopens as a reply still waiting for dispatch. Best
        effort: the turn is refused either way.
        """
        from functools import partial

        from loguru import logger

        persistence = self.persistence if persistence is None else persistence
        repository = getattr(persistence, "console_dispatch_repository", None)
        retire = getattr(repository, "retire_pending_reply_checkpoint", None)
        try:
            if callable(retire):
                # TASK-33621.195: its never-dispatched owner goes first, or the
                # tombstoned row would reopen as quarantined ownership.
                await self._run_owned_save(
                    partial(retire, message_id), persistence=persistence
                )
            await self._run_owned_save(
                partial(persistence.delete_message_subtree, message_id=message_id),
                persistence=persistence,
            )
        except Exception:  # noqa: BLE001 - best effort; the turn is refused anyway.
            logger.warning("Console refused reply row could not be discarded")

    async def save_pending_reply(
        self, session_id: str, assistant_message_id: str
    ) -> None:
        """Save an anchorless turn's empty reply row before provider entry.

        TASK-39119 review: a wake or goal iteration records no mix-in attempt,
        and the attempt's transaction was the only save of its reply row before
        the provider; a failed or interrupted automatic reply then left no row
        to show or retry. This is the same write without the attempt. Best
        effort: such a turn had no pre-provider save before either.

        Raises:
            MixinSnapshotUnavailableError: ``mixin_attempt_owner_changed`` when
                the chat's session, binding or persistence moved during the
                save, as ``accept_attempt`` refuses a manual turn (TASK-39159).
        """
        import asyncio
        from functools import partial

        from loguru import logger

        from .console_prompt_mixins import MixinSnapshotUnavailableError

        session = self._session(session_id)
        assistant = self.store.get_message(assistant_message_id)
        persistence = self.persistence
        if (
            session.ephemeral
            or session.persisted_conversation_id is None
            or assistant.persisted_message_id is not None
            or not callable(getattr(persistence, "save_pending_assistant", None))
            or getattr(persistence, "db", None) is None
        ):
            return
        binding = (
            session.incarnation_id,
            session.conversation_binding_revision,
            session.persisted_conversation_id,
        )
        callback = partial(
            persistence.save_pending_assistant,
            session.persisted_conversation_id,
            assistant.id,
            self.store.durable_parent_for_message(assistant.id),
            assistant.metadata.to_json() if assistant.metadata is not None else None,
        )
        try:
            cancelled = await self._run_owned_save(callback)
        except MixinSnapshotUnavailableError:
            logger.warning("Console reply row could not be saved before provider entry")
            return
        if (
            self.store._sessions.get(session_id) is not session
            or binding
            != (
                session.incarnation_id,
                session.conversation_binding_revision,
                session.persisted_conversation_id,
            )
            or self.store.persistence is not persistence
        ):
            await self._discard_refused_reply(assistant.id)
            raise MixinSnapshotUnavailableError("mixin_attempt_owner_changed")
        self.store.adopt_saved_pending_assistant(assistant.id)
        if cancelled:
            raise asyncio.CancelledError

    async def retry_snapshot(
        self, session_id: str, *, assistant_message_id: str
    ) -> MixinAttemptSnapshot:
        """Replay recorded instructions, mapping only genuinely legacy data empty."""
        import asyncio

        from .console_prompt_mixins import (
            MixinAttemptSnapshot,
            MixinSnapshotUnavailableError,
        )

        session = self._session(session_id)
        incarnation, binding = (
            session.incarnation_id,
            session.conversation_binding_revision,
        )
        message = next(
            (
                row
                for row in self.store.messages_for_session(session_id)
                if row.id == assistant_message_id
            ),
            None,
        )
        from .console_chat_models import ConsoleMessageRole

        if message is None or message.role is not ConsoleMessageRole.ASSISTANT:
            raise MixinSnapshotUnavailableError("mixin_retry_owner_unavailable")
        metadata = message.metadata
        marked = (
            metadata is not None and metadata.mixin_snapshot_schema_version is not None
        )
        if marked and metadata.mixin_attempt_id in session.prompt_mixin_attempts:
            batch = session.prompt_mixin_attempts[metadata.mixin_attempt_id]
            if batch.assistant_message_id != assistant_message_id:
                raise MixinSnapshotUnavailableError("mixin_retry_unavailable")
            return batch.snapshot
        if session.persisted_conversation_id is None:
            if (
                session.prompt_mixin_history is not None
                and assistant_message_id in dict(session.prompt_mixin_history.markers)
            ):
                replay = session.prompt_mixin_history.replay(assistant_message_id)
                if (
                    replay.status == "recorded"
                    and replay.snapshot is not None
                    and marked
                ):
                    marker = dict(session.prompt_mixin_history.markers).get(
                        assistant_message_id
                    )
                    import json

                    if (
                        json.loads(marker or "{}").get("mixin_attempt_id")
                        == metadata.mixin_attempt_id
                    ):
                        return replay.snapshot
                if replay.status != "legacy":
                    raise MixinSnapshotUnavailableError("mixin_retry_unavailable")
            if not marked:
                return MixinAttemptSnapshot()
            raise MixinSnapshotUnavailableError("mixin_retry_unavailable")
        if self.persistence is None:
            raise MixinSnapshotUnavailableError("mixin_retry_unavailable")
        from functools import partial

        from .console_preparation_reads import run_preparation_read

        persistence = self.persistence

        def current():
            if (
                self.store._sessions.get(session_id) is not session
                or session.incarnation_id != incarnation
                or session.conversation_binding_revision != binding
                or self.store.persistence is not persistence
                or self._closing(session_id)
            ):
                raise MixinSnapshotUnavailableError("mixin_retry_unavailable")

        callback = partial(
            persistence.get_conversation_mixin_attempt,
            session.persisted_conversation_id,
            attempt_id=metadata.mixin_attempt_id if marked else None,
            assistant_message_id=message.persisted_message_id or message.id,
        )
        try:
            async with asyncio.timeout(5.0):
                current()
                owner = self.preparation_owner
                if getattr(getattr(persistence, "db", None), "is_memory_db", False):
                    # Match the native commit/receipt writer's connection owner.
                    result = callback()
                elif owner is None:
                    from tldw_chatbook.Backup_Recovery.participants import (
                        run_finite_local_worker,
                    )

                    result = await asyncio.to_thread(run_finite_local_worker, callback)
                else:
                    result = await run_preparation_read(
                        callback,
                        creator=owner,
                        session_id=session_id,
                        reads=owner._preparation_reads,
                        require_current=current,
                    )
            current()
        except Exception:  # noqa: BLE001 - source uncertainty must refuse exact capture.
            raise MixinSnapshotUnavailableError("mixin_retry_unavailable") from None
        if result.status == "legacy" and not marked:
            return MixinAttemptSnapshot()
        if result.status != "recorded" or result.snapshot is None:
            raise MixinSnapshotUnavailableError("mixin_retry_unavailable")
        return result.snapshot


@dataclass(frozen=True)
class MixinPreferenceContribution:
    """Seed staged selections in a newly promoted conversation transaction."""

    preferences: MixinPreferences = field(repr=False)

    def __post_init__(self) -> None:
        if (
            type(self.preferences) is not MixinPreferences
            or self.preferences.revision < 1
        ):
            raise ValueError("mixin_invalid_preferences")

    def write(
        self,
        *,
        writer: ConsoleTransactionWriter,
        conversation_id: str,
        message_ids: Mapping[str, str],
    ) -> None:
        from .console_prompt_mixins import encode_mixin_preferences

        writer.execute(
            "INSERT INTO console_prompt_mixin_preferences(conversation_id,schema_version,revision,selection_json) VALUES(?,?,?,?)",
            (
                conversation_id,
                1,
                self.preferences.revision,
                encode_mixin_preferences(self.preferences),
            ),
        )
