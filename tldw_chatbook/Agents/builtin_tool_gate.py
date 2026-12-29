"""Permission gate for the agent runtime's in-process built-in tools.

The impure seam between ``BuiltinToolProvider`` (which must stay
dependency-light) and the MCP permission store. Owns per-turn payload
caching and this turn's approval stamps.

See ``Docs/superpowers/specs/2026-07-25-builtin-tool-permission-gate-design.md``.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from loguru import logger

from tldw_chatbook.Agents.agent_models import ApprovalDecision
from tldw_chatbook.Agents.approval_provenance import (
    ApprovalStamp,
    approval_stamp,
)
from tldw_chatbook.Agents.tool_refusals import TOOL_KILL_SWITCH_REFUSAL
from tldw_chatbook.MCP.permission_store import (
    _DEFAULT_PROFILE_ID,
    BUILTIN_TOOL_SERVER_KEY,
    EffectiveToolState,
    GatedToolRef,
    PermissionStoreSnapshotError,
    _as_mapping,
    resolve_builtin_state,
)
from tldw_chatbook.Tools.tool_executor import Tool


@dataclass(frozen=True, slots=True)
class BuiltinGateDecision:
    """One permission check, including only its authoritative answer fact."""

    refusal: str | None
    approval_decision: ApprovalDecision | None = None
    refusal_code: (
        Literal["approval_required", "denied", "kill_switch", "unavailable"] | None
    ) = None


#: Stamp values that permit execution for this turn.
_PERMITTING = {"approve_once", "approve_session", "always_allow"}


#: What the MODEL is told after a user denies a call. Stating the denial alone
#: left the obvious next move open, so a model would rephrase the same call and
#: re-ask -- costing turns and putting a second approval card in front of a user
#: who already decided. All three refusal sites share this one constant: the
#: wording is deliberately kept in sync across the MCP provider, this gate and
#: the console review hook, and three copies would drift.
#:
#: Kept separate from the refusal text itself so a user-authored denial reason
#: (TASK-18920) can be shown alongside it without the model reading the user's
#: words as system policy, or vice versa.
DENIAL_POLICY = (
    "Do not retry this call, do not rephrase it, and do not pursue the same "
    "outcome by another route. Ask the user what to do instead."
)


def user_denial_refusal(tool_name: str) -> str:
    """The model-facing result for an explicit user denial of ``tool_name``."""
    return f"tool call denied by the user: {tool_name}. {DENIAL_POLICY}"


def tool_ref(tool: Tool) -> GatedToolRef:
    """Adapt a built-in ``Tool`` into the resolver's reference type.

    Args:
        tool: The built-in tool to adapt.

    Returns:
        A ``GatedToolRef`` carrying ``tool``'s name, description, input
        schema, and risk tags under the built-in server key, suitable for
        ``resolve_builtin_state``.
    """
    return GatedToolRef(
        server_key=BUILTIN_TOOL_SERVER_KEY,
        name=tool.name,
        description=tool.description,
        input_schema=tool.parameters,
        tags=tuple(tool.risk_tags),
    )


class BuiltinToolGate:
    """Resolves and enforces allow/ask/deny for built-in tools.

    One instance per RUN TREE -- the console bridge builds one per user
    turn and shares it with every sub-agent that turn spawns.
    ``begin_turn(run_id)`` clears that ONE run's stamps and invalidates the
    cached payload; ``resolve()`` reports a state (used by the review hook
    to build the approval card); ``check(tool, run_id)`` is the
    execution-time verdict used by ``BuiltinToolProvider.invoke``.

    Per-run keying (PR2a Task 5): stamps live in one dict keyed
    ``(run_id, tool_name)``. Before this, they were keyed by tool name
    alone and ``begin_turn()`` cleared the dict wholesale, so a sub-agent
    starting its own turn wiped verdicts the parent (or, once children run
    concurrently, a sibling) had already been granted and not yet
    consumed -- with no per-call approval fallback to degrade to, that
    fails an approved call CLOSED. ``stamp_scope`` used to be the only
    protection; it is a snapshot/restore, which is sound only for a
    strictly nested (LIFO) inline child. Per-run keying is what makes N
    concurrent children safe.
    """

    _accepts_invocation_args: bool = True

    def __init__(self, service: Any | None, *, profile_id: str = "default") -> None:
        self._service = service
        self._profile_id = profile_id
        # CONFIG, not per-run state: the permission-store payload is the
        # same for every run in the tree (one file, one profile), so it
        # stays a single shared cache rather than being keyed by run id.
        # `begin_turn` still drops it -- that is a cache INVALIDATION, and
        # the worst a concurrent child's invalidation can cost a sibling
        # is one extra `store.load()`, never a wrong answer.
        self._payload: dict | None = None
        # TASK-32806.3 / Qodo #1: True when the permission store could not be
        # READ. An unreadable policy is an absence of knowledge, so the gate
        # denies (kill switch on, resolution deny) until it can read again --
        # never falling to the built-in allow floor.
        self._load_failed: bool = False
        self._stamps: dict[tuple[str, str], ApprovalStamp] = {}
        self._one_way_door_stamps: Any = None
        self._tool_tags: dict[str, tuple[str, ...]] = {}
        # RLock, not Lock. To be precise about why, since a plain Lock
        # would work today: NOTHING here currently re-enters the lock --
        # `check()` deliberately does not hold it across `resolve()`,
        # `stamped()`, or its service reads. But those public methods DO
        # compose (`check` -> `resolve` -> `_load_payload`, `check` ->
        # `stamped`), so a plain Lock would turn any later edit that
        # widens one of them into a silent self-deadlock instead of a
        # visible bug, for a saving of one owner check per acquire.
        #
        # The invariant that actually matters, and must be preserved: no
        # critical section holds this lock across a call into
        # `self._service` -- `stamp`'s session approval and `check`'s
        # kill-switch/session reads are all made OUTSIDE it. The single
        # deliberate exception is `_load_payload`'s `store.load()`, held
        # so N concurrent children cannot stampede the permission store;
        # that store never calls back into this gate.
        self._lock = threading.RLock()

    def begin_turn(self, run_id: str) -> None:
        """Drop ``run_id``'s stamps and invalidate the cached payload.

        Clearing stamps at turn start (not after a round trip) means a
        raising approval path can never leave a stale prior-turn stamp
        live for the next turn to consume -- the same discipline
        ``build_mcp_review_hook`` applies to its own stamps.

        Only ``run_id``'s own stamps are dropped. A sibling or parent run
        sharing this instance keeps whatever its user already decided:
        that is the whole point of keying by run.

        Args:
            run_id: The run whose turn is starting.
        """
        with self._lock:
            self._payload = None
            self._load_failed = False
            self._stamps = {
                key: value for key, value in self._stamps.items() if key[0] != run_id
            }
            if self._one_way_door_stamps is not None:
                self._one_way_door_stamps.clear_run(run_id)

    @contextlib.contextmanager
    def stamp_scope(self, run_id: str) -> Iterator[None]:
        """Snapshot ``run_id``'s stamps on enter; RESTORE (not merge) on exit.

        task-628, re-scoped by PR2a Task 5. Wired as part of
        ``AgentService``'s ``review_state_scope`` so it wraps every NESTED
        sub-agent run, mirroring ``MCPToolProvider.stamp_scope``.

        **Per-run keying is now the real mechanism.** A child's
        ``begin_turn(child_run_id)`` no longer touches the parent's
        stamps at all, so the clobber this scope was introduced to prevent
        cannot happen even with the scope unwired. This remains for the
        nested/inline path as belt-and-braces -- it guarantees the
        parent's slice is byte-identical after a nested run regardless of
        what that run did -- and because the seam is public: other
        providers implement ``stamp_scope`` and
        ``console_agent_bridge._combine_state_scopes`` composes three of
        them into the one ``review_state_scope`` the service holds.

        Unlike the pre-Task-5 version this does NOT restore ``_payload``.
        That is a shared config cache, not per-run state; restoring a
        snapshot of it could resurrect a payload a CONCURRENT sibling's
        ``begin_turn`` had deliberately invalidated, and the only cost of
        leaving it invalidated is one extra permission-store load.

        Args:
            run_id: The run whose slice is snapshotted and restored --
                normally the PARENT's, since it is the parent's already
                decided verdicts a nested run must not disturb.

        Yields:
            None. On exit ``run_id``'s stamps are put back exactly as they
            were, discarding whatever the nested run recorded against that
            same run id -- a restore, never a merge. Other runs' slices
            are untouched in both directions.
        """
        with self._lock:
            snapshot = {
                key: value for key, value in self._stamps.items() if key[0] == run_id
            }
            owd_snapshot = (
                self._one_way_door_stamps.snapshot_run(run_id, clear=False)
                if self._one_way_door_stamps is not None
                else None
            )
        try:
            yield
        finally:
            with self._lock:
                self._stamps = {
                    key: value
                    for key, value in self._stamps.items()
                    if key[0] != run_id
                }
                self._stamps.update(snapshot)
                if self._one_way_door_stamps is not None:
                    if owd_snapshot is not None:
                        self._one_way_door_stamps.restore_run(run_id, owd_snapshot)
                    else:
                        self._one_way_door_stamps.clear_run(run_id)

    def stamped(self, run_id: str, tool_name: str) -> str | None:
        """Peek at ``run_id``'s stamped decision for ``tool_name``, if any.

        Non-destructive: several calls to the same tool within one turn
        must all observe the same verdict, so reading never removes it --
        only ``begin_turn`` clears (mirrors
        ``MCPToolProvider.stamped_decision``'s Finding F1 contract).

        Args:
            run_id: The run whose verdict is being read.
            tool_name: The built-in tool's LLM-facing name.

        Returns:
            The decision string this run stamped this turn, or ``None``.
        """
        stamp = self._stamp_detail(run_id, tool_name)
        return stamp.decision if stamp is not None else None

    def _stamp_detail(self, run_id: str, tool_name: str) -> ApprovalStamp | None:
        with self._lock:
            return self._stamps.get((run_id, tool_name))

    def _owd_stamps(self) -> Any:
        stamps = self._one_way_door_stamps
        if stamps is None:
            from tldw_chatbook.MCP.one_way_door import OneWayDoorStampStore

            stamps = OneWayDoorStampStore()
            self._one_way_door_stamps = stamps
        return stamps

    def register_tool_tags(self, tool_name: str, tags: Sequence[str]) -> None:
        """Remember ``tool_name``'s risk tags so name-only ``stamp()`` enforces OWD."""
        normalized = tuple(str(tag) for tag in tags if tag)
        with self._lock:
            self._tool_tags[tool_name] = normalized

    def discard_one_way_door_call(
        self, run_id: str, call_id: str | None = None
    ) -> None:
        """Unconditionally consume any single-use OWD stamp for ``(run_id, call_id)``."""
        if self._one_way_door_stamps is None:
            return
        if call_id is None:
            from tldw_chatbook.Agents.run_context import current_tool_call_id

            call_id = current_tool_call_id()
        self._one_way_door_stamps.discard_call(run_id, call_id)

    def stamp_one_way_door_call(
        self,
        run_id: str,
        call_id: str,
        tool_name: str,
        args: Mapping[str, Any] | None,
        decision: str,
        *,
        unanswered: bool = False,
    ) -> None:
        """Record a single-use, call-id + args-bound stamp for one one-way-door call."""
        with self._lock:
            self._owd_stamps().record(
                run_id,
                call_id,
                decision,
                tool_name,
                args,
                unanswered=unanswered,
            )

    def stamp(
        self,
        run_id: str,
        tool_name: str,
        decision: str,
        *,
        unanswered: bool = False,
        tags: Sequence[str] = (),
        args: Mapping[str, Any] | None = None,
    ) -> None:
        """Record ``run_id``'s decision for ``tool_name`` this turn.

        ``"always_allow"`` is accepted as a permitting stamp for THIS
        call only -- Constraint 3 (P1 is session-scoped only) means it is
        never persisted via ``set_tool_state``; the built-in approval
        card does not offer that option in the first place, but the gate
        does not trust the caller to have enforced that and simply never
        makes the call that would write it.

        Args:
            run_id: The run this decision belongs to. A stamp is only ever
                visible to that run's own ``check()``.
            tool_name: The built-in tool's LLM-facing name.
            decision: The verdict string from the approval card.
            unanswered: Whether the decision defaulted from an unresolved round.
            tags: Optional risk tags for the built-in tool.
            args: Optional invocation arguments for Layer-B classification.
        """
        from tldw_chatbook.MCP.one_way_door import (
            classify_invocation_one_way_door,
            coerce_one_way_door_verdict,
        )

        with self._lock:
            registered_tags = self._tool_tags.get(tool_name, ())
        effective_tags = tuple(
            dict.fromkeys((*registered_tags, *(str(t) for t in tags if t)))
        )
        if (
            classify_invocation_one_way_door(
                BUILTIN_TOOL_SERVER_KEY,
                tool_name,
                args,
                tags=effective_tags,
                source="builtin",
            )
            is not None
        ):
            decision = coerce_one_way_door_verdict(decision)
        with self._lock:
            self._stamps[(run_id, tool_name)] = approval_stamp(
                decision, unanswered=unanswered
            )
        # Outside the lock on purpose: a session approval calls into the
        # control-plane service, and no gate lock is ever held across a
        # call into foreign code.
        from .approval_observation import publish_grant_application

        if decision == "approve_session" and (self._service is None or getattr(self._service, "approve_for_session", None) is None):
            publish_grant_application("not_applied", error_code="writer_unavailable")
        if decision == "approve_session" and self._service is not None:
            approve = getattr(self._service, "approve_for_session", None)
            if approve is not None:
                try:
                    approve(
                        BUILTIN_TOOL_SERVER_KEY,
                        tool_name,
                        profile_id=self._profile_id,
                    )
                except Exception as exc:  # noqa: BLE001 — best effort
                    publish_grant_application("failed", error_code="writer_failed")
                    logger.warning(f"builtin session approval failed: {exc}")

    def _load_payload(self) -> dict:
        # Constraint 8: one load per turn. A missing service, or any
        # failure reaching the store, resolves against {} -- the allow
        # floor, with risk flooring intact.
        #
        # The real accessor: `UnifiedMCPControlPlaneService.permission_store`
        # is a property returning `MCPPermissionStore | None` (there is no
        # `_load_payload`-named method on the service); its `.load()` is
        # what returns the raw payload dict (see
        # `unified_control_plane_service.py`'s `effective_tool_states`,
        # `gate_tool_test`, etc., which all follow this same
        # `store = self.permission_store; ...; store.load()` shape).
        #
        # Held under `self._lock` for the whole check-then-fill so N
        # concurrent children cannot each miss the cache and stampede the
        # store; the lock is reentrant, so a caller already holding it is
        # fine. `store.load()` is a local file read that never calls back
        # into this gate.
        with self._lock:
            if self._payload is None:
                self._payload = {}
                self._load_failed = False
                if self._service is not None:
                    try:
                        store = getattr(self._service, "permission_store", None)
                        if store is not None:
                            loaded = store.load()
                            if isinstance(loaded, dict):
                                self._payload = loaded
                    except Exception as exc:  # noqa: BLE001 — fail CLOSED
                        # TASK-32806.3 / Qodo #1: an unreadable store must not
                        # resolve untagged built-ins from the allow floor.
                        self._load_failed = True
                        logger.warning(f"builtin permission load failed: {exc}")
            return self._payload

    def _strict_payload(self) -> Mapping[str, Any]:
        """Read fresh authority through its owner, without touching the turn cache."""
        try:
            store = getattr(self._service, "permission_store", None)
            if store is None:
                raise PermissionStoreSnapshotError("unavailable")
            snapshot = store.read_snapshot_strict()
        except PermissionStoreSnapshotError:
            raise
        except Exception as exc:
            # Service access can fail independently of the store's strict reader.
            # Keep private exception text out of the public refusal and logs.
            raise PermissionStoreSnapshotError("unavailable") from exc
        if not snapshot.file_exists:
            raise PermissionStoreSnapshotError("missing")
        if (
            not isinstance(self._profile_id, str)
            or not self._profile_id
            or self._profile_id not in snapshot.payload["profiles"]
        ):
            raise PermissionStoreSnapshotError("profile_unavailable")
        return snapshot.payload

    def resolve(self, tool: Tool, *, strict: bool = False) -> EffectiveToolState:
        """Resolve ``tool``'s effective state (no stamps, no kill switch).

        The gate captures one permission profile at construction and uses
        that exact id for every resolution and session-approval path.

        Args:
            tool: The built-in tool to resolve.
            strict: Read fresh, existing authority without legacy recovery.

        Raises:
            PermissionStoreSnapshotError: Strict authority or the captured
                profile is unavailable. Ordinary callers retain their defaults.
        """
        self.register_tool_tags(tool.name, tool.risk_tags)
        if strict:
            # dev: strict callers read fresh, existing authority; _strict_payload
            # raises PermissionStoreSnapshotError on unavailability (their contract).
            return resolve_builtin_state(
                self._strict_payload(),
                tool_ref(tool),
                profile_id=self._profile_id,
            )
        payload = self._load_payload()
        if self._load_failed:
            # TASK-32806.3 / Qodo #1: a non-strict resolve against an unreadable
            # store must fail CLOSED, not resolve untagged built-ins from the
            # allow floor.
            return EffectiveToolState(state="deny", origin="gate_error")
        return resolve_builtin_state(
            payload, tool_ref(tool), profile_id=self._profile_id
        )

    def _kill_switch(self) -> bool:
        if self._service is None:
            return False
        getter = getattr(self._service, "get_kill_switch", None)
        if getter is None:
            return False
        try:
            return bool(getter())
        except Exception as exc:  # noqa: BLE001 — fail CLOSED
            # TASK-32806.3 / Qodo #1: an unreadable kill-switch is an absence
            # of knowledge on a SECURITY control -- block, do not allow.
            logger.warning(f"kill switch read failed: {exc}")
            return True

    def _session_approved(self, tool_name: str) -> bool:
        if self._service is None:
            return False
        checker = getattr(self._service, "is_session_approved", None)
        if checker is None:
            return False
        try:
            return bool(
                checker(
                    BUILTIN_TOOL_SERVER_KEY,
                    tool_name,
                    profile_id=self._profile_id,
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"session approval read failed: {exc}")
            return False

    def is_session_approved(self, tool_name: str) -> bool:
        """Public read of whether ``tool_name`` has a live session approval.

        Review finding 1 (task-545/T6): exposed for
        ``console_chat_controller.build_tool_review_hook``, which must
        skip adding a pending row for a tool that is already
        session-approved -- ``resolve()``/``resolve_builtin_state`` read
        the permission store ONLY and never consult session approvals (by
        design, mirroring ``resolve_effective_state``'s own store-only
        contract), so without this read a user who picks "Approve for
        session" would be re-prompted on the very next turn even though
        ``check()`` (via ``_session_approved``, below) already honors it
        at execution time. Thin wrapper over the existing private
        ``_session_approved`` -- kept as two names so ``check()``'s own
        call site never has to change, and so this public one reads as
        the intentional, stable seam a caller outside this class should
        use.
        """
        return self._session_approved(tool_name)

    def list_session_approvals(self) -> list[tuple[str, str]]:
        """Live session approvals for THIS gate's built-ins (task-32291).

        The built-in half of the review surface. Session grants all live in
        the control-plane service's one set (``stamp()`` above writes there
        under ``BUILTIN_TOOL_SERVER_KEY``), so this is a scoped read of
        that: only this gate's captured profile, only built-in tools -- an
        MCP server's grant is not the built-in gate's to report.

        Returns:
            Sorted ``(server_key, tool_name)`` pairs, always with
            ``server_key == BUILTIN_TOOL_SERVER_KEY``. Empty for a
            service-less gate or a failed read -- same fail-soft contract
            as ``_session_approved`` above.
        """
        if self._service is None:
            return []
        lister = getattr(self._service, "list_session_approvals", None)
        if lister is None:
            return []
        try:
            approvals = lister(profile_id=self._profile_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"session approval list failed: {exc}")
            return []
        return [
            (server_key, tool_name)
            for server_key, tool_name in approvals
            if server_key == BUILTIN_TOOL_SERVER_KEY
        ]

    def revoke_session_approval(self, server_key: str, tool_name: str) -> bool:
        """Drop one built-in session approval (task-32291).

        Scoped the same way ``list_session_approvals`` is: a non-built-in
        ``server_key`` is refused here rather than forwarded, so the
        built-in facade can never revoke an MCP server's grant.

        Args:
            server_key: Must be ``BUILTIN_TOOL_SERVER_KEY``.
            tool_name: The built-in tool's LLM-facing name.

        Returns:
            ``True`` if a grant was held and is now gone; ``False``
            otherwise (no service, wrong server key, nothing granted, or a
            failed call).
        """
        if self._service is None or server_key != BUILTIN_TOOL_SERVER_KEY:
            return False
        revoke = getattr(self._service, "revoke_session_approval", None)
        if revoke is None:
            return False
        try:
            return bool(revoke(server_key, tool_name, profile_id=self._profile_id))
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"session approval revoke failed: {exc}")
            return False

    def check(
        self,
        tool: Tool,
        run_id: str,
        *,
        args: Mapping[str, Any] | None = None,
        call_id: str | None = None,
    ) -> str | None:
        """Keep the compatible refusal-string API over one detailed check."""
        return self.check_detailed(
            tool, run_id, args=args, call_id=call_id
        ).refusal

    def check_detailed(
        self,
        tool: Tool,
        run_id: str,
        *,
        strict: bool = False,
        allow_session_approvals: bool = True,
        args: Mapping[str, Any] | None = None,
        call_id: str | None = None,
    ) -> BuiltinGateDecision:
        """Execution-time verdict for ``run_id``'s call to ``tool``.

        Args:
            tool: The built-in tool about to execute.
            run_id: The run dispatching this call -- the ONLY run whose
                stamps may permit it. ``BuiltinToolProvider.invoke``
                supplies this from ``run_context.current_run_id()`` (the
                ``ToolProvider.invoke`` Protocol has no run parameter to
                thread it through; see that module's docstring). ``""``
                means "no agent run bound one", which matches no stamp any
                review hook ever writes -- such a call falls through to
                the resolved state exactly as it did before per-run
                keying.
            strict: Use one fresh strict snapshot for both kill switch and
                effective state, returning a structured refusal on failure.
            allow_session_approvals: Consult the service's session grants when
                Ask has no stamp. Exact-effect callers disable this fallback.

        Returns:
            A detailed result whose refusal is ``None`` when the call may
            proceed, else the existing human-readable refusal reason.
            Its optional fact never overrides this gate decision. Never raises for
            a well-formed ``Tool`` (a subclass whose ``name``/
            ``description``/``parameters``/``risk_tags`` property itself
            raises would still propagate here); callers still wrap this
            in a try/except and fail closed (see
            ``BuiltinToolProvider.invoke``).
        """
        self.register_tool_tags(tool.name, tool.risk_tags)
        if call_id is None:
            from tldw_chatbook.Agents.run_context import current_tool_call_id

            effective_call_id = current_tool_call_id()
        else:
            effective_call_id = call_id
        if strict:
            try:
                payload = self._strict_payload()
            except PermissionStoreSnapshotError:
                self.discard_one_way_door_call(run_id, effective_call_id)
                return BuiltinGateDecision(
                    "tool permission authority is unavailable",
                    refusal_code="unavailable",
                )
            kill_switch = payload["kill_switch"]
        else:
            kill_switch = self._kill_switch()
        if kill_switch:
            # task-32285 (Qodo #2597 #2): the sentence has ONE definition,
            # `Agents.tool_refusals.TOOL_KILL_SWITCH_REFUSAL` -- this was
            # a raw literal, and the other four sites each had their own
            # copy, while downstream classifiers key on the wording.
            self.discard_one_way_door_call(run_id, effective_call_id)
            return BuiltinGateDecision(
                TOOL_KILL_SWITCH_REFUSAL,
                refusal_code="kill_switch" if strict else None,
            )

        # An effective `deny` (the user set the tool -- or its server
        # default -- to "Off") is absolute: it must be consulted BEFORE
        # any permitting stamp or session approval, never after. Built-in
        # tools have no catalog filtering (unlike MCP's
        # `compose_catalog`, which never discloses a denied tool to the
        # model in the first place) -- this `check()` is the ONLY thing
        # standing between the model and execution, so a stamp or a live
        # session approval must never be allowed to shadow a resolved
        # deny. `resolve()` is cheap here even on the stamped path:
        # `_load_payload` caches per turn (`begin_turn()` clears it), so
        # this adds no extra I/O within a turn.
        state = (
            resolve_builtin_state(payload, tool_ref(tool), profile_id=self._profile_id)
            if strict
            else self.resolve(tool)
        )
        if state.state == "deny":
            self.discard_one_way_door_call(run_id, effective_call_id)
            return BuiltinGateDecision(
                f"tool is set to Off: {tool.name}",
                "denied",
                refusal_code="denied" if strict else None,
            )

        from tldw_chatbook.MCP.one_way_door import classify_invocation_one_way_door

        if (
            classify_invocation_one_way_door(
                BUILTIN_TOOL_SERVER_KEY,
                tool.name,
                args,
                tags=tuple(tool.risk_tags),
                source="builtin",
            )
            is not None
        ):
            owd_detail = (
                self._one_way_door_stamps.pop_verified_detail(
                    run_id, effective_call_id, tool.name, args
                )
                if self._one_way_door_stamps is not None
                else None
            )
            if owd_detail is not None:
                owd_verdict, owd_unanswered = owd_detail
                if owd_verdict == "approve_once":
                    return BuiltinGateDecision(
                        None, None if owd_unanswered else "approved"
                    )
                return BuiltinGateDecision(
                    user_denial_refusal(tool.name),
                    None if owd_unanswered else "denied",
                    refusal_code="denied" if strict else None,
                )
            return BuiltinGateDecision(
                f"tool requires approval and none was granted: {tool.name}",
                refusal_code="approval_required" if strict else None,
            )

        detail = self._stamp_detail(run_id, tool.name)
        stamp = detail.decision if detail is not None else None
        if stamp == "deny":
            return BuiltinGateDecision(
                user_denial_refusal(tool.name),
                detail.approval_decision,
                refusal_code="denied" if strict else None,
            )
        if isinstance(stamp, str) and stamp in _PERMITTING:
            return BuiltinGateDecision(None, detail.approval_decision)

        if state.state == "allow":
            return BuiltinGateDecision(None)
        if allow_session_approvals and self._session_approved(tool.name):
            return BuiltinGateDecision(None, "approved")
        # "ask" with no stamp and no session approval: fail closed. In P1
        # this is unreachable (nothing is tagged high-risk yet); P2's
        # mutating tools make it live.
        return BuiltinGateDecision(
            f"tool requires approval and none was granted: {tool.name}",
            refusal_code="approval_required" if strict else None,
        )


def build_builtin_gate(
    service: Any | None = None, *, profile_id: str = "default"
) -> BuiltinToolGate:
    """Construct the real gate.

    No app-discovery sketch here: `self.app.unified_mcp_service` (the
    established pattern -- see `console_chat_controller.py`'s
    `_compose_mcp_provider`/`_record_cancelled_approval_decisions`, and
    `mcp_workbench.py`) is only reachable from a Textual widget/screen's
    `.app` property, not from a bare module-level function. There is no
    equivalent global/class-level accessor to fall back on. The caller
    that already has app access (the agent bridge / console controller,
    Task 6) is responsible for passing `service` explicitly; `service=None`
    yields a service-less gate, which is fail-closed-correct per
    Constraint 7 (untagged tools still run, `"mutates"` tools still fail
    closed) rather than "ungated".

    Args:
        service: The control-plane service (typically
            `UnifiedMCPControlPlaneService`) whose `permission_store`,
            `get_kill_switch`, `is_session_approved`, and
            `approve_for_session` the gate reads and calls. `None` builds
            a service-less gate that still gates (fail-closed), not an
            ungated one.
        profile_id: Exact permission profile captured by the gate.

    Returns:
        A `BuiltinToolGate` wired to `service`.
    """
    return BuiltinToolGate(service, profile_id=profile_id)


# --- task-627 (P2 Task 2): settings-time enumeration ------------------------
#
# A settings-time enumerator lives beside the runtime gate deliberately, to
# keep one definition of how a built-in tool maps to a `GatedToolRef`
# (`tool_ref`, above) shared between the execution-time gate and the
# permissions UI.


def _stored_builtin_tool_names(payload: dict) -> set[str]:
    """Names with a persisted decision under the built-in tool namespace.

    Args:
        payload: A loaded permission-store payload; tolerates a malformed
            shape (e.g. a hand-edited file) at every nesting level below the
            top-level mapping via ``_as_mapping``.

    Returns:
        The set of tool names with a ``tools`` entry under
        ``profiles.default.servers[BUILTIN_TOOL_SERVER_KEY]``.
    """
    profile = _as_mapping(_as_mapping(payload.get("profiles")).get(_DEFAULT_PROFILE_ID))
    servers = _as_mapping(profile.get("servers"))
    server_entry = _as_mapping(servers.get(BUILTIN_TOOL_SERVER_KEY))
    tools = _as_mapping(server_entry.get("tools"))
    return set(tools.keys())


@dataclass(frozen=True)
class BuiltinPermRow:
    """One built-in tool's row for the permissions UI.

    Attributes:
        name: The tool's LLM-facing name.
        description: One-line description, empty for an orphaned entry.
        effective: State resolved by ``resolve_builtin_state`` -- NEVER by
            the MCP resolver (see the design doc's spike findings).
        orphaned: True when a stored decision exists for a name no live
            built-in tool provides. Such rows must stay listed so the user
            can clear a decision for a tool a later release removed.
    """

    name: str
    description: str
    effective: EffectiveToolState
    orphaned: bool = False


def builtin_permission_rows(payload: dict) -> list[BuiltinPermRow]:
    """Enumerate built-in tools with their effective permission state.

    Settings-time enumeration: constructs a throwaway ``BuiltinToolProvider``
    (cheap -- it builds two Tool objects and its gate is lazy, built only on
    ``invoke()``), so no agent run is started and no gate is created.

    Args:
        payload: A loaded permission-store payload; ``{}`` is valid and
            resolves everything to the built-in allow floor.

    Returns:
        One row per live built-in tool, plus one per stored ``agent:builtin``
        tool entry with no matching live tool (``orphaned=True``), sorted by
        name.
    """
    from tldw_chatbook.Agents.tool_catalog import BuiltinToolProvider

    provider = BuiltinToolProvider()
    rows: list[BuiltinPermRow] = []
    live: set[str] = set()
    for entry in provider.list_catalog():
        tool = provider.tool_for(entry.name)
        if tool is None:  # defensive: catalog/registry disagree
            continue
        live.add(entry.name)
        rows.append(
            BuiltinPermRow(
                name=entry.name,
                description=entry.one_line_description,
                effective=resolve_builtin_state(payload, tool_ref(tool)),
            )
        )

    for name in _stored_builtin_tool_names(payload) - live:
        rows.append(
            BuiltinPermRow(
                name=name,
                description="",
                effective=resolve_builtin_state(
                    payload,
                    GatedToolRef(
                        server_key=BUILTIN_TOOL_SERVER_KEY,
                        name=name,
                        description="",
                        input_schema=None,
                        tags=(),
                    ),
                ),
                orphaned=True,
            )
        )
    return sorted(rows, key=lambda row: row.name)


# --- task-3240: unified [tools]/[console] REGISTRATION gate enumerator -----
#
# `builtin_permission_rows()` (above) enumerates the PERMISSION layer -- one
# row per LIVE tool a gate-enabled `BuiltinToolProvider` already registered.
# It cannot represent a gate-OFF tool at all (no instance to build a row
# from), which is exactly the layer conflation task-3240's design doc
# rejects: registration and permission are different concerns, and the
# affordance for "is this tool even switched on" belongs beside the other
# [mcp]-source config toggles (Servers mode's built-in detail pane), not
# folded into the Permissions matrix. `ToolGate`/`all_tool_gates()` are that
# enumerator's single source of truth.


@dataclass(frozen=True)
class ToolGate:
    """One ``[tools]``/``[console]`` registration gate, on or off.

    Unlike ``BuiltinPermRow``, this enumerates every KNOWN gate regardless
    of its current state -- the UI needs rows for gates that are OFF, which
    is exactly why it cannot ask a provider (a provider only lists what its
    own gates already permit; ``_GATEABLE_BUILTINS``'s own docstring in
    ``tool_catalog.py`` makes the identical argument for that table).

    Attributes:
        section: The config table the gate's ``key`` lives under -- ``
            "tools"`` for the ``[tools] <x>_enabled`` convention
            (``_GATEABLE_BUILTINS`` and ``web_deep_search``) or ``
            "console"`` for the ``[console] local_tools_enabled`` master
            switch.
        key: The config key within ``section``.
        tool_name: The LLM-facing tool name -- or, for the local group's
            master switch (which gates a GROUP, not a single tool), the
            config key itself.
        title: Plain-language display name (task-32284). For a
            ``_GATEABLE_BUILTINS`` row it IS that row's ``title``, so the
            MCP hub and the first-run wizard cannot name the same gate
            differently; the hand-listed local gates carry theirs below.
        description: One-line description for display (the hub renders it
            as the row's tooltip).
        enabled: The gate's current state, read through
            ``coerce_bool_setting`` -- never raw truthiness (task-3240's
            Critical prerequisite fixed the identical bug one layer down,
            in ``tool_catalog.py``'s registration read; this enumerator
            must never reintroduce it one layer up).
        group: ``"builtin"`` (the ``_GATEABLE_BUILTINS`` rows) or ``
            "local"`` (the local-workspace-tool group: its master switch
            plus ``web_deep_search``, which shares the group it masters).
        effect_scope: task-35153 -- WHEN flipping the gate takes effect,
            the one truth every gate surface renders (hub pane, Settings
            Tools & MCP category, first-run Tools step). ``next-chat``
            because every provider behind this pane is rebuilt per Console
            agent run (``Chat/console_agent_bridge.py``'s
            ``_compose_run_registry_and_allowed`` constructs
            ``BuiltinToolProvider``; ``console_chat_controller.py``'s
            ``_compose_local_provider`` constructs ``LocalToolProvider``);
            ``restart`` only for a gate that ALSO decides something built
            once per process start (external MCP publication, whose tool
            list ``MCPServer`` builds when it starts).
    """

    section: str
    key: str
    tool_name: str
    title: str
    description: str
    enabled: bool
    group: str
    effect_scope: str = "next-chat"

    @property
    def restart_required(self) -> bool:
        """Whether this gate also decides something built once per process start.

        task-35153: DERIVED from ``effect_scope`` (the single truth), kept
        because the hub pane's external-publication note reads it. Never
        re-add an independent ``restart_required`` field -- two flags over
        one fact is exactly the drift this task retired.
        """
        return self.effect_scope == EFFECT_SCOPE_RESTART


#: The local group's master-switch config key, named so it isn't re-typed
#: as a literal at every call/comparison site (the enumerator itself, and
#: the Servers-mode UI's master-vs-dependent branching).
LOCAL_TOOLS_MASTER_KEY = "local_tools_enabled"
LOCAL_TOOLS_DEFAULT_ENABLED = True

#: task-35153: the two effect scopes a gate can have. ``next-chat`` -- the
#: Console rebuilds its tool catalog every agent run, so the flip is live
#: at the next send, an open chat's included (TASK-47856: the label said
#: "next chat", so a user opened a new tab for a change the open chat picks
#: up anyway; the id keeps its old spelling). ``restart`` -- the gate ALSO
#: decides something built once per process start (the external MCP
#: server's published tool list), so that half needs a relaunch.
EFFECT_SCOPE_NEXT_CHAT = "next-chat"
EFFECT_SCOPE_RESTART = "restart"

#: task-35153: ONE short human string per scope (TASK-35018/35019
#: plain-language copy rules: one truth, no jargon). Rendered through
#: ``tool_gate_effect_suffix`` only -- never re-spelled at a call site.
EFFECT_SCOPE_LABELS: dict[str, str] = {
    EFFECT_SCOPE_NEXT_CHAT: "next send",
    EFFECT_SCOPE_RESTART: "restart to apply",
}


def tool_gate_effect_suffix(effect_scope: str) -> str:
    """The ONE rendering of one scope as a label suffix.

    Args:
        effect_scope: A scope from ``EFFECT_SCOPE_LABELS``.

    Returns:
        ``" (next send)"`` / ``" (restart to apply)"``, or ``""`` for an
        unknown scope (renders nothing rather than a wrong promise).
    """
    label = EFFECT_SCOPE_LABELS.get(effect_scope)
    return f" ({label})" if label else ""


def gate_effect_scopes() -> dict[tuple[str, str], str]:
    """Every gate's ``(section, key)`` -> effect scope, without reading config.

    task-35153: THE single scope assignment. ``all_tool_gates()`` rows take
    their ``effect_scope`` from this map, so the field can never disagree
    with itself; a new gate added to the enumerator without a scope here
    fails loudly (``KeyError``) instead of shipping an unlabeled row.
    Config-free on purpose: the first-run wizard renders scope suffixes
    from it without a disk read (its gate STATE deliberately comes from the
    in-memory ``app_config`` prefill, not the loader).

    Returns:
        One ``(section, key) -> scope`` entry per gate, covering exactly
        ``_gate_key_pairs()``.
    """
    from .code_review_models import CODE_REVIEW_GATE_KEY
    from .local_tool_provider import (
        ASK_USER_GATE_KEY,
        CHARACTER_TOOLS_GATE_KEY,
        WEB_DEEP_SEARCH_GATE_KEY,
    )
    from .tool_catalog import _GATEABLE_BUILTINS

    # Every builtin row and the local group's master/ask_user/character
    # gates are read at provider construction, once per Console agent run.
    # The one exception: web_deep_search -- its `[tools]` key is also read
    # by `MCP/local_server_tools.py::build_server_local_provider()`, which
    # the external MCP server runs once at startup (MCP/server.py), so
    # flipping it needs a restart for the external half.
    scopes: dict[tuple[str, str], str] = {
        ("tools", entry.gate_key): EFFECT_SCOPE_NEXT_CHAT
        for entry in _GATEABLE_BUILTINS
    }
    scopes.update(
        {
            ("console", LOCAL_TOOLS_MASTER_KEY): EFFECT_SCOPE_NEXT_CHAT,
            # Read when each Console turn composes the review provider.
            ("tools", CODE_REVIEW_GATE_KEY): EFFECT_SCOPE_NEXT_CHAT,
            ("tools", WEB_DEEP_SEARCH_GATE_KEY): EFFECT_SCOPE_RESTART,
            ("tools", ASK_USER_GATE_KEY): EFFECT_SCOPE_NEXT_CHAT,
            ("tools", CHARACTER_TOOLS_GATE_KEY): EFFECT_SCOPE_NEXT_CHAT,
        }
    )
    # TASK-34100.5.3: Full agent tools is read on every Console send
    # (ConsoleRuntime's light-surface reader) and decides nothing the
    # external MCP server publishes.
    from .plain_chat_tool_surface import FULL_AGENT_TOOLS_GATE_KEY

    scopes[("tools", FULL_AGENT_TOOLS_GATE_KEY)] = EFFECT_SCOPE_NEXT_CHAT
    return scopes


#: task-32284: the master switch's display name -- the raw config key is
#: unreadable as a label. Lives here, beside the enumerator that hands it
#: out, rather than in the one UI that happened to need it first.
LOCAL_TOOLS_MASTER_TITLE = "Local workspace, web, and Watchlists tools (master switch)"

#: task-32284: where the Tool gates pane actually is. Shared by the
#: Permissions legend's breadcrumb so the count never points at a place
#: the user has to guess ("the built-in server detail" named no pane).
#: TASK-36387: MCP is a Settings category (task-35150), not a screen.
TOOL_GATES_PANE_PATH = "Settings ▸ Tools & MCP ▸ Servers ▸ built-in row ▸ Tool gates"

#: Hand-written description for the local group's master switch -- it has
#: no corresponding Tool instance to read a description off of (it gates a
#: GROUP of tools, not one), unlike every _GATEABLE_BUILTINS row.
#:
#: task-3240 fix round 1 (Important 2): scoped to the Console/agent path
#: ONLY -- `MCP/local_server_tools.py`'s `build_server_local_provider()`
#: (external MCP-client serving, gated by `[mcp] expose_local_tools`)
#: never reads this key at all, so an enabled `web_deep_search` with this
#: master OFF is still live to external MCP clients. Wording-only fix;
#: making this switch also govern MCP exposure is a separate, out-of-scope
#: behavior change.
_LOCAL_TOOLS_MASTER_DESCRIPTION = (
    "Master switch for workspace, web, and Watchlists tools in the "
    "Console/agent path. On by default, but plain chat gets these tools only "
    "with Full agent tools on (ask_user and an opted-in web_deep_search need "
    "this switch either way); every call still follows the MCP permission "
    "state. Does NOT govern exposure to external MCP clients -- that's the "
    "separate [mcp] expose_local_tools switch."
)

#: Hand-written description for web_deep_search -- also has no Tool
#: instance (it's a LocalToolSpec, not a Tool ABC subclass; see
#: WEB_DEEP_SEARCH_GATE_KEY's own docstring in local_tool_provider.py).
_WEB_DEEP_SEARCH_DESCRIPTION = (
    "Multi-query web research; costs real money on paid providers. "
    "Applies to the next Console agent run; its publication to external "
    "MCP clients applies on their next client launch."
)

#: Hand-written like web_deep_search's -- native review is a tool provider,
#: not a Tool ABC subclass, so it has no _GATEABLE_BUILTINS row. Default ON
#: (CODE_REVIEW_DEFAULT_ENABLED): the guide alone starts no paid work.
_CODE_REVIEW_DESCRIPTION = (
    "Lets the Console assistant run a multi-model review of the bound "
    "workspace's changes with your saved reviewer team. On by default; "
    "reviewer runs still follow routing, consent and permission checks."
)

#: PRD Feature A (A12): hand-written like web_deep_search's -- ask_user is a
#: LocalToolSpec, not a Tool ABC subclass. Default ON (see ASK_USER_GATE_KEY).
_ASK_USER_DESCRIPTION = (
    "Lets an agent ask you up to four multiple-choice questions on a card "
    "above the Console transcript. On by default: it touches only your "
    "attention, never your data. Turn it off to remove the tool from every "
    "agent."
)

#: TASK-32954: hand-written like ask_user's -- character_search/get/save are
#: LocalToolSpecs, not a Tool ABC subclass. Default ON (see
#: CHARACTER_TOOLS_GATE_KEY): every save still asks via the mutates floor.
_CHARACTER_TOOLS_DESCRIPTION = (
    "Lets the Console assistant search, read, create, and update your local "
    "character cards (and set their avatars) when Full agent tools is on. On "
    "by default; every save asks for your approval first."
)


#: The web_deep_search gate's row title, shared by ``all_tool_gates()`` and
#: ``local_opt_in_gates()``.
WEB_DEEP_SEARCH_GATE_TITLE = "Deep web research (web_deep_search)"


def local_opt_in_gates() -> dict[str, tuple[str, str]]:
    """Local tools with their OWN default-off ``[tools]`` gate, without config.

    TASK-34100.5.3 review round 1: setup's Summary names these from the gate
    table, and must stay pure -- ``all_tool_gates()`` loads the live config,
    so the Summary (which reads the persisted mapping it is given) reads this
    instead.

    Returns:
        ``{tool name: (gate key, gate row title)}``.
    """
    from .local_tool_provider import WEB_DEEP_SEARCH_GATE_KEY

    return {"web_deep_search": (WEB_DEEP_SEARCH_GATE_KEY, WEB_DEEP_SEARCH_GATE_TITLE)}


def _gate_config_snapshot() -> tuple[dict, dict]:
    """Load the config ONCE and return its ``[tools]`` and ``[console]`` sections.

    task-32804.7: `all_tool_gates()` and `_off_tool_gate_status()` each read
    ~11 gate keys. Every `get_cli_setting` runs a full storage-admission pass
    (~4.8 ms, 482 syscalls) even against a warm cache, so 11 keys cost ~53 ms
    on the event loop -- re-run on every MCP-hub `_sync_children` pass and
    every Permissions-matrix Space press. All the keys live in just two
    sections, so one config load plus two dict reads replaces the per-key
    admission passes. The dict lookups reproduce `get_cli_setting`'s flat
    section read exactly (env overrides are already folded into the loaded
    config); `coerce_bool_setting` still guards every value.
    """
    from ..config import load_cli_config_and_ensure_existence

    config = load_cli_config_and_ensure_existence()
    tools_cfg = config.get("tools")
    console_cfg = config.get("console")
    return (
        tools_cfg if isinstance(tools_cfg, dict) else {},
        console_cfg if isinstance(console_cfg, dict) else {},
    )


def all_tool_gates(config: Mapping[str, Any] | None = None) -> list[ToolGate]:
    """Every ``[tools]``/``[console]`` registration gate, on or off.

    THE single source of truth for task-3240's MCP-hub gate affordance
    (Servers mode's built-in-source detail pane): every
    ``_GATEABLE_BUILTINS`` row (group ``"builtin"``, registration order),
    then the local group (group ``"local"``) -- its master switch
    (``[console] local_tools_enabled``) listed FIRST, since it masters the
    gate listed right after it, then ``web_deep_search``'s own gate.
    The legacy settings window used to hand-wire its own copy of these
    switches; it was removed (TASK-33244), so this enumerator is the only
    gate surface over these config keys.

    A builtin row's ``title``/``description`` come from its
    ``_GATEABLE_BUILTINS`` row (task-32284), not from a constructed Tool
    instance: the user-facing copy lives in ONE table that the first-run
    wizard renders too, and reading it needs no tool import -- which also
    retires the "Unavailable on this system." degrade path this used to
    need when an optional tool would not construct.

    TASK-34100.5.3 appends the ``"agent"`` group's one gate last:
    ``[tools] full_agent_tools_enabled``, the switch that gives plain Console
    chat the full agent surface (``plain_chat_tool_surface``).

    Args:
        config: TASK-34100.13 -- a config mapping to read the ``[tools]`` and
            ``[console]`` sections from instead of the loaded config, so the
            first-run Summary describes the file it just re-read and the
            Tools step the snapshot it is editing. ``None`` loads the config.

    Returns:
        Every gate in the order described above (the `_GATEABLE_BUILTINS`
        rows, then the local group's, then Full agent tools).
    """
    from ..config import coerce_bool_setting
    from .code_review_models import CODE_REVIEW_DEFAULT_ENABLED, CODE_REVIEW_GATE_KEY
    from .local_tool_provider import (
        ASK_USER_DEFAULT_ENABLED,
        ASK_USER_GATE_KEY,
        CHARACTER_TOOLS_DEFAULT_ENABLED,
        CHARACTER_TOOLS_GATE_KEY,
        WEB_DEEP_SEARCH_GATE_KEY,
    )
    from .tool_catalog import _GATEABLE_BUILTINS

    if config is None:
        tools_cfg, console_cfg = _gate_config_snapshot()
    else:
        tools_cfg = config.get("tools")
        console_cfg = config.get("console")
        tools_cfg = tools_cfg if isinstance(tools_cfg, Mapping) else {}
        console_cfg = console_cfg if isinstance(console_cfg, Mapping) else {}
    # task-35153: the ONE scope assignment (see `gate_effect_scopes`) --
    # rows read their scope from it, never from a per-row literal here.
    scopes = gate_effect_scopes()
    gates: list[ToolGate] = []
    for entry in _GATEABLE_BUILTINS:
        gates.append(
            ToolGate(
                section="tools",
                key=entry.gate_key,
                tool_name=entry.tool_name,
                title=entry.title,
                description=entry.blurb,
                enabled=coerce_bool_setting(
                    tools_cfg.get(entry.gate_key, False), False
                ),
                group="builtin",
                effect_scope=scopes[("tools", entry.gate_key)],
            )
        )
    gates.append(
        ToolGate(
            section="tools",
            key=CODE_REVIEW_GATE_KEY,
            tool_name="code_review_guide",
            title="Multi-model code review (code_review_*)",
            description=_CODE_REVIEW_DESCRIPTION,
            enabled=coerce_bool_setting(
                tools_cfg.get(CODE_REVIEW_GATE_KEY, CODE_REVIEW_DEFAULT_ENABLED),
                CODE_REVIEW_DEFAULT_ENABLED,
            ),
            group="builtin",
            effect_scope=scopes[("tools", CODE_REVIEW_GATE_KEY)],
        )
    )

    gates.append(
        ToolGate(
            section="console",
            key=LOCAL_TOOLS_MASTER_KEY,
            tool_name=LOCAL_TOOLS_MASTER_KEY,
            title=LOCAL_TOOLS_MASTER_TITLE,
            description=_LOCAL_TOOLS_MASTER_DESCRIPTION,
            enabled=coerce_bool_setting(
                console_cfg.get(LOCAL_TOOLS_MASTER_KEY, LOCAL_TOOLS_DEFAULT_ENABLED),
                LOCAL_TOOLS_DEFAULT_ENABLED,
            ),
            group="local",
            effect_scope=scopes[("console", LOCAL_TOOLS_MASTER_KEY)],
        )
    )
    gates.append(
        ToolGate(
            section="tools",
            key=WEB_DEEP_SEARCH_GATE_KEY,
            tool_name="web_deep_search",
            title=WEB_DEEP_SEARCH_GATE_TITLE,
            description=_WEB_DEEP_SEARCH_DESCRIPTION,
            enabled=coerce_bool_setting(
                tools_cfg.get(WEB_DEEP_SEARCH_GATE_KEY, False), False
            ),
            group="local",
            # The one restart-scoped gate here: it also decides what the
            # built-in MCP SERVER publishes -- `build_server_local_provider()`
            # filters `_default_specs()` for CONSOLE_AND_EXTERNAL_MCP exposure
            # once, when that server starts (MCP/server.py), so external
            # clients see the change only on their next launch. The
            # Console/agent half applies on the next run like every other
            # gate (task-35153's suffix says "restart to apply" for the
            # external half; the pane's restart note below explains it).
            effect_scope=scopes[("tools", WEB_DEEP_SEARCH_GATE_KEY)],
        )
    )
    gates.append(
        ToolGate(
            section="tools",
            key=ASK_USER_GATE_KEY,
            tool_name="ask_user",
            title="Ask you a question (ask_user)",
            description=_ASK_USER_DESCRIPTION,
            enabled=coerce_bool_setting(
                tools_cfg.get(ASK_USER_GATE_KEY, ASK_USER_DEFAULT_ENABLED),
                ASK_USER_DEFAULT_ENABLED,
            ),
            group="local",
            effect_scope=scopes[("tools", ASK_USER_GATE_KEY)],
        )
    )
    gates.append(
        ToolGate(
            section="tools",
            key=CHARACTER_TOOLS_GATE_KEY,
            tool_name="character_save",
            title="Character cards (character_*)",
            description=_CHARACTER_TOOLS_DESCRIPTION,
            enabled=coerce_bool_setting(
                tools_cfg.get(
                    CHARACTER_TOOLS_GATE_KEY, CHARACTER_TOOLS_DEFAULT_ENABLED
                ),
                CHARACTER_TOOLS_DEFAULT_ENABLED,
            ),
            group="local",
            effect_scope=scopes[("tools", CHARACTER_TOOLS_GATE_KEY)],
        )
    )
    from .plain_chat_tool_surface import (
        FULL_AGENT_TOOLS_DESCRIPTION,
        FULL_AGENT_TOOLS_GATE_KEY,
        FULL_AGENT_TOOLS_TITLE,
        full_agent_tools_enabled,
    )

    gates.append(
        ToolGate(
            section="tools",
            key=FULL_AGENT_TOOLS_GATE_KEY,
            tool_name="full_agent_tools",
            title=FULL_AGENT_TOOLS_TITLE,
            description=FULL_AGENT_TOOLS_DESCRIPTION,
            enabled=full_agent_tools_enabled(tools_cfg),
            group="agent",
            effect_scope=scopes[("tools", FULL_AGENT_TOOLS_GATE_KEY)],
        )
    )
    return gates


def _mcp_builtin_native_twins() -> dict[str, str]:
    """Built-in MCP tools that duplicate a gated native tool -> that gate's key.

    TASK-34100.13 (new-full-track-steps-02): the app's own MCP server
    (``builtin:tldw_chatbook``) offers ``create_note`` and the ADR-183
    character writes. With "Create note" left off in setup, the agent still
    had ``mcp__tldw_chatbook__create_note`` -- a parallel tool with the same
    effect, outside every gate. Reads (``list_characters``) have no twin.
    """
    from .local_tool_provider import CHARACTER_TOOLS_GATE_KEY

    return {
        "create_note": "create_note_enabled",
        "create_character": CHARACTER_TOOLS_GATE_KEY,
        "update_character": CHARACTER_TOOLS_GATE_KEY,
    }


def gated_off_mcp_builtin_twins(
    gates: list[ToolGate] | None = None,
) -> frozenset[str]:
    """Raw names of built-in MCP tools whose native twin's gate is off.

    Args:
        gates: A pre-fetched ``all_tool_gates()`` batch, or ``None`` to read
            the loaded config.

    Returns:
        The built-in server's raw tool names the agent catalog must drop.
    """
    if gates is None:
        gates = all_tool_gates()
    enabled = {gate.key: gate.enabled for gate in gates if gate.section == "tools"}
    # The [console] master drops the whole local group, the native character
    # tools included, so their twins go with it (TASK-34100.13 review F3).
    if any(
        gate.key == LOCAL_TOOLS_MASTER_KEY and not gate.enabled for gate in gates
    ):
        from .local_tool_provider import CHARACTER_TOOLS_GATE_KEY

        enabled[CHARACTER_TOOLS_GATE_KEY] = False
    return frozenset(
        name
        for name, gate_key in _mcp_builtin_native_twins().items()
        if not enabled.get(gate_key, False)
    )


def _gate_key_pairs() -> list[tuple[str, str]]:
    """Every gate's (section, key), in enumeration order, WITHOUT
    constructing any Tool — the cheap skeleton `all_tool_gates()` and the
    count path share so the key set can never drift between them."""
    from .code_review_models import CODE_REVIEW_GATE_KEY
    from .local_tool_provider import (
        ASK_USER_GATE_KEY,
        CHARACTER_TOOLS_GATE_KEY,
        WEB_DEEP_SEARCH_GATE_KEY,
    )
    from .tool_catalog import _GATEABLE_BUILTINS

    pairs: list[tuple[str, str]] = [
        ("tools", entry.gate_key) for entry in _GATEABLE_BUILTINS
    ]
    pairs.append(("tools", CODE_REVIEW_GATE_KEY))
    pairs.append(("console", LOCAL_TOOLS_MASTER_KEY))
    pairs.append(("tools", WEB_DEEP_SEARCH_GATE_KEY))
    pairs.append(("tools", ASK_USER_GATE_KEY))
    pairs.append(("tools", CHARACTER_TOOLS_GATE_KEY))
    from .plain_chat_tool_surface import FULL_AGENT_TOOLS_GATE_KEY

    pairs.append(("tools", FULL_AGENT_TOOLS_GATE_KEY))
    return pairs


def _off_tool_gate_status() -> tuple[int, bool]:
    """Read gate state once and summarize disabled registration gates.

    Returns:
        A pair of the disabled-gate count and whether the local-tools master
        gate is disabled.
    """
    from ..config import coerce_bool_setting
    from .code_review_models import CODE_REVIEW_DEFAULT_ENABLED, CODE_REVIEW_GATE_KEY
    from .local_tool_provider import (
        ASK_USER_DEFAULT_ENABLED,
        ASK_USER_GATE_KEY,
        CHARACTER_TOOLS_DEFAULT_ENABLED,
        CHARACTER_TOOLS_GATE_KEY,
    )

    tools_cfg, console_cfg = _gate_config_snapshot()
    off = 0
    local_master_off = False
    for section, key in _gate_key_pairs():
        if section == "console" and key == LOCAL_TOOLS_MASTER_KEY:
            default = LOCAL_TOOLS_DEFAULT_ENABLED
        elif section == "tools" and key == ASK_USER_GATE_KEY:
            # PRD A12: the one [tools] gate that defaults ON.
            default = ASK_USER_DEFAULT_ENABLED
        elif section == "tools" and key == CHARACTER_TOOLS_GATE_KEY:
            # TASK-32954: also defaults ON.
            default = CHARACTER_TOOLS_DEFAULT_ENABLED
        elif section == "tools" and key == CODE_REVIEW_GATE_KEY:
            default = CODE_REVIEW_DEFAULT_ENABLED
        else:
            default = False
        section_cfg = console_cfg if section == "console" else tools_cfg
        enabled = coerce_bool_setting(section_cfg.get(key, default), default)
        if enabled:
            continue
        off += 1
        if section == "console" and key == LOCAL_TOOLS_MASTER_KEY:
            local_master_off = True
    return off, local_master_off


def count_off_tool_gates() -> int:
    """Count disabled registration gates without constructing Tool objects."""
    return _off_tool_gate_status()[0]


def tool_gate_breadcrumb(gates: list[ToolGate] | None = None) -> str | None:
    """A one-line "N tool gate(s) are off" sentence, or ``None`` if none are.

    Shared text for task-3240's two discoverability breadcrumbs: the
    Permissions matrix's always-visible legend (primary) and
    ``MCPWorkbench._empty_tools_diagnosis()`` (secondary/partial, blind
    whenever any local tool source is non-empty -- see that method's own
    docstring). Both compute this fresh each render; ``gates`` lets a
    caller that already has a batch (e.g. one about to also render
    per-gate rows) reuse it instead of re-enumerating.

    Args:
        gates: A pre-fetched batch, or ``None`` to call ``all_tool_gates()``.

    Returns:
        The sentence, or ``None`` when every gate is on.
    """
    if gates is None:
        # Count-only path: no Tool construction (see count_off_tool_gates).
        off, local_master_off = _off_tool_gate_status()
    else:
        off = sum(1 for gate in gates if not gate.enabled)
        local_master_off = any(
            gate.key == LOCAL_TOOLS_MASTER_KEY and not gate.enabled for gate in gates
        )
    if off == 0:
        return None
    if local_master_off:
        return (
            "Workspace, web, and Watchlists tools are off. Enable 'Local "
            "workspace, web, and Watchlists tools' in Tools mode; the next "
            "Console agent run will use it. "
            f"{off} tool gate(s) are off in total — the rest are under "
            f"{TOOL_GATES_PANE_PATH}."
        )
    return (
        f"{off} tool gate(s) are off. Configure the workspace, web, and "
        "Watchlists master switch in Tools mode; other registration gates "
        f"are under {TOOL_GATES_PANE_PATH}."
    )
