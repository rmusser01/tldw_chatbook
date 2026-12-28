"""Owned MCP tools compose the existing provider's approval and typed-result path."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from contextvars import ContextVar
from typing import Any

from tldw_chatbook.Agents.agent_models import ToolCatalogEntry, ToolResult, ToolSchema
from tldw_chatbook.Agents.mcp_tool_provider import MCPToolProvider
from tldw_chatbook.MCP.connection_ownership import OwnedMCPInvocation, owned_invocation
from tldw_chatbook.MCP.unified_control_plane_service import UnifiedMCPControlPlaneService

_permission_profile = ContextVar("plugin_mcp_permission_profile", default=None)
_NATIVE_GATE = UnifiedMCPControlPlaneService.gate_tool_test
_NATIVE_ARG_RULE = UnifiedMCPControlPlaneService.arg_rule_allows_call


class PluginMCPProvider(MCPToolProvider):
    """Bind one captured plugin scope to exact reviewed tool definitions.

    Permission profile/persona and parent ceilings remain the normal MCP provider
    inputs; owning a package never substitutes for any of those gates.
    """

    def __init__(self, *, plugin_service, ownership, snapshot, **kwargs):
        self.plugins = plugin_service
        self.ownership = ownership
        self.snapshot = snapshot
        mappings = [
            row
            for row in json.loads(snapshot.mappings_json)
            if row["kind"] == "tool"
            and row["component_id"] in snapshot.selection
            and snapshot.inspection.inventory[row["component_id"]].kind == "mcp"
        ]
        self._tool_mappings = {row["target_reference"]: row for row in mappings}
        ceiling = kwargs.pop("maximum_tool_ids", None)
        hashes = kwargs.pop("maximum_definition_hashes", None)
        allowed = frozenset(self._tool_mappings)
        if ceiling is not None:
            allowed &= ceiling
        if hashes is not None:
            allowed = frozenset(
                key
                for key in allowed
                if hashes.get(key) == self._tool_mappings[key]["definition_digest"]
            )
        super().__init__(
            maximum_tool_ids=allowed,
            maximum_definition_hashes={
                key: self._tool_mappings[key]["definition_digest"] for key in allowed
            },
            owned_profile_ids=frozenset(
                key.partition("::")[0].removeprefix("local:") for key in allowed
            ),
            **kwargs,
        )

    def _kill_switch_engaged(self) -> bool:
        """Owned authority refuses unavailable switch state without logging it."""
        try:
            return bool(self._service.get_kill_switch())
        except Exception:  # noqa: BLE001
            return True

    def _current_persona_policy(self):
        from tldw_chatbook.Agents.persona_policy import PersonaToolPolicy

        try:
            policy = (
                self._persona_policy_provider()
                if self._persona_policy_provider is not None
                else None
            )
            if policy is not None and not isinstance(policy, PersonaToolPolicy):
                raise TypeError("invalid persona authority")
            return policy
        except Exception:  # noqa: BLE001
            raise PermissionError("plugin_permission_unavailable") from None

    def _persona_floor(self, state, tool):
        from tldw_chatbook.Agents.persona_policy import persona_floor_state

        policy = self._current_persona_policy()
        return (
            state if policy is None else persona_floor_state(state, policy, tool.name)
        )

    async def compose_catalog(self) -> None:
        self._catalog, self._entry_by_llm_name = [], {}
        self._not_connected_count = 0
        with self._decisions_lock:
            self._stamped_decisions.clear()
        try:
            self._current_persona_policy()
            if self._kill_switch_engaged():
                return
            for mapping in self._tool_mappings.values():
                await self.plugins.check_mcp_snapshot(
                    self.snapshot, mapping["component_id"]
                )
            await super().compose_catalog()
            renamed, catalog = {}, []
            for tool, state in self._entry_by_llm_name.values():
                mapping = self._tool_mappings[tool.tool_id]
                from .host_references import owned_mcp_tool_name

                name = owned_mcp_tool_name(
                    self.snapshot.installation_id, mapping["component_id"], tool.name
                )
                renamed[name] = (tool, state)
                catalog.append(
                    ToolCatalogEntry(
                        id=name,
                        name=name,
                        one_line_description=tool.description,
                        source="plugin_mcp",
                    )
                )
            self._entry_by_llm_name = renamed
            self._catalog = catalog
            self._current_persona_policy()
            if self._kill_switch_engaged():
                self._catalog, self._entry_by_llm_name = [], {}
        except Exception:  # noqa: BLE001
            self._catalog, self._entry_by_llm_name = [], {}
            self._not_connected_count = 0
            raise PermissionError("plugin_catalog_authority_unavailable") from None

    def _check_actor(self, tool) -> None:
        mapping = self._tool_mappings.get(tool.tool_id)
        if mapping is None:
            raise PermissionError("plugin_tool_not_reviewed")
        self.plugins.check_effect_actor(self.snapshot, mapping["component_id"])

    def pending_gate_for(
        self, llm_name: str, args: dict, call_id: str = "", rationale: str = ""
    ) -> Any:
        try:
            self._check_actor(self._entry_by_llm_name[llm_name][0])
        except Exception:  # noqa: BLE001
            return None
        return super().pending_gate_for(llm_name, args, call_id, rationale)

    def invoke(self, tool_id: str, args: dict) -> ToolResult:
        try:
            self._check_actor(self._entry_by_llm_name[tool_id][0])
            profile = self._profile_kwargs()
        except Exception:  # noqa: BLE001
            self._discard_owd_stamp()
            return ToolResult(
                ok=False,
                error="plugin_permission_unavailable",
                dispatch_state="not_started",
            )
        token = _permission_profile.set(profile)
        try:
            return super().invoke(tool_id, args)
        finally:
            _permission_profile.reset(token)

    def _check_permission(self, tool, args, decision=None):
        self._check_actor(tool)
        if (
            self._kill_switch_engaged()
            or self._profile_kwargs() != _permission_profile.get()
        ):
            raise PermissionError("plugin_permission_changed")
        state = self._persona_floor(
            self._service.gate_tool_test(tool, **self._profile_kwargs()), tool
        )
        if state.state == "deny":
            raise PermissionError("plugin_permission_changed")
        if (
            decision == "allowed"
            and state.state != "allow"
            and not self._arg_rule_allows_safe(tool, args)
        ):
            raise PermissionError("plugin_permission_changed")
        if decision == "approved-session" and not self._is_session_approved_safe(tool):
            raise PermissionError("plugin_permission_changed")

    def _check_result_permission(self, tool, args, decision):
        # Called under the original invocation's captured permission profile.
        self._check_permission(tool, args, decision)

    async def _check_invocation_permission(self, tool, args, decision):
        """Read the stock policy once, then apply the actor, profile and persona on their loop."""
        from tldw_chatbook.MCP.activation import tool_io
        from tldw_chatbook.MCP.console_snapshot import standard_console_sources
        from tldw_chatbook.MCP.permission_store import (
            arg_rule_allows,
            resolve_effective_state,
        )

        service = self._service

        def native_readers():
            return (
                standard_console_sources(service, _include_log=False, _bound=False)
                and "gate_tool_test" not in vars(service)
                and type(service).gate_tool_test is _NATIVE_GATE
                and "arg_rule_allows_call" not in vars(service)
                and type(service).arg_rule_allows_call is _NATIVE_ARG_RULE
            )

        custom_reads = {
            "_check_permission",
            "_kill_switch_engaged",
            "_arg_rule_allows_safe",
        }
        if (
            type(self) is not PluginMCPProvider
            or custom_reads.intersection(vars(self))
            or not native_readers()
        ):
            self._check_permission(tool, args, decision)
            return lambda: self._check_permission(tool, args, decision)

        self._check_actor(tool)
        local, selected = service.local_service, service.local_service.store
        expected = service._permission_store

        def read_policy():
            if (
                not native_readers()
                or service.local_service is not local
                or local.store is not selected
            ):
                raise PermissionError("plugin_permission_changed")
            store = service.permission_store
            if store is None or (expected is not None and store is not expected):
                raise PermissionError("plugin_permission_changed")
            # Capture the observed token under the same reentrant lock as load.
            # Later writes invalidate it before publishing the updated policy.
            with store.mutation_fence():
                payload = store.load()
                publication = store._permission_publication
                return store, store.path, payload, publication, publication.token

        try:
            store, path, payload, publication, token = await tool_io(read_policy)
        except Exception:
            # As with the synchronous kill switch, unavailable policy blocks the call.
            raise PermissionError("plugin_permission_changed") from None

        def require_current():
            self._check_actor(tool)
            profile = self._profile_kwargs()
            if (
                self._service is not service
                or service.local_service is not local
                or local.store is not selected
                or service._permission_store is not store
                or store.path != path
                or not native_readers()
                or profile != _permission_profile.get()
                or payload.get("kill_switch", False)
            ):
                raise PermissionError("plugin_permission_changed")
            state = self._persona_floor(
                resolve_effective_state(payload, tool, **profile), tool
            )
            if state.state == "deny" or (
                decision == "allowed"
                and state.state != "allow"
                and not arg_rule_allows(payload, tool, args, **profile)
            ):
                raise PermissionError("plugin_permission_changed")
            if decision == "approved-session" and not self._is_session_approved_safe(
                tool
            ):
                raise PermissionError("plugin_permission_changed")
            if (
                store._permission_publication is not publication
                or token is None
                or publication.token is not token
                or publication.pending
                or publication.uncertain
            ):
                raise PermissionError("plugin_permission_changed")

        require_current()
        return require_current

    def _result_currentness(self, tool, args, decision):
        current = super()._result_currentness(tool, args, decision)
        snapshot = self.snapshot
        mapping = dict(self._tool_mappings[tool.tool_id])

        def check():
            current()
            if (
                self.snapshot != snapshot
                or self._tool_mappings.get(tool.tool_id) != mapping
            ):
                raise PermissionError("plugin_result_authority_changed")
            self.plugins.fences.check_snapshot(snapshot)
            self.plugins._call_from_agent(
                lambda: self.plugins._admission.check(snapshot, mapping["component_id"])
            )
            # That existing owner check can wait; re-read permission/automatic
            # authority after it, preserving the original same-call approval.
            current()

        return check

    def _check_passive_result_permission(self, tool, args, decision, profile):
        # Bind only the original permission profile, never a spent run/owner.
        token = _permission_profile.set(profile)
        try:
            super()._check_passive_result_permission(tool, args, decision, profile)
        finally:
            _permission_profile.reset(token)

    def _apply_verdict(
        self, verdict, tool, args, *, unanswered=False, one_way_door=False
    ):
        try:
            self._check_permission(tool, args)
        except Exception:  # noqa: BLE001
            return ToolResult(
                ok=False,
                error="plugin_permission_changed",
                dispatch_state="not_started",
            )
        return super()._apply_verdict(
            verdict, tool, args, unanswered=unanswered, one_way_door=one_way_door
        )

    def _execute(self, tool, args, *, decision):
        mapping = self._tool_mappings.get(tool.tool_id)
        if mapping is None:
            return ToolResult(
                ok=False, error="plugin_tool_not_reviewed", dispatch_state="not_started"
            )
        try:
            self._check_permission(tool, args, decision)
            self.plugins.fences.check_snapshot(self.snapshot)
            self.plugins._call_from_agent(
                lambda: self.plugins._admission.check(
                    self.snapshot, mapping["component_id"]
                )
            )
        except Exception:  # noqa: BLE001
            return ToolResult(
                ok=False,
                error="plugin_tool_authority_changed",
                dispatch_state="not_started",
            )
        token = owned_invocation.set(
            OwnedMCPInvocation(
                self.ownership,
                self.snapshot,
                mapping["component_id"],
                mapping,
                lambda: self._check_invocation_permission(tool, args, decision),
            )
        )
        try:
            result = super()._execute(tool, args, decision=decision)
            try:
                self._check_permission(tool, args, decision)
                self.plugins._call_from_agent(
                    lambda: self.plugins._admission.check(
                        self.snapshot, mapping["component_id"]
                    )
                )
            except Exception:  # noqa: BLE001
                return ToolResult(
                    ok=False,
                    error="plugin_result_revoked",
                    dispatch_state=result.dispatch_state,
                )
            return result
        finally:
            owned_invocation.reset(token)

    async def connect(self, component_id: str) -> dict:
        """Explicit host launch using the reviewed connection and normal launch gate."""
        mappings = [
            row
            for row in json.loads(self.snapshot.mappings_json)
            if row["kind"] == "connection" and row["component_id"] == component_id
        ]
        if len(mappings) != 1:
            raise PermissionError("plugin_connection_not_reviewed")
        token = owned_invocation.set(
            OwnedMCPInvocation(self.ownership, self.snapshot, component_id)
        )
        try:
            return await self.ownership.local.connect_profile(
                mappings[0]["target_reference"].removeprefix("local:")
            )
        finally:
            owned_invocation.reset(token)


class MCPProviderGroup:
    """Route catalogs/review to their actual owners; retain each owner's stamps."""

    def hook_operation(self, tool_id: str) -> str | None:
        owner = self.owners.get(tool_id)
        return owner.hook_operation(tool_id) if owner is not None else None

    def __init__(self, providers: Sequence[MCPToolProvider]) -> None:
        self.providers = tuple(providers)
        self.owners = {}
        for provider in self.providers:
            for entry in provider.list_catalog():
                if entry.name in self.owners:
                    raise PermissionError("plugin_mcp_namespace_collision")
                self.owners[entry.name] = provider

    def provider_for(self, name: str) -> MCPToolProvider | None:
        return self.owners.get(name)

    def server_key_for(self, tool_name: str) -> str | None:
        """The server a composed tool comes from, asked of its owner.

        TASK-34100.5.3: plain chat's light surface keeps tools from servers
        the user added; without this the group answered nothing and every
        MCP tool was dropped whenever a plugin skill was available.
        """
        owner = self.owners.get(tool_name)
        return None if owner is None else owner.server_key_for(tool_name)

    @property
    def not_connected_count(self) -> int:
        return sum(provider.not_connected_count for provider in self.providers)

    def list_catalog(self) -> list[ToolCatalogEntry]:
        return [
            entry for provider in self.providers for entry in provider.list_catalog()
        ]

    def load_schema(self, tool_id: str) -> ToolSchema:
        return self.owners[tool_id].load_schema(tool_id)

    def invoke(self, tool_id: str, args: dict) -> ToolResult:
        owner = self.owners.get(tool_id)
        return (
            owner.invoke(tool_id, args)
            if owner is not None
            else ToolResult(
                ok=False,
                error="plugin_mcp_tool_unavailable",
                dispatch_state="not_started",
            )
        )

    def pending_gate_for(
        self, llm_name: str, args: dict, call_id: str = "", rationale: str = ""
    ) -> Any:
        # MCPToolProvider's parameters: _collect_mcp_pending passes call_id
        # positionally (TASK-47117 review).
        owner = self.owners.get(llm_name)
        return (
            None
            if owner is None
            else owner.pending_gate_for(llm_name, args, call_id, rationale)
        )

    def apply_batch_decisions(self, run_id: str, decisions: dict[str, str]) -> None:
        # Preserve the original per-call unanswered provenance, never dict-filter it.
        for provider in self.providers:
            provider.apply_batch_decisions(run_id, decisions)

    def hub_tool_for(self, llm_name: str) -> Any:
        owner = self.owners.get(llm_name)
        return None if owner is None else owner.hub_tool_for(llm_name)

    def stamp_one_way_door_call(
        self,
        run_id: str,
        call_id: str,
        tool_name: str,
        args: Mapping[str, Any] | None,
        verdict: str,
        *,
        unanswered: bool = False,
    ) -> None:
        """Hand one reviewed one-way-door answer to the provider that will run it.

        ``tool_name`` is the server's own name, which ``owners`` (keyed by LLM
        name) cannot route, so every member gets the stamp. Only the call with
        this run, call id and arguments can use it, and only once.
        """
        for provider in self.providers:
            provider.stamp_one_way_door_call(
                run_id, call_id, tool_name, args, verdict, unanswered=unanswered
            )

    def record_user_denial(self, llm_name: str) -> None:
        owner = self.owners.get(llm_name)
        if owner is not None:
            owner.record_user_denial(llm_name)

    def record_hook_refusal(self, llm_name: str, *, timed_out: bool) -> None:
        owner = self.owners.get(llm_name)
        if owner is not None:
            owner.record_hook_refusal(llm_name, timed_out=timed_out)

    def stamp_scope(self, run_id: str) -> ExitStack:
        stack = ExitStack()
        try:
            for provider in self.providers:
                stack.enter_context(provider.stamp_scope(run_id))
        except BaseException:
            stack.close()
            raise
        return stack
