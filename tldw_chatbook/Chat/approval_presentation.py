"""Ephemeral, owner-captured approval facts; never a permission input."""

from __future__ import annotations

import copy
import json
import shlex
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal
from unicodedata import category

from tldw_chatbook.MCP.redaction import redact_args, redact_mapping

if TYPE_CHECKING:
    from tldw_chatbook.Agents.mcp_tool_provider import MCPPendingCall
    from tldw_chatbook.Tools.patch_tool_impls import PatchFile


@dataclass(frozen=True)
class ApprovalAuthority:
    """Display facts supplied by the permission owner."""

    provider_kind: Literal[
        "mcp", "builtin", "local", "virtual_cli", "raw_shell", "runtime"
    ]
    profile_id: str | None
    profile_label: str
    location_label: str
    grant_domain: Literal["profile", "console_chat", "none"]
    stamp_domain: Literal["call", "tool_name", "shared_group"]
    revocation_label: str
    inherits_default: bool = False
    # A display hint only: it must not split calls that share one verdict.
    has_saved_inputs: bool = field(default=False, compare=False)


@dataclass(frozen=True)
class ApprovalRowView:
    """One addressable verdict, including every captured call it controls."""

    verdict_key: str
    call_count: int
    action_label: str
    targets: tuple[str, ...]
    authority: ApprovalAuthority
    legal_decisions: tuple[str, ...]
    requires_review: bool
    withheld_scope_copy: str
    argument_sets: tuple[Mapping[str, object], ...] = field(repr=False, compare=False)
    proposal: str = field(default="", repr=False)
    read_notice: str = field(default="", repr=False)


@dataclass(frozen=True)
class ApprovalBatchView:
    """Worker snapshot identified by its owning round and semantic revision."""

    round_id: str
    session_id: str
    run_id: str
    revision: int
    rows: tuple[ApprovalRowView, ...]
    call_count: int
    bulk_once: bool
    bulk_deny: bool


_DECISIONS = (
    "approve_once",
    "approve_session",
    "allow_matching",
    "always_allow",
    "deny",
)
_ONE_WAY_DOOR_REASON = "one_way_door"
_ONE_WAY_DOOR_OPTIONS = ("approve_once", "deny")
_ONE_WAY_DOOR_WITHHELD_COPY = (
    "Irreversible one-way door action — explicit per-call confirmation is "
    "always required; standing grants do not apply."
)
_ACTIONS = {
    "read_file": "Read file",
    "fs_read": "Read file",
    "write_file": "Write file",
    "fs_write": "Write file",
    "fs_edit": "Edit file",
    "fs_patch": "Apply patch",
    "edit_file": "Edit file",
    "list_directory": "List directory",
    "fs_list": "List directory",
    "fs_glob": "Find files",
    "fs_grep": "Search files",
}


def display_literal(value: str) -> str:
    """Expose line, terminal and Unicode formatting controls in display facts."""
    return "".join(
        char.encode("unicode_escape").decode("ascii")
        if category(char) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
        else char
        for char in value
    )


def profile_authority(
    provider_kind: Literal["mcp", "builtin", "local", "virtual_cli"],
    profile_id: str | None,
    location_label: str,
    stamp_domain: Literal["call", "tool_name", "shared_group"],
) -> ApprovalAuthority:
    """Capture the exact permission-profile identity (the store's name)."""
    if profile_id is None:
        return ApprovalAuthority(
            provider_kind,
            None,
            "Unknown permission scope",
            location_label,
            "none",
            stamp_domain,
            "Unknown revocation scope",
        )
    return ApprovalAuthority(
        provider_kind,
        profile_id,
        "Default" if profile_id == "default" else profile_id,
        location_label,
        "profile",
        stamp_domain,
        "Settings ▸ Tools & MCP ▸ Permissions",
        profile_id == "default",
    )


_PARAMETER_PREVIEW_BYTES = 256
_MAX_ARGUMENT_DEPTH = 128


class ApprovalArgumentsTooDeep(ValueError):
    """Approval cannot present all levels of the request for review."""


def _check_argument_depth(value: object, depth: int = 1) -> None:
    if depth > _MAX_ARGUMENT_DEPTH:
        raise ApprovalArgumentsTooDeep("Approval arguments exceed the nesting limit")
    if isinstance(value, Mapping):
        children = value.values()
    elif isinstance(value, (list, tuple)):
        children = value
    else:
        return
    for child in children:
        _check_argument_depth(child, depth + 1)


def _capture_arguments(call: MCPPendingCall) -> Mapping[str, object]:
    arguments = call.arguments
    # The target uses dispatch arguments while Details can retain earlier inputs.
    _check_argument_depth(arguments)
    if call.captured_arguments is not None and call.captured_arguments is not arguments:
        arguments = call.captured_arguments
        _check_argument_depth(arguments)
    return MappingProxyType(copy.deepcopy(dict(arguments)))


def _display_target(arguments: Mapping[str, object], provider_kind: str) -> str:
    """Keep identifying targets complete and label bounded parameter excerpts."""
    safe = redact_mapping(dict(arguments or {}))
    if provider_kind == "virtual_cli" and isinstance(safe.get("argv"), (list, tuple)):
        tokens = [str(safe.get("command", "")), *(str(value) for value in safe["argv"])]
        return shlex.join(redact_args(tokens))
    for key in (
        "path",
        "file_path",
        "directory_path",
        "command",
        "url",
        "uri",
        "target",
        "destination",
        "filename",
    ):
        if key in safe:
            return str(safe[key])
    text = display_literal(json.dumps(safe, ensure_ascii=False, default=str))
    encoded = text.encode("utf-8")
    if len(encoded) > _PARAMETER_PREVIEW_BYTES:
        text = (
            encoded[:_PARAMETER_PREVIEW_BYTES].decode("utf-8", errors="ignore")
            + "… (parameters omitted)"
        )
    return "Parameters preview: " + text


_PREVIEW_LINES = 4
_PREVIEW_COLUMNS = 96
_PREVIEW_LIMIT = 8192


def _patch_plans(diff: object) -> tuple[PatchFile, ...]:
    """Parse a patch with the parser that applies it; empty when it cannot."""
    from tldw_chatbook.Tools.patch_tool_impls import parse_patch_targets

    try:
        return parse_patch_targets(diff)  # type: ignore[arg-type]
    except ValueError:
        # Broader than FilesystemPatchError: a huge hunk number or a lone
        # surrogate raises a plain ValueError, and the card must still appear.
        return ()


def _patch_targets(diff: object) -> tuple[str, ...]:
    """Name every file a patch would write."""
    plans = _patch_plans(diff)
    if not plans:
        return ("Patch files could not be identified; inspect the patch in Details",)
    paths = dict.fromkeys(plan.new_path or "" for plan in plans)
    return tuple(str(redact_mapping({"path": path})["path"]) for path in paths)


def _looks_sensitive(key: str, text: str) -> bool:
    from tldw_chatbook.Utils.log_sanitizer import has_credential

    return redact_mapping({key: text})[key] != text or has_credential(text)


def _proposal(tool: str, args: Mapping[str, object]) -> str:
    """Show dispatch inputs only. Never read the destination to construct a diff."""
    fields = {
        "fs_edit": (("old_string", "- "), ("new_string", "+ ")),
        "fs_write": (("content", "+ "),),
        "write_file": (("content", "+ "),),
        "fs_patch": (("diff", ""),),
    }.get(tool)
    if not fields:
        return ""
    title = {
        "fs_edit": "Proposed replacement",
        "fs_patch": "Proposed patch",
    }.get(tool, "Proposed contents · existing file may be overwritten")
    if tool == "fs_edit" and args.get("replace_all") is True:
        title += " · every match"
    if tool == "write_file" and args.get("mode") == "append":
        title = "Proposed text to append"
    # The built-in write_file has no dry_run: it ignores the key and writes.
    if tool != "write_file" and args.get("dry_run") is True:
        title += " · dry run"
    plans = _patch_plans(args.get("diff")) if tool == "fs_patch" else ()
    # A patch may hold several sections for one file; all of them apply.
    first = [plan for plan in plans if plan.new_path == plans[0].new_path]
    more = len(first) < len(plans)
    if more:
        title += " · first file shown"
    lines = [title + " (unverified)"]
    for key, prefix in fields:
        value = args.get(key)
        if not isinstance(value, str) or len(value) > _PREVIEW_LIMIT:
            return "Preview unavailable · inspect inputs in Details"
        parts = value.split("\n")
        # A patch's own +/- column can hide a "password =" line from the scrubber.
        # splitlines() because the patch parser breaks lines on more than "\n".
        bare = (
            "\n".join(part[1:] for part in value.splitlines())
            if tool == "fs_patch"
            else ""
        )
        if _looks_sensitive(key, value) or _looks_sensitive(key, bare):
            return "Sensitive content hidden · Details may show it"
        if key == "content" and len(parts) > 1 and not parts[-1]:
            parts.pop()  # The final newline is not a line of its own.
        shown = [(prefix, part) for part in parts]
        if plans:
            # What the parser would apply, not headers or text it would skip.
            shown = [
                ("- " if line.kind == "remove" else "+ ", line.text)
                for plan in first
                for hunk in plan.hunks
                for line in hunk.lines
                if line.kind != "context"
            ]
        cut = more or len(shown) > _PREVIEW_LINES
        for sign, part in shown[:_PREVIEW_LINES]:
            literal = display_literal(part)
            lines.append(
                sign
                + literal[:_PREVIEW_COLUMNS]
                + ("…" if len(literal) > _PREVIEW_COLUMNS else "")
            )
            cut = cut or len(literal) > _PREVIEW_COLUMNS
        if cut:
            lines.append("… more in Details")
    return "\n".join(lines)


def batch_actions(view: ApprovalBatchView) -> str:
    """Count calls by trusted action without merging individual decisions."""
    counts: Counter[str] = Counter()
    for row in view.rows:
        kind = row.authority.provider_kind
        label = {
            "raw_shell": "Shell",
            "virtual_cli": "CLI",
            "mcp": "MCP",
            "runtime": "Other",
        }.get(
            kind,
            row.action_label if row.action_label in _ACTIONS.values() else kind.title(),
        )
        counts[label] += row.call_count
    groups = list(counts.items())
    pieces = [f"{label} ×{count}" for label, count in groups[:3]]
    if len(groups) > 3:
        pieces.append(f"Other ×{sum(n for _, n in groups[3:])}")
    return " · ".join(pieces)


def capture_approval_view(
    pending: Sequence[MCPPendingCall],
    *,
    round_id: str,
    session_id: str,
    run_id: str,
    revision: int,
) -> ApprovalBatchView:
    """Capture presentation on the owning worker without changing gate data.

    Args:
        pending: Producer-owned pending requests, in existing verdict order.
        round_id: Exact approval-round identity.
        session_id: Owning Console chat identity.
        run_id: Owning run identity.
        revision: Owner-supplied semantic version; change when replacing a snapshot.

    Returns:
        A display-only snapshot. Argument bodies are excluded from hot equality.

    Raises:
        ApprovalArgumentsTooDeep: An argument exceeds the review nesting limit.
    """
    grouped: dict[str, list[MCPPendingCall]] = {}
    for call in pending:
        grouped.setdefault(call.call_id or call.llm_name, []).append(call)
    stamps = Counter(
        (call.server_key, call.tool_name, call.presentation_authority.profile_id)
        for calls in grouped.values()
        for call in calls[:1]
        if call.presentation_authority is not None
        and call.presentation_authority.provider_kind == "mcp"
        and call.presentation_authority.stamp_domain == "tool_name"
    )
    rows = []
    for key, calls in grouped.items():
        first = calls[0]
        owner = first.presentation_authority
        if owner is None or any(call.presentation_authority != owner for call in calls):
            owner = ApprovalAuthority(
                "runtime",
                None,
                "Unknown permission scope",
                "Unknown location",
                "none",
                "shared_group",
                "Unknown revocation scope",
            )
        else:
            owner = replace(
                owner,
                has_saved_inputs=any(
                    call.presentation_authority.has_saved_inputs for call in calls
                ),
            )
        choices = set(_DECISIONS)
        for call in calls:
            choices.intersection_update(call.options or _DECISIONS)
        is_one_way_door = any(
            getattr(call, "reason", "") == _ONE_WAY_DOOR_REASON for call in calls
        )
        if owner.grant_domain == "none" or is_one_way_door:
            choices.intersection_update(_ONE_WAY_DOOR_OPTIONS)
        withheld = _ONE_WAY_DOOR_WITHHELD_COPY if is_one_way_door else ""
        if (
            owner.provider_kind == "mcp"
            and owner.stamp_domain == "tool_name"
            and stamps[(first.server_key, first.tool_name, owner.profile_id)] > 1
            and "allow_matching" in choices
        ):
            choices.remove("allow_matching")
            withheld = (
                "Remember these inputs is unavailable: independent calls to this tool "
                "share a permission stamp. Allow once remains available."
            )
        owner = replace(
            owner,
            profile_label=display_literal(owner.profile_label),
            location_label=display_literal(owner.location_label),
            revocation_label=display_literal(owner.revocation_label),
        )
        action = first.tool_name
        if owner.provider_kind in ("local", "builtin"):
            action = _ACTIONS.get(first.tool_name, first.tool_name)
        elif owner.provider_kind == "virtual_cli":
            action = "Run " + first.tool_name
        elif owner.provider_kind == "raw_shell":
            action = "Run shell command"
        arguments = tuple(_capture_arguments(call) for call in calls)
        # Display redaction must precede target derivation. Matching keeps originals above.
        targets = tuple(
            display_literal(target)
            for call in calls
            for target in (
                _patch_targets(call.arguments.get("diff"))
                if owner.provider_kind == "local" and call.tool_name == "fs_patch"
                else (_display_target(call.arguments, owner.provider_kind),)
            )
        )
        read_notice = ""
        if (
            len(calls) == 1
            and owner.provider_kind == "local"
            and first.tool_name == "fs_read"
            and first.call_id
            and first.read_request is not None
            and owner.profile_id == first.read_request.scope.profile
            and "remember_read" in first.options
            and not is_one_way_door
            and not first.requires_individual_review
        ):
            read_notice = first.read_request.notice
        rows.append(
            ApprovalRowView(
                key,
                len(calls),
                display_literal(action),
                targets,
                owner,
                tuple(decision for decision in _DECISIONS if decision in choices)
                + (("remember_read",) if read_notice else ()),
                is_one_way_door or any(call.requires_individual_review for call in calls),
                withheld,
                arguments,
                _proposal(first.tool_name, first.arguments)
                if len(calls) == 1 and owner.provider_kind in ("local", "builtin")
                else "",
                read_notice,
            )
        )
    captured = tuple(rows)
    return ApprovalBatchView(
        round_id,
        session_id,
        run_id,
        revision,
        captured,
        len(pending),
        bool(captured)
        and all(
            "approve_once" in row.legal_decisions and not row.requires_review
            for row in captured
        ),
        bool(captured) and all("deny" in row.legal_decisions for row in captured),
    )


def scope_copy(row: ApprovalRowView, decision: str) -> str:
    """Explain a supported choice using captured owner facts and full counts."""
    if decision not in row.legal_decisions:
        return "This scope is unavailable for the captured request."
    calls = (
        "this call" if row.call_count == 1 else f"all {row.call_count} captured calls"
    )
    if decision == "remember_read":
        return row.read_notice
    if decision == "approve_once":
        return f"Allow {calls} once."
    if decision == "deny":
        return f"Deny {calls}; the model is told not to retry."
    owner = row.authority
    if decision == "approve_session":
        if owner.grant_domain == "console_chat":
            return (
                "Until Chatbook exits: future shell commands in this Console chat. "
                "Clears on Disarm or when Chatbook exits."
            )
        return (
            f"Until Chatbook exits: every call to this tool in profile {owner.profile_label}, "
            "across chats using that exact profile. "
            "Revoke in Settings ▸ Tools & MCP ▸ Tools: selected tool → Revoke."
        )
    scope = (
        f"Remember exactly the inputs of {calls}"
        if decision == "allow_matching"
        else "Remember this tool"
    )
    route = (
        "Settings ▸ Tools & MCP ▸ Tools: selected tool → Remove the matching input rule"
        if decision == "allow_matching"
        else "Settings ▸ Tools & MCP ▸ Permissions: change this tool’s policy"
    )
    copy_text = f"{scope} in profile {owner.profile_label}. Revoke in {route}."
    if owner.inherits_default:
        copy_text += " Named profiles inherit Default wherever they leave policy unset."
    return copy_text


def _build_approval_payload(
    round_id: str,
    session_id: str,
    run_id: str,
    pending: list[MCPPendingCall],
    timeout_seconds: float,
    deadline: float | None,
    *,
    read_global_ToolExecutionPolicy: Callable[[], Any],
    revision: int = 1,
) -> dict[str, Any]:
    """Marshal one approval round's card payload.

    ADR-090: rows carry ``rationale`` (the model's advisory context) and
    ``description`` (the tool definition's own text, for the external
    summarizer); the payload carries a ``summary`` slot that starts ``None``
    and is filled by the advisory summarizer -- payload-carried so any
    remount re-renders it rather than depending on a live patch surviving.
    ``revision`` changes only when the owner replaces the captured pending
    snapshot; advisory summary patches retain both the snapshot and revision.
    """
    view = capture_approval_view(
        pending,
        round_id=round_id,
        session_id=session_id,
        run_id=run_id,
        revision=revision,
    )
    return {
        "view": view,
        "presentation_state": {},
        "presentation_revision": revision,
        "round_id": round_id,
        "session_id": session_id,
        "run_id": run_id,
        "calls": [
            {
                "llm_name": call.llm_name,
                "server_key": call.server_key,
                "tool_name": call.tool_name,
                "server_label": call.server_label,
                "arguments": dict(call.arguments or {}),
                "reason": call.reason,
                "options": (
                    (
                        [opt for opt in call.options if opt in _ONE_WAY_DOOR_OPTIONS]
                        or list(_ONE_WAY_DOOR_OPTIONS)
                    )
                    if call.reason == _ONE_WAY_DOOR_REASON
                    else list(call.options)
                ),
                "effects": list(call.effects),
                "execution_policy": (
                    call.execution_policy.value
                    if isinstance(
                        call.execution_policy, read_global_ToolExecutionPolicy()
                    )
                    else read_global_ToolExecutionPolicy().BOUNDED_ABANDONABLE.value
                ),
                "path_precheck_failed": call.path_precheck_failed,
                "call_id": call.call_id,
                "full_command": call.full_command,
                "warning": call.warning,
                "scope_notice": call.scope_notice,
                "requires_individual_review": bool(
                    call.requires_individual_review
                    or call.reason == _ONE_WAY_DOOR_REASON
                ),
                "rationale": str(getattr(call, "rationale", "") or ""),
                "description": str(getattr(call, "description", "") or ""),
            }
            for call in pending
        ],
        "timeout_seconds": timeout_seconds,
        "deadline_monotonic": deadline,
        "summary": None,
    }
