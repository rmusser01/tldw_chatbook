"""Ephemeral, owner-captured approval facts; never a permission input."""

from __future__ import annotations

import copy
import json
import os
import shlex
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal
from unicodedata import category

from tldw_chatbook.MCP.redaction import (
    is_secret_name,
    redact_args,
    redact_for_review,
    redact_text_spans,
)

if TYPE_CHECKING:
    from tldw_chatbook.Agents.mcp_tool_provider import MCPPendingCall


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
    #: TASK-47886 review: the folder's full path or SSH locator, for hover only.
    location_detail: str = ""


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
_ACTIONS = {
    "read_file": "Read file",
    "fs_read": "Read file",
    "write_file": "Write file",
    "fs_write": "Write file",
    "fs_edit": "Edit file",
    "list_directory": "List directory",
    "fs_list": "List directory",
    "fs_glob": "Find files",
    "fs_grep": "Search files",
}


def _literal(char: str, keep: str = "") -> str:
    """One character as shown: controls, bidi, zero-width and surrogate
    characters become visible escapes unless ``keep`` names them."""
    if char not in keep and category(char) in {"Cc", "Cf", "Cs", "Zl", "Zp"}:
        return char.encode("unicode_escape").decode("ascii")
    return char


def display_literal(value: str) -> str:
    """Expose line, terminal and Unicode formatting controls in display facts."""
    return "".join(_literal(char) for char in value)


#: TASK-47887: how much of a file write the card shows. Only the output of
#: this many original characters is shown, so a hidden span's shrink cannot
#: pull part of a later secret into view (security re-review).
WRITE_PREVIEW_BYTES = 64 * 1024
_WRITE_ACTIONS = {
    "create": "Creates a new file",
    "overwrite": "Overwrites the existing file",
    "dry_run": "Dry run: nothing is written",
    "refused": "Will be refused: the file already exists",
    "repeat": "Creates the file, or overwrites it if an earlier call here writes it first",
    "guarded_repeat": "Creates the file; refused if an earlier call here creates it first",
}


def _escaped_prefix(text: str) -> tuple[str, bool]:
    """Escaped preview text within 64 KB, and whether it was cut there.

    CRLF reads as one line break; every other control, bidi and zero-width
    character shows as an escape, and the cut never splits one.
    """
    pieces, used = [], 0
    for char in text.replace("\r\n", "\n"):
        piece = _literal(char, keep="\n\t")
        used += len(piece.encode("utf-8"))
        if used > WRITE_PREVIEW_BYTES:
            return "".join(pieces), True
        pieces.append(piece)
    return "".join(pieces), False


def _write_preview(call: MCPPendingCall, disposition: str) -> dict[str, str] | None:
    """The fs_write card's facts line and preview, built on the run's worker.

    TASK-47887 reviews: counts survive a lone surrogate. Each secret span of
    the first 64 K characters is hidden (as in Details) and counted with the
    lines it covers. When something is hidden or cut, ``raw`` carries the
    same prefix unredacted, escaped the same way, for the card's reveal.
    """
    content = (call.arguments or {}).get("content")
    if call.tool_name != "fs_write" or not isinstance(content, str):
        return None
    lines = content.count("\n") + (not content.endswith("\n") and bool(content))
    size = len(content.encode("utf-8", "surrogatepass"))
    # Its file's name says how its lines read (round 7: .env; round 12: Rule C).
    redacted = redact_text_spans(content, limit=WRITE_PREVIEW_BYTES, path=(call.arguments or {}).get("path"))
    text, cut = _escaped_prefix(redacted.text)
    cut = cut or len(content) > WRITE_PREVIEW_BYTES
    action = _WRITE_ACTIONS.get(disposition, "Writes the file")
    facts = f"{action} · {lines:,} lines · {size:,} bytes"
    if cut:
        facts += " · preview cut at 64 KB"
    if redacted.secrets:
        facts += f" · {redacted.secrets} hidden"
        facts += f" ({redacted.lines:,} lines)" if redacted.lines else ""
    if not (cut or redacted.secrets):
        return {"facts": facts, "text": text}
    facts += " · Show hidden below"  # ADR-299: no chord; the button is focusable
    return {"facts": facts, "text": text, "raw": _escaped_prefix(content[:WRITE_PREVIEW_BYTES])[0]}


def _write_previews(pending: Sequence[MCPPendingCall]) -> list[dict[str, str] | None]:
    """Each call's write preview; a later write to a path this batch already
    writes cannot promise to create it (TASK-47887 review)."""
    seen: set[tuple[str, object, str]] = set()
    previews = []
    for call in pending:
        disposition = str(getattr(call, "write_disposition", "") or "")
        args = call.arguments or {}
        if call.tool_name == "fs_write":
            # ponytail: same spelling after normpath only; "a" vs "/root/a" is
            # not matched. Carry the resolved target if that case matters.
            key = (call.server_key, args.get("root_alias"), os.path.normpath(str(args.get("path", ""))))
            if key in seen and disposition == "create":
                guarded = args.get("expected_absent") is True
                disposition = "guarded_repeat" if guarded else "repeat"
            if disposition in ("create", "overwrite", ""):
                seen.add(key)  # only a write that can land changes the path
        previews.append(_write_preview(call, disposition))
    return previews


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
    # Round 7: Rules A and B, as in Details, on only what is shown; a token
    # in a path hides the token, not the traversal after it.
    arguments = dict(arguments or {})
    argv = arguments.get("argv")
    if provider_kind == "virtual_cli" and isinstance(argv, (list, tuple)):
        tokens = [str(arguments.get("command", "")), *(str(value) for value in argv)]
        return shlex.join(redact_args(tokens, secret_name=is_secret_name))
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
        if key in arguments:
            return str(redact_for_review({key: arguments[key]})[key])
    # Argv as redact_args reads it (round 6, round 18); round 19 (m3): only
    # what the preview's bytes can show, read as a cut text is (no secret
    # across the cut shows; a megabyte argument cost about a second).
    safe = redact_for_review(arguments, limit=_PARAMETER_PREVIEW_BYTES)
    text = display_literal(json.dumps(safe, ensure_ascii=False, default=str))
    encoded = text.encode("utf-8")
    if len(encoded) > _PARAMETER_PREVIEW_BYTES:
        text = (
            encoded[:_PARAMETER_PREVIEW_BYTES].decode("utf-8", errors="ignore")
            + "… (parameters omitted)"
        )
    return "Parameters preview: " + text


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
        choices = set(_DECISIONS)
        for call in calls:
            choices.intersection_update(call.options or _DECISIONS)
        if owner.grant_domain == "none":
            choices.intersection_update(("approve_once", "deny"))
        withheld = ""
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
            location_detail=display_literal(owner.location_detail),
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
            display_literal(_display_target(call.arguments, owner.provider_kind))
            for call in calls
        )
        rows.append(
            ApprovalRowView(
                key,
                len(calls),
                display_literal(action),
                targets,
                owner,
                tuple(decision for decision in _DECISIONS if decision in choices),
                any(call.requires_individual_review for call in calls),
                withheld,
                arguments,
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


def name_workspace_profiles(
    view: ApprovalBatchView, workspace_name: Callable[[str], str | None]
) -> ApprovalBatchView:
    """Show a workspace's own profile (``ws-<workspace id>``) by its name.

    TASK-47886: cards read 'Profile: ws-workspace-local-1'. The id stays on
    ``profile_id`` for the hover detail; other profiles keep their label.
    """
    rows = []
    for row in view.rows:
        owner = row.authority
        profile_id = owner.profile_id or ""
        try:
            name = workspace_name(profile_id[3:]) if profile_id.startswith("ws-") else None
        except Exception:  # noqa: BLE001 - the profile id stays the label
            name = None
        if name:
            label = name if name.lower().endswith("workspace") else f"{name} workspace"
            row = replace(row, authority=replace(owner, profile_label=display_literal(label)))
        rows.append(row)
    rows = tuple(rows)
    return view if rows == view.rows else replace(view, rows=rows)


def scope_copy(row: ApprovalRowView, decision: str) -> str:
    """Explain a supported choice using captured owner facts and full counts."""
    if decision not in row.legal_decisions:
        return "This scope is unavailable for the captured request."
    calls = (
        "this call" if row.call_count == 1 else f"all {row.call_count} captured calls"
    )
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
                "options": list(call.options),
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
                "write_preview": write_preview,
                "rationale": str(getattr(call, "rationale", "") or ""),
                "description": str(getattr(call, "description", "") or ""),
            }
            for call, write_preview in zip(pending, _write_previews(pending))
        ],
        "timeout_seconds": timeout_seconds,
        "deadline_monotonic": deadline,
        "summary": None,
    }
