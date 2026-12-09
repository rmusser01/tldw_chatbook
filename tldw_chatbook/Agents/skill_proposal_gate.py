"""Run-bound approval gate for foreground Console new-skill proposals.

Enforces ADR-376 boundaries:
- Strictly foreground-primary (`actor.kind == "primary"`).
- Strictly create-only (refuses shadowed built-ins, existing local skills,
  built-in skills, and plugin-owned skills via preflight + create_skill).
- Structured inputs only; canonical SKILL.md synthesized via
  ``render_skill_markdown()`` and validated via ``SkillCreate``.
- Credential screening via ``looks_like_secret_value()`` across body, metadata,
  and all supporting files.
- Single-use `(run_id, call_id, canonical_digest)` approval stamps; commits
  always pass ``trust_approved=False``.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from ..Library.library_skills_state import _SHADOWED_BUILTIN_NAMES
from ..MCP.redaction import looks_like_secret_value
from ..Skills_Interop.local_skills_service import describe_supporting_file_runnability
from ..tldw_api.skills_schemas import (
    SkillCreate,
    _normalize_skill_name,
    render_skill_markdown,
    validate_supporting_file_path,
)
from .agent_models import ToolResult
from .mcp_tool_provider import MCPPendingCall
from .run_context import current_run_actor, current_tool_call_id

# Task 5 will swap this literal to importing PROPOSE_NEW_SKILL_TOOL_NAME from
# agent_models once the runtime tool constant is registered there.
PROPOSE_NEW_SKILL_TOOL_NAME_LITERAL = "propose_new_skill"

MAX_PROPOSED_BODY_BYTES = 64 * 1024
MAX_PROPOSED_SUPPORTING_FILES = 10
MAX_PROPOSED_FILE_BYTES = 64 * 1024
MAX_PROPOSED_TOTAL_BYTES = 192 * 1024
MAX_PROPOSALS_PER_RUN = 3
MAX_CREATIONS_PER_TURN = 1

_ALLOWED_KEYS = frozenset(
    {
        "name",
        "description",
        "body",
        "rationale",
        "argument_hint",
        "allowed_tools",
        "context",
        "supporting_files",
    }
)
_REQUIRED_KEYS = ("name", "description", "body", "rationale")
_TRUST_NOTICE = (
    "Saves UNTRUSTED. Review and approve in Library > Skills before it can run."
)


class _SkillProposalValidationError(ValueError):
    """Structured validation error carrying a safe refusal code prefix."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class _ParsedNewSkillProposal:
    name: str
    description: str = field(repr=False)
    body: str = field(repr=False)
    rationale: str = field(repr=False)
    argument_hint: str | None = field(repr=False)
    allowed_tools: tuple[str, ...]
    context: Literal["inline", "fork"]
    sorted_files: tuple[tuple[str, str], ...] = field(repr=False)
    skill_md: str = field(repr=False)
    canonical_digest: str


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _canonical_digest(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _contains_secret(text: str) -> bool:
    if looks_like_secret_value(text):
        return True
    return any(looks_like_secret_value(line) for line in text.splitlines())


def _require_bounded_text(
    value: object,
    field_name: str,
    *,
    max_chars: int,
    allow_empty: bool = False,
) -> str:
    if not isinstance(value, str):
        raise _SkillProposalValidationError(
            "invalid_skill_proposal",
            f"invalid_skill_proposal: {field_name} must be a string.",
        )
    if "\x00" in value:
        raise _SkillProposalValidationError(
            "invalid_skill_proposal",
            f"invalid_skill_proposal: {field_name} cannot contain NUL bytes.",
        )
    stripped = value.strip()
    if not allow_empty and not stripped:
        raise _SkillProposalValidationError(
            "invalid_skill_proposal",
            f"invalid_skill_proposal: {field_name} must be non-empty.",
        )
    if len(stripped) > max_chars:
        raise _SkillProposalValidationError(
            "invalid_skill_proposal",
            f"invalid_skill_proposal: {field_name} exceeds {max_chars} characters.",
        )
    if stripped and _contains_secret(stripped):
        raise _SkillProposalValidationError(
            "secret_detected_in_proposal",
            f"secret_detected_in_proposal: {field_name} contains credential-like material.",
        )
    return stripped


def _parse_new_skill_request(args: object) -> _ParsedNewSkillProposal:
    if not isinstance(args, Mapping):
        raise _SkillProposalValidationError(
            "invalid_skill_proposal",
            "invalid_skill_proposal: arguments must be a mapping.",
        )
    unknown = sorted(set(args.keys()) - _ALLOWED_KEYS)
    if unknown:
        raise _SkillProposalValidationError(
            "invalid_skill_proposal",
            f"invalid_skill_proposal: unknown argument(s): {', '.join(unknown)}.",
        )
    missing = [key for key in _REQUIRED_KEYS if key not in args]
    if missing:
        raise _SkillProposalValidationError(
            "invalid_skill_proposal",
            f"invalid_skill_proposal: missing required field(s): {', '.join(missing)}.",
        )

    raw_name = args["name"]
    if not isinstance(raw_name, str) or "\x00" in raw_name or not raw_name.strip():
        raise _SkillProposalValidationError(
            "invalid_skill_proposal",
            "invalid_skill_proposal: name must be a non-empty string.",
        )
    # Check shadowing BEFORE regex normalization so underscored built-in names
    # (e.g. spawn_subagent, propose_new_skill) produce shadows_builtin clearly.
    candidate_name = raw_name.strip().lower()
    if (
        candidate_name in _SHADOWED_BUILTIN_NAMES
        or candidate_name == PROPOSE_NEW_SKILL_TOOL_NAME_LITERAL
    ):
        raise _SkillProposalValidationError(
            "shadows_builtin",
            f"shadows_builtin: skill name {candidate_name!r} shadows a built-in tool or command.",
        )
    try:
        normalized_name = _normalize_skill_name(raw_name)
    except ValueError as exc:
        raise _SkillProposalValidationError(
            "invalid_skill_proposal",
            f"invalid_skill_proposal: {exc}",
        ) from exc
    if (
        normalized_name in _SHADOWED_BUILTIN_NAMES
        or normalized_name == PROPOSE_NEW_SKILL_TOOL_NAME_LITERAL
    ):
        raise _SkillProposalValidationError(
            "shadows_builtin",
            f"shadows_builtin: skill name {normalized_name!r} shadows a built-in tool or command.",
        )

    description = _require_bounded_text(args["description"], "description", max_chars=500)
    rationale = _require_bounded_text(args["rationale"], "rationale", max_chars=1000)

    raw_body = args["body"]
    if not isinstance(raw_body, str):
        raise _SkillProposalValidationError(
            "invalid_skill_proposal",
            "invalid_skill_proposal: body must be a string.",
        )
    if "\x00" in raw_body:
        raise _SkillProposalValidationError(
            "invalid_skill_proposal",
            "invalid_skill_proposal: body cannot contain NUL bytes.",
        )
    if not raw_body.strip():
        raise _SkillProposalValidationError(
            "invalid_skill_proposal",
            "invalid_skill_proposal: body must be non-empty.",
        )
    body_bytes = len(raw_body.encode("utf-8"))
    if body_bytes > MAX_PROPOSED_BODY_BYTES:
        raise _SkillProposalValidationError(
            "invalid_skill_proposal",
            f"invalid_skill_proposal: body exceeds {MAX_PROPOSED_BODY_BYTES} bytes.",
        )
    if _contains_secret(raw_body):
        raise _SkillProposalValidationError(
            "secret_detected_in_proposal",
            "secret_detected_in_proposal: body contains credential-like material.",
        )

    raw_hint = args.get("argument_hint")
    if raw_hint is None:
        argument_hint: str | None = None
    else:
        hint_text = _require_bounded_text(
            raw_hint, "argument_hint", max_chars=500, allow_empty=True
        )
        argument_hint = hint_text or None

    raw_tools = args.get("allowed_tools")
    if raw_tools is None:
        allowed_tools: tuple[str, ...] = ()
    else:
        if not isinstance(raw_tools, list):
            raise _SkillProposalValidationError(
                "invalid_skill_proposal",
                "invalid_skill_proposal: allowed_tools must be a list of strings.",
            )
        if len(raw_tools) > 50:
            raise _SkillProposalValidationError(
                "invalid_skill_proposal",
                "invalid_skill_proposal: allowed_tools cannot exceed 50 items.",
            )
        cleaned_tools: list[str] = []
        for idx, tool_item in enumerate(raw_tools):
            cleaned_tools.append(
                _require_bounded_text(
                    tool_item, f"allowed_tools[{idx}]", max_chars=128
                )
            )
        allowed_tools = tuple(cleaned_tools)

    raw_context = args.get("context")
    if raw_context is None:
        context: Literal["inline", "fork"] = "inline"
    elif raw_context in ("inline", "fork") and isinstance(raw_context, str):
        context = raw_context  # type: ignore[assignment]
    else:
        raise _SkillProposalValidationError(
            "invalid_skill_proposal",
            "invalid_skill_proposal: context must be 'inline' or 'fork'.",
        )

    raw_files = args.get("supporting_files")
    cleaned_files: dict[str, str] = {}
    files_total_bytes = 0
    if raw_files is not None:
        if not isinstance(raw_files, Mapping):
            raise _SkillProposalValidationError(
                "invalid_skill_proposal",
                "invalid_skill_proposal: supporting_files must be a mapping.",
            )
        if len(raw_files) > MAX_PROPOSED_SUPPORTING_FILES:
            raise _SkillProposalValidationError(
                "invalid_skill_proposal",
                "invalid_skill_proposal: supporting_files cannot exceed "
                f"{MAX_PROPOSED_SUPPORTING_FILES} files.",
            )
        seen_lower: dict[str, str] = {}
        for raw_path, raw_content in raw_files.items():
            if not isinstance(raw_path, str) or "\x00" in raw_path:
                raise _SkillProposalValidationError(
                    "invalid_skill_proposal",
                    "invalid_skill_proposal: supporting file path must be a valid string.",
                )
            try:
                path = validate_supporting_file_path(raw_path)
            except ValueError as exc:
                raise _SkillProposalValidationError(
                    "invalid_skill_proposal",
                    f"invalid_skill_proposal: {exc}",
                ) from exc
            lower_key = path.casefold()
            prior = seen_lower.get(lower_key)
            if prior is not None:
                raise _SkillProposalValidationError(
                    "invalid_skill_proposal",
                    "invalid_skill_proposal: supporting file paths collide "
                    f"case-insensitively: {prior!r} vs {path!r}.",
                )
            seen_lower[lower_key] = path
            if not isinstance(raw_content, str):
                raise _SkillProposalValidationError(
                    "invalid_skill_proposal",
                    f"invalid_skill_proposal: supporting file {path!r} content must be a string.",
                )
            if "\x00" in raw_content:
                raise _SkillProposalValidationError(
                    "invalid_skill_proposal",
                    f"invalid_skill_proposal: supporting file {path!r} cannot contain NUL bytes.",
                )
            file_bytes = len(raw_content.encode("utf-8"))
            if file_bytes > MAX_PROPOSED_FILE_BYTES:
                raise _SkillProposalValidationError(
                    "invalid_skill_proposal",
                    f"invalid_skill_proposal: supporting file {path!r} exceeds "
                    f"{MAX_PROPOSED_FILE_BYTES} bytes.",
                )
            if _contains_secret(raw_content):
                raise _SkillProposalValidationError(
                    "secret_detected_in_proposal",
                    f"secret_detected_in_proposal: supporting file {path!r} contains credential-like material.",
                )
            files_total_bytes += file_bytes
            cleaned_files[path] = raw_content

    if body_bytes + files_total_bytes > MAX_PROPOSED_TOTAL_BYTES:
        raise _SkillProposalValidationError(
            "invalid_skill_proposal",
            f"invalid_skill_proposal: total proposal size exceeds {MAX_PROPOSED_TOTAL_BYTES} bytes.",
        )

    skill_md = render_skill_markdown(
        name=normalized_name,
        description=description,
        body=raw_body,
        argument_hint=argument_hint,
        allowed_tools=allowed_tools or None,
        user_invocable=True,
        disable_model_invocation=False,
        context=context,
    )
    try:
        SkillCreate(
            name=normalized_name,
            content=skill_md,
            supporting_files=cleaned_files or None,
        )
    except ValueError as exc:
        raise _SkillProposalValidationError(
            "invalid_skill_proposal",
            f"invalid_skill_proposal: {exc}",
        ) from exc

    sorted_files = tuple(sorted(cleaned_files.items(), key=lambda item: item[0]))
    canonical_digest = _canonical_digest(
        {
            "name": normalized_name,
            "skill_md": skill_md,
            "supporting_files": sorted_files,
        }
    )
    return _ParsedNewSkillProposal(
        name=normalized_name,
        description=description,
        body=raw_body,
        rationale=rationale,
        argument_hint=argument_hint,
        allowed_tools=allowed_tools,
        context=context,
        sorted_files=sorted_files,
        skill_md=skill_md,
        canonical_digest=canonical_digest,
    )


def _next_step_for_trust_status(trust_status: str) -> str:
    if trust_status == "trust_uninitialized":
        return (
            "Set up skill trust in Library > Skills to establish a trusted "
            "baseline before running."
        )
    if trust_status == "trust_locked":
        return (
            "Unlock skill trust and review this skill in Library > Skills "
            "before running."
        )
    return "Review and approve this skill in Library > Skills before running."


class NewSkillProposalGate:
    """Run-bound approval gate for create-only foreground new-skill proposals."""

    def __init__(
        self,
        *,
        preflight: Callable[[str], str | None] | None = None,
        creator: Callable[..., Mapping[str, Any]] | None = None,
        on_created: Callable[[str], None] | None = None,
    ) -> None:
        if preflight is not None and not callable(preflight):
            raise TypeError("preflight must be callable")
        if creator is not None and not callable(creator):
            raise TypeError("creator must be callable")
        if on_created is not None and not callable(on_created):
            raise TypeError("on_created must be callable")
        self._preflight = preflight
        self._creator = creator
        self._on_created = on_created
        self._stamps: dict[tuple[str, str, str], str] = {}
        self._turn_refusals: dict[tuple[str, str], str] = {}
        self._run_proposal_counts: dict[str, int] = {}
        self._turn_creation_counts: dict[str, int] = {}
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        """Return whether both preflight and creation callbacks are bound."""
        with self._lock:
            return self._preflight is not None and self._creator is not None

    def bind_service(
        self,
        *,
        preflight: Callable[[str], str | None],
        creator: Callable[..., Mapping[str, Any]],
        on_created: Callable[[str], None] | None = None,
    ) -> None:
        """Bind local-skill preflight/creation callbacks and reset gate state."""
        if not callable(preflight):
            raise TypeError("preflight must be callable")
        if not callable(creator):
            raise TypeError("creator must be callable")
        if on_created is not None and not callable(on_created):
            raise TypeError("on_created must be callable")
        with self._lock:
            self._preflight = preflight
            self._creator = creator
            self._on_created = on_created
            self._stamps.clear()
            self._turn_refusals.clear()
            self._run_proposal_counts.clear()
            self._turn_creation_counts.clear()

    def unbind_service(self) -> None:
        """Drop service authority and clear all ephemeral stamps and counters."""
        with self._lock:
            self._preflight = None
            self._creator = None
            self._on_created = None
            self._stamps.clear()
            self._turn_refusals.clear()
            self._run_proposal_counts.clear()
            self._turn_creation_counts.clear()

    def clear(self, run_id: str) -> None:
        """Clear per-turn stamps, refusals, and creation count for ``run_id``.

        Preserves ``_run_proposal_counts[run_id]`` so the per-run proposal
        budget persists across turns in the same run until ``reset_run`` or
        ``unbind_service``.
        """
        with self._lock:
            self._stamps = {
                key: value for key, value in self._stamps.items() if key[0] != run_id
            }
            self._turn_refusals = {
                key: value
                for key, value in self._turn_refusals.items()
                if key[0] != run_id
            }
            self._turn_creation_counts.pop(run_id, None)

    def reset_run(self, run_id: str) -> None:
        """Clear all state including the per-run proposal budget for ``run_id``."""
        with self._lock:
            self._stamps = {
                key: value for key, value in self._stamps.items() if key[0] != run_id
            }
            self._turn_refusals = {
                key: value
                for key, value in self._turn_refusals.items()
                if key[0] != run_id
            }
            self._turn_creation_counts.pop(run_id, None)
            self._run_proposal_counts.pop(run_id, None)

    def refusal_for(self, run_id: str, call_id: str) -> str | None:
        """Return the cached pre-review refusal reason for ``(run_id, call_id)``."""
        with self._lock:
            return self._turn_refusals.get((run_id, call_id))

    def _record_refusal(self, run_id: str, call_id: str, reason: str) -> None:
        with self._lock:
            self._turn_refusals[(run_id, call_id)] = reason

    def pending_gate_for(
        self,
        name: str,
        args: object,
        *,
        run_id: str,
        call_id: str,
    ) -> MCPPendingCall | None:
        """Validate a proposal and build one approve-once card, or record refusal."""
        if name != PROPOSE_NEW_SKILL_TOOL_NAME_LITERAL:
            return None

        actor = current_run_actor()
        if actor is None or actor.kind != "primary" or actor.run_id != run_id:
            self._record_refusal(
                run_id,
                call_id,
                "foreground_required: only the foreground primary agent may propose a new skill.",
            )
            return None

        with self._lock:
            preflight = self._preflight
            creator = self._creator
        if preflight is None or creator is None or not call_id:
            self._record_refusal(run_id, call_id, "new_skill_proposal_unavailable")
            return None

        try:
            parsed = _parse_new_skill_request(args)
        except _SkillProposalValidationError as exc:
            self._record_refusal(run_id, call_id, str(exc))
            return None
        except (TypeError, ValueError, UnicodeEncodeError) as exc:
            self._record_refusal(run_id, call_id, f"invalid_skill_proposal: {exc}")
            return None

        try:
            preflight_refusal = preflight(parsed.name)
        except Exception as exc:  # noqa: BLE001
            self._record_refusal(run_id, call_id, f"preflight_error: {exc}")
            return None
        if isinstance(preflight_refusal, str) and preflight_refusal.strip():
            self._record_refusal(run_id, call_id, preflight_refusal.strip())
            return None

        with self._lock:
            if self._preflight is None or self._creator is None:
                self._turn_refusals[(run_id, call_id)] = (
                    "new_skill_proposal_unavailable"
                )
                return None
            used = self._run_proposal_counts.get(run_id, 0)
            if used >= MAX_PROPOSALS_PER_RUN:
                self._turn_refusals[(run_id, call_id)] = (
                    "proposal_budget_exhausted: maximum 3 new-skill proposals per run."
                )
                return None
            self._run_proposal_counts[run_id] = used + 1
            self._turn_refusals.pop((run_id, call_id), None)

        file_entries: list[dict[str, Any]] = [
            {
                "path": "SKILL.md",
                "bytes": len(parsed.skill_md.encode("utf-8")),
                "sha256": _sha256_text(parsed.skill_md),
                "runnable": False,
                "runnability": "Skill definition (SKILL.md)",
                "content": parsed.skill_md,
            }
        ]
        script_count = 0
        for path, text in parsed.sorted_files:
            is_runnable, runnability_note = describe_supporting_file_runnability(path)
            if is_runnable:
                script_count += 1
            file_entries.append(
                {
                    "path": path,
                    "bytes": len(text.encode("utf-8")),
                    "sha256": _sha256_text(text),
                    "runnable": bool(is_runnable),
                    "runnability": runnability_note,
                    "content": text,
                }
            )

        file_paths = [entry["path"] for entry in file_entries]
        total_bytes = sum(int(entry["bytes"]) for entry in file_entries)
        return MCPPendingCall(
            llm_name=name,
            server_key="agent:new-skill-proposal",
            tool_name=name,
            server_label="New Skill Proposal",
            arguments={
                "skill_name": parsed.name,
                "file_paths": file_paths,
                "script_count": script_count,
                "total_bytes": total_bytes,
                "description": parsed.description,
                "context": parsed.context,
                "allowed_tools": list(parsed.allowed_tools),
                "rationale": parsed.rationale,
                "trust_notice": _TRUST_NOTICE,
                "files": file_entries,
                "call_digest": parsed.canonical_digest,
            },
            reason="new_skill_proposal",
            options=("approve_once", "deny"),
            call_id=call_id,
        )

    def apply_decisions(
        self,
        run_id: str,
        calls: Sequence[Any],
        decisions: Mapping[str, str],
    ) -> None:
        """Stamp single-use exact digests for ``approve_once`` calls only."""
        with self._lock:
            self._stamps = {
                key: value for key, value in self._stamps.items() if key[0] != run_id
            }
            for call in calls:
                if getattr(call, "name", None) != PROPOSE_NEW_SKILL_TOOL_NAME_LITERAL:
                    continue
                call_id = getattr(call, "call_id", "") or ""
                if not call_id:
                    continue
                if decisions.get(call_id) != "approve_once":
                    continue
                try:
                    parsed = _parse_new_skill_request(getattr(call, "args", None))
                except (TypeError, ValueError, UnicodeEncodeError):
                    continue
                self._stamps[(run_id, call_id, parsed.canonical_digest)] = (
                    "approve_once"
                )

    def _release_turn_creation_slot(self, run_id: str) -> None:
        with self._lock:
            current = self._turn_creation_counts.get(run_id, 0)
            remaining = max(0, current - 1)
            if remaining == 0:
                self._turn_creation_counts.pop(run_id, None)
            else:
                self._turn_creation_counts[run_id] = remaining

    def invoke(
        self,
        args: Mapping[str, Any],
        *,
        run_id: str | None = None,
        call_id: str | None = None,
    ) -> ToolResult:
        """Verify foreground actor + single-use digest stamp and commit untrusted."""
        actor = current_run_actor()
        if actor is None or actor.kind != "primary":
            return ToolResult.blocked(
                "foreground_required: only the foreground primary agent may propose a new skill."
            )
        if run_id is not None and run_id != actor.run_id:
            return ToolResult.blocked(
                "foreground_required: only the foreground primary agent may propose a new skill."
            )
        eff_run_id = run_id or actor.run_id
        eff_call_id = call_id or current_tool_call_id() or ""
        if not eff_call_id:
            return ToolResult.blocked(
                "new_skill_proposal_approval_required: a fresh exact approve_once approval is required."
            )

        try:
            parsed = _parse_new_skill_request(args)
        except _SkillProposalValidationError as exc:
            return ToolResult.blocked(str(exc))
        except (TypeError, ValueError, UnicodeEncodeError) as exc:
            return ToolResult.blocked(f"invalid_skill_proposal: {exc}")

        with self._lock:
            if self._turn_creation_counts.get(eff_run_id, 0) >= MAX_CREATIONS_PER_TURN:
                return ToolResult.blocked(
                    "turn_creation_limit_reached: maximum 1 new-skill creation per turn."
                )
            approved = self._stamps.pop(
                (eff_run_id, eff_call_id, parsed.canonical_digest),
                None,
            )
            creator = self._creator
            on_created = self._on_created
            if approved != "approve_once" or creator is None:
                return ToolResult.blocked(
                    "new_skill_proposal_approval_required: a fresh exact approve_once approval is required; no skill was created."
                )
            # Reserve the per-turn creation slot atomically before releasing
            # the lock so concurrent invocations cannot bypass MAX_CREATIONS_PER_TURN.
            self._turn_creation_counts[eff_run_id] = (
                self._turn_creation_counts.get(eff_run_id, 0) + 1
            )

        try:
            created = creator(
                name=parsed.name,
                content=parsed.skill_md,
                supporting_files=dict(parsed.sorted_files) or None,
                trust_approved=False,
            )
        except ValueError as exc:
            self._release_turn_creation_slot(eff_run_id)
            msg = str(exc)
            if msg.startswith("local_skill_exists:"):
                return ToolResult.blocked(msg)
            return ToolResult(ok=False, error=f"new_skill_creation_failed: {msg}")
        except Exception as exc:  # noqa: BLE001
            self._release_turn_creation_slot(eff_run_id)
            return ToolResult(ok=False, error=f"new_skill_creation_failed: {exc}")

        created_map = created if isinstance(created, Mapping) else {}
        skill_name = str(created_map.get("name") or parsed.name)
        trust_status = str(created_map.get("trust_status") or "quarantined_added")
        next_step = _next_step_for_trust_status(trust_status)
        files_written = ["SKILL.md", *[path for path, _ in parsed.sorted_files]]

        if on_created is not None:
            try:
                on_created(skill_name)
            except Exception:  # noqa: BLE001 - UI handoff failure never fails commit
                pass

        receipt = {
            "status": "created_untrusted",
            "skill_name": skill_name,
            "files_written": files_written,
            "trust_status": trust_status,
            "next_step": next_step,
        }
        return ToolResult(
            ok=True,
            content=json.dumps(
                receipt,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
        )


__all__ = [
    "MAX_CREATIONS_PER_TURN",
    "MAX_PROPOSALS_PER_RUN",
    "MAX_PROPOSED_BODY_BYTES",
    "MAX_PROPOSED_FILE_BYTES",
    "MAX_PROPOSED_SUPPORTING_FILES",
    "MAX_PROPOSED_TOTAL_BYTES",
    "NewSkillProposalGate",
    "PROPOSE_NEW_SKILL_TOOL_NAME_LITERAL",
]
