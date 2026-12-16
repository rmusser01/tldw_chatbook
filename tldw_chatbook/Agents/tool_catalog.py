# tldw_chatbook/Agents/tool_catalog.py
"""ToolProvider capability interface + registry + builtin provider.

This is the plugin seam: MCP (task-201) and Skills (task-200) register as
providers here — the runtime never changes. May import tool_executor
(wrapping it is this module's job); no UI/DB imports.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
from collections.abc import Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace as _dataclass_replace
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ContextManager,
    Iterable,
    Iterator,
    Mapping,
    NamedTuple,
    Protocol,
    runtime_checkable,
)

from loguru import logger

from tldw_chatbook.Chat.console_library_policy import (
    ConsoleAssistantLibraryAccess,
)
from tldw_chatbook.Library.library_tool_contract import LIBRARY_TOOL_DESCRIPTORS
from tldw_chatbook.Tools.remote_root_types import RemoteRoot, display_uri
from tldw_chatbook.Tools.tool_executor import CalculatorTool, DateTimeTool

from .library_rag_tool_provider import LibraryRagToolProvider, RAG_TOOL_NAME
from .library_tool_provider import BuiltinLibraryAuthority, LibraryToolProvider
from .agent_models import (  # noqa: F401  (PathAwareToolProvider, ToolPathTarget re-exported)
    PathAwareToolProvider,
    ToolPathTarget,
    AgentDefinition,
    MESSAGE_TOOL_NAMES,
    CHECK_AGENTS_TOOL_NAME,
    DISCARD_AGENT_WORKTREE_TOOL_NAME,
    FIND_TOOLS_RESULT_LIMIT,
    FIND_TOOLS_NAME,
    FORK_CHAT_TOOL_NAME,
    INSTALL_SKILL_TOOL_NAME,
    LOAD_TOOLS_NAME,
    MERGE_AGENT_WORKTREE_TOOL_NAME,
    NEW_CHAT_TOOL_NAME,
    RUN_LOG_SLICE_TOOL_NAME,
    RUN_LOG_STATS_TOOL_NAME,
    RUN_SKILL_SCRIPT_TOOL_NAME,
    SEARCH_RUN_LOG_TOOL_NAME,
    PREPARE_MANAGED_SKILL_PROMOTION_TOOL_NAME,
    PROPOSE_NEW_SKILL_TOOL_NAME,
    SEND_TO_AGENT_TOOL_NAME,
    SKILL_FILE_TOOL_NAME,
    SPAWN_TOOL_NAME,
    ToolCatalogEntry,
    ToolCall,
    ToolProjectionAudience,
    ToolRecordProjection,
    ToolResult,
    ToolSchema,
    WAIT_AGENTS_TOOL_NAME,
    default_tool_record_projection,
    failed_tool_record_projection,
)
from .run_context import current_run_id

# ADR-097 boot ratchet: deferred off the boot path (loads on first use). (tool_arg_coercion imports at the dispatch site.)
from .run_log_search import (
    MAX_CROSS_RUN_RUNS,
    MAX_SLICE_RECORDS,
    MAX_STATS_GROUPS,
    STATS_GROUP_BY_FIELDS,
)

# NOTE (boot budget, ADR-097): `run_tool_policy` is annotation-only here
# (`from __future__ import annotations` above); the TYPE_CHECKING import
# keeps the module off the UI-ready census path. The live policy object is
# constructed by its callers (see `Chat/console_agent_bridge.py`).
if TYPE_CHECKING:
    from .fleet_message_tools import (
        READ_AGENT_MESSAGES_SCHEMA as READ_AGENT_MESSAGES_SCHEMA,
        LIST_PEER_AGENTS_SCHEMA as LIST_PEER_AGENTS_SCHEMA,  # noqa: PLC0414
        SEND_TO_PEER_SCHEMA as SEND_TO_PEER_SCHEMA,  # noqa: PLC0414
        REPORT_TO_SUPERVISOR_SCHEMA as REPORT_TO_SUPERVISOR_SCHEMA,
    )
    from .run_tool_policy import RunToolPolicy
    from .archive_recovery_tool_provider import ArchiveRecoveryToolProvider

SEARCH_ARCHIVED_CONVERSATIONS = "search_archived_conversations"
REQUEST_CONVERSATION_RESTORE = "request_conversation_restore"
RECOVERY_RESERVED_TOOL_NAMES = frozenset(
    {SEARCH_ARCHIVED_CONVERSATIONS, REQUEST_CONVERSATION_RESTORE}
)

LIBRARY_RESERVED_TOOL_NAMES: frozenset[str] = frozenset(
    (*LIBRARY_TOOL_DESCRIPTORS.keys(), RAG_TOOL_NAME)
)
PROFILE_RESERVED_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "profile_search",
        "profile_get",
        "profile_propose",
        "profile_update",
        "profile_promote",
    }
)
CANVAS_RESERVED_TOOL_NAMES: frozenset[str] = frozenset(
    {"canvas_list", "canvas_read", "canvas_create", "canvas_update", "canvas_guide"}
)


CODE_REVIEW_RESERVED_TOOL_NAMES = frozenset(
    "code_review_" + name for name in ("guide", "prepare", "read", "submit", "release")
)


class ToolExecutionPolicy(StrEnum):
    """How the agent runtime may stop waiting after a tool starts."""

    BOUNDED_ABANDONABLE = "bounded_abandonable"
    DEFINITIVE_AFTER_START = "definitive_after_start"


SPAWN_TOOL_SCHEMA = ToolSchema(
    id="runtime:spawn_subagent",
    name=SPAWN_TOOL_NAME,
    description=(
        "Delegate a self-contained task to an isolated sub-agent. It sees "
        "only the task text you pass, works on it, and returns a result."
    ),
    parameters={
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": "Complete, self-contained task description.",
            },
            "isolation": {
                "type": "string",
                "enum": ["worktree"],
                "description": (
                    "Run this child in an isolated git worktree; its changes "
                    "stay out of the shared tree until explicitly merged back "
                    "with merge_agent_worktree. Worktree isolation governs "
                    "the built-in filesystem tools; shell and virtual-CLI "
                    "access are withheld from isolated children, and "
                    "external (MCP) tools are outside its guarantee."
                ),
            },
        },
        "required": ["task"],
    },
)


def review_spawn_schema(schema: ToolSchema) -> ToolSchema:
    """Add the mutually exclusive host-prepared slot form to ordinary spawn."""
    parameters = dict(schema.parameters)
    properties = dict(parameters["properties"])
    properties.update(
        review_id={"type": "string", "minLength": 1},
        review_slot_id={"type": "string", "minLength": 1},
    )
    parameters.pop("required", None)
    parameters.update(
        properties=properties,
        oneOf=[
            {
                "required": ["task"],
                "not": {
                    "anyOf": [
                        {"required": ["review_id"]},
                        {"required": ["review_slot_id"]},
                    ]
                },
            },
            {
                "required": ["review_id", "review_slot_id"],
                "not": {
                    "anyOf": [
                        {"required": [name]}
                        for name in properties
                        if name not in {"review_id", "review_slot_id"}
                    ]
                },
            },
        ],
    )
    return _dataclass_replace(
        schema,
        parameters=parameters,
        description=schema.description
        + " For an admitted review slot, supply only review_id and review_slot_id; "
        "do not combine them with task, agent, provider, model or isolation.",
    )


def build_spawn_schema(
    definitions: Sequence[AgentDefinition],
    *,
    override_enabled: bool = False,
    override_targets: Sequence[tuple[str, tuple[str, ...]]] = (),
) -> ToolSchema:
    """The spawn tool's schema for THIS run.

    With no definitions AND the override gate closed, returns
    ``SPAWN_TOOL_SCHEMA`` itself (identity — byte-identical payloads for
    every pre-ADR-344 caller). With definitions, adds an OPTIONAL ``agent``
    parameter carrying both an ``enum`` (native tool-calling) and a prose
    roster in the description (fence-protocol models read prose better than
    schema; this text rides every fence-model turn, which is why
    AgentDefinition.description is hard-capped). A definition that sets
    ``provider`` or ``model`` (ADR-344) gets its roster line suffixed with
    ``(runs on <provider> / <model>)`` so the master can SEE the preset's
    routing; an unrouted definition's line is unchanged.

    When ``override_enabled`` ([agents] spawn_override_enabled), also adds
    OPTIONAL ``provider``/``model`` string args — the exact names Task 6's
    spawn dispatch parses. ``override_targets`` enumerates the allowlisted
    targets as ``(provider, models)`` pairs rendered into the ``provider``
    description so the master can pick a VALID target; the enumeration is
    identity-only (provider ids and model names — never base URLs or
    params), and allowlist globs are NOT expanded (the model description
    says so: the master picks from the enumerated models).

    Args:
        definitions: This turn's named agent presets (may be empty).
        override_enabled: Whether ad-hoc provider/model spawn args are
            offered at all.
        override_targets: Allowlisted ``(provider, models)`` pairs to
            enumerate in the ``provider`` description.

    Returns:
        ``SPAWN_TOOL_SCHEMA`` itself when there is nothing to add, else a
        new ToolSchema sharing its id/name/description.
    """
    if not definitions and not override_enabled:
        return SPAWN_TOOL_SCHEMA
    roster = "\n".join(_spawn_roster_line(d) for d in definitions)
    properties: dict[str, Any] = {
        # Shallow-copied so no future consumer of the built schema can
        # mutate the module-global SPAWN_TOOL_SCHEMA through this alias.
        "task": dict(SPAWN_TOOL_SCHEMA.parameters["properties"]["task"]),
        "isolation": dict(SPAWN_TOOL_SCHEMA.parameters["properties"]["isolation"]),
    }
    if definitions:
        properties["agent"] = {
            "type": "string",
            "enum": [d.name for d in definitions],
            "description": (
                "Optional: run the task as one of these named agents "
                "(omit for a generic sub-agent):\n" + roster
            ),
        }
    if override_enabled:
        properties["provider"] = {
            "type": "string",
            "description": _override_provider_description(override_targets),
        }
        properties["model"] = {
            "type": "string",
            "description": (
                "Optional: run the sub-agent on this model instead of the "
                "resolved default. Pick one of the models enumerated under "
                "your chosen provider above; allowlist globs are NOT "
                "expanded here, so a model that is not listed will be "
                "refused."
            ),
        }
    parameters = {
        "type": "object",
        "properties": properties,
        "required": ["task"],
    }
    return ToolSchema(
        id=SPAWN_TOOL_SCHEMA.id,
        name=SPAWN_TOOL_SCHEMA.name,
        description=SPAWN_TOOL_SCHEMA.description,
        parameters=parameters,
    )


def build_chat_create_schema(
    base: ToolSchema,
    definitions: Sequence[AgentDefinition],
    *,
    override_enabled: bool = False,
    override_targets: Sequence[tuple[str, tuple[str, ...]]] = (),
) -> ToolSchema:
    """A chat-creation tool's schema for THIS run (TASK-32874).

    Mirrors ``build_spawn_schema``'s ADR-344 pattern: returns ``base``
    itself when there is nothing to add (byte-identical disclosure for
    every pre-routing caller). Adds an OPTIONAL ``preset`` string arg --
    enum + prose roster -- when named definitions carry routing
    (provider/model); their sub-agent task fields are irrelevant here,
    only the routing rides. When ``spawn_override_enabled``, also adds the
    OPTIONAL ``provider``/``model`` ad-hoc args with the allowlisted
    targets enumerated (identity only).

    Args:
        base: ``FORK_CHAT_TOOL_SCHEMA`` or ``NEW_CHAT_TOOL_SCHEMA``.
        definitions: This turn's named agent presets (may be empty).
        override_enabled: Whether ad-hoc provider/model args are offered.
        override_targets: Allowlisted ``(provider, models)`` pairs.

    Returns:
        ``base`` itself when nothing to add, else a new ToolSchema sharing
        its id/name/description.
    """
    routed = tuple(d for d in definitions if (d.provider or d.model))
    if not routed and not override_enabled:
        return base
    properties: dict[str, Any] = {
        name: dict(spec) for name, spec in base.parameters["properties"].items()
    }
    if routed:
        roster = "\n".join(
            f"- {d.name} (runs on {d.provider or 'parent'}"
            f" / {d.model or 'default model'})"
            for d in routed
        )
        properties["preset"] = {
            "type": "string",
            "enum": [d.name for d in routed],
            "description": (
                "Optional: create the chat with this named profile's "
                "provider/model routing:\n" + roster
            ),
        }
    if override_enabled:
        properties["provider"] = {
            "type": "string",
            "description": _override_provider_description(override_targets),
        }
        properties["model"] = {
            "type": "string",
            "description": (
                "Optional: the model for the new chat on the chosen "
                "provider. Prefer one of the models enumerated under your "
                "chosen provider above; an unlisted model is still accepted "
                "when it matches an allowlist glob (globs are not expanded "
                "here) and refused otherwise."
            ),
        }
    return ToolSchema(
        id=base.id,
        name=base.name,
        description=base.description,
        parameters={
            "type": "object",
            "properties": properties,
            "required": list(base.parameters.get("required") or []),
        },
    )


def _spawn_roster_line(d: AgentDefinition) -> str:
    """One roster line; ADR-344 routing suffix only when routed."""
    line = f"- {d.name} — {d.description}" if d.description else f"- {d.name}"
    if d.provider or d.model:
        line += f" (runs on {d.provider or 'parent'} / {d.model or 'default model'})"
    return line


def _override_provider_description(
    override_targets: Sequence[tuple[str, tuple[str, ...]]],
) -> str:
    """The ``provider`` arg description: enumerated allowlisted targets.

    Identity only — provider ids and model names; base URLs and params
    never reach the schema.
    """
    header = (
        "Optional: run the sub-agent on this provider instead of the "
        "resolved default. Allowed targets:"
    )
    if not override_targets:
        return header + "\n(none configured — any override will be refused)"
    lines = "\n".join(
        f"- {provider} (models: {', '.join(models)})" if models else f"- {provider}"
        for provider, models in override_targets
    )
    return header + "\n" + lines


# Fleet (PR2a Task 6). Pinned together with the spawn schema, and only
# for a run that actually has a fleet coordinator -- a model told it can
# wait on children it can never start has been handed a dead end.
WAIT_AGENTS_SCHEMA = ToolSchema(
    id="runtime:wait_agents",
    name=WAIT_AGENTS_TOOL_NAME,
    description=(
        "Wait for sub-agents you started with spawn_subagent and collect "
        "their results. Omit 'ids' to wait for every sub-agent still "
        "running, or pass the handle ids spawn_subagent returned to wait "
        "for just those. Results that arrive after your final answer are "
        "wasted, so always call this before you answer. When several "
        "results come back together each one is shortened to share this "
        "turn's result budget -- call wait_agents with a single id to get "
        "that one sub-agent's full result."
    ),
    parameters={
        "type": "object",
        "properties": {
            "ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": ("Handle ids to wait for (omit for all of them)."),
            }
        },
        "required": [],
    },
)

CHECK_AGENTS_SCHEMA = ToolSchema(
    id="runtime:check_agents",
    name=CHECK_AGENTS_TOOL_NAME,
    description=(
        "List every sub-agent you have started in this turn with its "
        "handle id, status, and elapsed time. Returns immediately and "
        "never waits -- use wait_agents to actually collect results."
    ),
    parameters={"type": "object", "properties": {}, "required": []},
)

# Fleet steering (PR3b Task 2, spec SS6). Pinned and wired under the SAME
# `fleet_active` predicate as the two schemas above: without a live fleet
# there is no mailbox to post into, and a sub-agent never sees it (depth-1:
# children cannot steer each other). The description is the supervisor's
# whole curriculum -- both id vocabularies, the honest delivery latency,
# and spec SS3 invariant 4 (steering never cancels) -- because nothing else
# teaches the model any of it.
SEND_TO_AGENT_SCHEMA = ToolSchema(
    id="runtime:send_to_agent",
    name=SEND_TO_AGENT_TOOL_NAME,
    description=(
        "Send a steering message to a sub-agent that is still running. "
        "'id' accepts either vocabulary: the handle id spawn_subagent "
        "returned (also shown by check_agents), or the run id a "
        "completion notice named. The message is queued and handed to the "
        "sub-agent as a labeled user-role message at its next model turn "
        "-- a sub-agent inside a long tool call sees it late, only after "
        "that call returns. Steering never cancels or restarts the "
        "sub-agent: it keeps its task and its progress, and simply reads "
        "your message as extra direction. Sent to a recently FINISHED "
        "sub-agent, this instead starts a NEW run seeded with its "
        "retained transcript plus your message (the finished run itself "
        "is untouched); the new run costs a spawn slot, and transcripts "
        "are kept in memory only -- not across an app restart."
    ),
    parameters={
        "type": "object",
        "properties": {
            "id": {
                "type": "string",
                "description": (
                    "Which sub-agent: a handle id (from spawn_subagent or "
                    "check_agents) or a run id (from a completion notice)."
                ),
            },
            "message": {
                "type": "string",
                "description": (
                    "The steering text to deliver. Plain text; must be non-empty."
                ),
            },
        },
        "required": ["id", "message"],
    },
)


# TASK-28238 phase 2 Task 5: merge/discard for a worktree-isolated child
# (Task 4's spawn_subagent isolation="worktree"). Pinned beside the fleet
# schemas above and gated under the SAME `fleet_active` predicate -- a
# worktree only exists for a fleet-launched child, so a run with no live
# fleet has nothing to merge or discard.
MERGE_AGENT_WORKTREE_SCHEMA = ToolSchema(
    id="runtime:merge_agent_worktree",
    name=MERGE_AGENT_WORKTREE_TOOL_NAME,
    description=(
        'Land a FINISHED isolation="worktree" sub-agent\'s changes into '
        "the shared workspace. Both modes require the user's explicit "
        "confirmation: 'apply' lands the changes as UNCOMMITTED edits for "
        "the user to review and commit themselves; 'merge' creates a real "
        "merge commit on the shared branch. The child must have finished "
        "(check with check_agents or wait_agents first). Only handles "
        "from THIS turn's spawns are available. Older recorded work is available "
        "through Console Recover agent work. The source checkout is retained."
    ),
    parameters={
        "type": "object",
        "properties": {
            "handle_id": {
                "type": "string",
                "description": "The isolated child's handle id.",
            },
            "mode": {
                "type": "string",
                "enum": ["apply", "merge"],
                "description": (
                    "'apply' (default): land as uncommitted changes for "
                    "review. 'merge': create a real merge commit."
                ),
            },
        },
        "required": ["handle_id"],
    },
)

DISCARD_AGENT_WORKTREE_SCHEMA = ToolSchema(
    id="runtime:discard_agent_worktree",
    name=DISCARD_AGENT_WORKTREE_TOOL_NAME,
    description=(
        'Permanently discard a FINISHED isolation="worktree" sub-agent\'s '
        "changes and exact branch, retaining a detached baseline checkout. "
        "Requires the user's explicit confirmation and positive writer drain. "
        "Only handles from THIS turn's spawns are available. Older recorded "
        "work is available through Console Recover agent work."
    ),
    parameters={
        "type": "object",
        "properties": {
            "handle_id": {
                "type": "string",
                "description": "The isolated child's handle id.",
            },
        },
        "required": ["handle_id"],
    },
)

FIND_TOOLS_SCHEMA = ToolSchema(
    id="runtime:find_tools",
    name=FIND_TOOLS_NAME,
    description="Search the tool catalog by keyword; returns ids + one-liners.",
    parameters={
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    },
)

LOAD_TOOLS_SCHEMA = ToolSchema(
    id="runtime:load_tools",
    name=LOAD_TOOLS_NAME,
    description=(
        "Call alone in its tool batch. Select full schemas for catalog ids; "
        "accepted ids replace the current catalog tool set, so include every "
        "tool to retain."
    ),
    parameters={
        "type": "object",
        "properties": {"ids": {"type": "array", "items": {"type": "string"}}},
        "required": ["ids"],
    },
)


#: TASK-26007: cap on the tool-name listing embedded in find_tools'
#: description; past it the listing degrades to prefix groups (AC#3).
_FIND_TOOLS_LISTING_CHAR_LIMIT = 700


_FUZZY_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "by",
        "for",
        "in",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
    }
)


def _fuzzy_stem(token: str) -> str:
    """Light deterministic stemming: files->file, reading->read."""
    for suffix in ("ing", "es", "ed", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def _fuzzy_tokens(text: str) -> frozenset[str]:
    return frozenset(
        _fuzzy_stem(token)
        for token in re.findall(r"[a-z0-9]+", text.casefold())
        if token not in _FUZZY_STOPWORDS and len(token) > 1
    )


def build_find_tools_schema(names: "Sequence[str]") -> ToolSchema:
    """find_tools' schema with the available tools named in its description.

    TASK-26007 AC#2: a deferred catalog used to be invisible -- the model
    saw only find_tools/load_tools and could conclude a present capability
    was absent. Embedding the (bounded, deterministic) listing in the
    search tool's own description closes that. Empty ``names`` returns the
    plain schema object unchanged.
    """
    unique = sorted(dict.fromkeys(str(name) for name in names if str(name)))
    if not unique:
        return FIND_TOOLS_SCHEMA
    listing = ", ".join(unique)
    if len(listing) > _FIND_TOOLS_LISTING_CHAR_LIMIT:
        groups: dict[str, int] = {}
        for name in unique:
            prefix = f"{name.split('_', 1)[0]}_*" if "_" in name else name
            groups[prefix] = groups.get(prefix, 0) + 1
        listing = ", ".join(
            f"{group} ({count})" for group, count in sorted(groups.items())
        )
        label = "Available tool groups"
    else:
        label = "Available tools"
    suffix = f" {label}: {listing}."
    if len(suffix) > _FIND_TOOLS_LISTING_CHAR_LIMIT:
        suffix = suffix[:_FIND_TOOLS_LISTING_CHAR_LIMIT] + "…"
    return _dataclass_replace(
        FIND_TOOLS_SCHEMA, description=FIND_TOOLS_SCHEMA.description + suffix
    )


SKILL_FILE_TOOL_SCHEMA = ToolSchema(
    id="runtime:skill_file",
    name=SKILL_FILE_TOOL_NAME,
    description=(
        "Read a bundled reference file of a skill active in this run. "
        "Args: skill_name (the skill whose bundle to read), path (relative "
        "POSIX path, e.g. references/api.md). Text files only."
    ),
    parameters={
        "type": "object",
        "properties": {
            "skill_name": {"type": "string"},
            "path": {"type": "string"},
        },
        "required": ["skill_name", "path"],
    },
)

INSTALL_SKILL_TOOL_SCHEMA = ToolSchema(
    id="runtime:install_skill",
    name=INSTALL_SKILL_TOOL_NAME,
    description=(
        "Install a skill from a GitHub repository/tree URL or a direct "
        "https .zip URL. The user is asked to confirm before anything is "
        "downloaded. On success the skill is installed but left pending the "
        "user's review — it cannot run until the user approves it in "
        "Library > Skills. If the repository contains multiple skills, the "
        "tool returns the list of candidates; re-call with a URL that points "
        "at one skill's subdirectory."
    ),
    parameters={
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": (
                    "A GitHub repo/tree URL or a direct https .zip URL for "
                    "the skill to install."
                ),
            }
        },
        "required": ["url"],
    },
)

PREPARE_MANAGED_SKILL_PROMOTION_TOOL_SCHEMA = ToolSchema(
    id="runtime:prepare_managed_skill_promotion",
    name=PREPARE_MANAGED_SKILL_PROMOTION_TOOL_NAME,
    description=(
        "Prepare an exact proposal to update one Chatbook-managed local skill "
        "from independently verified Agent Lesson evidence. This action is "
        "read-only: after review it returns replacement text for the user to "
        "apply manually in Library > Skills; it never updates or re-trusts a skill."
    ),
    parameters={
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "skill_name": {"type": "string", "minLength": 1},
            "skill_public_id": {"type": "string", "minLength": 1},
            "expected_version": {"type": "integer", "minimum": 0},
            "expected_trust_state": {"type": "string", "minLength": 1},
            "current_sha256": {
                "type": "string",
                "pattern": "^[0-9a-f]{64}$",
            },
            "replacement_content": {"type": "string"},
            "evidence": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "lesson_note_ids": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                        "minItems": 1,
                        "uniqueItems": True,
                    },
                    "summary": {"type": "string", "minLength": 1},
                    "provenance": {"type": "string", "minLength": 1},
                    "verification": {"type": "string", "minLength": 1},
                    "principle": {"type": "string", "minLength": 1},
                    "rationale": {"type": "string", "minLength": 1},
                    "procedural": {"type": "boolean"},
                    "reusable": {"type": "boolean"},
                    "independently_verified": {"type": "boolean"},
                    "contradictory": {"type": "boolean"},
                    "interaction_specific": {"type": "boolean"},
                },
                "required": [
                    "lesson_note_ids",
                    "summary",
                    "provenance",
                    "verification",
                    "principle",
                    "rationale",
                    "procedural",
                    "reusable",
                    "independently_verified",
                ],
            },
        },
        "required": [
            "skill_name",
            "skill_public_id",
            "expected_version",
            "expected_trust_state",
            "current_sha256",
            "replacement_content",
            "evidence",
        ],
    },
)

PROPOSE_NEW_SKILL_TOOL_SCHEMA = ToolSchema(
    id="runtime:propose_new_skill",
    name=PROPOSE_NEW_SKILL_TOOL_NAME,
    description=(
        "Propose a brand-new local skill (with optional text scripts or "
        "reference files) for foreground user review. On user approval, the "
        "skill is saved UNTRUSTED (trust_approved=False) — the user must "
        "review and approve it in Library > Skills before it or its scripts "
        "can execute. Scripts run via run_skill_script are POSIX-only and use "
        "scrubbed-PATH interpreters (.py via /usr/bin/python3 stdlib, .sh via "
        "/bin/sh, .bash via /bin/bash, .js only if node exists on "
        "/usr/bin:/bin). Cannot overwrite existing skills (use "
        "prepare_managed_skill_promotion for existing managed skills)."
    ),
    parameters={
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "name": {
                "type": "string",
                "minLength": 1,
                "maxLength": 64,
                "pattern": "^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$",
                "description": (
                    "Lowercase hyphen-separated name for the brand-new local "
                    "skill (cannot shadow built-in tools/commands or overwrite "
                    "existing skills)."
                ),
            },
            "description": {
                "type": "string",
                "minLength": 1,
                "maxLength": 500,
                "description": (
                    "Concise summary of what the skill does and when to use it."
                ),
            },
            "body": {
                "type": "string",
                "minLength": 1,
                "maxLength": 65536,
                "description": (
                    "Markdown instructions body for SKILL.md (frontmatter is "
                    "synthesized server-side; max 64 KiB)."
                ),
            },
            "rationale": {
                "type": "string",
                "minLength": 1,
                "maxLength": 1000,
                "description": "Why you are proposing this new skill.",
            },
            "argument_hint": {
                "type": "string",
                "maxLength": 100,
                "description": (
                    "Optional short hint describing expected slash-command arguments."
                ),
            },
            "allowed_tools": {
                "type": "array",
                "items": {"type": "string", "minLength": 1, "maxLength": 128},
                "maxItems": 50,
                "description": (
                    "Optional list of tool names this skill recommends allowing."
                ),
            },
            "context": {
                "type": "string",
                "enum": ["inline", "fork"],
                "description": (
                    "Optional execution context ('inline' default, or 'fork')."
                ),
            },
            "supporting_files": {
                "type": "object",
                "additionalProperties": {"type": "string"},
                "maxProperties": 10,
                "description": (
                    "Optional mapping of relative POSIX paths (e.g. "
                    "scripts/tool.py or references/guide.md) to UTF-8 text "
                    "contents (max 10 files, 64 KiB each, 192 KiB total with body)."
                ),
            },
        },
        "required": ["name", "description", "body", "rationale"],
    },
)

RUN_SKILL_SCRIPT_TOOL_SCHEMA = ToolSchema(
    id="runtime:run_skill_script",
    name=RUN_SKILL_SCRIPT_TOOL_NAME,
    description=(
        "Run a script bundled with a trusted skill. The user is asked to "
        "confirm each run unless they have granted this skill standing "
        "permission. The script runs with a scrubbed environment in a "
        "temporary working directory (not the skill's own folder), under CPU "
        "and time limits; only its stdout/stderr and exit code come back, and "
        "any files it writes are discarded. Args: skill_name (the skill that "
        "owns the script), script_path (relative POSIX path, e.g. "
        "scripts/extract.py), args (optional list of string arguments)."
    ),
    parameters={
        "type": "object",
        "properties": {
            "skill_name": {
                "type": "string",
                "description": "The skill whose bundled script to run.",
            },
            "script_path": {
                "type": "string",
                "description": (
                    "Relative POSIX path of the script inside the skill's "
                    "bundle, e.g. scripts/extract.py."
                ),
            },
            "args": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional string arguments passed to the script.",
            },
        },
        "required": ["skill_name", "script_path"],
    },
)

FORK_CHAT_TOOL_SCHEMA = ToolSchema(
    id="runtime:fork_chat",
    name=FORK_CHAT_TOOL_NAME,
    description=(
        "Fork the current chat into a new chat so the user can pursue a parallel "
        "workstream: the conversation's active message history is copied verbatim "
        "into a brand-new chat (nothing is removed from the current chat). The "
        "user is asked to confirm every fork. The copy is a snapshot at the "
        "moment of this call — your current in-progress reply is NOT included, "
        "so put the workstream's framing into opening_prompt. opening_prompt is "
        "placed in the new chat's input box as a draft the user reviews and "
        "sends themselves; it is never sent automatically. instructions, when "
        "given, become the new chat's standing system prompt (refused for "
        "character chats). The new chat opens in the background; the user "
        "switches to it when ready. Use sparingly — each call shows the user an "
        "approval card, and do not retry after the user declines."
    ),
    parameters={
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "Short title for the new chat, e.g. 'Workstream: DB migration'.",
            },
            "opening_prompt": {
                "type": "string",
                "description": (
                    "First message for the workstream, delivered as a draft in "
                    "the new chat's input box for the user to review, edit, and send."
                ),
            },
            "instructions": {
                "type": "string",
                "description": (
                    "Optional standing system prompt for the new chat, replacing "
                    "the forked chat's system prompt. Not allowed when the current "
                    "chat is bound to a character."
                ),
            },
        },
        "required": [],
    },
)

NEW_CHAT_TOOL_SCHEMA = ToolSchema(
    id="runtime:new_chat",
    name=NEW_CHAT_TOOL_NAME,
    description=(
        "Create a fresh chat in same_workspace (default) or casual scope. "
        "mode=draft (default) saves opening_prompt for review; mode=start "
        "requires a nonblank opening_prompt and attempts one bounded background "
        "agent turn. instructions optionally overrides the destination assistant's "
        "standing prompt. Approval is required unless remembered for this exact "
        "mode and destination. Keeps the current chat, composer and focus intact. "
        "Returns draft, not_started, started (accepted, completion pending), or "
        "review_required. A blocked/uncertain start still created the chat: do not "
        "repeat creation to recover it. Use its normal review/retry controls. "
        "Do not retry after denial."
    ),
    parameters={
        "type": "object",
        "properties": {
            "destination": {
                "type": "string",
                "enum": ["same_workspace", "casual"],
                "default": "same_workspace",
            },
            "mode": {
                "type": "string",
                "enum": ["draft", "start"],
                "default": "draft",
            },
            "title": {
                "type": "string",
                "description": "Short title for the new chat.",
            },
            "opening_prompt": {
                "type": "string",
                "description": (
                    "First message for the new chat. With mode=draft (default), "
                    "it is saved in the input box for review. With mode=start, "
                    "it must be nonblank and is submitted as one bounded background "
                    "agent turn after confirmation and runtime admission. Text is "
                    "literal; slash commands and @ references are not expanded."
                ),
            },
            "instructions": {
                "type": "string",
                "description": "Optional standing system prompt for the new chat.",
            },
        },
        "required": [],
    },
)


SEARCH_RUN_LOG_TOOL_SCHEMA = ToolSchema(
    id="runtime:search_run_log",
    name=SEARCH_RUN_LOG_TOOL_NAME,
    description=(
        "Search this run's own complete log. Your context holds a truncated "
        "view; the log holds every model turn, tool call, and tool result in "
        "full. Use it to recover a truncated result or recall an earlier step "
        "instead of re-running work. 'contains' (literal substring) and "
        "'pattern' (regular expression, first 500 characters per record "
        "only) both match a record's CONTENT ONLY -- never its metadata. "
        "Use 'tool', 'type', 'status', and 'kind' to filter by metadata "
        "instead -- e.g. to find every call to a specific tool, filter "
        "with 'tool' rather than 'contains', since the tool's name may "
        "never appear inside its own arguments or result. A record's "
        "rendered content is windowed: when 'contains' or 'pattern' is set, "
        "the window is centred on that record's first match; otherwise it "
        "starts at the beginning. When a record is shown only partially, "
        "the render states the character range and total size, and the "
        "'offset' to pass next to keep reading. By default this searches "
        "only THIS run; set 'scope' to also search this conversation's "
        "earlier runs."
    ),
    parameters={
        "type": "object",
        "properties": {
            "scope": {
                "type": "string",
                "description": (
                    "Which run(s) to search. 'run' (default): only this "
                    "run's own log, exactly as before. 'conversation': "
                    "also search this conversation's earlier runs, newest "
                    f"first, up to {MAX_CROSS_RUN_RUNS} runs per call -- "
                    "each hit is labelled with which run it came from and "
                    "whether it is this run. A run whose log cannot be "
                    "found under the current root (e.g. the workspace "
                    "folder was bound, rebound, or unbound since) is "
                    "reported as unavailable rather than silently omitted "
                    "-- the response always states how many runs were "
                    "actually searched vs. could not be located."
                ),
            },
            "contains": {
                "type": "string",
                "description": "Literal substring to find in a record's content "
                "(case-insensitive). Never matches metadata such as the tool "
                "name -- use 'tool' for that.",
            },
            "pattern": {
                "type": "string",
                "description": "Regular expression over a record's content "
                "only; first 500 chars per record.",
            },
            "tool": {"type": "string", "description": "Filter by tool name."},
            "type": {
                "type": "string",
                "description": "Filter by record type: model, tool_call, tool_result.",
            },
            "status": {"type": "string", "description": "Filter: ok or error."},
            "kind": {
                "type": "string",
                "description": "Filter by agent kind: primary or subagent.",
            },
            "from_record": {"type": "integer", "description": "Lowest record number."},
            "to_record": {"type": "integer", "description": "Highest record number."},
            "context": {
                "type": "integer",
                "description": "Records to include either side of each hit.",
            },
            "offset": {
                "type": "integer",
                "description": "Character offset into each record's rendered "
                "content to start from. Use this to page through a record "
                "larger than the render window -- the previous result names "
                "the offset to pass next. Defaults to 0; ignored in favour "
                "of a match-centred window when 'contains' or 'pattern' "
                "matches and no offset is given.",
            },
        },
        "required": [],
    },
)


# Phase 2 (run-log spec §10, task-1271): two more runtime tools that COMPUTE
# over the log rather than only retrieving from it -- registered exactly
# like SEARCH_RUN_LOG_TOOL_SCHEMA above (same runtime-tool pattern, same
# primary-agent-only gate in agent_service.py's `log_active` block).

RUN_LOG_STATS_TOOL_SCHEMA = ToolSchema(
    id="runtime:run_log_stats",
    name=RUN_LOG_STATS_TOOL_NAME,
    description=(
        "Get bounded aggregate statistics over this run's own log WITHOUT "
        "paging individual records through your context -- counts, error "
        "counts, and content-byte totals grouped by tool, record type, "
        "status, or agent kind (primary vs. sub-agent). Use this to answer "
        "'which tool have I called most, and how often did it fail?' "
        "Output is one line per distinct group value, never one line per "
        "record, so it stays small no matter how long this run gets. At "
        f"most {MAX_STATS_GROUPS} groups are shown per call, ranked by "
        "count (the most frequent survive); if more distinct values "
        "exist, the response says so explicitly with a count of how many "
        "were omitted -- narrow with tool=/type=/status=/kind= or a "
        "record range to see the rest. "
        "Per-record token counts are not tracked in this run's log -- only "
        "the whole run's total token spend is recorded once the run "
        "finishes -- so this tool cannot report a live token total; "
        "content_bytes is reported instead as an exact, always-available "
        "proxy for how much content each group has produced."
    ),
    parameters={
        "type": "object",
        "properties": {
            "group_by": {
                "type": "string",
                "description": "Dimension to group by: "
                + ", ".join(STATS_GROUP_BY_FIELDS)
                + " (default: tool). An unrecognised value falls back to tool.",
            },
            "tool": {
                "type": "string",
                "description": "Restrict to records for this tool before grouping.",
            },
            "type": {
                "type": "string",
                "description": "Restrict to this record type before grouping: "
                "model, tool_call, tool_result.",
            },
            "status": {
                "type": "string",
                "description": "Restrict to this status before grouping: ok or error.",
            },
            "kind": {
                "type": "string",
                "description": "Restrict to this agent kind before grouping: "
                "primary or subagent.",
            },
            "from_record": {"type": "integer", "description": "Lowest record number."},
            "to_record": {"type": "integer", "description": "Highest record number."},
        },
        "required": [],
    },
)

RUN_LOG_SLICE_TOOL_SCHEMA = ToolSchema(
    id="runtime:run_log_slice",
    name=RUN_LOG_SLICE_TOOL_NAME,
    description=(
        "Retrieve a contiguous range of this run's own log records as one "
        "coherent unit, so you can reconstruct a stretch of your own "
        "reasoning instead of assembling it from separate search_run_log "
        "hits. Bounded the same way search_run_log bounds its own output: "
        f"at most {MAX_SLICE_RECORDS} records per call regardless of how "
        "wide the requested range is, and each record's content is "
        "windowed at this run's own tool-result limit. When the requested "
        "range is wider than what one call returns, the rendering states "
        "how many records were shown and the from_record to pass next to "
        "continue."
    ),
    parameters={
        "type": "object",
        "properties": {
            "from_record": {
                "type": "integer",
                "description": "Lowest record number to include. Coerced to "
                "1 if missing or invalid.",
            },
            "to_record": {
                "type": "integer",
                "description": "Highest record number to include. Omit for "
                "a default-width window starting at from_record.",
            },
        },
        "required": ["from_record"],
    },
)


class ToolProvider(Protocol):
    """The capability interface providers implement."""

    def list_catalog(self) -> list[ToolCatalogEntry]: ...

    def load_schema(self, tool_id: str) -> ToolSchema: ...

    def invoke(self, tool_id: str, args: dict) -> ToolResult: ...


@runtime_checkable
class ToolRecordProjectionProvider(Protocol):
    """Optional provider hook for audience-specific tool-record redaction."""

    def project_tool_record(
        self,
        audience: ToolProjectionAudience,
        call: ToolCall,
        result: ToolResult | None,
    ) -> ToolRecordProjection: ...


@dataclass(frozen=True, slots=True)
class _ToolOwnerRecord:
    tool_id: str
    provider: ToolProvider
    source: str | None


@dataclass(frozen=True, slots=True)
class _CatalogSnapshot:
    by_id: Mapping[str, _ToolOwnerRecord]
    by_name: Mapping[str, _ToolOwnerRecord]
    entries: tuple[ToolCatalogEntry, ...]


def build_builtin_gate(*args: Any, **kwargs: Any) -> Any:
    """Thin, monkeypatchable indirection to the real gate builder.

    Defined here (rather than imported at module scope) so this module
    stays dependency-light: `builtin_tool_gate` (which pulls in the MCP
    permission store) is only imported the first time this is actually
    *called*, not merely when `tool_catalog` itself is imported. Keeping
    it as a real module-level name -- instead of a `from ... import` done
    inline inside `_resolve_gate` -- is what lets tests monkeypatch
    `tool_catalog.build_builtin_gate` directly to prove a bare
    `BuiltinToolProvider()` is gated by default (Constraint 6): a
    function-local import only ever binds a local name, never a module
    attribute, so `monkeypatch.setattr(module, "build_builtin_gate", ...)`
    would have nothing to patch without this indirection.
    """
    from tldw_chatbook.Agents.builtin_tool_gate import (
        build_builtin_gate as _build_builtin_gate,
    )

    return _build_builtin_gate(*args, **kwargs)


class GateableTool(NamedTuple):
    """A built-in tool that a ``[tools]`` config flag turns on or off.

    Attributes:
        gate_key: The ``[tools]`` key that enables it (default False).
        module_name: Module under ``tldw_chatbook.Tools`` defining it.
        factory_name: Class name to instantiate.
        tool_name: The name the LLM calls it by.
        title: Plain-language name for every surface that offers the gate
            (task-32284) -- the first-run wizard's Tools step and the MCP
            hub's Tool gates pane both render it. Required, with no
            fallback: a row without copy would ship a blank switch, which
            is exactly the failure this field exists to make impossible.
        blurb: One-line, user-facing description of what turning the gate
            on allows -- shown under the wizard's switch and as the hub
            row's tooltip. ``⚠`` marks a tool that creates or changes data
            on disk (a static judgment mirroring its ``risk_tags``).
            TASK-34100.13: every row is risk-tagged, so the gate floors it
            to ``ask`` and its approval row offers Once, Until Chatbook
            exits and Deny (``build_tool_review_hook``); every blurb ends
            "Asks before running unless you approve a longer scope." A file
            tool also names where it can reach: the chat scratch area and
            the run's LOCAL Workspace folders (``allowed_file_roots`` skips
            SSH bindings; ``write_file`` gets only read-write ones).
        worktree_effect: What the tool does to the run's bound folders --
            ``"read"``, ``"write"``, ``"none"`` or ``"opaque"`` -- for the
            ordinary Console tree's footprint.
    """

    gate_key: str
    module_name: str
    factory_name: str
    tool_name: str
    title: str
    blurb: str
    worktree_effect: str = "opaque"


#: Built-ins registered unconditionally -- no gate, cannot be turned off.
ALWAYS_ON_BUILTIN_NAMES: tuple[str, ...] = ("calculator", "get_current_datetime")

#: THE source of truth for config-gateable built-ins. Both
#: `BuiltinToolProvider.__init__` and the Settings UI derive from this, so
#: they cannot disagree about which tools exist. The UI needs entries for
#: tools whose gate is OFF -- which is exactly why it cannot ask a provider,
#: since a provider only lists what its gates already permit.
_GATEABLE_BUILTINS: tuple[GateableTool, ...] = (
    GateableTool(
        "read_file_enabled",
        "file_operation_tools",
        "ReadFileTool",
        "read_file",
        "Read file",
        "Read a file in your local Workspace folders or the chat scratch area. Asks before running unless you approve a longer scope.",
        worktree_effect='read',
    ),
    GateableTool(
        "list_directory_enabled",
        "file_operation_tools",
        "ListDirectoryTool",
        "list_directory",
        "List directory",
        "List a folder in your local Workspace folders or the chat scratch area. Asks before running unless you approve a longer scope.",
        worktree_effect='read',
    ),
    GateableTool(
        "write_file_enabled",
        "file_operation_tools",
        "WriteFileTool",
        "write_file",
        "Write file",
        "⚠ Creates or overwrites files in your read-write local Workspace folders or the chat scratch area. Asks before running unless you approve a longer scope.",
        worktree_effect='write',
    ),
    GateableTool(
        "create_note_enabled",
        "note_management_tools",
        "CreateNoteTool",
        "create_note",
        "Create note",
        "⚠ Adds new notes to your notebook. Asks before running unless you approve a longer scope.",
        worktree_effect='none',
    ),
    GateableTool(
        "update_note_enabled",
        "note_management_tools",
        "UpdateNoteTool",
        "update_note",
        "Update note",
        "⚠ Edits your existing notes. Asks before running unless you approve a longer scope.",
        worktree_effect='none',
    ),
    GateableTool(
        "glob_files_enabled",
        "file_operation_tools",
        "GlobFiles",
        "glob_files",
        "Find files",
        "Match file names (like *.md) in your local Workspace folders or the chat scratch area. Asks before running unless you approve a longer scope.",
        worktree_effect='read',
    ),
    GateableTool(
        "grep_files_enabled",
        "file_operation_tools",
        "GrepFiles",
        "grep_files",
        "Search in files",
        "Search inside files in your local Workspace folders or the chat scratch area. Asks before running unless you approve a longer scope.",
        worktree_effect='read',
    ),
    GateableTool(
        "expand_document_enabled",
        "document_expansion_tool",
        "ExpandDocumentTool",
        "expand_document",
        "Expand document",
        "Read the whole document behind a search result. Asks before running unless you approve a longer scope.",
        worktree_effect='none',
    ),
)


def gateable_builtin_tools() -> tuple[GateableTool, ...]:
    """Every config-gateable built-in, whether or not its gate is on.

    Returns:
        The full table, in registration order.
    """
    return _GATEABLE_BUILTINS


def build_gateable_tool(
    entry: GateableTool, storage_provider: Callable[[], Any] | None = None
) -> Any:
    """Instantiate ``entry``'s tool class.

    Raises rather than returning ``None`` so callers can report *why* a tool
    is unavailable -- the registration loop logs the exception, and the
    Settings UI degrades the row.

    Args:
        entry: The table entry to construct.
        storage_provider: Zero-argument callable returning the host's
            ``ProfileStorage`` (ADR-250 section 6). Tool classes that declare
            ``accepts_storage_provider`` get it; those that declare
            ``accepts_notes_db_provider`` get its ChaChaNotes DB; others
            ignore it. ``None`` leaves each tool without a database.

    Returns:
        The instantiated ``Tool``.

    Raises:
        Exception: Whatever import or construction raised.
    """
    import importlib

    module = importlib.import_module(
        f"..Tools.{entry.module_name}", package=__package__
    )
    factory = getattr(module, entry.factory_name)
    if storage_provider is not None:
        if getattr(factory, "accepts_storage_provider", False):
            return factory(storage_provider=storage_provider)
        if getattr(factory, "accepts_notes_db_provider", False):
            return factory(
                db_provider=lambda: getattr(storage_provider(), "chachanotes", None)
            )
    return factory()


_FILE_AUTHORITY_BUILTIN_NAMES = frozenset(
    {
        "read_file",
        "write_file",
        "list_directory",
        "glob_files",
        "grep_files",
        "expand_document",
    }
)


def redact_root_locator(value: Any, root: "Path | RemoteRoot | None") -> Any:
    """Replace an opaque private-root locator with model-safe relative text.

    Tool-provider results are copied into both model history and run logs.
    Console scratch roots are process-local capabilities, so their absolute
    locator must be removed at that shared boundary. Containers are rebuilt
    recursively because built-in tools return nested JSON-shaped values.

    Task 17 (Phase 3c): ``root`` may be a :class:`RemoteRoot` — redaction
    is then pure LEXICAL replacement of the descriptor's locator
    spellings (canonical locator, remote root path, display URI), never
    laptop-disk work (a RemoteRoot has no local presence to resolve
    against; the macOS ``/var`` -> ``/private/var`` resolve-drop hazard
    is void by construction).

    Args:
        value: Tool result value or error text to sanitize.
        root: Opaque root whose locator must not leave the provider.

    Returns:
        A value of the same JSON-compatible shape with root-owned paths made
        relative and exact root occurrences replaced by ``.``. Non-Console
        callers pass ``None`` and retain their existing output byte-for-byte.
    """
    if root is None:
        return value
    if isinstance(root, RemoteRoot):
        if isinstance(value, str):
            locators = {
                str(root.canonical_locator),
                str(root.root),
                display_uri(root),
            }
            for locator in sorted(locators, key=len, reverse=True):
                if locator:
                    value = value.replace(f"{locator}/", "")
                    value = value.replace(locator, ".")
            return value
        if isinstance(value, dict):
            return {key: redact_root_locator(item, root) for key, item in value.items()}
        if isinstance(value, list):
            return [redact_root_locator(item, root) for item in value]
        if isinstance(value, tuple):
            return tuple(redact_root_locator(item, root) for item in value)
        return value
    if isinstance(value, str):
        locators = {str(root), root.as_posix()}
        for locator in sorted(locators, key=len, reverse=True):
            if locator:
                value = value.replace(f"{locator}/", "")
                value = value.replace(f"{locator}\\", "")
                value = value.replace(locator, ".")
        return value
    if isinstance(value, dict):
        return {key: redact_root_locator(item, root) for key, item in value.items()}
    if isinstance(value, list):
        return [redact_root_locator(item, root) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_root_locator(item, root) for item in value)
    return value


class BuiltinToolProvider:
    """Wraps tool_executor's built-in tools behind the provider interface."""

    SOURCE = "builtin"

    def hook_operation(self, tool_id: str) -> str | None:
        name = tool_id.removeprefix("builtin:")
        if name not in self._tools:
            return None
        return {
            "read_file": "file.read",
            "write_file": "file.write",
            "list_directory": "directory.list",
            "glob_files": "file.search",
            "grep_files": "file.search",
        }.get(name)

    def __init__(
        self,
        gate: Any | None = None,
        workspace_id: str | None = None,
        workspace_read_binding_ids: tuple[str, ...] | None = None,
        workspace_write_binding_ids: tuple[str, ...] | None = None,
        workspace_binding_authority: tuple[Any, ...] | None = None,
        ephemeral: bool = False,
        diff_sink: Callable[[tuple[str, str, str, str]], None] | None = None,
        instruction_root: Path | None = None,
        sandbox_root: Path | None = None,
        sandbox_lease: Callable[[], ContextManager[Path]] | None = None,
        storage_provider: Callable[[], Any] | None = None,
    ) -> None:
        # The note tools and expand_document get their databases from the
        # host's ProfileStorage (ADR-250 section 6): the TUI's services bundle,
        # or a root's own factory-opened storage. None leaves them unavailable.
        self._storage_provider = storage_provider
        # settings-workspaces-folder-roots spec §3: the run's workspace,
        # bound around every tool execution (see `invoke`) so file tools
        # resolve THIS run's folder roots -- never whatever workspace the
        # user happens to be looking at when the tool actually fires.
        # `None` (the default -- every construction site that never cares
        # about workspace-scoped file roots, e.g. Settings-time enumeration
        # in `builtin_tool_gate.builtin_permission_rows`) leaves
        # `allowed_file_roots` to fall back to the active workspace.
        self._workspace_id = workspace_id
        self._workspace_read_binding_ids = workspace_read_binding_ids
        self._workspace_write_binding_ids = workspace_write_binding_ids
        self._workspace_binding_authority = workspace_binding_authority
        self._sandbox_root = (
            Path(sandbox_root).resolve() if sandbox_root is not None else None
        )
        self._sandbox_lease = sandbox_lease
        self._instruction_root = (
            Path(instruction_root).resolve() if instruction_root is not None else None
        )
        # final-review F4: whether THIS run's owning Console session is
        # temporary. Mirrors `_workspace_id` exactly -- `False` (the
        # default) preserves every pre-existing construction site's
        # behavior unchanged; `console_agent_bridge._compose_run_registry_
        # and_allowed` threads the real value through for an actual
        # Console run. `invoke()` uses it to refuse the write-shaped
        # built-ins (`create_note`/`update_note`/`write_file`) -- an
        # ordinary agent reply composes and dispatches these exactly like
        # any other built-in, independently of the Console UI action-id
        # registry in `Chat/console_ephemeral.py`.
        self._ephemeral = ephemeral
        self._tools = {t.name: t for t in (CalculatorTool(), DateTimeTool())}
        # task-584: surface the app's existing sandbox-rooted file tools to the
        # agent loop. They were registered on the global ToolExecutor but never
        # reachable from here, so retained script output -- deliberately written
        # under the file-tool sandbox root -- had no consumer. Behind the SAME
        # [tools] gates that already govern them, which default to DISABLED:
        # this changes reachability, not the default posture. TASK-545 P2 adds
        # the mutating tools on the same terms.
        from .run_context import current_planning_preparation

        for entry in (
            () if current_planning_preparation() is not None else _GATEABLE_BUILTINS
        ):
            try:
                from ..config import coerce_bool_setting, get_cli_setting

                # task-3240 Critical prerequisite: get_cli_setting returns the
                # RAW TOML value, and a mis-typed quoted "false" is truthy --
                # raw truthiness would have REGISTERED the tool while a
                # coerced UI (the MCP-hub gate affordance) showed it OFF.
                # coerce_bool_setting applies load_settings' own bool rules
                # ("false"/unrecognized -> False), matching every other
                # reader of a [tools]/[console] gate (see
                # Agents/local_tool_provider.py's web_deep_search gate and
                # Agents/builtin_tool_gate.py's all_tool_gates()).
                if not coerce_bool_setting(
                    get_cli_setting("tools", entry.gate_key, False), False
                ):
                    continue
                tool = build_gateable_tool(entry, self._storage_provider)
            except Exception as exc:  # noqa: BLE001 — an unavailable tool is just absent
                # Log rather than vanish silently. The gate-off path `continue`s
                # ABOVE this handler, so reaching here means the user asked for
                # the tool and it could not be built -- indistinguishable from
                # "gate is off" without this line. That is not hypothetical:
                # note_management_tools was unimportable on dev for an unknown
                # period (it imported a name that exists only inside a string
                # literal in config.py) and nothing surfaced it. The legacy
                # path logged the same failure before it was retired (P3).
                # opt(exception=True), not exc_info=True: loguru ignores the
                # latter, and an import-time failure is undiagnosable without
                # the traceback naming the module and line.
                logger.opt(exception=True).warning(
                    f"Could not register builtin tool {entry.factory_name} "
                    f"(gate {entry.gate_key} is enabled): {exc}"
                )
                continue
            self._tools[tool.name] = tool
        # `None` means "build the real gate on first use" -- NOT "ungated".
        # Every construction site (console_agent_bridge's default registry
        # and its per-run registry) passes nothing today, so an ungated
        # default would silently leave the shipping path unprotected.
        self._gate = gate
        # TASK-1366: optional UI-side channel for raw before/after file
        # contents, invoked at the strip seam in `invoke()` with a single
        # ``(tool_name, file_path, old_content, new_content)`` tuple just
        # BEFORE the raw keys are removed from the LLM/run-log-bound dict.
        # This is the ONLY way the live Console can render a diff: the
        # stripped JSON text is all that leaves this method. `None` (the
        # default) means no UI is listening -- behavior is byte-identical
        # to pre-diff-channel runs. The sink runs on the tool call's
        # PER-CALL DAEMON THREAD (AgentService._call_with_timeout) -- on
        # timeout/cancel that thread is abandoned unjoined and the sink
        # can fire LATE, after the call's result step already passed (the
        # bridge's pairing tolerates this; see console_agent_bridge.
        # _pair_step_diff). Its exceptions are swallowed (a UI failure
        # must never break a tool call), so it must be cheap, non-
        # blocking, and safe to call cross-thread -- the bridge hands in
        # a `deque.append` (single-argument contract, atomic in CPython).
        self._diff_sink = diff_sink

    @property
    def sandbox_root(self) -> Path | None:
        """Return this provider's explicit run sandbox, when one was bound.

        Returns:
            The resolved per-run sandbox root, or ``None`` when absent.
        """
        return self._sandbox_root

    @property
    def sandbox_lease(self) -> Callable[[], ContextManager[Path]] | None:
        """Return the lease factory paired with the explicit run sandbox.

        Returns:
            A context-manager factory that leases the sandbox generation, or
            ``None`` when the provider has no explicit sandbox authority.
        """
        return self._sandbox_lease

    @contextmanager
    def _file_authority(self) -> Iterator[None]:
        """Keep the explicit scratch generation alive for one file access."""
        from tldw_chatbook.Tools.workspace_file_roots import run_file_sandbox

        lease = (
            self._sandbox_lease() if self._sandbox_lease is not None else nullcontext()
        )
        sandbox = (
            run_file_sandbox(self._sandbox_root)
            if self._sandbox_root is not None
            else nullcontext()
        )
        with lease, sandbox:
            yield

    def _tool_id(self, name: str) -> str:
        return f"{self.SOURCE}:{name}"

    def tool_for(self, name: str) -> Any | None:
        """Return the built-in ``Tool`` registered under ``name``, if any."""
        return self._tools.get(name)

    def timeout_for(self, tool_id: str) -> float | None:
        """Return this tool's own timeout ceiling, if it declares one."""
        tool = self._tools.get(tool_id.split(":", 1)[-1])
        seconds = float(getattr(tool, "timeout_seconds", 0.0) or 0.0)
        return seconds if seconds > 0 else None

    def path_targets(
        self, tool_id: str, args: Mapping[str, Any]
    ) -> tuple[ToolPathTarget, ...]:
        """Map enabled built-in file tools to their validated target path."""
        name = tool_id.split(":", 1)[-1]
        root = self._instruction_root
        arguments = {
            "read_file": ("file_path", "exact", False),
            "write_file": ("file_path", "exact", True),
            "list_directory": ("directory_path", "directory", False),
        }
        mapping = arguments.get(name)
        if root is None or mapping is None or name not in self._tools:
            return ()
        argument, kind, write = mapping
        value = args.get(argument)
        if not isinstance(value, (str, Path)):
            return ()

        from tldw_chatbook.Tools.file_operation_tools import (
            _tool_sandbox_root,
            allowed_file_roots,
        )
        from tldw_chatbook.Tools.workspace_file_roots import run_workspace
        from tldw_chatbook.Utils.path_validation import validate_path_multi

        with (
            self._file_authority(),
            run_workspace(
                self._workspace_id,
                read_binding_ids=self._workspace_read_binding_ids,
                write_binding_ids=self._workspace_write_binding_ids,
                binding_authority=self._workspace_binding_authority,
            ),
        ):
            roots = allowed_file_roots(write=write, sandbox_root=_tool_sandbox_root())
            path = validate_path_multi(value, roots)
            try:
                path.relative_to(root)
            except ValueError:
                return (ToolPathTarget(path=path, kind="outside"),)
            return (ToolPathTarget(path=path, kind=kind),)

    def _resolve_gate(self) -> Any:
        """Return the provider's gate, building one lazily on first use.

        Note: nothing here calls `begin_turn()` on a lazily-built gate,
        so its permission-store payload is loaded once and never
        invalidated for the life of this provider. Harmless today --
        `build_builtin_gate()`'s default, service-less gate always has
        an empty `{}` payload -- but any gate handed to (or built by)
        this provider must be driven by a caller that calls
        `begin_turn()` once per turn, as `console_chat_controller`'s
        review-hook path already does, or its permission state will
        freeze at first use.
        """
        if self._gate is None:
            # Module-global lookup (not a local import) so a test's
            # monkeypatch of `tool_catalog.build_builtin_gate` is honored.
            self._gate = build_builtin_gate()
        return self._gate

    def list_catalog(self) -> list[ToolCatalogEntry]:
        return [
            ToolCatalogEntry(
                id=self._tool_id(t.name),
                name=t.name,
                one_line_description=t.description,
                source=self.SOURCE,
            )
            for t in self._tools.values()
        ]

    def load_schema(self, tool_id: str) -> ToolSchema:
        name = tool_id.split(":", 1)[1]
        tool = self._tools[name]
        return ToolSchema(
            id=tool_id,
            name=tool.name,
            description=tool.description,
            parameters=tool.parameters,
        )

    def invoke(self, tool_id: str, args: dict) -> ToolResult:
        name = tool_id.split(":", 1)[1]
        from .workflow_task_scope import check_task_provider

        try:
            check_task_provider(self, tool_id, args)
        except Exception:  # noqa: BLE001 - authority failures must refuse
            return ToolResult.blocked("workflow task scope refused")
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(ok=False, error=f"Unknown builtin tool: {name}")
        # final-review F4: a temporary Console session must refuse the
        # write-shaped built-ins outright, BEFORE the approval gate below
        # -- this is an absolute local-durability boundary, not a
        # permission decision, so it must win even for a tool the user has
        # already approved (session or always-allow). Checked first, same
        # reasoning `_console_save_as_destinations` already uses for the
        # per-message Save-as row: "the write itself is the problem,
        # service/approval readiness is moot."
        if self._ephemeral:
            from tldw_chatbook.Chat.console_ephemeral import blocked_reason

            reason = blocked_reason(name, ephemeral=True)
            if reason is not None:
                return ToolResult.blocked(reason)
        # Defense in depth: the run-level review hook is the primary gate
        # (it batches approvals into one card per turn), but a caller that
        # reaches invoke() without going through it must still not execute
        # ungated. A gate that raises fails CLOSED -- never into the pure
        # loop, which must not see exceptions from tool invocation.
        # PR2a Task 5: the gate keys this turn's stamps by run, and only
        # the DISPATCHING run's own stamp may permit this call. The
        # `ToolProvider.invoke` Protocol has no run parameter, so the run
        # id rides `run_context` (bound by `AgentService` around each
        # invocation -- see that module's docstring for why). Outside any
        # run this resolves to `""`, which matches no stamp a review hook
        # ever writes, so such a call falls through to the resolved
        # permission state exactly as it did before per-run keying.
        try:
            gate = self._resolve_gate()
            detailed_check = getattr(gate, "check_detailed", None)
            if callable(detailed_check):
                decision = detailed_check(tool, current_run_id())
                refusal = decision.refusal
                approval_decision = decision.approval_decision
            else:
                # Legacy injected gates retain their string-only contract.
                refusal = gate.check(tool, current_run_id())
                approval_decision = None
        except Exception as exc:  # noqa: BLE001 — fail closed
            return ToolResult(ok=False, error=f"permission check failed: {exc}")
        if refusal is not None:
            return ToolResult.blocked(refusal, approval_decision=approval_decision)
        from tldw_chatbook.Tools.workspace_file_roots import run_workspace

        authority = (
            self._file_authority()
            if name in _FILE_AUTHORITY_BUILTIN_NAMES
            else nullcontext()
        )
        execution_started = False
        try:
            # Providers bridge async tools; the loop's interface is sync.
            # Safe here: the service runs in a worker thread with no
            # running event loop. `run_workspace` binds this run's
            # workspace for the DURATION of the call only (context-managed,
            # reset in its own `finally`) so file tools (`allowed_file_
            # roots`) resolve THIS run's folder bindings, never a stale or
            # concurrent run's. `self._workspace_id=None` keeps the
            # ContextVar at `None`, which is `allowed_file_roots`' own
            # documented fallback to the active workspace.
            with (
                authority,
                run_workspace(
                    self._workspace_id,
                    read_binding_ids=self._workspace_read_binding_ids,
                    write_binding_ids=self._workspace_write_binding_ids,
                    binding_authority=self._workspace_binding_authority,
                ),
            ):
                try:
                    check_task_provider(self, tool_id, args)
                except Exception:  # noqa: BLE001 - authority failures must refuse
                    return ToolResult.blocked("workflow task scope refused")
                execution_started = True
                raw = asyncio.run(tool.execute(**args))
        except Exception as exc:  # noqa: BLE001 — captured, never escapes
            return ToolResult(
                ok=False,
                error=redact_root_locator(str(exc), self._sandbox_root),
                approval_decision=approval_decision if execution_started else None,
            )
        if isinstance(raw, dict) and raw.get("error"):
            return ToolResult(
                ok=False,
                error=redact_root_locator(str(raw["error"]), self._sandbox_root),
                approval_decision=approval_decision,
            )
        if isinstance(raw, dict):
            # Raw before/after contents captured for UI diff rendering
            # (TASK-1351) are live-session display state only. This is the
            # seam where a builtin tool's result dict becomes the JSON text
            # that feeds BOTH the model history (_append_tool_result) and
            # the on-disk run log (_emit_record) -- strip here so the raw
            # contents are never replayed to a provider or persisted.
            from tldw_chatbook.Tools.file_operation_tools import DIFF_CONTENT_KEYS

            # TASK-1366: hand the raw contents to the UI diff channel
            # FIRST, while they still exist -- after the strip below they
            # are gone from everything this method returns. Only the sink
            # (an in-memory, live-session channel) ever sees them.
            if self._diff_sink is not None:
                old_content = raw.get("old_content")
                new_content = raw.get("new_content")
                if isinstance(old_content, str) and isinstance(new_content, str):
                    try:
                        self._diff_sink(
                            (
                                name,
                                redact_root_locator(
                                    str(raw.get("file_path") or "file"),
                                    self._sandbox_root,
                                ),
                                old_content,
                                new_content,
                            )
                        )
                    except Exception:  # noqa: BLE001 — UI failure never breaks a tool call
                        logger.opt(exception=True).warning(
                            "diff_sink raised during tool result capture; "
                            "console diff rows will be missing for this write"
                        )
            raw = {
                key: value for key, value in raw.items() if key not in DIFF_CONTENT_KEYS
            }
        raw = redact_root_locator(raw, self._sandbox_root)
        content = json.dumps(raw) if isinstance(raw, (dict, list)) else str(raw)
        return ToolResult(ok=True, content=content, approval_decision=approval_decision)


def intersect_skill_tools(
    skill_allowed_tools: list[str] | None,
    builtin_names: Iterable[str],
) -> tuple[str, ...]:
    """A skill's `allowed_tools` narrows the given tool set; never grants.

    ``None`` means the skill did not narrow — the whole set passes through.
    Otherwise only names present in both survive, ordered by
    ``builtin_names`` (not the skill's own order) so callers get a stable,
    registry-consistent ordering regardless of how the skill listed them.

    Despite the parameter name (kept for call-site compatibility), the second
    argument is the full narrowing set: since phase 3c the bridge passes
    builtins + local tool names, so a skill may narrow against both — never
    against skill, runtime, or MCP names.

    Args:
        skill_allowed_tools: The skill's own declared ``allowed_tools``
            list (front-matter), or ``None`` when the skill did not narrow
            its child's tool set at all.
        builtin_names: The narrowing set, in registry order — the widest
            set a narrowed list can ever be intersected down to; a name
            absent here can never be granted regardless of what the skill
            declares.

    Returns:
        ``tuple(builtin_names)`` unchanged when ``skill_allowed_tools`` is
        ``None``; otherwise the subset of ``builtin_names`` also present in
        ``skill_allowed_tools``, preserving ``builtin_names``' order.
    """
    if skill_allowed_tools is None:
        return tuple(builtin_names)
    allowed = set(skill_allowed_tools)
    return tuple(name for name in builtin_names if name in allowed)


class SkillToolProvider:
    """Exposes trusted, model-invocable skills as catalog tools.

    Built from a per-run snapshot of skill summaries (plain mappings with
    "name", "description", "argument_hint") — never imports Skills_Interop
    itself, so this module stays importable without that subsystem and the
    catalog is always as fresh as the snapshot the caller passed in (the
    per-run freshness doctrine: callers re-read skills at run start, not
    once at import time).

    ``invoke()`` deliberately raises: skill tools never execute via plain
    provider.invoke(). They route through the run-scoped spawn executor
    (budget-counted, cancellable, DB-lineage-tracked sub-agent runs — see
    the skills design doc's Architecture section). This method exists only
    to satisfy the ToolProvider protocol; calling it directly is a bug.
    """

    SOURCE = "skill"

    def __init__(self, entries: list[Mapping]) -> None:
        self._entries = list(entries)

    def _tool_id(self, name: str) -> str:
        return f"{self.SOURCE}:{name}"

    def list_catalog(self) -> list[ToolCatalogEntry]:
        """Return one cheap-to-list catalog row per skill entry.

        Returns:
            A `ToolCatalogEntry` for each skill this provider was built
            with, in the order the entries were passed to `__init__`; each
            entry's `id` is `"skill:<name>"` and its `source` is
            `SOURCE` (`"skill"`).
        """
        return [
            ToolCatalogEntry(
                id=self._tool_id(e["name"]),
                name=e["name"],
                one_line_description=e["description"],
                source=self.SOURCE,
            )
            for e in self._entries
        ]

    def load_schema(self, tool_id: str) -> ToolSchema:
        """Return the full tool schema for one previously-listed skill entry.

        Args:
            tool_id: A catalog id previously returned by `list_catalog`
                (``"skill:<name>"``).

        Returns:
            A `ToolSchema` whose single parameter is a free-form ``args``
            string (described by the skill's own ``argument_hint``, or its
            ``description`` when no hint was given) — skills never expose a
            structured parameter schema the way builtin tools do.

        Raises:
            StopIteration: ``tool_id``'s name does not match any entry this
                provider was built with (mirrors `next()`'s own behavior
                with no default; never expected in practice since
                `tool_id` always comes from this provider's own
                `list_catalog`).
        """
        name = tool_id.split(":", 1)[1]
        entry = next(e for e in self._entries if e["name"] == name)
        hint = entry.get("argument_hint") or entry["description"]
        return ToolSchema(
            id=tool_id,
            name=name,
            description=entry["description"],
            parameters={
                "type": "object",
                "properties": {"args": {"type": "string", "description": hint}},
                "required": [],
            },
        )

    def invoke(self, tool_id: str, args: dict) -> ToolResult:
        """Never called: satisfies the `ToolProvider` protocol only.

        Args:
            tool_id: Unused — present only to match the protocol shape.
            args: Unused — present only to match the protocol shape.

        Raises:
            RuntimeError: Always. A skill-tool call must route through the
                run-scoped spawn executor (see this class's own docstring
                and `console_agent_bridge._BridgeSkillRunner`), never
                through a plain `ToolProvider.invoke`. Reaching this method
                at all is a caller bug.
        """
        raise RuntimeError(
            "SkillToolProvider.invoke must not be called; skills route "
            "through the run-scoped spawn executor"
        )


@dataclass(frozen=True)
class ToolDefinitionSnapshot:
    """Detached exact schema and host owner generation for hook preparation."""

    tool_id: str
    name: str
    provider: str
    parameters_json: str
    generation: int
    owner_generation: int
    operation: str | None = None

    @classmethod
    def from_schema(
        cls, schema, provider, generation, owner_generation, *, operation=None
    ):
        return cls(
            schema.id,
            schema.name,
            provider,
            json.dumps(
                schema.parameters,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ),
            generation,
            owner_generation,
            operation,
        )


def _canonical_tool_args(args: dict) -> str | None:
    """Canonical reviewed-argument JSON, or ``None`` when unserializable.

    Non-finite floats are the motivating case (TASK-38610): Python's
    ``json.loads`` accepts ``NaN``/``Infinity`` literals, so such values
    survive provider parsing, while ``json.dumps(..., allow_nan=False)``
    refuses them. Returning ``None`` instead of raising lets
    ``invoke_by_name`` keep its never-raise dispatch contract and fail the
    unverifiable reviewed call closed via ``ToolResult.blocked``.
    """
    try:
        return json.dumps(args, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return None


class ToolCatalogRegistry:
    """Ordered provider registry: catalog, search, schema, invocation."""

    def __init__(self, *, ephemeral: bool = False) -> None:
        self._providers: list[ToolProvider] = []
        self._builtin_library_provider: ToolProvider | None = None
        self._builtin_library_authority: BuiltinLibraryAuthority | None = None
        self._archive_recovery_provider = None
        self._archive_recovery_authority = None
        self._canvas_provider: ToolProvider | None = None
        self._canvas_authority: object | None = None
        # Whether the Console session owning THIS run is temporary ("not
        # saved locally"). Enforced in `invoke_by_name` -- the one choke
        # point every provider's `invoke()` is reached through -- rather
        # than inside any individual provider, so the guarantee does not
        # depend on each provider (including ones added later) remembering
        # to implement it. `BuiltinToolProvider` keeps its own equivalent
        # check as defense in depth; this one is the load-bearing gate.
        # `False` (the default) preserves every pre-existing construction
        # site's behavior exactly.
        self._ephemeral = ephemeral
        # One immutable owner snapshot is built lazily per run. Public
        # lookups retain the returned object, so a concurrent reset or
        # registration cannot make one lookup reread a different generation.
        self._catalog_snapshot: _CatalogSnapshot | None = None
        self._catalog_lock = threading.RLock()
        self._catalog_generation = 0
        # Workspace assistant defaults (Task 7): THIS run's persona-policy
        # call caps, enforced in `invoke_by_name` below. Set only by the
        # per-run composition (`console_agent_bridge.
        # _compose_run_registry_and_allowed`) on a FRESHLY built registry;
        # deliberately NOT cleared by `reset_catalog_cache`, which
        # `AgentService` calls at the top of the run tree -- AFTER this
        # registry was composed and its policy armed, and BEFORE dispatch.
        # Clearing there would disarm every run's caps.
        self._run_tool_policy: RunToolPolicy | None = None
        self._review_service = None

    def for_review_child(self, service) -> ToolCatalogRegistry:
        """Give one authenticated child a private, closed review catalog."""
        from .code_review_tool_provider import CodeReviewToolProvider

        registry = ToolCatalogRegistry(ephemeral=self._ephemeral)
        registry.set_run_tool_policy(self._run_tool_policy)
        registry.register_provider(CodeReviewToolProvider(service))
        registry._review_service = service
        return registry

    def set_run_tool_policy(self, policy: RunToolPolicy | None) -> None:
        """Arm (or clear) this registry's per-run persona-policy call caps.

        Workspace assistant defaults (Task 7): the per-run composition
        builds a fresh ``RunToolPolicy`` from the workspace persona's
        ``max_calls_per_turn`` rule verdicts and arms it here, so the cap
        binds at ``invoke_by_name`` -- the one choke point every provider's
        ``invoke()`` is reached through. ``None`` (the default, and the
        no-rules posture) leaves invocation behavior unchanged.

        Args:
            policy: The policy to consult before every dispatch, or ``None``
                to disable cap enforcement on this registry.
        """
        self._run_tool_policy = policy

    def allows_runtime_tool_disclosure(self, name: str) -> bool:
        """Return False when ephemeral mode or a zero RunToolPolicy cap blocks disclosure."""
        if self._ephemeral:
            return False
        policy = self._run_tool_policy
        if policy is not None:
            cap = policy._caps.get(name)
            if cap is not None and cap <= 0:
                return False
        return True

    def check_runtime_tool_policy(
        self, name: str, *, run_id: str | None = None
    ) -> ToolResult | None:
        """Apply RunToolPolicy call cap to a native in-loop runtime tool."""
        if self._run_tool_policy is None:
            return None
        effective_run_id = current_run_id() if run_id is None else run_id
        allowed, refusal = self._run_tool_policy.check(effective_run_id, name)
        if not allowed:
            return ToolResult.blocked(
                refusal or f"persona_policy_call_cap_reached: {name}"
            )
        return None

    def register_provider(self, provider: ToolProvider) -> None:
        # The append lives inside the lock too, alongside the three
        # invalidations: a concurrent reader must never be able to observe
        # the new provider in `self._providers` while still holding a
        # cache built before it was appended (or vice versa).
        with self._catalog_lock:
            self._providers.append(provider)
            # A newly registered provider's tools aren't reflected in any
            # cache already built — invalidate so the next lookup rebuilds it.
            self._catalog_snapshot = None
            self._catalog_generation += 1

    def register_builtin_library_provider(
        self,
        provider: ToolProvider,
        authority: BuiltinLibraryAuthority | None,
    ) -> bool:
        """Register one exact in-tree Library provider with its live capability.

        Source strings and structural lookalikes are deliberately irrelevant:
        only the concrete built-in provider classes and the exact authority
        object currently issued by that same instance cross this boundary.
        """
        provider_type = type(provider)
        if provider_type is LibraryToolProvider:
            expected_names = frozenset(LIBRARY_TOOL_DESCRIPTORS)
        elif provider_type is LibraryRagToolProvider:
            expected_names = frozenset({RAG_TOOL_NAME})
        else:
            return False
        if (
            not isinstance(authority, BuiltinLibraryAuthority)
            or authority.assistant_access is not ConsoleAssistantLibraryAccess.ALLOWED
            or authority.reserved_names is not LIBRARY_RESERVED_TOOL_NAMES
            or not provider.authenticates_builtin_authority(authority)
        ):
            return False
        try:
            entries = provider.list_catalog()
        except Exception:  # noqa: BLE001 - malformed provider fails closed
            return False
        if frozenset(entry.name for entry in entries) != expected_names or any(
            entry.source != "library" for entry in entries
        ):
            return False
        with self._catalog_lock:
            if self._builtin_library_provider is not None:
                return False
            self._builtin_library_provider = provider
            self._builtin_library_authority = authority
            self._providers.append(provider)
            self._catalog_snapshot = None
            self._catalog_generation += 1
        return True

    def register_archive_recovery_provider(
        self, provider: ArchiveRecoveryToolProvider, authority: object
    ) -> bool:
        """Register exact app-issued turn authority; pending cannot execute."""
        from .archive_recovery_tool_provider import ArchiveRecoveryToolProvider

        if (
            type(provider) is not ArchiveRecoveryToolProvider
            or self._ephemeral
            or not provider.authenticates_authority(authority)
        ):
            return False
        entries = provider.list_catalog()
        if frozenset(e.name for e in entries) != RECOVERY_RESERVED_TOOL_NAMES or any(
            e.source != "archive_recovery" for e in entries
        ):
            return False
        with self._catalog_lock:
            if self._archive_recovery_provider is not None:
                return False
            self._archive_recovery_provider = provider
            self._archive_recovery_authority = authority
            self._providers.append(provider)
            self._catalog_snapshot = None
            self._catalog_generation += 1
        return True

    def _authenticated_recovery_name(self, provider: object, name: str) -> bool:
        if (
            name not in RECOVERY_RESERVED_TOOL_NAMES
            or provider is None
            or provider is not self._archive_recovery_provider
        ):
            return False
        from .archive_recovery_tool_provider import ArchiveRecoveryToolProvider

        return bool(
            type(provider) is ArchiveRecoveryToolProvider
            and provider.authenticates_authority(self._archive_recovery_authority)
        )

    def check_archive_recovery_call(self, name: str) -> ToolResult | None:
        """Apply exact owner and persona caps to native in-loop dispatch."""
        provider = self._archive_recovery_provider
        if self._ephemeral or not self._authenticated_recovery_name(provider, name):
            return ToolResult.blocked("Recovery authority is unavailable.")
        if self._run_tool_policy is not None:
            allowed, refusal = self._run_tool_policy.check(current_run_id(), name)
            if not allowed:
                return ToolResult.blocked(refusal)
        return None

    def register_canvas_provider(self, provider: object, authority: object) -> bool:
        """Register only an exact live scoped Canvas provider and capability.

        Canvas names are reserved even while Canvas is unavailable.  Neither
        matching names/source strings nor a structural protocol lookalike can
        acquire the reversible-conversation-local approval classification.
        """

        from .canvas_tool_provider import (  # deferred off the default boot path
            CANVAS_MUTATION_APPROVAL_CLASSIFICATION,
            CanvasToolProvider,
            CanvasToolRegistrationAuthority,
        )

        if type(provider) is not CanvasToolProvider:
            return False
        assert isinstance(provider, CanvasToolProvider)
        if (
            type(authority) is not CanvasToolRegistrationAuthority
            or authority.classification is not CANVAS_MUTATION_APPROVAL_CLASSIFICATION
            or not provider.authenticates_registration_authority(authority)
            or not provider.scope_is_current()
        ):
            return False
        try:
            entries = provider.list_catalog()
        except Exception:  # noqa: BLE001 - malformed provider fails closed
            return False
        if frozenset(
            entry.name for entry in entries
        ) != CANVAS_RESERVED_TOOL_NAMES or any(
            entry.source != "canvas" for entry in entries
        ):
            return False
        with self._catalog_lock:
            if self._canvas_provider is not None:
                return False
            self._canvas_provider = provider
            self._canvas_authority = authority
            self._providers.append(provider)
            self._catalog_snapshot = None
            self._catalog_generation += 1
        return True

    def _authenticated_builtin_library_name(
        self, provider: ToolProvider, name: str
    ) -> bool:
        """Return whether ``name`` is live-authorized for this exact provider."""
        authority = self._builtin_library_authority
        return bool(
            provider is self._builtin_library_provider
            and isinstance(authority, BuiltinLibraryAuthority)
            and authority.assistant_access is ConsoleAssistantLibraryAccess.ALLOWED
            and authority.reserved_names is LIBRARY_RESERVED_TOOL_NAMES
            and name in LIBRARY_RESERVED_TOOL_NAMES
            and provider.authenticates_builtin_authority(authority)
        )

    def _authenticated_canvas_name(self, provider: ToolProvider, name: str) -> bool:
        """Return whether one reserved name has its exact live Canvas owner."""

        from .canvas_tool_provider import (  # deferred off the default boot path
            CanvasToolProvider,
            CanvasToolRegistrationAuthority,
        )

        authority = self._canvas_authority
        return bool(
            provider is self._canvas_provider
            and type(provider) is CanvasToolProvider
            and type(authority) is CanvasToolRegistrationAuthority
            and name in CANVAS_RESERVED_TOOL_NAMES
            and provider.authenticates_registration_authority(authority)
            and provider.scope_is_current()
        )

    def reset_catalog_cache(self) -> None:
        """Drop the owner-map/name-map cache; call once at the start of a run.

        Cache scope is PER RUN: the catalog is listed fresh at run start
        (``AgentService.run_turn`` calls this before dispatching), so any
        skill CRUD (or other provider mutation) between runs is always
        picked up. No cross-run invalidation signal is needed beyond this
        single reset — see the skills spec's Catalog scale section.
        """
        with self._catalog_lock:
            self._catalog_snapshot = None
            self._catalog_generation += 1

    def list_catalog(self) -> list[ToolCatalogEntry]:
        entries = self._ensure_catalog_cache().entries
        from .workflow_task_scope import (
            current_planning_authorization,
            current_task_authorization,
        )

        planning = current_planning_authorization()
        if planning is not None:
            planning.check_preparation()
            entries = tuple(
                e
                for e in entries
                if planning.registry is self and planning.permits_name(e.name)
            )
        task = current_task_authorization()
        if task is not None:
            if task._binding_state:
                task._check_continuation()
            else:
                task.check_preparation()
            entries = tuple(
                e
                for e in entries
                if task.registry is self and task.permits_name(e.name)
            )
        provider = self._canvas_provider
        return [
            entry
            for entry in entries
            if (
                entry.name not in CANVAS_RESERVED_TOOL_NAMES
                or (
                    provider is not None
                    and self._authenticated_canvas_name(provider, entry.name)
                )
            )
            and (
                entry.name not in RECOVERY_RESERVED_TOOL_NAMES
                or self._authenticated_recovery_name(
                    self._archive_recovery_provider, entry.name
                )
            )
        ]

    def find(
        self,
        query: str,
        *,
        allowed_names: Iterable[str] | None = None,
        limit: int = FIND_TOOLS_RESULT_LIMIT,
    ) -> list[ToolCatalogEntry]:
        """Return deterministic, relevance-ranked catalog metadata.

        Args:
            query: Case-insensitive name or description substring to find.
            allowed_names: Optional name allow-list applied before ranking.
            limit: Maximum number of matching catalog rows to return.

        Returns:
            Matching entries ordered by exact, prefix, name-substring, then
            description-substring relevance with deterministic tie-breaking.
        """
        needle = query.strip().casefold()
        if not needle:
            return []
        allowed = None if allowed_names is None else frozenset(allowed_names)
        # TASK-26007: tier 4 -- stemmed-token overlap, so a paraphrase
        # ("find files by name") reaches a tool sharing no literal
        # substring. Deterministic: more matched tokens rank earlier, ties
        # break on (name, id) exactly like the substring tiers.
        query_tokens = _fuzzy_tokens(needle)
        ranked: list[tuple[int, int, str, str, ToolCatalogEntry]] = []
        for entry in self.list_catalog():
            if allowed is not None and entry.name not in allowed:
                continue
            name = entry.name.casefold()
            description = entry.one_line_description.casefold()
            bias = 0
            if name == needle:
                rank = 0
            elif name.startswith(needle):
                rank = 1
            elif needle in name:
                rank = 2
            elif needle in description:
                rank = 3
            else:
                matched = len(query_tokens & _fuzzy_tokens(f"{name} {description}"))
                if not matched or not query_tokens:
                    continue
                rank = 4
                bias = len(query_tokens) - matched
            ranked.append((rank, bias, name, entry.id, entry))
        ranked.sort(key=lambda item: item[:4])
        return [item[4] for item in ranked[: max(int(limit), 0)]]

    def _authenticated_review_provider(self, provider) -> bool:
        from .code_review_service import CodeReviewService, ReviewStageIssuer
        from .code_review_tool_provider import CodeReviewToolProvider

        if self._ephemeral or type(provider) is not CodeReviewToolProvider:
            return False
        service = provider.service
        if (
            type(service) is not CodeReviewService
            or type(service.issuer) is not ReviewStageIssuer
        ):
            return False
        try:
            service.validate_authority()
            return service.enabled
        except ValueError:
            return False

    def _build_owner_cache(
        self,
    ) -> _CatalogSnapshot:
        by_id: dict[str, _ToolOwnerRecord] = {}
        by_name: dict[str, _ToolOwnerRecord] = {}
        accepted_entries: list[ToolCatalogEntry] = []
        for provider in self._providers:
            for entry in provider.list_catalog():
                if (
                    (
                    entry.name in CODE_REVIEW_RESERVED_TOOL_NAMES
                    and not self._authenticated_review_provider(provider)
                    ) or (
                    entry.name in RECOVERY_RESERVED_TOOL_NAMES
                    and not self._authenticated_recovery_name(provider, entry.name)
                    )
                ):
                    continue
                if (
                    entry.name in CANVAS_RESERVED_TOOL_NAMES
                    and not self._authenticated_canvas_name(provider, entry.name)
                ):
                    continue
                if (
                    self._ephemeral
                    and entry.source == "library"
                    and not self._authenticated_builtin_library_name(
                        provider, entry.name
                    )
                ):
                    continue
                if entry.id in by_id or entry.name in by_name:
                    continue
                record = _ToolOwnerRecord(
                    tool_id=entry.id,
                    provider=provider,
                    source=entry.source,
                )
                by_id[entry.id] = record
                by_name[entry.name] = record
                accepted_entries.append(entry)
        return _CatalogSnapshot(
            by_id=MappingProxyType(by_id),
            by_name=MappingProxyType(by_name),
            entries=tuple(accepted_entries),
        )

    def _ensure_catalog_cache(self) -> _CatalogSnapshot:
        # This is the fix MCP (task-201) also needs: a network-backed
        # provider must not re-list_catalog() per lookup. The ID and name
        # indexes are built together from one provider sweep and published as
        # one snapshot. Task-327's per-call daemon threads can outlive a run;
        # the lock and generation check keep such a build from publishing
        # after reset_catalog_cache() has invalidated its generation.
        with self._catalog_lock:
            for _attempt in range(2):
                if self._catalog_snapshot is not None:
                    return self._catalog_snapshot
                generation = self._catalog_generation
                built = self._build_owner_cache()
                if generation != self._catalog_generation:
                    continue
                self._catalog_snapshot = built
                return built
            raise RuntimeError("tool catalog changed during cache build")

    def _owner_and_id(self, tool_id: str):
        record = self._ensure_catalog_cache().by_id.get(tool_id)
        return record.provider if record is not None else None

    def _source_for(self, tool_id: str) -> str | None:
        """Return the catalog ``source`` that owns ``tool_id``, if known.

        ``None`` when the id is absent from the cache — which the ephemeral
        gate treats as an unaudited source and refuses, never as "allow".
        """
        record = self._ensure_catalog_cache().by_id.get(tool_id)
        return record.source if record is not None else None

    def snapshot_for_hook(self, name: str) -> ToolDefinitionSnapshot:
        """Resolve current host identity and schema under the catalog lock."""
        from .workflow_task_scope import current_planning_authorization

        planning = current_planning_authorization()
        if planning is not None:
            if planning.registry is not self or not planning.permits_name(name):
                raise ValueError("Tool outside workflow planning scope")
            planning.check_preparation()
        with self._catalog_lock:
            record = self._owner_record_for_name(name)
            if record is None:
                raise ValueError("tool unavailable")
            if (
                name in CANVAS_RESERVED_TOOL_NAMES
                and not self._authenticated_canvas_name(record.provider, name)
            ):
                raise ValueError("Canvas authority unavailable")
            if self._ephemeral and not (
                self._authenticated_canvas_name(record.provider, name)
                or self._authenticated_builtin_library_name(record.provider, name)
            ):
                from tldw_chatbook.Chat.console_ephemeral import tool_blocked_reason

                if tool_blocked_reason(name, source=record.source, ephemeral=True):
                    raise ValueError("temporary session tool unavailable")
            schema = record.provider.load_schema(record.tool_id)
            if schema.id != record.tool_id or schema.name != name:
                raise ValueError("tool schema identity changed")
            classify = getattr(record.provider, "hook_operation", None)
            operation = classify(record.tool_id) if callable(classify) else None
            if operation not in {
                None,
                "file.read",
                "file.write",
                "file.edit",
                "directory.list",
                "file.search",
                "mcp.call",
            }:
                raise ValueError("tool operation unavailable")
            return ToolDefinitionSnapshot.from_schema(
                schema,
                record.source,
                self._catalog_generation,
                id(record.provider),
                operation=operation,
            )

    def load_schema(self, tool_id: str) -> ToolSchema:
        from .workflow_task_scope import current_planning_authorization

        planning = current_planning_authorization()
        if planning is not None:
            if planning.registry is not self or not any(
                owner[0] == tool_id for _name, owner in planning.owners
            ):
                raise KeyError("Tool outside workflow planning scope")
            planning.check_preparation()
        provider = self._owner_and_id(tool_id)
        if provider is None:
            raise KeyError(f"Unknown tool id: {tool_id}")
        schema = provider.load_schema(tool_id)
        from .workflow_task_scope import current_task_authorization

        task = current_task_authorization()
        if task is not None and (
            task.registry is not self or not task.permits_name(schema.name)
        ):
            raise KeyError("Tool outside workflow task scope")
        return schema

    def resolve_name(self, name: str) -> str | None:
        record = self._ensure_catalog_cache().by_name.get(name)
        return record.tool_id if record is not None else None

    def _owner_record_for_name(self, name: str) -> _ToolOwnerRecord | None:
        return self._ensure_catalog_cache().by_name.get(name)

    def resolve_owner_for_name(self, name: str) -> tuple[str, ToolProvider] | None:
        """Atomically resolve one LLM-facing name to its cached first owner."""
        record = self._owner_record_for_name(name)
        if record is None:
            return None
        return record.tool_id, record.provider

    def has_tool_record_projection(self, name: str) -> bool:
        """Return whether this tool's cached owner opted into projection.

        This registry-owned distinction controls compatibility behavior at
        runtime.  It is deliberately not a flag returned by an untrusted
        projector, which could otherwise request the permissive fallback.
        """
        record = self._owner_record_for_name(name)
        return record is not None and isinstance(
            record.provider, ToolRecordProjectionProvider
        )

    def is_canvas_reversible_conversation_local_mutation(self, name: str) -> bool:
        """Return the narrow nominal pre-authorization for Canvas mutations."""

        from .canvas_tool_provider import (  # deferred off the default boot path
            CANVAS_MUTATION_APPROVAL_CLASSIFICATION,
            CanvasToolProvider,
        )

        record = self._owner_record_for_name(name)
        if (
            record is None
            or type(record.provider) is not CanvasToolProvider
            or not self._authenticated_canvas_name(record.provider, name)
        ):
            return False
        try:
            return (
                record.provider.approval_classification_for(record.tool_id)
                is CANVAS_MUTATION_APPROVAL_CLASSIFICATION
            )
        except Exception:  # noqa: BLE001 - approval classification fails closed
            return False

    def project_tool_record(
        self,
        audience: ToolProjectionAudience,
        call: ToolCall,
        result: ToolResult | None,
    ) -> ToolRecordProjection:
        """Return the owning provider's safe record view for one audience.

        Existing providers intentionally do not need to implement the hook:
        their fallback is byte-compatible with the records the runtime wrote
        before projections existed.  A sensitive provider that cannot project
        is fail-closed; no exception text, raw arguments, or raw result is
        retained by the fallback.
        """
        record = self._owner_record_for_name(call.name)
        provider = record.provider if record is not None else None
        if not isinstance(provider, ToolRecordProjectionProvider):
            return default_tool_record_projection(call, result)
        try:
            projected = provider.project_tool_record(audience, call, result)
            if not isinstance(projected, ToolRecordProjection):
                raise TypeError("tool projection returned an invalid value")
            if (
                not isinstance(projected.content, str)
                or not isinstance(projected.error, str)
                or not isinstance(projected.error_category, str)
                or projected.ok not in {None, True, False}
            ):
                raise TypeError("tool projection contains invalid metadata")
            json.dumps(dict(projected.arguments), sort_keys=True, allow_nan=False)
            return projected
        except Exception as exc:  # noqa: BLE001 -- content boundary fails closed
            category = type(exc).__name__[:64] or "ProjectionError"
            return failed_tool_record_projection(call, result, category)

    def _coerce_arguments(self, name, tool_id, provider, args: dict) -> dict:
        """Repair JSON-string arguments against the tool's declared schema.

        Never raises and never blocks a call: a provider that cannot produce a
        schema simply gets the arguments unchanged, because failing to repair
        is strictly better than failing to dispatch.
        """
        try:
            schema = provider.load_schema(tool_id)
            from .tool_arg_coercion import (
                coerce_tool_args,
            )  # ADR-097 boot ratchet: deferred off the boot path (loads on first use).

            repaired, coerced = coerce_tool_args(
                args, getattr(schema, "parameters", None)
            )
        except Exception:  # noqa: BLE001 -- repair is best-effort by design
            return args
        if coerced:
            # Reported, not masked: a model that systematically mis-encodes
            # arguments is a prompt/model problem the operator should see.
            logger.warning(
                "Repaired JSON-string tool arguments for {} (fields: {}).",
                name,
                ", ".join(coerced),
            )
        return repaired

    def authorize_review_source(
        self, name, args, *, allowed_names, expected_binding_id
    ):
        """Use the composed local owner and the same per-run policy counters."""
        from .local_tool_provider import LocalToolProvider

        if name not in allowed_names:
            return "source_permission_denied"
        with self._catalog_lock:
            record = self._owner_record_for_name(name)
        if record is None or not isinstance(record.provider, LocalToolProvider):
            return "source_permission_unavailable"
        if self._run_tool_policy is not None:
            allowed, _ = self._run_tool_policy.check(current_run_id(), name)
            if not allowed:
                return "source_policy_call_cap_reached"
        return record.provider.authorize_review_source(
            name, args, expected_binding_id=expected_binding_id
        )

    def invoke_by_name(
        self,
        name: str,
        args: dict,
        *,
        expected_definition: ToolDefinitionSnapshot | None = None,
    ) -> ToolResult:
        if self._review_service is not None and name not in {
            "code_review_read",
            "code_review_submit",
        }:
            return ToolResult(ok=False, error="role_denied", dispatch_state="not_started")
        from .workflow_task_scope import current_planning_authorization

        planning = current_planning_authorization()
        if planning is not None and (
            planning.registry is not self or not planning.permits_name(name)
        ):
            return ToolResult.blocked("Tool outside workflow planning scope")
        with self._catalog_lock:
            if expected_definition is not None:
                try:
                    if self.snapshot_for_hook(name) != expected_definition:
                        return ToolResult.blocked("reviewed tool definition changed")
                except Exception:  # noqa: BLE001 -- fail closed
                    return ToolResult.blocked("reviewed tool definition unavailable")
            record = self._owner_record_for_name(name)
        if record is None:
            return ToolResult(
                ok=False, error=f"Unknown tool: {name}", dispatch_state="not_started"
            )
        tool_id, provider = record.tool_id, record.provider
        if (
            name in CODE_REVIEW_RESERVED_TOOL_NAMES
            and not self._authenticated_review_provider(provider)
        ):
            return ToolResult.blocked("Review authority is unavailable.")
        from .execution_capacity import current_ordinary_tree

        ordinary = current_ordinary_tree()
        if ordinary is not None and self in ordinary.catalogs:
            try:
                ordinary.check_catalog_call(self, name, provider)
            except RuntimeError as error:
                return ToolResult.blocked(str(error))
        if ordinary is not None and provider in ordinary.builtin_providers:
            try:
                ordinary.check_builtin_call(provider, name)
            except RuntimeError as exc:
                return ToolResult.blocked(str(exc))
        if ordinary is not None and provider in ordinary.library_providers:
            try:
                ordinary.check_library_call(provider, name)
            except RuntimeError as error:
                return ToolResult.blocked(str(error))
        if ordinary is not None and provider in ordinary.local_providers:
            try:
                ordinary.check_local_call(provider, name)
            except RuntimeError as exc:
                return ToolResult.blocked(str(exc))
        if name in CANVAS_RESERVED_TOOL_NAMES:
            if not self._authenticated_canvas_name(provider, name):
                from .canvas_tool_provider import CanvasToolProvider

                if (
                    isinstance(provider, CanvasToolProvider)
                    and not provider.canvas_enabled
                ):
                    return ToolResult.blocked(
                        "Canvas is disabled. Restart Chatbook after re-enabling it."
                    )
                return ToolResult.blocked("Canvas authority is unavailable.")
            if name in {"canvas_create", "canvas_update"} and not (
                self.is_canvas_reversible_conversation_local_mutation(name)
            ):
                return ToolResult.blocked(
                    "Canvas reversible conversation-local authority is unavailable."
                )
        # TASK-26005: repair arguments the model JSON-encoded as strings before
        # anything downstream sees them. Placed here rather than at either
        # `provider.invoke` below because this method has two dispatch sites and
        # is the one line every provider is reached through -- the same reason
        # the ephemeral gate and the call caps live here.
        #
        # TASK-38610: the canonical-args snapshot uses allow_nan=False, and
        # Python's json.loads ACCEPTS NaN/Infinity literals -- such values
        # survive provider parsing and would raise ValueError out of a method
        # whose contract is that the pure loop never sees an exception from
        # tool invocation. Canonicalization is therefore non-raising: an
        # uncanonicalizable reviewed call cannot be verified, so it fails
        # closed through the same ToolResult channel as every other review
        # mismatch below rather than silently skipping the comparison.
        original_args = (
            _canonical_tool_args(args) if expected_definition is not None else None
        )
        args = self._coerce_arguments(name, tool_id, provider, args)
        if expected_definition is not None:
            if original_args is None:
                return ToolResult.blocked(
                    "reviewed tool arguments are not canonicalizable"
                )
            if _canonical_tool_args(args) != original_args:
                return ToolResult.blocked(
                    "reviewed tool arguments changed during coercion"
                )
        # Workspace assistant defaults (Task 7): persona-policy call caps,
        # refused BEFORE dispatch in the exact error-`ToolResult` shape the
        # unknown-tool branch above uses. Narrowing-only -- a capped tool is
        # refused, never widened; the run id keys the counters so concurrent
        # sub-agent runs sharing this registry keep independent budgets.
        if self._run_tool_policy is not None:
            allowed, refusal = self._run_tool_policy.check(current_run_id(), name)
            if not allowed:
                return ToolResult(ok=False, error=refusal, dispatch_state="not_started")

        # THE choke point for the temporary-session ("not saved locally")
        # guarantee. Every provider's invoke() is reached through this one
        # line, so gating here -- rather than in each provider -- is what
        # makes the guarantee hold for MCP tools, skill tools, and any
        # provider added later, without each of them having to opt in.
        # `tool_blocked_reason` owns the policy (built-ins judged per name,
        # everything else refused); an unresolvable source refuses too.
        # Returns a ToolResult rather than raising: the pure loop must never
        # see an exception out of tool invocation.
        def invoke_current() -> ToolResult:
            from .automatic_work_runtime import current_automatic_work
            from .workflow_task_scope import check_current_task_call

            try:
                check_current_task_call(ToolCall(name, args), registry=self)
            except Exception:  # noqa: BLE001 - authority failures must refuse
                return ToolResult.blocked("workflow task scope refused")

            automatic = current_automatic_work()
            if automatic is not None and automatic.workflow is not None:
                automatic.check()
            if automatic is not None and automatic.goal is not None:
                automatic.check()
                if tool_id not in automatic.goal.goal.request.tool_scope.catalog_tools:
                    return ToolResult.blocked("Tool outside goal scope.")
            if expected_definition is not None:
                try:
                    if self.snapshot_for_hook(name) != expected_definition:
                        return ToolResult.blocked("reviewed tool definition changed")
                except Exception:  # noqa: BLE001 -- fail closed
                    return ToolResult.blocked("reviewed tool definition unavailable")
            if automatic is not None and automatic.workflow is not None:
                automatic.ledger.resume_workflow_phase(
                    automatic.attempt_id,
                    owner_id=automatic.owner_id,
                    _dispatch=automatic._workflow_dispatch(),
                )
            return provider.invoke(tool_id, args)

        if self._ephemeral:
            if self._authenticated_canvas_name(provider, name):
                return invoke_current()
            if self._authenticated_builtin_library_name(provider, name):
                return invoke_current()
            from tldw_chatbook.Chat.console_ephemeral import tool_blocked_reason

            reason = tool_blocked_reason(name, source=record.source, ephemeral=True)
            if reason is not None:
                return ToolResult.blocked(reason)
        return invoke_current()

    def timeout_for(self, name: str) -> float | None:
        """Resolve a tool's per-call timeout override by LLM-facing name.

        Duck-typed like the rest of the provider interface: a provider that
        does not implement ``timeout_for`` simply has no overrides, so MCP
        and skill tools keep using the run budget unchanged.

        Args:
            name: The tool name the model called.

        Returns:
            A positive seconds value, or None to use the run default.
        """
        record = self._owner_record_for_name(name)
        if record is None:
            return None
        getter = getattr(record.provider, "timeout_for", None)
        return getter(record.tool_id) if getter is not None else None

    def execution_policy_for(self, name: str) -> ToolExecutionPolicy:
        """Resolve code-owned execution ownership for one tool name.

        Providers without this optional capability, missing tools, invalid
        values, and provider errors retain the bounded abandonable behavior.
        Only an explicit enum value may disable the runtime timeout.
        """
        record = self._owner_record_for_name(name)
        if record is None:
            return ToolExecutionPolicy.BOUNDED_ABANDONABLE
        getter = getattr(record.provider, "execution_policy_for", None)
        if getter is None:
            return ToolExecutionPolicy.BOUNDED_ABANDONABLE
        try:
            policy = getter(record.tool_id)
        except Exception:  # noqa: BLE001 - unknown policy fails closed
            return ToolExecutionPolicy.BOUNDED_ABANDONABLE
        return (
            policy
            if isinstance(policy, ToolExecutionPolicy)
            else ToolExecutionPolicy.BOUNDED_ABANDONABLE
        )


def probe_initial_catalog(
    registry: ToolCatalogRegistry,
    allowed_names: Iterable[str],
    max_schema_tokens: int,
    measure_schema_set: Callable[[tuple[ToolSchema, ...]], int],
    *,
    catalog_entries: tuple[ToolCatalogEntry, ...] | None = None,
    schema_loader: Callable[[str], ToolSchema] | None = None,
) -> tuple[ToolSchema, ...] | None:
    """Return every allowed schema only when each cumulative set is proven fit.

    Args:
        registry: Catalog whose allowed schemas are probed in stable order.
        allowed_names: Tool names eligible for initial disclosure.
        max_schema_tokens: Maximum measured size for the full disclosed set.
        measure_schema_set: Callback that measures each cumulative schema set.
        catalog_entries: Optional disposable catalog metadata, without authority.
        schema_loader: Read-only loader for that metadata; called only inside
            the guarded, incremental probe.

    Returns:
        Every allowed schema when all cumulative measurements fit; otherwise
        ``None`` so the caller can switch to progressive discovery.
    """
    if type(max_schema_tokens) is not int or max_schema_tokens <= 0:
        return None
    allowed = frozenset(allowed_names)
    schemas: list[ToolSchema] = []
    try:
        load = schema_loader or registry.load_schema
        entries = (
            catalog_entries if catalog_entries is not None else registry.list_catalog()
        )
        for entry in entries:
            if entry.name not in allowed or entry.name in MESSAGE_TOOL_NAMES:
                continue
            schemas.append(load(entry.id))
            measured = measure_schema_set(tuple(schemas))
            if type(measured) is not int or measured <= 0:
                return None
            if measured > max_schema_tokens:
                return None
    except Exception:
        return None
    return tuple(schemas)


def __getattr__(name: str):
    """Keep the public progress-schema exports lazy until explicitly requested."""
    if name in {
        "READ_AGENT_MESSAGES_SCHEMA", "REPORT_TO_SUPERVISOR_SCHEMA",
        "LIST_PEER_AGENTS_SCHEMA", "SEND_TO_PEER_SCHEMA",
    }:
        from . import fleet_message_tools

        return getattr(fleet_message_tools, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_NATIVE_SSH_CATALOG_METHODS = {
    name: getattr(ToolCatalogRegistry, name)
    for name in ("invoke_by_name", "resolve_owner_for_name")
}

_NATIVE_ORDINARY_BUILTIN_PROVIDER = BuiltinToolProvider
_NATIVE_ORDINARY_BUILTIN_DECLARATIONS = _GATEABLE_BUILTINS
_NATIVE_ORDINARY_BUILTIN_FACTORY = (build_gateable_tool, build_gateable_tool.__code__)
_NATIVE_ORDINARY_BUILTIN_METHODS = tuple(
    (name, descriptor)
    for name, descriptor in vars(BuiltinToolProvider).items()
    if callable(descriptor)
    or isinstance(descriptor, (staticmethod, classmethod, property))
)

_NATIVE_ORDINARY_ALWAYS_ON_CLASSES = (CalculatorTool, DateTimeTool)

_NATIVE_ORDINARY_BUILTIN_DECLARATION_VALUES = tuple(
    (
        entry.gate_key,
        entry.module_name,
        entry.factory_name,
        entry.tool_name,
        entry.worktree_effect,
    )
    for entry in _GATEABLE_BUILTINS
)
_NATIVE_ORDINARY_BUILTIN_IMPLEMENTATIONS = tuple(
    (
        function,
        function.__code__,
        function.__defaults__,
        function.__kwdefaults__,
        tuple((function.__kwdefaults__ or {}).items()),
        function.__closure__,
        tuple((cell, cell.cell_contents) for cell in function.__closure__ or ()),
    )
    for function in (
        build_gateable_tool,
        *(
            descriptor.__func__
            if isinstance(descriptor, (staticmethod, classmethod))
            else descriptor.fget
            if isinstance(descriptor, property)
            else descriptor
            for _name, descriptor in _NATIVE_ORDINARY_BUILTIN_METHODS
        ),
    )
    if isinstance(function, type(lambda: None))
)


def is_native_builtin_provider(provider: object) -> bool:
    """Recognize the catalog's original built-in provider class."""
    return type(provider) is _NATIVE_ORDINARY_BUILTIN_PROVIDER


def planning_builtin_selection_changed(provider: BuiltinToolProvider, tools: tuple) -> bool:
    """Check the retained planning inventory and its original pure tool types."""
    return tuple(provider._tools.items()) != tools or any(
        type(tool) not in _NATIVE_ORDINARY_ALWAYS_ON_CLASSES
        for tool in provider._tools.values()
    )


# Planning qualifies only these original always-on implementations; no optional
# builtin is constructed to supply a planning schema or prospective descriptor.
_PLANNING_PURE_TOOL_METHODS = tuple(
    (cls, name, descriptor)
    for cls in _NATIVE_ORDINARY_ALWAYS_ON_CLASSES
    for name, descriptor in vars(cls).items()
    if callable(descriptor) or isinstance(descriptor, property)
)
_PLANNING_PURE_TOOL_FUNCTIONS = tuple(
    (
        function,
        function.__code__,
        function.__defaults__,
        function.__kwdefaults__,
        tuple((function.__kwdefaults__ or {}).items()),
        function.__closure__,
        tuple((cell, cell.cell_contents) for cell in function.__closure__ or ()),
    )
    for _cls, _name, descriptor in _PLANNING_PURE_TOOL_METHODS
    for function in (
        descriptor.fget if isinstance(descriptor, property) else descriptor,
    )
    if hasattr(function, "__code__")
)
