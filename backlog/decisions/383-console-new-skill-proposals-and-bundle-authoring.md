# ADR-383: Console New-Skill Proposals and Library Skill-Bundle Authoring

Status: Accepted 2026-12-09 (user-approved design; implementation pending)
Date: 2026-12-09
Renumbered: from ADR-376 on 2026-12-14 to resolve collision with 376-writing-destination-and-two-mode-harness.md (2026-12-04)
Spec: [Skill Bundle Authoring and Console New-Skill Proposals](../../Docs/superpowers/specs/2026-12-09-skill-authoring-and-console-proposals-design.md)
Extends: [ADR-009](009-local-skill-trust-boundary.md), [ADR-106](106-human-reviewed-agent-lesson-promotion.md)
Preserves: [ADR-150](150-design-token-system-and-design-language.md), [ADR-154](154-agent-denial-streak-boundary.md), [ADR-161](161-component-pattern-library.md), [ADR-285](285-native-phased-agent-workflows.md), [ADR-299](299-tui-keybinding-and-footer-hint-conventions.md), [ADR-300](300-local-agent-tool-permission-boundary.md), [ADR-302](302-local-agent-process-execution-boundary.md), [ADR-314](314-indefinite-human-approval-waits.md)

## Context

Users cannot author executable tools directly inside Chatbook today:
- `LocalSkillsService.create_skill` and `update_skill` already support atomic text supporting files (including nested `scripts/*.py` and `scripts/*.sh`), `SkillTrustService` hashes every file in a skill bundle (ADR-009), and `run_skill_script` runs trusted scripts inside a scrubbed-environment, resource-limited, process-group-reaped POSIX sandbox (ADR-302).
- However, the Library → Skills TUI editor (`LibrarySkillsCanvas` / `LibrarySkillsController`) only edits `SKILL.md` and displays `Supporting files` as read-only text.
- Meanwhile, inside the Console agent harness, existing skill runtime tools are intentionally non-authoring: `skill_file` is read-only, `install_skill` downloads only external GitHub/zip URLs, `prepare_managed_skill_promotion` (ADR-106) is a read-only update proposal for an *existing* skill, and `run_skill_script` runs only already-trusted scripts.

Allowing Console agents to propose brand-new script-backed skills while letting users author and inspect complete skill bundles in Library → Skills crosses the local-skill trust boundary (ADR-009), the managed-skill write boundary (ADR-106), and the process-execution boundary (ADR-302). Those boundaries must be decided explicitly before code or UI work begins.

## Decision

1. **Extend Library → Skills to author complete text skill bundles atomically.**
   - `LibrarySkillsCanvas` and `LibrarySkillsController` add inline CRUD for supporting text files (`scripts/*`, `references/*`, etc.) in both Create and Edit modes.
   - Supporting-file additions, edits, and deletions are staged alongside `SKILL.md` edits and committed atomically in a single `LocalSkillsService.create_skill(..., supporting_files=..., trust_approved=False)` or `update_skill(..., expected_version=..., supporting_files=..., trust_approved=False)` call.
   - `LocalSkillsService.create_skill` refuses when `skill_dir` already exists on disk (even if missing from `index.json`), validates all paths/collisions before writing, and cleans up the newly created directory on mid-write failure before `_save_index()` commits. `update_skill` validates all staged paths and collisions before writing or unlinking any file.
   - Existing binary bundle files remain preserved and read-only. Deleting the last file in a subdirectory prunes empty ancestor directories strictly inside the skill folder (never removing `skill_dir` itself).
   - Path validation rejects case-folded duplicate paths (`path.lower()`, preventing silent overwrites on macOS APFS / Windows NTFS) and NUL bytes (`\x00`) in text supporting files.

2. **Add a create-only, foreground-primary Console runtime tool: `runtime:propose_new_skill`.**
   - `propose_new_skill` accepts **structured arguments** (`name`, `description`, `body`, optional `argument_hint`, `allowed_tools`, `context`, `supporting_files`, `rationale`) and synthesizes canonical `SKILL.md` via a shared domain helper `render_skill_markdown()` (used by both `NewSkillProposalGate` and Library's `compose_skill_markdown()`, avoiding UI-dataclass coupling). Raw `SKILL.md` frontmatter input is rejected by design so a model cannot emit mismatched `name`/`description` metadata, broken YAML, or unadvertised frontmatter keys.
   - Pre-review refuses any proposal whose `body` or supporting files match `looks_like_secret_value()` (`secret_detected_in_proposal`), ensuring credentials are never redacted in the approval UI while still written to disk.
   - `propose_new_skill` is strictly **create-only**: pre-review refuses any `name` that already exists in `LocalSkillsService`, matches an installed plugin-owned skill, matches a built-in skill, or collides with `_SHADOWED_BUILTIN_NAMES` (which is extended to include `"propose_new_skill"`). Updates to existing managed skills remain governed by ADR-106's `prepare_managed_skill_promotion` and the Library editor.
   - Disclosure and execution fail closed to the **foreground primary agent** in ordinary local-skills-backed Console sessions (wired off `self._skills_service`, independent of `library_provider`), respecting `RunToolPolicy` (ADR-325) and session tool overrides (ADR-360): subagents (`foreground_required`), ephemeral sessions, goal runs, workflow tasks (`workflow_task_scope.py`), server-only skills scopes, and runs without foreground approval UI never advertise or execute `propose_new_skill`.

3. **Keep ADR-009 trust signing strictly owned by Library — Console commits untrusted only.**
   - Every eligible `propose_new_skill` call passes through a dedicated `NewSkillProposalGate` and the existing `request_approvals([MCPPendingCall])` / `ChatApprovalCard` seam with `options=("approve_once", "deny")` only (`name_fallback=False`, no session approval, no "Always allow"). If `review_tool_calls` raises in `agent_runtime.py`, `propose_new_skill` fails closed with an explicit refusal verdict (recording `STEP_APPROVAL_DENIED`, never reaching `_phase_before_dispatch`).
   - Supporting files are projected into `MCPPendingCall.arguments` as an ordered list of `{path, bytes, sha256, content}` records (never a filename-keyed dict, preventing `redact_mapping()` from redacting file bodies whose paths contain secret-like words such as `token` or `key`). `ApprovalDetailsController` (`iter_redacted_details`) formats `new_skill_proposal` payloads with literal multi-line file sections (`=== <path> ===`) instead of escaped single-line JSON strings so every proposed script is directly human-auditable across pages. Strict payload caps (≤ 10 supporting files, ≤ 64 KiB per file, ≤ 192 KiB total, `body` ≤ 64 KiB) bound review size.
   - On `approve_once`, `NewSkillProposalGate` verifies its single-use `(run_id, call_id, canonical_digest)` stamp, re-checks governance (`skills.create.local`) and non-existence under `LocalSkillsService._lock`, and writes via `LocalSkillsService.create_skill(..., trust_approved=False)`.
   - Because `trust_approved=False` and `ToolCatalogRegistry` is immutable per run, neither the newly created skill nor any bundled script can execute in the creating turn. The tool returns a structured receipt (`status="created_untrusted"`, `skill_name`, `files_written`, `trust_status`, `next_step`) paired with a non-authorizing deep-link handoff to open `skill_name` directly in **Library → Skills** for ADR-009 review and trust approval.

4. **Bound proposal volume at batch level and enforce denial streaks.**
   - The review hook enforces **1 proposal per turn** during the batch pass (only the first eligible `propose_new_skill` call in a multi-call batch prompts the user; subsequent calls in the same batch receive an immediate refusal verdict without prompting) and caps a run at **3 proposals per run**.
   - A user `deny` decision writes nothing to disk and counts toward the ADR-154 consecutive-denial streak.
   - Cancelling, switching away (parked per ADR-314 until answered or cancelled), or shutting down fails closed without creating files.

## Required Boundaries

- `LocalSkillsService.create_skill` remains the sole write authority for local managed skills; raw workspace file tools (`fs_write`, `fs_edit`) never write into Chatbook-managed skill storage.
- `SkillTrustService` and the Library → Skills trust panel remain the sole passphrase-rooted trust-signing surface (ADR-009). Console approval authorizes only *creating an untrusted draft on disk*, never trusting or executing it.
- Approval stamps in `NewSkillProposalGate` are ephemeral, run-scoped, call-ID-scoped, digest-bound, and single-use.
- `propose_new_skill` is added to `RUNTIME_TOOL_NAMES` and `_SHADOWED_BUILTIN_NAMES` so the four-source namespace drift guard remains green.
- Script runnability remains governed by `_INTERPRETER_MAP` + `resolve_interpreter()` on `SCRUBBED_PATH` (`/usr/bin:/bin`, POSIX-only); neither Library authoring nor `propose_new_skill` relaxes `skill_script_runner.py` containment or sets arbitrary executable bits.

## Alternatives Considered

| Option | Why rejected |
| --- | --- |
| Write and trust directly inside Console's approval card | Expands ADR-009 passphrase-rooted trust signing into Console, weakens separation between proposal review and trusted-baseline signing, and prevents users from editing drafted scripts in Library before signing. |
| Proposal-only (no disk write; pre-fill Library Create editor in memory) | Loses the draft if the user navigates away, restarts, or has another unsaved Library item open; `create_skill(..., trust_approved=False)` already provides durable quarantined storage with zero execution authority. |
| Allow `propose_new_skill` to overwrite existing user skills | Directly undercuts ADR-106's boundary on existing managed skills and risks clobbering trusted baselines; existing skill updates remain on `prepare_managed_skill_promotion` and the Library editor. |
| Accept raw `SKILL.md` markdown in `propose_new_skill` | Allows YAML syntax failures, mismatched `name`/`description` frontmatter, and unadvertised `allowed-tools`/`context` injection; structured arguments + `compose_skill_markdown()` eliminate all three. |
| Dedicated `SkillCreateConfirmCard` widget separate from `ChatApprovalCard` | Duplicates session parking, cancellation, timeout, focus, and accessibility machinery already owned and tested by `ChatApprovalCard` and `ApprovalDetailsController`. |
| Live mid-run hot-registration into `ToolCatalogRegistry` | Violates ADR-009 trust review, per-run immutable catalog snapshots, and `RunToolPolicy` call-cap invariants. |

## Consequences

- **Positive:** Users can author complete script-backed skills directly inside Library → Skills and collaborate with the Console primary agent to draft new skills with scripts, while preserving every ADR-009, ADR-106, ADR-154, and ADR-302 safety invariant.
- **Trade-offs:** Activating an agent-proposed skill remains a deliberate two-step flow (approve untrusted creation in Console → review & trust in Library → Skills), and script execution remains subject to POSIX scrubbed-PATH interpreters (`python3`, `sh`, `bash`, `node` when present in `/usr/bin:/bin`).
