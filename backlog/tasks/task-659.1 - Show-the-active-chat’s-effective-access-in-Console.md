---
id: TASK-659.1
title: Show the active chat’s effective access in Console
status: Done
assignee:
  - '@codex'
created_date: '2026-12-10T15:38:24Z'
updated_date: '2026-12-14T04:20:20Z'
labels:
  - console
  - settings
  - permissions
dependencies: []
references:
  - backlog/decisions/414-console-effective-access.md
  - Docs/superpowers/plans/2026-12-13-console-effective-access.md
  - Docs/Architecture/console.md
  - tldw_chatbook/Widgets/Console/console_status_chips.py
  - Docs/Architecture/console-file-authority.md
  - Docs/Architecture/mcp-hub.md
  - backlog/decisions/174-workspace-binding-exclusions.md
  - backlog/decisions/325-workspace-assistant-defaults.md
  - backlog/decisions/094-raw-and-virtual-cli-execution-boundaries.md
  - https://antigravity.google/docs/agent-settings/
parent_task_id: TASK-659
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Before asking an agent to work, a person should be able to identify the files and tools it can use and the source of that access. The existing workspace, profile and permissions screens each answer a different piece of that question.

**Agreed behavior — always-visible access summary**

Keep the active chat’s permission profile and file access visible in the Console status bar before sending and throughout the run. For example, “Access · Research · docs (read only)”. Flag an armed host shell or disabled model tools directly in the summary. A read-only folder describes structured file access only. An armed host shell can reach beyond the workspace.

When several workspace folders are available to the active chat, group them by access mode in the summary, for example “Access · Research · 2 read-only · 1 writable”. Count each folder once. Exclude private scratch and bindings outside the displayed run’s scope. In **Access details**, list each folder’s name, whether it is local or SSH, and its access mode.

Open **Access details** to inspect the active chat’s profile source, private scratch, local and SSH bindings, virtual CLI, host shell, model-tool kill switch and temporary grants. Keep the summary read-only and link to the existing grant controls and F4 Settings → Tools & MCP for changes.

**Agreed behavior — changes during a run**

Keep the current run’s effective access visible. When a change applies only to the next run, show **Changes next run**. Expanding it compares **Current run** and **Next run** for the affected settings. Clear the indicator when no differences remain. Reflect immediate restrictions, including the model-tool kill switch and newly added file exclusions, as soon as they take effect. Removing an exclusion during a run leaves it in force for that run and appears as a next-run change. Keep excluded path names hidden in both views.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The Console status bar always shows the active chat’s permission profile and file access while idle and during a run. With multiple admitted folders, it shows separate read-only and writable counts. Details identify the profile source, distinguish private scratch and list each folder’s name, local or SSH connection and access mode without exposing private scratch paths or hidden exclusion names.
- [x] #2 The summary distinguishes the structured virtual CLI from an armed host shell, reports the model-tool kill switch, and shows active grants with their actual owner and expiry when available.
- [x] #3 Switching chats or changing bindings, profiles or shell arming refreshes the selected chat’s effective access. Changes next run expands to compare current and pending values and disappears when they match. Immediate restrictions update the current view as they take effect. Missing facts are labelled unavailable.
- [x] #4 A keyboard user can inspect details, reach the existing profile or permission management surface and find revocation for a listed revocable grant. The summary itself grants no access.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/414-console-effective-access.md
Reason: The status bar combines run authority and mutable permission settings.

1. Test and implement a read-only comparison of admitted access, current restrictions and next-run settings.
2. Pin the summary in the status bar and add a keyboard-accessible details dialog linking to Settings.
3. Verify with targeted runtime and Textual tests and document the boundary in the Console architecture guide.

See Docs/superpowers/plans/2026-12-13-console-effective-access.md.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Pinned Access beside the Console status text and added a keyboard-accessible details dialog. The dialog loads its own stylesheet on first open to preserve the [ADR-097](../decisions/097-boot-budget-ratchets.md) startup budget. The dialog compares current and next-run settings, identifies temporary grant owners and links to Permissions, Profiles and Privacy & Security. Narrow terminals use RO and RW and retain the shell and kill-switch warnings.

Chat/console_effective_access.py projects the selected chat’s live state. The controller and agent reply capture the actual admission and release it with the owning stream. Selected folders now retain exclusions frozen before their first tool call. The display reads the strict permission snapshot, never repairs a damaged store and never probes SSH. See backlog/decisions/414-console-effective-access.md and Docs/Architecture/console.md.

The access timer awaits each off-loop read. It reuses one immutable permission snapshot for display until the store, file stamp, configuration generation or recovery epoch changes. Shell arming and temporary grants stay live. Corrupt permissions show as unavailable. Both idle scenarios measured zero storage admissions with unchanged thresholds.

Passed 245 targeted tests including 41 performance and layout checks. CSS reproduction, the Textual worker contract and Ruff gates passed. No new formatting or Bandit findings, dependencies or license changes. Repository preflight still reports unrelated duplicate tasks 34991 and 35028, ADRs 237, 238 and 240, and the Evals source_reader timestamp writer. Verified task 659.1, ADR 411 and all six Console modules separately. The full suite was not run.
<!-- SECTION:NOTES:END -->
