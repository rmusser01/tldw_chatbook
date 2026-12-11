# Manual Workflow Definition Exchange Implementation Plan

**Goal:** Fetch a private server definition into Workflows and publish a saved
definition as a new private server row.

**Architecture:** Runtime policy and the active server provider authorize the
workflow definition routes in the existing API client. The Workflows exchange
service validates the outgoing contract and verifies stored content. The screen
uses existing choice dialogs and the existing local authoring owner.

**Tech stack:** Python, httpx, Pydantic, Textual and pytest.

**Spec:** [Manual workflow definition exchange](../specs/2026-12-10-workflow-server-exchange-design.md).

ADR required: yes, amendment.
ADR path: backlog/decisions/138-portable-workflow-definitions-and-local-execution.md
Reason: This adds a server write boundary and defines exchange identity and conflicts.

- [x] Pin the server schema and endpoint behavior. Test default projection,
  unsupported fields and values that lose precision before implementing the
  exchange service and bounded API calls.
- [x] Test mounted fetch and publish through More. Add the picker and preview
  using existing dialogs, then route confirmed imports through WorkflowAuthoring.
- [x] Verify server switching, conflict and uncertain outcomes, and keyboard
  access at compact and wide widths. Run existing authoring and runtime-policy
  regressions, update the Workflows guide and record evidence in Backlog.
