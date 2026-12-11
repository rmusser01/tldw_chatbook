---
id: TASK-45881
title: Exchange private workflow definitions with tldw_server
status: Done
assignee:
  - '@codex'
created_date: '2026-12-11T06:55:40Z'
updated_date: '2026-12-11T19:39:20Z'
labels:
  - workflows
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Let users explicitly fetch and publish compatible saved workflow definitions through the active tldw_server profile.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Browse and preview server definitions and import the selected definition without replacing an existing draft or revision.
- [x] #2 Create a private server definition from the exact reviewed local saved revision and verify the stored content.
- [x] #3 Explain unsupported fields, server defaults, identity collisions, refusals and uncertain outcomes while preserving existing work.
- [x] #4 Verify the server contract and mounted Workflows actions with targeted tests.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes, amendment.
ADR path: backlog/decisions/138-portable-workflow-definitions-and-local-execution.md
Reason: Define the server write boundary, identity and collision handling.

1. Verify the current server routes, authority header, schema and stored response.
2. Add bounded fetch and publish with tests for lossy values, conflicts and receipts.
3. Mount both actions in Workflows and reuse the authoring owner to import.
4. Verify compact and wide journeys and update the guide.

See [design](../../Docs/superpowers/specs/2026-12-10-workflow-server-exchange-design.md)
and [plan](../../Docs/superpowers/plans/2026-12-10-workflow-server-exchange.md).
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Added Fetch from server and Publish to server in Workflows. The exchange uses the active authenticated server client, runtime policy and expected-user header. Import reuses WorkflowAuthoring and preserves local drafts and immutable revisions. Publication rejects lossy fields and inline credentials, reviews server defaults, and requires HTTP 201 plus matching readback. A generic backend duplicate response remains uncertain on the client and is documented in the user guide. ADR-138 records the boundary. Verification: 39 exchange, mounted and runtime policy cases, 204 authoring/document cases, 36 policy/design-token/CSS checks (23 overlapping policy cases), and 5 pinned server endpoint cases. Review fixes were retested. Scoped lint and formatting passed with existing client lint/format and policy test format diagnostics attributed to the base.

Follow-up on 2026-12-11: replayed the original patch unchanged on Chatbook dev 4d58c6e4b7. All 39 targeted exchange, mounted and runtime-policy checks passed. tldw_server TASK-16190 restores the existing duplicate response on PostgreSQL. Chatbook retains uncertain-outcome handling for older servers and generic failures.
<!-- SECTION:NOTES:END -->
