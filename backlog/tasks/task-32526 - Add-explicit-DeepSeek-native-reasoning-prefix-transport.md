---
id: TASK-32526
title: Add explicit DeepSeek native reasoning prefix transport
status: Done
assignee:
  - '@codex'
created_date: '2026-09-13 03:20'
updated_date: '2026-09-13 07:42'
labels: []
dependencies:
  - TASK-32521
  - TASK-32523
  - TASK-32525
documentation:
  - Docs/superpowers/specs/2026-09-12-console-native-reasoning-prefill-design.md
  - Docs/superpowers/plans/2026-09-12-console-native-reasoning-prefill.md
  - backlog/decisions/159-console-native-reasoning-prefill.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Carry native reasoning prefixes through the real DeepSeek Chat Completions wire while refusing unqualified modes and combinations.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A native DeepSeek candidate preserves exact reasoning input, required prefix fields, and the configured endpoint through streaming and non-stream transport.
- [x] #2 Unverified or unsupported targets, API modes, thinking settings, tools, and response-prefill combinations fail before network contact without fallback.
- [x] #3 Qualification status stays Unverified until versioned native and echo evidence is recorded; ordinary unprefilled requests remain unchanged.
- [x] #4 Capability identity derives from the actual final endpoint and API route; editing a URL under an unchanged slug, changing the queued destination, or redirecting to an unqualified target never contacts the replacement destination.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes. ADR path: backlog/decisions/159-console-native-reasoning-prefill.md. Reason: implement the accepted native provider transport contract. Extend the shared target module with detached qualified native payload projection, then propagate through actual gateway preparation, Chat_Functions common caller and DeepSeek HTTP adapter. Preserve exact input, configured route, captured thinking/tools/answer-prefix combination and no-seed behavior; reject target changes, unqualified modes and redirects before replacement contact. Prove both stream and non-stream actual HTTP payloads and failure privacy with injected test capabilities; keep production records Unverified until Task 8. Run targeted adapter/gateway/common-caller checks and scoped lint, independent spec then quality review, document and commit.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Implemented the gated DeepSeek native prefix candidate under ADR-159 (backlog/decisions/159-console-native-reasoning-prefill.md). One detached projection owns literal reasoning input and optional answer prefix; the existing immutable prepared request shares that projection across accounting and actual gateway/common-caller/HTTP dispatch. Both HTTP modes preserve the explicitly configured beta route, revalidate current target/payload, refuse redirects and incompatible settings, and keep ordinary unseeded behavior. Production qualification remains Unverified pending Task 8 live evidence.

Extended prepared-request and narrow direct-controller interfaces because adapter-only appends would bypass wire/accounting ownership or duplicate the answer prefix. Capture On independently verifies native wire/provenance while typed snapshot/capability ownership is attached only at runtime after capture verification. Provider errors are content-free, including raw exception chains. Existing custom registry has no DeepSeek family; no new custom route was invented. Task 3 covers saved-slug identity and this task covers actual configured DeepSeek destination changes with no replacement contact. Output attribution, full tool routing/replay and local transport remain subsequent tasks.

Validation: final affected adapter/prepared/gateway/redaction/lifecycle run 581 passed, 3 skips (one inapplicable combination and two existing listener-permission skips); 19 post-cleanup capture/error/effort/common controls passed. Hosted loopback rerun with automatic sandbox approval passed 16 tests, resolving the earlier socket-bind-only failures. New candidate file contributes 64 passing cases. New module/tests pass Ruff lint/format, changed legacy lines have zero findings, and diff check passes; inherited import-order and dependency/pytest cleanup warnings were not broadly changed. Independent spec and quality reviews approved with no findings. Modified shared native module, DeepSeek adapter, common caller, prepared request, gateway, direct controller handoff, trace reconstruction and focused HTTP integration tests.
<!-- SECTION:NOTES:END -->
