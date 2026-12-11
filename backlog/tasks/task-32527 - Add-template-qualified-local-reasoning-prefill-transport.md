---
id: TASK-32527
title: Add template-qualified local reasoning prefill transport
status: Done
assignee:
  - '@codex'
created_date: '2026-09-13 03:20'
updated_date: '2026-09-13 18:02'
labels: []
dependencies:
  - TASK-32521
  - TASK-32523
  - TASK-32526
documentation:
  - Docs/superpowers/specs/2026-09-12-console-native-reasoning-prefill-design.md
  - Docs/superpowers/plans/2026-09-12-console-native-reasoning-prefill.md
  - backlog/decisions/159-console-native-reasoning-prefill.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Support native reasoning continuation for qualified local server and template combinations without enabling answer-prefill shortcuts.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Local candidates validate server, template, model, thinking, tools, and response-prefill constraints and serialize one unfinished reasoning prefix.
- [x] #2 The reasoning path never forces thinking off, bypasses tools, or rewrites endpoint settings; unknown custom endpoints remain Unverified.
- [x] #3 Rendered-boundary and transport tests cover streaming and non-stream candidates; qualified flags require separate live evidence.
- [x] #4 Local qualification uses a trustworthy current server/template identity source with explicit freshness rules; missing, stale, or changed facts remain Unverified despite unchanged model names or endpoint slugs.
- [x] #5 Local identity hashes the server-reported served-model identity separately from aliases; changed reported identity invalidates qualification despite unchanged alias/build/template. The identity source and undetectable same-path model-byte replacement limitation are explicit.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes. ADR path: backlog/decisions/159-console-native-reasoning-prefill.md. Reason: implement the accepted local native transport and current identity boundary. Reuse bounded provider metadata readiness to establish fresh server build, template and actual served-model identity; expose those facts to synchronous admission without stale support or reservation races. Extend the existing native projector/prepared owner and actual local streaming/nonstream paths for the proved llama.cpp continuation contract, preserving tool/thinking/answer settings and no-seed behavior. Keep vLLM Unverified unless real open-reasoning projection is established; retain the Qwen boolean-continuation negative render. Test identity absence/staleness/replacement, readiness refresh, exact boundary/wire and fallback behavior, then targeted local/gateway/native regressions and scoped lint. Independent spec then quality review, document and commit; production support awaits Task 8 live qualification.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Implemented the llama.cpp native candidate through the existing prepared request owner and central projection. Fresh bounded /props observations supply separate build/template/reported-model identity, with preaccept readiness and final adapter revalidation. Both HTTP modes preserve thinking and exact input; successful empty-stream fallback retains one owner, while redirects and ambiguous HTTP/network failures refuse automatic resend. Native HTTP/JSON errors do not retain seed bodies in exception context. Capture keeps runtime custody out of metadata.

Validation: 33 native cases pass; final affected local/native/gateway run 505 passed and 2 existing loopback-permission skips; preceding broader targeted run 705 passed and 3 skips. New files/shared projector lint and format pass; changed-line Ruff has zero findings and git diff --check passes. Independent spec and quality reviews approved. Existing Requests dependency and pytest Kokoro cleanup warnings remain unrelated environment limitations.

ADR: backlog/decisions/159-console-native-reasoning-prefill.md. Plan refinements: bounded async readiness precedes synchronous custody, with no duplicate configuration capture; the absent planned Qwen test was replaced by an actual pinned-template negative render in the new test file. served_model_sha256 hashes the reported model_path, not file bytes; changed reported identity invalidates, identical-path byte replacement is undetectable. vLLM stays Unverified. Production qualification and output/tool replay remain Tasks 8 and 6. Modified shared projector, prepared request, gateway, controller, queue UI seam and focused tests; no user config or live generation changed.
<!-- SECTION:NOTES:END -->
