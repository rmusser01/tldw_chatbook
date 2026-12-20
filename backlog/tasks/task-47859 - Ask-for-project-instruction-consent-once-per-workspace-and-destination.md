---
id: TASK-47859
title: Ask for project-instruction consent once per workspace and destination
status: Done
created_date: 2026-12-19 21:13
updated_date: '2026-12-19'
labels:
- console
- workspaces
- ux
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). 'Send project instructions?' appears before every new chat, even when there is nothing to send ('No root file found · 0 bytes'), and shows a raw session UUID; it appeared 6 times in one walkthrough. Required today by ADR-317 (backlog/decisions/317-console-project-instruction-local-state-and-preflight.md:140; per-session key at Chat/console_project_instructions.py:52-58, compared at Chat/console_chat_controller.py:2266). The owner approved amending ADR-317 on 2026-12-19: ask once per workspace + folder + destination.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 ADR-317 is amended: an acknowledgement is remembered per workspace, bound folder set and provider destination, and the prompt returns only when one of those changes
- [x] #2 When no instruction file exists the prompt uses short copy and no session id
- [x] #3 Tests pinning the per-session prompt (test_no_root_still_confirms_before_first_provider_call, test_notice_key_reprompts_for_provider_or_endpoint_not_model) are updated to the amended rule
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Amend ADR-317 with a dated, owner-approved section: Proceed is remembered per workspace, bound folder set and provider destination; the prompt returns only when one changes. The session's own notice key and control envelope stay as they are.
2. Pure key: `project_instruction_acknowledgement_key(workspace_id, folder_identities, provider, endpoint)` beside the notice key in Chat/console_project_instructions.py (domain-separated SHA-256, folder order-free, no raw locator, no model).
3. Storage: a local-only `workspace_project_instruction_acks` table in the Workspace DB base script (IF NOT EXISTS, the TASK-1979 `workspace_change_review` precedent, no sync path) with has/record methods.
4. Move `commit_project_instruction_dispatch_decision` out of the controller (size ratchet) into a new Chat/console_project_consent.py, re-exported from the controller. With a `destination`, an unasked session adopts a remembered acknowledgement as Proceed, and Proceed records one; Cancel/Disable record nothing. Pass the destination from both callers (console_project_dispatch, console_workflow_preparation). The background-start check (`_native_start_project_required_action`) also honours a remembered acknowledgement.
5. Notice modal: with no root file, short copy and no session id; both variants say when it asks again.
6. Tests first: end-to-end controller test (second new chat not asked; new folder asks; new endpoint asks), widget test for the short copy; update the two pinned tests named in AC #3 to the amended rule.
7. User Guide: Docs/User_Guide/console/agent-runs-and-tools.md.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Owner-approved ADR-317 amendment (2026-12-19), recorded as a dated section in backlog/decisions/317-console-project-instruction-local-state-and-preflight.md (and the Consequences bullet it narrows).

Cause of the repeat prompt: consent lived only in each session's notice key (Chat/console_project_instructions.py `new_session()` starts it at `None`), compared at Chat/console_chat_controller.py:2266 (`commit_project_instruction_dispatch_decision`), so every new chat prompted.

- `project_instruction_acknowledgement_key()` (Chat/console_project_instructions.py): SHA-256 over workspace ID, the sorted bound-folder identities (binding ID + locator) and the existing destination fingerprint; folder order-free, model-free, no raw locator in the key.
- Workspace DB: `workspace_project_instruction_acks` (base script, `CREATE TABLE IF NOT EXISTS`, the TASK-1979 `workspace_change_review` precedent, so no version bump) with `has_/record_project_instruction_acknowledgement`. Local only; no sync trigger touches it.
- New Chat/console_project_consent.py: `commit_project_instruction_dispatch_decision` moved here from the controller (re-exported there, controller helpers looked up at call time) because the controller had 2 lines of size headroom. Given a `destination`, an unasked session whose workspace already acknowledged the same folder set + destination adopts its notice key as Proceed with no prompt; Proceed records the acknowledgement; Cancel/Disable record nothing; an unreadable registry means asking. Both callers (Chat/console_project_dispatch.py, Chat/console_workflow_preparation.py) pass the destination; the background-start pre-check (`_native_start_project_required_action`) honours the acknowledgement too. Controller: 29,251 -> 29,219 lines.
- Notice modal (Widgets/Console/console_project_instructions.py): no root file -> header, destination, one short line, no session ID and no "0 bytes"; both variants say it asks again only when the workspace's folders or the provider change.
- Docs: Docs/User_Guide/console/agent-runs-and-tools.md.
- Tests: new `test_new_chat_in_an_acknowledged_workspace_is_not_asked_again` (end-to-end through `submit_draft`: second new chat not asked, added folder asks, changed endpoint asks; red on base with 2 notices) and `test_notice_modal_without_a_root_file_is_short_and_hides_the_session_id` (red on base). Pinned tests updated per AC #3: `test_no_root_still_confirms_before_first_provider_call` -> `test_no_root_still_checks_consent_before_first_provider_call` (the hook still runs before any provider call; the controller may answer it from the acknowledgement) and `test_notice_key_reprompts_for_provider_or_endpoint_not_model` -> `test_consent_keys_reprompt_for_workspace_folders_or_destination_not_model` (adds the workspace/folder-set/destination/model rows for the new key; keeps the notice-key rows).
- Follow-up from preflight: the acknowledgement timestamp now uses the canonical `utc_now_iso()` (ADR-173; the timestamp-writer census flagged `isoformat()`), and Docs/security/production-diagnostic-inventory.json pins console_project_consent.py's one diagnostic, a static `logger.debug("project_instruction_acknowledgement_write_failed")` with no interpolation (reviewed with `--statements`).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
