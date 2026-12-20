---
id: TASK-47858
title: Show Persona memory controls only when a saved Persona is chosen
status: Done
created_date: 2026-12-19 21:13
updated_date: '2026-12-19'
labels:
- workspaces
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). The New Workspace dialog shows disabled Persona-memory controls while the default 'Create a workspace Agent' is selected (Widgets/workspace_persona_default.py:194-203; default per ADR-325).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Persona memory controls appear only when a saved Persona is selected
- [x] #2 The automatic workspace Agent option is labelled in plain words
- [x] #3 ADR-325's automatic Agent behaviour is unchanged
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Pin it first in Tests/UI/test_workspace_persona_creation.py (real CSS harness): with the default automatic option and with None the Persona memory label, select and confirm checkbox are hidden; choosing a saved Persona shows them; the automatic option reads in plain words.
2. In `WorkspacePersonaPicker._sync_memory_controls` toggle `display` on the three memory controls (keep the existing `disabled` logic); give the "Persona memory" label an id.
3. Relabel the automatic option; leave `creation_kwargs` (ADR-325's automatic Agent path) untouched.
4. Update the Default Persona paragraph in Docs/User_Guide/console/sessions-tabs-workspaces.md.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause: `_sync_memory_controls` (Widgets/workspace_persona_default.py:194-203 on base) only disabled the memory Select and confirm Checkbox for the automatic Agent and None; the "Persona memory" label and both controls stayed on screen.

- The three controls now set `display` from "is a saved Persona selected"; `disabled` is kept so the existing identity pins (a saved Persona literally named "none"/"auto" keeps memory enabled) are unchanged. Applies to both picker hosts (New Workspace and Default Persona modals).
- The automatic option reads "New Agent for this workspace (automatic)" instead of "Create a workspace Agent".
- ADR-325 behaviour unchanged: `creation_kwargs` is untouched (automatic still returns `{}` and provisions `"{name} Agent"`); Tests/UI/test_workspace_cold_provisioning.py and Tests/UI/test_workspace_persona_picker_identity.py pass unchanged.
- Docs: Default Persona paragraph in Docs/User_Guide/console/sessions-tabs-workspaces.md.
- Test: Tests/UI/test_workspace_persona_creation.py::test_memory_controls_show_only_for_a_saved_persona (red on base on the label, green after); the three files run 25 passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
