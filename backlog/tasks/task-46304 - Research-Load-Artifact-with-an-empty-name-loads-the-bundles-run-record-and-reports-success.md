---
id: TASK-46304
title: Research Load Artifact with an empty name loads the bundle's run record and reports success
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - research
  - bug
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After a Local run's bundle loads, pressing Load Artifact with the Artifact name field empty reports "Loaded research artifact run." while the artifact pane shows "No artifact loaded.".

`_resolve_artifact_name` (`UI/Research_Window.py:921-932` on origin/dev 87e7233194) falls back to the bundle's first key when the field is empty. A Local bundle is `{"run": ..., "artifacts": [...]}` (`Research_Interop/local_research_service.get_bundle`, line 2071-2077), plus the `backend` key `_normalize_bundle` adds, so the first key is `run`, which is not an artifact. `load_selected_run_artifact` (line 674-686) then asks for an artifact named `run`, gets None and still reports it loaded. The fallback fits the server shape, where the bundle's keys are artifact names (`Research_Modules/bundle_rendering._artifact_names`, line 30-41).

The field is empty when the bundle has no artifacts (a bundle load fills it only when `default_artifact_for_bundle` finds one, line 661-669) or when the user clears it.

This was hidden until now: every Local artifact load raised a TypeError in the controller, which PR #4121 (TASK-37330) fixes. That PR's new contract test pins the status for a name the run does not have ("Loaded research artifact absent.md.") as the established outcome, so changing that wording is out of scope here unless the owner asks for it.

Source: local review of PR #4121 (TASK-37330), 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Load Artifact with an empty field never requests or reports the bundle's `run` record as an artifact
- [ ] #2 With an empty field it either opens the artifact a bundle load opens by default, or says an artifact name is required
- [ ] #3 For a server-shaped bundle, whose keys are artifact names, the empty-field behaviour is unchanged
- [ ] #4 A mounted-screen test (Load Bundle, clear the field, Load Artifact on a Local run) fails before this fix, with PR #4121's controller fix in place, and passes after
<!-- AC:END -->
