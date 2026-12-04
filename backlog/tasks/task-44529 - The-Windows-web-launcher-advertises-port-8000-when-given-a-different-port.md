---
id: TASK-44529
title: The Windows web launcher advertises port 8000 when given a different port
status: Done
created_date: 2026-12-02 18:22
priority: low
references:
- Packaging/windows/scripts/tldw-serve.bat
- Packaging/windows/build_exe.py
- tldw_chatbook/Web_Server/serve.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:29
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding SX-07 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

Start the distributed batch launcher with a supported custom first argument, such as `tldw-serve.bat 8111`. The launch banner sends the user to localhost:8000 even though the server receives --port 8111. The displayed URL can fail or lead to some unrelated service already running there.

Reached through The Windows packager copies the batch launcher into its distribution and names it in the bundled run instructions. The optional Start Menu link also targets it.. Affected code is tldw-serve.bat lines 8 and 14–18.

Evidence (established by code inspection). The batch source prints a literal http://localhost:8000 before assigning PORT. It then sets PORT from the first argument and passes it to the executable's --port flag. Web_Server/serve.py parses that explicit integer and forwards it to the server. The default path is consistent. No Windows process was executed.

Smallest improvement. Resolve the selected port before printing the startup banner, and use the same value for the user-visible URL and the server invocation.

Related work. Searched the launcher basename, Windows launcher/URL/port terms, and the existing Windows installer/portable-app tasks. SX-02 concerns extracting the optional component; the banner error is reachable from a distributed launcher with an installed executable.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The default launcher banner and executable invocation both use port 8000.
- [x] #2 Launching with port 8111 displays localhost:8111 and invokes the executable with --port 8111.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Exercise default and custom ports in the shipped Windows launcher and reuse the selected port in its banner and server command.

ADR required: no
ADR path: N/A
Reason: Restore established launch arguments, optional components and process exit codes.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The Windows wrapper assigns its port before displaying the URL and uses the same selected port in the quoted server invocation. Checked both the default 8000 and explicit 8111 cases against the shipped batch script.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
