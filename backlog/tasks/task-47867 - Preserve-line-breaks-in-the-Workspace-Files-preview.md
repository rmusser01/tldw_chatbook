---
id: TASK-47867
title: Preserve line breaks in the Workspace Files preview
status: Done
created_date: 2026-12-19 21:16
updated_date: '2026-12-19'
labels:
- workspaces
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). The Workspace Files 'safe preview' showed an 18-line index.html as one paragraph with literal \n sequences. Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The preview shows text files line by line while keeping its safety guarantees
- [x] #2 Regression test covers a multi-line file
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace the cause and record it before changing behaviour.
2. Pin it first in Tests/Workspaces/test_workspace_file_inspector.py: an 18-line index.html (CRLF first line, a tab, ESC and a bidi override) reads back line by line with the controls still escaped; a paged file keeps its lines too.
3. Give `safe_filesystem_text` a `multiline` mode for file contents only (keep LF and tab, fold CRLF, escape everything else as before); names and paths keep the one-line escaping.
4. One line in Docs/User_Guide/console.md.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause: Workspaces/file_inspector.py:252-253 -- `safe_filesystem_text` escapes "\n" to a literal "\\n" (right for file and directory names, which must stay on one line), and `read_file` applied the same function to file contents (:608, :647, :668), so the modal's preview Static (Widgets/Console/console_workspace_files_modal.py:952) showed one paragraph of literal \n.

- `safe_filesystem_text(value, multiline=True)` keeps LF and tab, folds CRLF to LF, and escapes everything else exactly as before (lone CR, C0/C1 controls, surrogate-escaped bytes, bidi overrides); the preview Static still renders with `markup=False`. Only the three file-content call sites pass `multiline=True`; entry names and display paths are unchanged (the existing one-way-safety test still pins "\\n\\t" in a name).
- Docs/User_Guide/console.md: one sentence on the preview.
- Test: Tests/Workspaces/test_workspace_file_inspector.py::test_preview_keeps_line_breaks_and_still_neutralizes_controls -- red on base (one escaped line), green after; the file's other tests pass.

Review fix (2026-12-20): a CRLF split by a page boundary showed a lone `\r` at the end of the page. The page decoder now keeps one lookahead character, and `read_file` drops a page-final CR when that character is LF (cached pages store the trimmed text). A CR not followed by LF still shows escaped. Test: `test_crlf_split_by_a_page_boundary_shows_no_lone_cr`, red on e472f719c2; the existing exact-length paging test still pins 100,000-character pages.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
