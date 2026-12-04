---
id: TASK-44111
title: Avoid formatting discarded matches in workspace fs_grep
status: Done
created_date: 2026-12-02 16:44
priority: medium
references:
- tldw_chatbook/Tools/local_tool_impls.py
- tldw_chatbook/Tools/workspace_tool_dispatch.py
- tldw_chatbook/Tools/workspace_tool_worker.py
- tldw_chatbook/Agents/local_tool_provider.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:42
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding CON-04 on 23b402e74f47f5f5377f5829dd376da8396a945c.

An agent asks for matching filenames or a small result limit in a log or data file where many lines match. The worker constructs and retains a formatted string for every hit, even in filename-only mode or after max_results is reached.

Reached through LocalToolProvider fs_grep → WorkspaceToolExecutor → run_workspace_worker → execute_pinned_operation → _grep_relative_files. Affected code is _grep_relative_files (local_tool_impls.py:1784–1804).

Evidence (measured). console-journey-probe.py grep on one 600,000-byte log with 100,000 identical 'ready' lines, max_results=1: files returned only 'sample.log' with peak 11,715 KiB; count and content peaked at 11,712 KiB. The same no-match file peaked at 5,863–5,864 KiB. Measurements from tracemalloc; times include tracing overhead.

Smallest improvement. Count matches as each line is examined and format only visible content rows. Filename mode can stop on the first match in each file. Preserve the case-insensitive near-miss and overflow reporting. Small change to one worker core.

Related work. Searched fs_grep, _grep_relative_files, allocation, materialization, every match and caller paths in tasks/archive/drafts. Done TASK-2820 defines modes and capping returned rows. TASK-843 and the legacy grep_files batch work use a different tool family.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Filename mode returns the same file list and truncation count while it stops checking a file after its first hit.
- [x] #2 Count/content results and near-miss hints remain exact; a capped result on a 100,000-line fixture does not allocate one formatted string per match.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Exercise high-match filename, content and count searches and preserve the overflow and near-miss contract while limiting formatting to the returned rows.

ADR required: no
ADR path: N/A
Reason: Keep the existing workspace grep output and provider streaming contracts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Dense filename mode stops checking each file on its first match. Count and content modes count exact hits, preserve truncation and the near-miss hint, and format only visible rows. On 100,000 matching lines with limit 1 peak allocation fell from roughly 11,715 KiB to 5,863–5,866 KiB.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
