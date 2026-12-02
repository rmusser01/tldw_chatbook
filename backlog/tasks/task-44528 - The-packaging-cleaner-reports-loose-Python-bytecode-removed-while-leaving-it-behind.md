---
id: TASK-44528
title: The packaging cleaner reports loose Python bytecode removed while leaving it
  behind
status: Done
created_date: 2026-12-02 18:21
priority: low
references:
- Packaging/clean.sh
assignee:
- '@codex'
updated_date: 2026-12-02 19:23
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding SX-06 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

A source tree contains .pyc files outside an __pycache__ directory, for example a legacy in-place compiled module. The cleanup exits successfully and includes these files in its removed count, but the loose bytecode survives and can contaminate later clean-build checks.

Reached through The standalone `bash Packaging/clean.sh` maintenance entry changes into the checkout containing the script before cleaning its build outputs.. Affected code is The compiled-file deletion expression at line 20 and final count summary.

Evidence (measured). systems-packaging-second.py copied the unchanged cleaner into a disposable project tree with loose.pyc, loose.pyo and sub/__pycache__/cached.pyc. The script returned zero and reported three compiled files removed. Only loose.pyc remained. The ungrouped find expression attaches -exec to the *.pyo branch only.

Smallest improvement. Apply the compiled-file deletion action to both filename patterns and count successful removals or avoid reporting a pre-clean inventory as removals.

Related work. Searched packaging clean.sh, loose/stray .pyc, compiled bytecode cleanup and previous audit findings across active, Done, archived and draft records. No matching cleanup task was found.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Given nested and standalone .pyc and .pyo files, the cleanup entry removes all of them while retaining unrelated Python sources.
- [x] #2 Its success summary reports the actual result for a mixed fixture containing both loose and __pycache__ files.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Verify cleanup removes both bytecode extensions at the project root and nested in the fixture and reports correct totals.

ADR required: no
ADR path: N/A
Reason: Repair existing release and packaging behavior without changing the release format.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The cleanup entry now applies the deletion and type predicate to both suffixes. Its disposable project regression removed all four cached and loose .pyc/.pyo files, reported four, and preserved the adjacent source.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
