---
id: TASK-46315
title: Old Chatbooks with two note files differing only in case or Unicode form are refused whole on import
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - chatbooks
  - import
  - bug
  - follow-up
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A Chatbook that holds two note files whose names differ only in case (`Plan.md` and `plan.md`), only in Unicode normalization form, or only under full case folding, cannot be imported at all. The user gets "Unsafe or duplicate archive member path." and none of the bundle's conversations, notes or characters arrive.

On origin/dev 87e7233194, `ChatbookImporter._preflight_archive` (`Chatbooks/chatbook_importer.py:506+`) rejects the whole archive when two members share an NFC form or a casefolded form (line 527-542). That protects extraction on case-insensitive filesystems. The exporter, though, names note files from the sanitized title alone (`Chatbooks/chatbook_creator.py:1516-1517`). So a bundle exported on Linux from notes titled "Plan" and "plan", or from titles that differ only in Unicode form or case folding, holds exactly such a pair, and the importer refuses it.

PR #4116 (TASK-34000.81) makes new exports choose names that cannot collide. Bundles already written stay unreadable, and its follow-up list names this case.

Source: local review of PR #4116 (TASK-34000.81), 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A bundle whose note files differ only in case, Unicode form or case folding imports, with every note arriving with its own content
- [ ] #2 Archives with genuinely unsafe paths (traversal, duplicate exact names, a file and folder of one name) are still refused
- [ ] #3 Extraction on a case-insensitive filesystem never lets one such note overwrite another
- [ ] #4 A test importing such a bundle, built as dev's exporter writes it on Linux, fails on dev and passes with the fix
<!-- AC:END -->
