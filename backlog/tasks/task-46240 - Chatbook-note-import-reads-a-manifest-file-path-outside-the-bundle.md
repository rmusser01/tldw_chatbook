---
id: TASK-46240
title: Chatbook note import reads a manifest file path outside the bundle
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-11 23:50'
labels:
  - chatbooks
  - notes
  - security
  - import
dependencies: []
priority: high
references:
  - tldw_chatbook/Chatbooks/chatbook_importer.py
  - Tests/Chatbooks/test_chatbook_note_path_containment.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A chatbook is a file people receive from someone else, so everything in its `manifest.json` is untrusted text. Importing notes joins the extraction directory with each note item's manifest `file_path` and opens the result with no containment check, while the conversation and kept-briefing imports send the same manifest field through the importer's containment helper. The archive preflight validates ZIP member names only, never the manifest's `file_path` strings. A crafted bundle whose note item names `../<somewhere>/secret.txt` or an absolute path therefore makes the importer read that local file and store its text as a note in the user's notes database, where it can later be exported, synced or shared.

Found by a code reviewer reading PR #4116 (TASK-34000.81, which edits the same note import loop). Reproduced on dev `87e7233194` with a real crafted bundle through `ChatbookImporter.import_chatbook`: both a relative traversal and an absolute path imported the outside file's text as a note, and the import reported "Successfully imported 2/2 items".
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Importing a chatbook whose manifest gives a note a `file_path` that resolves outside the extracted bundle (a `..` traversal or an absolute path) reads no file outside the bundle and writes none of its contents to the notes database
- [ ] #2 Only the offending note is refused, counted as a failed note with an error naming the item, the same way the conversation import refuses an escaping path; the bundle's other notes still import
- [ ] #3 No error, warning or result message from the import carries the outside file's contents
- [ ] #4 A regression test imports a real crafted bundle through `ChatbookImporter.import_chatbook` into file-backed SQLite and fails on the code before the fix
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm reachability on origin/dev: check whether the archive preflight or the manifest model validates a note's `file_path` (it does not; preflight checks ZIP member names, `ContentItem.from_dict` copies the string), then reproduce with a real crafted bundle.
2. Write the regression test first: one note inside the bundle, one whose manifest path escapes it, parametrized over a relative traversal and an absolute path, with a negative control that the crafted path really names the outside file. Show it failing on dev.
3. Route `_import_notes`'s path join through `_safe_manifest_relative_path`, the helper the conversation and kept-briefing imports already use. An escaping path raises inside the existing per-note `try`, whose `except` records the failure and an error, as the conversation import's does. Keep the change to that one join so it merges cleanly with PR #4116, which edits the same loop further down.
4. Audit the other manifest-derived path joins in the importer (characters, media, prompts, kept briefings, Canvas sources, attachments) and report any further gap rather than widening this change.
5. Run `Tests/Chatbooks/`, the module size ratchet, the pinned ruff gate and preflight; check `git merge-tree` against PR #4116's branch.
<!-- SECTION:PLAN:END -->
