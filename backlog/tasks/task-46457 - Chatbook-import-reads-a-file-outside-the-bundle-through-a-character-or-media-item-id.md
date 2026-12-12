---
id: TASK-46457
title: >-
  Chatbook import reads a file outside the bundle through a character or media
  item id
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-12 02:30'
labels:
  - chatbooks
  - security
  - import
dependencies: []
priority: high
references:
  - tldw_chatbook/Chatbooks/chatbook_importer.py
  - Tests/Chatbooks/test_chatbook_item_id_containment.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A chatbook is a file people receive from someone else, so every manifest value is untrusted text, item ids included. The importer builds the character and media file paths from the manifest item id with no check (`character_<id>.json`, `media_<id>.json`, `media_<id>.txt`). The conversation and kept-briefing fallbacks build the same kind of name and run it through `validate_filename` first. A crafted id such as `x/../../../../<somewhere>/card` therefore walks out of the extraction directory: the importer reads that local file and stores its fields in the user's character or media database, where they can later be exported, synced or shared.

Found while auditing the importer's manifest-derived paths for TASK-46240 (PR #4157, the note `file_path` fix). A probe on dev `87e7233194` imported an outside `.json` file's contents into `character_cards` and into `Media`. Prompt ids are already checked against a fixed pattern and are out of scope.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 No character or media item id in a chatbook manifest can make the import read a file outside the extracted bundle, whether as the character card, the media metadata or the media text
- [ ] #2 Only the item with the crafted id is refused, counted as a failed item with an error naming it; the bundle's other items of the same type still import
- [ ] #3 No error, warning or result message from the import carries the outside file's contents
- [ ] #4 A regression test imports real crafted bundles through `ChatbookImporter.import_chatbook` into file-backed SQLite and fails on the code before the fix, for each of the three paths
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. List every path in `chatbook_importer.py` built from a manifest item id; check which are already validated (conversation and kept-briefing fallbacks, prompt ids) and which are not (character card, media metadata, media text).
2. Write the regression test first: real ZIPs whose manifest pairs one legitimate item with one crafted id walking out of the bundle with `/` (and `\` on Windows), with a negative control that the crafted name really resolves to the outside file. Cover the media text path with an id that keeps the metadata inside the bundle while the text resolves outside it. Show all red on dev.
3. Add one helper that runs the id-built name through `validate_filename`, as the conversation fallback does, then resolves it with the strict `_safe_manifest_relative_path` containment check. Use it at the three call sites. A refused id raises inside each item's existing `try`, whose `except` records the failure and an error naming the id.
4. Check whether absolute or rooted ids can escape at all, given the fixed `character_`/`media_` prefix.
5. Run `Tests/Chatbooks/` and compare the failure set with dev's; ruff gate, size ratchet, preflight; check `git merge-tree` against PR #4157.
6. Record the TASK-46240 lesson (`validate_filename` cannot check title-built names) in `backlog/docs/lessons-testing-evidence.md`.
<!-- SECTION:PLAN:END -->
