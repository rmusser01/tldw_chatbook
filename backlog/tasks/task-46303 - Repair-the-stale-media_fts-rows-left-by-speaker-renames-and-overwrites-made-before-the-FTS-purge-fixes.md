---
id: TASK-46303
title: Repair the stale media_fts rows left by speaker renames and overwrites made before the FTS purge fixes
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - db
  - search
  - library
  - bug
  - follow-up
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`media_fts` is an external-content FTS5 table. Until TASK-38588 (b42955fa33, 2026-11-02), overwriting a Media row's title or content re-inserted the new values without first deleting the old ones, so words found only in the old text kept matching in Library search. Meeting speaker renames have the same gap: `Library/meeting_speaker_rename.py:390` on origin/dev 87e7233194 still calls `db._update_fts_media(conn, media_id, row["title"], new_content)` without `old_title`/`old_content`, so each rename adds the new speaker names and leaves the old ones searchable. PR #4123 (TASK-38615) passes the old values from now on.

Neither fix touches rows that are already damaged, and a later correct update cannot clean them: its FTS5 'delete' removes only the tokens of the values it is given, so the old tokens stay. Nothing in `tldw_chatbook/` runs `INSERT INTO media_fts(media_fts) VALUES('rebuild')`; ChaChaNotes rebuilds `flashcards_fts` and `character_cards_fts`, with no media equivalent. A user who renamed speakers, or whose media was overwritten before 2026-11-02, keeps getting search hits for names and words no longer in the item, and the FTS5 integrity-check (with the content comparison TASK-38588's test uses) fails on that database.

This is the same damage class as TASK-38588, so one repair covers both. TASK-21100 (moving the ChaChaNotes v46 `messages_fts` rebuild out of the version-bump transaction) is the precedent for rebuilding without stalling the first start.

Source: local review of PR #4123 (TASK-38615), 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 On a Media database holding stale rows from an old-style rename or overwrite, words only in the old text stop matching after the repair, and words in the current text still match
- [ ] #2 After the repair, the FTS5 integrity-check passes on that database
- [ ] #3 The repair runs once per database, not on every start
- [ ] #4 A large library's first start after the upgrade is not blocked by the repair: it runs off the startup path, or its cost is measured and within a budget the owner accepts
- [ ] #5 A test builds the damaged state with the pre-fix call shape, fails before the repair and passes after
<!-- AC:END -->
