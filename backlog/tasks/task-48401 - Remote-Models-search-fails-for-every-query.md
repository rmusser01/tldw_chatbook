---
id: TASK-48401
title: Remote Models search fails for every query
status: Done
assignee:
  - '@claude'
created_date: '2026-12-22 18:35'
updated_date: '2026-12-22 18:35'
labels:
  - models
  - bug
dependencies:
  - TASK-48371
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Every free-text search in Remote Models ends with "This repository cannot be safely inspected." Hugging Face no longer includes the access-gating field in its default search response, and one entry without it makes the app refuse the whole response. Found while checking TASK-48371 live.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A free-text search lists matching repositories with their access, gating, downloads, likes and update date.
- [x] #2 A search still makes one metadata request, with the same result limit and size bound.
- [x] #3 An entry that cannot be used is left out without hiding the others.
- [x] #4 A response with no usable entry is reported as a failed search, not as "no matching repositories", and the message does not blame a repository.
- [x] #5 A repository whose name is within Hugging Face's own 96-character limit is listed and can be opened, even when the full ID is longer.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
Reason: same endpoint and trust boundary; only the requested fields change.

1. Ask for the fields the parser reads, by name, and read the repository from `id`.
2. Leave out unusable entries; fail when none is usable.
3. Give a failed search its own message.
4. Test against the current response shape and check a live search in the app.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Remote Models search returns results again.

- The search request names the fields the parser reads (`expand[]`) instead of relying on Hugging Face's defaults, which on 2026-12-22 had no `gated` or `lastModified`. A response of 50 results is about 10 KB, against 30 KB before and up to 150 KB with `full=true`. With `expand[]` the repository comes as `id`; `modelId` is not returned.
- An unusable entry is left out. A response where every entry is unusable still fails, so another format change shows as an error rather than as "no matching repositories".
- A failed search says the results could not be read and suggests an exact ID, instead of "This repository cannot be safely inspected."
- The 96-character limit now applies to the owner and the name separately, as Hugging Face does. Applied to the whole ID, it hid real repositories, some with over a million downloads, and refused their pasted IDs.

Local code review findings: the length limit and one host-screen test that pinned the old URL, both fixed. Not done: logging how many entries were left out. The length limit was the only cause seen in live results, and a response with nothing usable already fails visibly.

Second review, 2026-12-23: with the longer IDs now allowed, the 160-character variant label, which becomes the Installed title, could lose the whole file name. The repository part is now cut at 96 characters. Labels for IDs that already worked are unchanged, because a stored label must match on reinstall.

Verified 2026-12-22 in the real app on a scratch profile: "smollm3 gguf" lists results with access, counts and dates; a result opens; the Recommended Models cards come back; an install started from a search result opens its review (cancelled, nothing downloaded).

Files: `Model_Artifacts/remote_huggingface.py`, `UI/Screens/model_remote_view.py`, `Tests/Model_Artifacts/test_remote_huggingface.py`, `Tests/UI/test_model_remote_view.py`, `Tests/UI/test_model_remote_recommended.py`, `Tests/UI/test_llm_screen_lab_adoption.py`.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
