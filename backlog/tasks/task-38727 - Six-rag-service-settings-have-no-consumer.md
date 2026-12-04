---
id: TASK-38727
title: "Six [rag.service] settings have no consumer"
status: Done
assignee:
- '@claude'
created_date: 2026-11-04 02:52
updated_date: '2026-11-28 20:54'
labels:
- follow-up
- architecture-review-2026-10-25
- rag
priority: low
references:
- tldw_chatbook/RAG_Search/simplified/rag_service.py
- tldw_chatbook/RAG_Search/README_enhanced_services.md
dependencies:
- TASK-36945.3
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-36945.3 made rag_service read its `[rag.service]` table when used. Before that, the read used a key that never exists, so the whole table was dead. Six of the table's 20 entries are still read by nothing: CACHE_TIMEOUT_SECONDS, EMBEDDING_IDLE_TIMEOUT, MIN_SYSTEM_MEMORY_MB, MEMORY_PRESSURE_REDUCTION, EMBEDDING_PROGRESS_INTERVAL and DEFAULT_BATCH_SIZE. A user who sets them gets no effect.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each of the six entries is either read by the code it is meant to tune, with a test showing the setting takes effect, or removed from the table and any docs that mention it
- [x] #2 The rag_service tests show no new failures against dev
<!-- AC:END -->

## Implementation Plan

Coordinator ruling: delete over wiring when the criteria allow it, and AC#1 does.

1. Add a source-scan test beside the TASK-36945.3 use-time tests in `Tests/Local_Ingestion/test_ingest_import_weight.py` (on a PR lane): every `_RAG_SERVICE_CONSTANTS` entry must be read through `_rag_const("NAME")` or as a `rag_service.NAME` attribute. Show it red at base on exactly the six.
2. Delete the six rows. No docs, `.toml` or code outside the table mention their config keys. The separate hard-coded constants in `vector_store.py` and the indexing helpers stay as they are; they were never these settings.
3. Lower `rag_service.py`'s size-ratchet row by the same six lines in the same commit.
4. Run the rag_service tests against dev.

## Implementation Notes

I deleted the six dead rows, following the coordinator's ruling: delete rather than wire, which AC#1 allows. A new test stops the next dead row from slipping in.

- **What went.** `CACHE_TIMEOUT_SECONDS`, `EMBEDDING_IDLE_TIMEOUT`, `MIN_SYSTEM_MEMORY_MB`, `MEMORY_PRESSURE_REDUCTION`, `EMBEDDING_PROGRESS_INTERVAL` and `DEFAULT_BATCH_SIZE` are gone from `_RAG_SERVICE_CONSTANTS`, which now has 14 rows.
  - Nothing read them, either through `_rag_const` or as a `rag_service.NAME` attribute.
  - No doc, `.toml` or code outside the table names their config keys. `RAG_Search/README_enhanced_services.md` documents only `[rag.service].profile`.
  - The same-named hard-coded constants in `vector_store.py:52-53`, `indexing_helpers.py:30` and `enhanced_indexing_helpers.py:34` stay as they are. They never read these settings, so removing the rows changes no behaviour.
- **Guard.** `Tests/Local_Ingestion/test_ingest_import_weight.py::test_every_rag_service_setting_has_a_reader` sits beside the TASK-36945.3 use-time tests, and that file is on a PR lane. It parses the table with `ast` and requires every name to be read through `_rag_const("NAME")` or as a `rag_service.NAME` attribute. A same-named constant elsewhere does not count. Red at base, naming exactly the six; green after.
- **Ratchet.** `rag_service.py` is 4605 -> 4599 lines. Its row in `Tests/Architecture/test_module_size_ratchet.py` drops to 4599 in the same commit, and the file passes (214 passed, together with the guard).
- **AC#2, against dev cf788f548e (run.sh, `-n 4`).** I ran the same file set at head and at base: `Tests/Local_Ingestion/test_ingest_import_weight.py`, `Tests/RAG/simplified`, four `Tests/RAG` files, `Tests/RAG_Search`, two Library rag files and `Tests/test_config_hot_reload.py`.
  - Head: 914 passed and 194 failed, plus 2 errors.
  - Base: 913 passed and 194 failed, plus 2 errors.
  - The failing ids are identical; about 188 of the 196 stop on `RecoveryRequired: raw_source_selection_changed`. The one extra pass at head is the new guard.
  - Unmasked A/B: with `@private_profile_test` temporarily on 49 of them (`test_rag_service_basic.py`, store errors, search signature, scope filtering, fusion knobs), 46 passed and 3 failed on each side, with the same ids. Sync tests that call `asyncio.run` also needed a thread wrapper. The other 147 were not unmasked.
- **Files:** `tldw_chatbook/RAG_Search/simplified/rag_service.py`, `Tests/Architecture/test_module_size_ratchet.py`, `Tests/Local_Ingestion/test_ingest_import_weight.py`.
