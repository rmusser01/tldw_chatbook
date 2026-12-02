---
id: TASK-44458
title: Make the RAG configuration example disable automatic indexing when its documented
  switch is off
status: Done
created_date: 2026-12-02 18:05
priority: medium
references:
- tldw_chatbook/RAG_Search/rag_config_example.toml
- tldw_chatbook/RAG_Search/ingestion_indexing.py
- tldw_chatbook/RAG_Search/simplified/active_config.py
updated_date: 2026-12-02 19:08
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding LX-01 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

Copy the supplied example and set auto_index_new_content=false as named there, then reload configuration. The user can believe automatic background indexing is disabled while the live gate remains on. The advertised top-level modular-service flag and environment variable also lack current Python consumers.

Reached through The shipped example explicitly instructs users to copy its sections into config.toml. Active ingestion consults semantic_indexing_available → _indexing_enabled_in_config → get_cli_setting('AppRAGSearchConfig','rag').. Affected code is rag_config_example.toml [rag.indexing].auto_index_new_content; ingestion_indexing._indexing_enabled_in_config.

Evidence (measured). library-rag-example-result.json: the actual config loader and ingestion gate on isolated scratch TOML reported automatic_indexing_enabled=true for the complete example with its named switch set false. As a control, [AppRAGSearchConfig.rag.indexing] enabled=false yielded false. The actual canonical reader returned no indexing section for the sample. A repository-wide Python symbol search found no use_modular_service or USE_MODULAR_RAG consumer.

Smallest improvement. Provide a user-copyable example using the current configuration and active-profile contracts, including the real indexing kill switch; remove obsolete toggles or label them as historical. Exercise the published example against the real loader.

Related work. Searched active and archived tasks for rag_config_example.toml, root [rag], auto_index_new_content, USE_MODULAR_RAG, inactive settings and configuration examples. TASK-256 updated a fusion comment and TASK-252 removed old modules. TASK-502 covered runtime config resolution. No task repairs the public example’s indexing switch.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Starting from the shipped example, following its instructions to disable automatic indexing makes the real ingestion gate return false.
- [x] #2 Every example section or advertised feature toggle describes a recognized current application setting or the active profile workflow; a focused check guards the documented indexing behavior.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/288-invest-in-local-rag-mirroring-tldw-server.md. Exercise the shipped example with the actual gate, remove retired configuration and point tuning to its supported profile interface.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Replaced retired modular RAG settings with the actual ingestion gate and pointed index tuning to RAG Profiles. Wrote the shipped example to the temporary test configuration and reloaded it: enabled=false disabled the real automatic indexing gate. Targeted suite 6 passed. ADR-288 applies.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
