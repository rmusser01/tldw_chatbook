---
id: TASK-44324
title: Give credential-bearing legacy site configurations a working save and reopen
  contract
status: Done
created_date: 2026-12-02 17:26
priority: low
references:
- tldw_chatbook/Subscriptions/site_config_manager.py
- tldw_chatbook/Subscriptions/web_scraping_pipelines.py
- tldw_chatbook/Utils/config_encryption.py
assignee:
- '@codex'
updated_date: 2026-12-02 20:03
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding SUB-01 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Save a site configuration containing any nonempty credential or cookie string through the shipped service. A configured legacy caller cannot save the new credentials. The current native Watchlists route uses a separate monitor, and its retired site-settings screen has no live UI route.

Reached through Shipped BaseScrapingPipeline → SiteConfigManager.save_config/get_config; also directly callable through the site-config service. Affected code is SiteConfigManager._save_config, _encrypt_dict and _decrypt_dict against ConfigEncryption.encrypt_value/decrypt_value.

Evidence (measured). In a disposable real subscriptions DB a no-credentials save returned True. The same object with a synthetic credential returned False, leaving only the original saved row. The encryption calls omit the required password. The reader also catches its corresponding decrypt error. No secret values are needed to reproduce the result.

Smallest improvement. Give the still-supported service an explicit encryption-owner contract, or explicitly retire the unserved credential capability and return an actionable unsupported result.

Related work. Searched SiteConfigManager, encryption helpers and the legacy scraper path. TASK-16865 retired the old UI; TASK-896 relocated the schema. Neither fixes the shipped service method.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A supported credential-bearing configuration can save and reopen through the public service with correct values, or its unsupported capability is reported explicitly to its caller.
- [x] #2 No plaintext credential is persisted or logged, and a failed update preserves the previously stored configuration.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Use the unlocked configuration owner to encrypt site fields. Preserve existing rows on read or write refusal, use the established authenticated ciphertext format, and verify the public service across lock, reopen and export.

ADR required: yes
ADR path: backlog/decisions/372-site-config-session-credentials.md
Reason: Site configuration now explicitly shares the session credential lifecycle and the backup-recognized enc: representation.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR-372 links SiteConfigManager to the unlocked configuration session and the existing enc: format. Auth values, cookies and private custom headers survived close/reopen. Lock, a wrong password and a credential-clearing update preserved the exact original row. The export retained the public Accept header and omitted protected fields. Five real SQLite tests passed, including three-manager, pre-existing database and public preset controls. The scoped Ruff ratchet passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
