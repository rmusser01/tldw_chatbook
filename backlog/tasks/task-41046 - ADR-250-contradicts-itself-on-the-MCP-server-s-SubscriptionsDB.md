---
id: TASK-41046
title: "ADR-250 contradicts itself on the MCP server's SubscriptionsDB"
status: Done
created_date: 2026-11-15 02:03
assignee:
- '@claude'
updated_date: 2026-11-28 23:01
labels:
- follow-up
- architecture-review-2026-10-25
- architecture
- adr
- mcp
priority: low
references:
- backlog/decisions/250-application-services-bundle.md
- tldw_chatbook/MCP/local_server_tools.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR-250 contradicts itself on where the MCP server's read-only `SubscriptionsDB` (`MCP/local_server_tools.py:116`) belongs:
- **§2 rule 3** says that when a second composition root opens a database, it moves into the services bundle's `storage` "when that root migrates", and it names the MCP server's `SubscriptionsDB` as the one case.
- **§6** pins the exact `open_profile_storage(...)` signature, which has no subscriptions path.

TASK-36947.7 migrated the MCP root under §6 and left `SubscriptionsDB` opened directly. The owner question it raised on 2026-11-07 is still open. Until one rule wins, the next change to either root has two binding answers.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 ADR-250 states one rule for the MCP server's SubscriptionsDB and records the owner's decision
- [x] #2 The code follows that rule
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Owner ruling 2026-11-28: "Amend rule 3". Docs only.
1. Add a dated amendment section to `backlog/decisions/250-application-services-bundle.md` that quotes the ruling: the MCP server's read-only `SubscriptionsDB` is a named exception to §2 rule 3 and stays with `_LazyWatchlistsDBResolver` (`MCP/local_server_tools.py`), which the in-app Hub shares; §6's `open_profile_storage` signature is unchanged. Leave the accepted text as it is.
2. Confirm the code already follows that rule (the resolver opens it; no `ProfileStorage` field or opener carries it) and record the evidence. No code change.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Docs only, per the owner's 2026-11-28 ruling ("Amend rule 3").

- **ADR.** `backlog/decisions/250-application-services-bundle.md` gains a section, "Amendment 2026-11-28, owner decision ("Amend rule 3"; TASK-41046)". It sits after "Owner rulings" and quotes the option the owner chose. It names the MCP server's read-only `SubscriptionsDB` as the one exception to §2 rule 3: it stays with `_LazyWatchlistsDBResolver`, and §6's `open_profile_storage` signature is unchanged. The accepted text was not edited; the amendment says it governs where the two differ. The header's `Status:` line marks the amendment (review r1), as ADR-012, ADR-019 and ADR-033 do, and so does its row in `backlog/decisions/README.md`.
- **Correction to the plan.** The plan above paraphrases the ruling and says the in-app Hub "shares" the resolver. They share the class, not an instance: the standalone server's provider and each Hub provider handle hold their own.
- **AC#2, the code follows the rule. No change was needed.** At base cf788f548e:
  - `SubscriptionsDB(get_subscriptions_db_path(), read_only=True)` is constructed only in `_LazyWatchlistsDBResolver.__call__` (`MCP/local_server_tools.py:116`).
  - The standalone server's `build_server_local_provider` (:409) and the Hub's `_build_hub_local_provider_handle` (:256, held by `HubLocalProviderHandle`) each build a resolver. Both Hub builders, `build_hub_local_provider` (:318) and `build_hub_local_inspection_provider` (:335), go through that second one.
  - `ProfileStorage` has no subscriptions field, and `app_services.py` has no subscriptions opener. The only `SubscriptionsDB` in `app_services.py` is the TUI's `WatchlistsServices.subscriptions_db`, which rule 3 keeps in its feature slice.
- **Tests.** None: no test pins ADR-250's text (grep of `Tests/` and `scripts/`).
- **Files.** `backlog/decisions/250-application-services-bundle.md`, `backlog/decisions/README.md` and this task file.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
