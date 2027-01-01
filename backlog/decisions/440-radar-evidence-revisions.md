# ADR-440 — Research Radar evidence revisions and current claims

Renumbered from ADR-419 to ADR-440 on 2027-01-01 during the rebase of PR #4323. The [Console permission floor](419-console-one-way-door-permission-floor.md) dated 2026-12-14 keeps ADR-419. Earlier Radar commits use the original number.

Adopted 2026-12-20 for TASK-48016 through TASK-48020. Extends [ADR-433](433-research-radar-source-ownership.md) under [ADR-208](208-migration-sql-files-are-the-executed-source.md).

## Decision

Keep the existing provider aliases and reader identity. SubscriptionsDB v9 stores source-owned retrieval receipts linked to the reader item, with a normalized title and abstract fingerprint, original text, URL, provider key, version and time. A content change on the supplying record updates the current input while preserving previous evidence and reader decisions. Link cleanup and late DOI assignment preserve the analysis key. Legacy evidence stays unknown until observed. Use the same additive SQL for native upgrade and recovery.

Check explicit notices and superseding versions at prompt assembly and again in the publication transaction. Withhold a generated narrative if the evidence changed while the model ran. Display warnings on reopening old reports and keep the stored historical text. A correction or retraction names a public identifier, so it warns about that paper in every local watch, while each event row stays owned by the watch that observed it (TASK-48216). Use the existing job key and reservations. Reauthorizing the displayed route and limits explicitly admits stale revisions. Retain completed rows. Count admitted keys and completions over the same hour and disclose unadmitted work.

Bind pair decisions to the comparison rules as well as the quoted evidence. Without comparable populations and intervention context, withhold directional suggestions. Human review remains authoritative.

## Alternatives and consequences

A provider identity hash cannot detect changed claims under a stable identifier. The sibling server's Research discovery identity and synthesis markers remain server-owned. Neither server credentials nor local judgments cross that boundary. Replacing a prior receipt would lose the evidentiary history. Private receipts increase local storage and cascade with their source. Checks that find the same evidence keep only the first and latest receipt of that stretch (TASK-48216), since each receipt holds the abstract. Requiring renewed approval for changed paid inputs can delay fresh analysis.
