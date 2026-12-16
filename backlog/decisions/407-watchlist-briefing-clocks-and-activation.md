# ADR-407 — Fixed daily times and rolling Watchlist briefings

**Proposed for implementation · 2026-12-16 · [TASK-47560](../tasks/task-47560%20-%20Guide-the-first-Watchlists-briefing-and-support-fixed-local-times-and-rolling-intervals.md)**

[Design](../../Docs/superpowers/specs/2026-12-16-watchlists-daily-briefing-design.md) · [Implementation plan](../../Docs/superpowers/plans/2026-12-16-watchlists-daily-briefing.md)

## Context

The user chose both a daily local time and an elapsed interval. These differ across daylight-saving changes, after missed runs and after manual generation. A successful reload says nothing about whether a provider can deliver text. Polling a source is a separate operation shared across Watchlists.

This extends [ADR-019](019-watchlist-scheduler-migration.md) and [ADR-323](323-daily-reports-surface-and-demo-seeding.md). The reader remains the default per [ADR-042](042-watchlists-reader-first-ia.md). [ADR-208](208-migration-sql-files-are-the-executed-source.md) governs migration.

## Decision

1. One local Watchlist has one optional generation schedule. Keep SubscriptionsDB authoritative. Keep the current SchedulerLoop, BriefingProjection, briefing job ID and generation handler. Watchlists owns editing, Settings the global gate, Schedules a read-only summary and link. Keep Library Reports derived. No remote worker, background daemon, email delivery or recurring speech pipeline.
2. Preserve the elapsed seconds and existing attempt-based anchor of every legacy interval, including custom values. Off stays off. Add a mutually exclusive local daily time with an explicit IANA zone. Store activation in UTC, a revision and the last admitted local date. Derive the kind from the stored fields. Never encode daily time as 86,400 seconds.
3. The daily schedule uses the first slot strictly after the confirmed change. Use the earlier instant of a repeated local minute, advance a missing minute to the first valid minute that date and skip missing dates. While the local runtime is available, allow one late attempt on the same local date. Skip earlier dates. Manual generation never moves a fixed slot. A failed or empty scheduled attempt consumes its slot. Show the named zone and these rules before confirming. These are proposed defaults for the selected two-mode feature.
4. Revalidate due state on dispatch. In one immediate transaction check revision, eligibility and source membership, win the existing generation claim and record the date. An overlapping manual claim leaves an unclaimed due occurrence pending. A crash after durable admission consumes the occurrence. Startup reconciliation surfaces the interruption. A user may explicitly try again. This limits duplicate spend without promising exactly-once delivery across a provider call.
5. The same pure clock supplies previews, jobs, commands and receipts. Require deliberate activation for a new or changed recurring schedule. Console keeps its existing explicit approval. A preview is read-only. Use a separately labeled action for a real first generation. The example-feeds path needs explicit consent before any side effect. Allow Off even when gates or provider setup prevent running.
6. New guided setup requires a named list, checked inputs and provider readiness. A healthy quiet feed can be scheduled with explicit acknowledgement. Separate saved configuration, effective runtime, last attempt and last written text. Keep active source polling independent when generation stops.

## Alternatives and consequences

- Translating an 08:00 request into an elapsed interval would drift after a clock change or manual run. Using the latest briefing row as a daily marker would conflate manual and scheduled work.
- A second reminder record would introduce two owners, divergent pause semantics and a second dispatch route. A summary link preserves discoverability with a single writer.
- Following the device on travel could silently change a recurring commitment. The confirmed named zone stays fixed until explicitly edited. Show a device-local equivalent when different.
- Replaying each missed day would issue surprising calls and could produce redundant reports. Same-date recovery favors timely news. Systems with missing time zone data must expose a repair path and keep interval mode usable.
- The schema advances from v3 on the reviewed branch. Older binaries reject newer stores. Preserve a pre-upgrade backup and use the global gate to stop dispatch during rollback. Never downgrade a live database in place.

## Phase 3 implementation · time zone data

Use Python's `zoneinfo` with the first-party `tzdata` package as its fallback
on installations without a system IANA database, including Windows. A numeric
offset cannot describe tomorrow's transition. If neither source can resolve
the saved zone, suspend that fixed schedule until repaired. Other clocks and
the Off action remain available.
