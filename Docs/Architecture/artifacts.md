# Artifacts

This document describes the Artifacts surface: a top-level destination that was **retired into Library** (ADR-172), the composite catalog that reads existing owners without owning storage, kept briefings, and Daily Reports. Four surfaces show artifact content today, and the Console lists the Chatbook artifacts of the current conversation.

## Route retirement (the current shape)

- `screen_registry._SCREEN_ALIASES` maps `"artifacts"` → `"library"`; no `ScreenRoute` exists for artifacts. The shell route map resolves `"artifacts"` to Library while preserving the public route name.
- `ARTIFACTS_COMPATIBILITY_SHORTCUT = "ctrl+6"` is a retained hotkey for the retired route, outside permanent navigation (there is no ctrl+6 slot in the destination shortcut walk); the palette still offers "Open Artifacts".
- `UI/Screens/artifacts_screen.py` (`ArtifactsScreen`) still exists but is **unrouted** — zero instantiations in app code. It survives as a test fixture and as a static-helper donor (its chatbook-console-launch builder is imported by the Library artifacts controller). Any doc claiming the screen is reachable by navigation is wrong: `NavigateToScreen("artifacts")` lands on `LibraryScreen`.
- The `chatbooks` route is a **separate** ZIP-pack manager route under Library, not part of this retirement.

## Where Artifacts surface today

1. **Library Artifacts browse (canonical)** — `UI/Library_Modules/library_artifacts_controller.py` + `Widgets/Library/library_artifacts_widgets.py` / reader shell; rail rows `artifacts-all/-reports/-chatbooks/-dreams` under an Artifacts section, with an `artifacts_open` preference.
2. **The catalog composite read** — `Library/library_artifacts_catalog.py::LibraryArtifactsCatalog` composes existing owners without owning storage: the chatbook registry's artifact snapshot, the live reports snapshot from SubscriptionsDB, kept reports from ChaChaNotes (`kept_briefings`), and the dreams artifact snapshot. Views `all|reports|chatbooks|dreams` plus a Kept filter; `ArtifactReadError` ensures an owner failure never renders as "empty".
3. **Watchlists → Briefings** (key **6**) shows the selected local Watchlist’s attempts, text and citations. The navigation context keeps `section="artifacts"` and accepts a briefing ID.
4. **Home** — the newest chatbook artifact appears as an active row (older ones as recent), with open-details routing to the artifacts alias and an "Open Chatbook in Console" handoff staged through the pending-handoff store (`local:chatbook:` prefix).

The Console Inspector's **Outputs** section is a fifth reader, but shows no artifact content. It lists the Chatbook artifacts whose `metadata.conversation_id` equals the current conversation (`artifact_read_snapshot().records_for_conversation()`), beside notes, Canvases, images, videos and changed files. It is read-only and stores nothing; `LibraryArtifactsCatalog` is not involved. See [console.md](./console.md#inspector-outputs-section-adr-436).

## Daily Reports (the read model, ADR-323)

A Daily Report is a briefing. `Subscriptions/daily_reports_view.py`
derives rows from the briefing, script and audio tables in SubscriptionsDB
v4. `list_recent_reports` normalizes timestamps and includes status, so a
newer empty or failed attempt can appear alongside the last completed text.
**Schedules → Library Reports** navigates to `mode="artifacts-reports"`.
**Watchlists → Briefings → Open latest** selects the last written text
for a single Watchlist.

Feed checks collect items. A manual request, a daily time in a named zone
or a rolling interval can generate text from those items. Only the two
recurring modes require the global `briefing_schedules_enabled` switch.
[Timing and activation](subscriptions-watchlists.md#briefing-schedules)
belong to Watchlists. Reading a report cannot start a model call.
**Create audio script** is a separate action for completed text.

**Kept briefings** use `Subscriptions/briefing_keep.py::keep_briefing`
to copy a completed briefing and its scripts into ChaChaNotes, where they
survive Watchlist deletion. `KeepRefused` precedes any write. Conflict
handling makes the copy idempotent on `source_briefing_id`. The catalog
gives live and kept reports separate identities, so totals can include
both copies. The kept badge needs a cross-database lookup.

The example flow (`daily_report_demo.py`) shares consent between Watchlists
and Library Reports. After confirmation it can install a persistent Daily
Brief Watchlist, hourly RSS checks, a preset and a rolling 24-hour schedule.
The first run can also create a script and audio with configured voices.
Future scheduled runs generate text only.

## Dataflow

1. Scheduled or manual briefing completes (see [subscriptions-watchlists.md](./subscriptions-watchlists.md)); scheduled completions attempt an automatic Keep and dispatch a policy-gated `category="briefing"` notification.
2. Library Artifacts browse queries the catalog; the catalog fans out to its owners (chatbook registry, SubscriptionsDB, ChaChaNotes kept tables, dreams snapshot) and merges bounded pages.
3. **Watchlists → Briefings** lists the same live results per Watchlist. **Keep** writes a copy on request.
4. Home surfaces the newest chatbook artifact as an active-work row with console/open-details handoffs.

The request-owned Chatbook snapshot ranks matching metadata by lightweight
order keys. It constructs summaries and their revision digests for the
requested window or exact selected record.

## Governing decisions

ADR-172 (`172-library-artifacts-browse-and-navigation.md` — note: its written status line says "implementation pending", but the route alias, Library sections, and catalog are demonstrably implemented; the ADR lags the code), ADR-323 (`323-daily-reports-surface-and-demo-seeding.md`), ADR-123 (artifact share web export), ADR-015 (Artifacts was the fifth destination pre-172), ADR-322 (no second universal artifact DB), ADR-436 (Console Outputs is a read projection over existing owners). Specs: `2026-08-01-kept-briefings-design.md`, `2026-08-29-daily-reports-demo-design.md` (under `Docs/superpowers/specs/`).

## Verified gotchas

1. `NavigateToScreen("artifacts")` resolves to Library — the old screen class is unreachable.
2. Cross-DB kept lookups are per-row, not joins.
3. The retired screen's dreams modals are reused by the Library artifacts controller — the file is not dead code, just dead UI.

## Related docs

- [subscriptions-watchlists.md](./subscriptions-watchlists.md) — briefing production
- [library-shell.md](./library-shell.md) — the host destination
- [home.md](./home.md) — artifact rows in active work
- [console.md](./console.md) — the Outputs section of the current conversation
