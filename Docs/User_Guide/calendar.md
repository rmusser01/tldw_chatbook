# Calendar — Agenda and Week view over events, tasks, and scheduled runs

The Calendar destination (nav strip: **Calendar**, or **F10**; command palette:
"calendar" / "agenda" / "week" / "events" / "caldav") presents a unified
Agenda and Week schedule across:

- **Local Calendar store** (`tldw_chatbook_calendar.db`) — local events, tasks,
  recurrence rules, tags, links, and reminder projections created offline or
  for local-only planning.
- **Projected Scheduled Tasks** — active local reminders and automation
  definitions from [Schedules](schedules.md), surfaced read-only in the calendar
  stream with deep-link navigation (`o`) straight to the owning schedule row.
- **Connected server & CalDAV calendars** — when connected to a `tldw_server`
  backend, Calendar displays server calendars, memberships, and linked external
  CalDAV accounts/bindings alongside read-only provenance badges.

## Layout & panes

- **Header strip** — active source badge (`Local` or `Server`), Agenda / Week /
  Sync mode controls (`1` / `2` / `3`), date range label, and quick actions.
- **Left filter rail** — calendar checkboxes, item kind filters (event / task),
  tag filters, and search; toggleable (`f`) and auto-collapsed on narrow terminals.
- **Main pane** — Agenda chronological list, 7-day Week column strip, or
  Server CalDAV Sync account/binding manager.
- **Right inspector** — full detail for the selected occurrence, source/provenance
  badges, tags/annotations, linked targets, and primary actions (toggleable with `i`).

## Getting there

- Press **F10** from anywhere (works even while a text field has focus).
- Click **F10 Calendar** in the top navigation bar (or open **More ▾** on narrow
  windows).
- Press **Ctrl+P** → "Tab Navigation: Switch to Calendar".

## Keys & actions

Calendar uses single-letter htop-style bindings (ADR-299) inside the screen:

| Key | Action |
|---|---|
| `j` / `↓` | Move to the next item in the active view |
| `k` / `↑` | Move to the previous item in the active view |
| `h` / `←` | Move to the previous day column (Week view) |
| `l` / `→` | Move to the next day column (Week view) |
| `[` / `]` | Move to the previous / next date window |
| `g` | Jump to today |
| `1` / `2` / `3` | Switch to Agenda (`1`), Week (`2`), or Sync (`3`) view |
| `f` | Toggle the left filter rail |
| `i` | Toggle the right item inspector |
| `/` | Focus the search filter |
| `r` | Refresh calendar items and projections |
| `s` | Switch between Local and Server view scopes (when server is configured) |
| `n` | Create a new calendar item (event or task) |
| `c` | Create a new calendar in the active mode (local or server) |
| `e` | Edit the selected local item |
| `d` | Delete the selected local item (with confirmation) |
| `y` | Copy the selected item to a local calendar |
| `a` | Add an annotation to the selected item |
| `t` | Edit local tags on the selected local or provider item |
| `u` | Manage links on the selected local or provider item |
| `m` | Create a reminder schedule from the selected item |
| `o` | Open the linked internal target (Schedules, Library note/media, or Console conversation) |
| `Esc` | Return focus to the active main pane |
