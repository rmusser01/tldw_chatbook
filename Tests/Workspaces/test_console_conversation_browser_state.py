"""Pure tests for the Default/unassigned Console Conversations projection."""

from __future__ import annotations

from datetime import datetime, timezone

from tldw_chatbook.Workspaces.conversation_browser_state import (
    CONSOLE_CONVERSATION_BROWSER_GROUP_ROW_LIMIT,
    CONSOLE_CONVERSATION_BROWSER_ROW_HEIGHT,
    CONSOLE_RAIL_SECTION_MIN_BUDGET_LINES,
    DATE_BUCKET_OLDER,
    DATE_BUCKET_THIS_WEEK,
    DATE_BUCKET_TODAY,
    DATE_BUCKET_YESTERDAY,
    ConsoleConversationBrowserInputRow,
    build_console_conversation_browser_state,
    console_conversation_browser_group_row_limit,
    console_conversation_date_bucket,
    console_conversation_date_dividers,
    console_persisted_row_updated_sort,
    console_rail_section_height_budget,
    format_console_relative_age,
    overlay_console_conversation_markers,
)
from tldw_chatbook.Workspaces.models import DEFAULT_WORKSPACE_ID


def _row(
    key: str,
    title: str,
    *,
    workspace_id: str | None = DEFAULT_WORKSPACE_ID,
    scope_type: str = "workspace",
    workspace_label: str = "Chats",
    starred: bool = False,
    selected: bool = False,
    source_kind: str = "persisted",
    updated_sort: str = "",
    updated_label: str = "",
    run_marker: str = "",
    icon: str = "",
    color: str = "",
    character_id: str | None = None,
    character_label: str = "",
) -> ConsoleConversationBrowserInputRow:
    return ConsoleConversationBrowserInputRow(
        row_key=key,
        conversation_id=None if key.startswith("native:") else key,
        native_session_id=key.removeprefix("native:")
        if key.startswith("native:")
        else None,
        title=title,
        scope_type=scope_type,
        workspace_id=workspace_id,
        workspace_label=workspace_label,
        status="active" if selected else "workspace-thread",
        updated_label=updated_label,
        selected=selected,
        starred=starred,
        star_enabled=not key.startswith("native:"),
        source_kind=source_kind,
        updated_sort=updated_sort,
        run_marker=run_marker,
        icon=icon,
        color=color,
        character_id=character_id,
        character_label=character_label,
    )


def _chats(state):
    assert [section.section_id for section in state.sections] == ["chats"]
    return state.sections[0]


def test_section_budget_defaults_to_the_historical_ceiling_without_a_measurement():
    assert (
        console_rail_section_height_budget(None)
        == CONSOLE_RAIL_SECTION_MIN_BUDGET_LINES
    )
    assert (
        console_rail_section_height_budget(0) == CONSOLE_RAIL_SECTION_MIN_BUDGET_LINES
    )
    assert (
        console_rail_section_height_budget(-5) == CONSOLE_RAIL_SECTION_MIN_BUDGET_LINES
    )


def test_section_budget_splits_a_tall_rail_evenly_between_peer_sections():
    # 200 available lines: the Workspaces and Conversations sections each
    # get half the rail as their growth ceiling.
    assert console_rail_section_height_budget(200) == 100
    assert console_rail_section_height_budget(120) == 60
    # A 40-line rail halves below the historical ceiling: unchanged.
    assert (
        console_rail_section_height_budget(40) == CONSOLE_RAIL_SECTION_MIN_BUDGET_LINES
    )


def test_group_row_limit_defaults_to_the_historical_cap_without_a_measurement():
    assert (
        console_conversation_browser_group_row_limit(None)
        == CONSOLE_CONVERSATION_BROWSER_GROUP_ROW_LIMIT
    )
    assert (
        console_conversation_browser_group_row_limit(0)
        == CONSOLE_CONVERSATION_BROWSER_GROUP_ROW_LIMIT
    )
    assert (
        console_conversation_browser_group_row_limit(-5)
        == CONSOLE_CONVERSATION_BROWSER_GROUP_ROW_LIMIT
    )


def test_group_row_limit_keeps_the_default_on_short_rails():
    # A 40-line rail keeps the historical 20-line budget; after the tray's
    # fixed chrome that is 4 rows, below the 12-row floor: short terminals
    # are unchanged from the pre-adaptive behaviour.
    assert (
        console_conversation_browser_group_row_limit(40)
        == CONSOLE_CONVERSATION_BROWSER_GROUP_ROW_LIMIT
    )


def test_group_row_limit_scales_a_tall_rail_to_the_chats_share():
    # 200 available lines: the Chats budget is half the rail (100 lines),
    # and after the fixed chrome the visible-row cap is (100 - 8) // 3 = 30
    # rows -- the list fills its half of the rail alongside the Workspaces
    # section's half.
    budget = console_rail_section_height_budget(200)
    assert budget == 100
    assert (
        console_conversation_browser_group_row_limit(200)
        == (budget - 8) // CONSOLE_CONVERSATION_BROWSER_ROW_HEIGHT
        == 30
    )


def test_group_row_limit_grows_monotonically_with_available_height():
    limits = [
        console_conversation_browser_group_row_limit(height)
        for height in (None, 24, 48, 120, 200, 400)
    ]
    assert limits == sorted(limits)
    assert console_conversation_browser_group_row_limit(400) > (
        console_conversation_browser_group_row_limit(120)
    )


def test_flat_projection_excludes_named_workspaces_and_starred_aggregate() -> None:
    state = build_console_conversation_browser_state(
        rows=(
            _row(
                "named", "Named", workspace_id="ws-a", workspace_label="A", starred=True
            ),
            _row("default", "Default", starred=True),
            _row("global", "Global", workspace_id=None, scope_type="global"),
        ),
        active_workspace_id="ws-a",
    )

    chats = _chats(state)
    assert [row.conversation_id for row in chats.rows] == ["default", "global"]
    assert chats.count == 2


def test_starred_is_a_property_and_sorts_first_then_by_recency() -> None:
    state = build_console_conversation_browser_state(
        rows=(
            _row("new", "New", updated_sort="2026-08-22"),
            _row("star-old", "Star old", starred=True, updated_sort="2026-08-01"),
            _row("star-new", "Star new", starred=True, updated_sort="2026-08-20"),
            _row("old", "Old", updated_sort="2026-08-02"),
        ),
        active_workspace_id=None,
    )

    assert [row.conversation_id for row in _chats(state).rows] == [
        "star-new",
        "star-old",
        "new",
        "old",
    ]


def test_duplicate_stable_ids_are_materialized_once() -> None:
    state = build_console_conversation_browser_state(
        rows=(
            _row("same", "First", starred=True),
            _row("same", "Duplicate", starred=True),
        ),
        active_workspace_id=None,
    )

    assert [(row.conversation_id, row.title) for row in _chats(state).rows] == [
        ("same", "First")
    ]


def test_query_matches_only_flat_scope_and_reports_service_total() -> None:
    state = build_console_conversation_browser_state(
        rows=(
            _row("default", "Needle"),
            _row("named", "Needle named", workspace_id="ws-a", workspace_label="A"),
        ),
        active_workspace_id="ws-a",
        query="needle",
        result_total_count=7,
    )

    assert [row.conversation_id for row in _chats(state).rows] == ["default"]
    assert state.result_total_count == 7
    assert state.status_copy == "7 matches. Showing 1 of 7"


def test_query_keeps_the_users_raw_text_and_matches_case_insensitively() -> None:
    """TASK-33622.6 AC#2: the state carries what the user typed, not a lowercase copy.

    A tray that is rebuilt from this state seeds its filter input from
    ``query``. Storing the stripped, lowercased form made 'OK' read back as
    'ok' (and dropped a trailing space the user was about to type past).
    Matching still ignores case and surrounding whitespace.
    """
    state = build_console_conversation_browser_state(
        rows=(_row("ok", "OK 9 rollout"), _row("other", "Unrelated")),
        active_workspace_id=None,
        query="OK ",
    )

    assert state.query == "OK "
    assert [row.conversation_id for row in _chats(state).rows] == ["ok"]
    assert state.status_copy == "1 match"


def test_query_matches_titles_only() -> None:
    """TASK-33622.6 AC#4 (owner decision 2026-10-27): the filter matches titles.

    'Filter visible titles' used to match workspace labels, status words and
    scope copy too ('chats' matched every row through "default workspace
    chats"), while the database counted message content. The rows and the
    count now follow one rule: the title.
    """
    rows = (
        _row("plan", "Rollout plan"),
        _row("chats", "Group chats recap"),
    )
    by_scope = build_console_conversation_browser_state(
        rows=rows, active_workspace_id=None, query="workspace"
    )
    by_title = build_console_conversation_browser_state(
        rows=rows, active_workspace_id=None, query="chats"
    )

    assert _chats(by_scope).rows == ()
    assert by_scope.status_copy == "0 matches"
    assert [row.conversation_id for row in _chats(by_title).rows] == ["chats"]
    assert by_title.status_copy == "1 match"


def test_title_matcher_is_a_case_insensitive_literal_substring() -> None:
    from tldw_chatbook.Workspaces.conversation_browser_state import (
        console_conversation_title_matches_query,
    )

    assert console_conversation_title_matches_query("OK 9 rollout", " ok ")
    assert console_conversation_title_matches_query("a_b plan", "a_b")
    assert not console_conversation_title_matches_query("axb plan", "a_b")
    assert not console_conversation_title_matches_query("Rollout", "Default")
    assert console_conversation_title_matches_query("anything", "   ")


def test_literal_title_and_selected_run_marker_are_preserved() -> None:
    title = "[bold]你好[/bold] 🧭"
    state = build_console_conversation_browser_state(
        rows=(_row("selected", title, selected=True, run_marker="◆"),),
        active_workspace_id=None,
    )

    row = _chats(state).rows[0]
    assert row.title == title
    assert row.selected is True
    assert row.run_marker == "◆"
    assert state.selected_summary == title


def test_marker_overlay_reuses_unrelated_rows() -> None:
    target = _row("target", "Target")
    cleared = _row("cleared", "Cleared", run_marker="✗")
    unrelated = _row("unrelated", "Unrelated", run_marker="✓")

    rows = overlay_console_conversation_markers(
        (target, cleared, unrelated),
        starred_ids=("target",),
        selected_conversation_id="target",
        run_markers={"target": "◆", "cleared": ""},
    )

    assert (rows[0].starred, rows[0].selected, rows[0].run_marker) == (
        True,
        True,
        "◆",
    )
    assert rows[1].run_marker == ""
    assert rows[2] is unrelated


def test_flat_cap_reports_hidden_rows_and_marker_without_duplicates() -> None:
    state = build_console_conversation_browser_state(
        rows=(
            _row("one", "One", updated_sort="3"),
            _row("two", "Two", updated_sort="2"),
            _row("three", "Three", updated_sort="1", run_marker="◆"),
        ),
        active_workspace_id=None,
        group_row_limit=2,
    )

    chats = _chats(state)
    assert [row.conversation_id for row in chats.rows] == ["one", "two"]
    assert chats.hidden_count == 1
    assert chats.capped_run_marker == "◆"
    assert state.status_copy == "1 more conversation — search with Ctrl+K"


def test_empty_copy_points_named_workspace_users_to_workspaces() -> None:
    state = build_console_conversation_browser_state(
        rows=(_row("named", "Named", workspace_id="ws-a", workspace_label="A"),),
        active_workspace_id="ws-a",
    )

    chats = _chats(state)
    assert chats.count == 0
    assert chats.collapsed is True
    assert "Workspaces" in chats.empty_copy


def test_builder_fills_and_preserves_updated_labels() -> None:
    now = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
    generated = build_console_conversation_browser_state(
        rows=(_row("a", "A", updated_sort="2026-06-01T11:00:00+00:00"),),
        active_workspace_id=None,
        now=now,
    )
    supplied = build_console_conversation_browser_state(
        rows=(
            _row(
                "b",
                "B",
                updated_sort="2026-06-01T11:00:00+00:00",
                updated_label="recent",
            ),
        ),
        active_workspace_id=None,
        now=now,
    )

    assert _chats(generated).rows[0].updated_label == "1h"
    assert _chats(supplied).rows[0].updated_label == "recent"


def test_format_console_relative_age_buckets_and_bad_input() -> None:
    now = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)

    assert format_console_relative_age("2026-06-01T11:58:00Z", now=now) == "2m"
    assert format_console_relative_age("2026-06-01T10:00:00Z", now=now) == "2h"
    assert format_console_relative_age("2026-05-29T12:00:00Z", now=now) == "3d"
    assert format_console_relative_age("not-a-time", now=now) == ""


def test_persisted_updated_sort_uses_activity_fallback_chain() -> None:
    assert (
        console_persisted_row_updated_sort(
            {
                "updated_at": "explicit",
                "last_modified": "modified",
                "created_at": "created",
            }
        )
        == "explicit"
    )
    assert (
        console_persisted_row_updated_sort(
            {"last_modified": "modified", "created_at": "created"}
        )
        == "modified"
    )
    assert console_persisted_row_updated_sort({"created_at": "created"}) == "created"
    assert console_persisted_row_updated_sort({}) == ""


def _all_browser_rows(state):
    for section in state.sections:
        yield from section.rows
        for group in section.groups:
            yield from group.rows


def test_browser_rows_carry_icon_and_color():
    """task-31207: an input row's icon/color survive the builder unchanged."""
    state = build_console_conversation_browser_state(
        rows=(
            _row("conv-icon", "Lab chat", icon="🧪", color="#f87171"),
            _row("conv-plain", "Plain chat"),
        ),
        active_workspace_id="ws-a",
    )
    by_key = {row.row_key: row for row in _all_browser_rows(state)}
    assert by_key["conv-icon"].icon == "🧪"
    assert by_key["conv-icon"].color == "#f87171"
    assert by_key["conv-plain"].icon == ""
    assert by_key["conv-plain"].color == ""


def test_browser_row_icon_color_defaults_are_empty_strings():
    """task-31207: rows built without appearance render exactly as before."""
    state = build_console_conversation_browser_state(
        rows=(_row("conv-defaults", "Any chat"),),
        active_workspace_id="ws-a",
    )
    (row,) = list(_all_browser_rows(state))
    assert row.icon == ""
    assert row.color == ""


def test_browser_row_appearance_participates_in_equality():
    """task-31207: icon/color are part of row value equality, so the tray's
    structural recompose guard (TASK-15454) repaints on an appearance change
    instead of skipping as a no-op."""
    base = _row("conv-eq", "Same title")
    recolored = _row("conv-eq", "Same title", color="#22d3ee")
    assert base != recolored


# -- Character-chat exclusion (TASK-32309) -------------------------------------


def _character_row(
    key: str,
    title: str,
    *,
    character_id: str = "7",
    **kwargs,
) -> ConsoleConversationBrowserInputRow:
    kwargs.setdefault("scope_type", "global")
    kwargs.setdefault("workspace_id", None)
    kwargs.setdefault("workspace_label", "")
    return _row(
        key,
        title,
        character_id=character_id,
        character_label="Detective Vale",
        **kwargs,
    )


def test_flat_chats_lane_excludes_character_conversations():
    """TASK-32309: global character conversations leave the flat Chats lane.

    The Character section owns them; the flat Conversations list must show
    only non-character Default/unassigned rows (the same
    one-owner-per-conversation rule the workspace Tree already follows).
    """
    state = build_console_conversation_browser_state(
        rows=(
            _character_row("conv-c1", "Locket case"),
            _row(
                "conv-g1",
                "Plain global chat",
                scope_type="global",
                workspace_id=None,
                workspace_label="",
            ),
        ),
        active_workspace_id=None,
    )

    assert [row.row_key for row in _chats(state).rows] == ["conv-g1"]


def test_default_workspace_character_rows_leave_the_flat_lane():
    """A Default-workspace character conversation is also owned by Character."""
    state = build_console_conversation_browser_state(
        rows=(
            _character_row(
                "conv-c2",
                "Default-scoped character chat",
                workspace_id=DEFAULT_WORKSPACE_ID,
                workspace_label="Chats",
            ),
        ),
        active_workspace_id=None,
    )

    assert _chats(state).rows == ()


def test_character_row_identity_survives_normalization():
    """A starred character row keeps its character identity for its owner lane.

    TASK-32309: the marks overlay (`overlay_console_conversation_markers`)
    re-derives rows from the flat lane's prepared rows, so a starred
    character conversation must keep its character identity through the
    builder even while the flat section itself stays empty.
    """
    starred_overlay = overlay_console_conversation_markers(
        (
            _character_row("conv-c3", "Cold case"),
            _row(
                "conv-g1",
                "Plain global chat",
                scope_type="global",
                workspace_id=None,
                workspace_label="",
            ),
        ),
        starred_ids=("conv-c3",),
        selected_conversation_id=None,
        run_markers={},
    )
    by_key = {row.row_key: row for row in starred_overlay}
    assert by_key["conv-c3"].starred is True
    assert by_key["conv-c3"].character_id == "7"
    assert by_key["conv-c3"].character_label == "Detective Vale"
    assert by_key["conv-g1"].character_id is None

    state = build_console_conversation_browser_state(
        rows=(_character_row("conv-c3", "Cold case", starred=True),),
        active_workspace_id=None,
    )
    assert _chats(state).rows == ()


# ---------------------------------------------------------------------------
# TASK-18924: Chats date dividers
# ---------------------------------------------------------------------------

from datetime import timedelta


def _iso(moment: datetime) -> str:
    return moment.isoformat()


_NOW = datetime(2026, 10, 11, 12, 0, tzinfo=timezone.utc)


def test_date_bucket_boundaries_are_deterministic():
    now = _NOW
    assert (
        console_conversation_date_bucket(_iso(now - timedelta(minutes=5)), now=now)
        == DATE_BUCKET_TODAY
    )
    # Same UTC date, earlier hour: still Today.
    assert (
        console_conversation_date_bucket(_iso(now.replace(hour=0, minute=5)), now=now)
        == DATE_BUCKET_TODAY
    )
    assert (
        console_conversation_date_bucket(
            _iso(now - timedelta(days=1, hours=1)), now=now
        )
        == DATE_BUCKET_YESTERDAY
    )
    assert (
        console_conversation_date_bucket(_iso(now - timedelta(days=3)), now=now)
        == DATE_BUCKET_THIS_WEEK
    )
    # Six days back is the last "This week" day; seven is Older.
    assert (
        console_conversation_date_bucket(_iso(now - timedelta(days=6)), now=now)
        == DATE_BUCKET_THIS_WEEK
    )
    assert (
        console_conversation_date_bucket(_iso(now - timedelta(days=7)), now=now)
        == DATE_BUCKET_OLDER
    )
    # Missing/unparseable timestamps fall to Older; future ones to Today.
    assert console_conversation_date_bucket("", now=now) == DATE_BUCKET_OLDER
    assert console_conversation_date_bucket("not-a-date", now=now) == DATE_BUCKET_OLDER
    assert (
        console_conversation_date_bucket(_iso(now + timedelta(hours=3)), now=now)
        == DATE_BUCKET_TODAY
    )


def test_chats_section_carries_date_dividers_by_recency_order():
    state = build_console_conversation_browser_state(
        rows=[
            _row("old", "Old chat", updated_sort=_iso(_NOW - timedelta(days=30))),
            _row("today2", "Today 2", updated_sort=_iso(_NOW - timedelta(minutes=1))),
            _row("today1", "Today 1", updated_sort=_iso(_NOW - timedelta(minutes=2))),
            _row("yday", "Yesterday", updated_sort=_iso(_NOW - timedelta(days=1))),
        ],
        active_workspace_id=DEFAULT_WORKSPACE_ID,
        now=_NOW,
    )
    section = _chats(state)
    # Sorted newest first: today2 (1m), today1 (2m), yday, old — one
    # divider per bucket run, before the first row of each run.
    assert [row.row_key for row in section.rows] == [
        "today2",
        "today1",
        "yday",
        "old",
    ]
    assert section.date_dividers == (
        (0, DATE_BUCKET_TODAY),
        (2, DATE_BUCKET_YESTERDAY),
        (3, DATE_BUCKET_OLDER),
    )


def test_single_bucket_list_still_leads_with_its_divider():
    state = build_console_conversation_browser_state(
        rows=[
            _row("a", "A", updated_sort=_iso(_NOW - timedelta(minutes=1))),
            _row("b", "B", updated_sort=_iso(_NOW - timedelta(minutes=2))),
        ],
        active_workspace_id=DEFAULT_WORKSPACE_ID,
        now=_NOW,
    )
    assert _chats(state).date_dividers == ((0, DATE_BUCKET_TODAY),)


def test_dividers_stay_while_search_filtering_is_active():
    # AC#2 pinned decision: dividers STAY under filtering — the display
    # order stays recency-based, so buckets stay truthful.
    state = build_console_conversation_browser_state(
        rows=[
            _row("a", "alpha today", updated_sort=_iso(_NOW - timedelta(minutes=1))),
            _row("b", "alpha old", updated_sort=_iso(_NOW - timedelta(days=30))),
        ],
        active_workspace_id=DEFAULT_WORKSPACE_ID,
        query="alpha",
        now=_NOW,
    )
    section = _chats(state)
    assert [row.row_key for row in section.rows] == ["a", "b"]
    assert section.date_dividers == (
        (0, DATE_BUCKET_TODAY),
        (1, DATE_BUCKET_OLDER),
    )


def test_dividers_address_only_visible_rows_under_the_cap():
    state = build_console_conversation_browser_state(
        rows=[
            _row(
                f"r{index}",
                f"Row {index}",
                updated_sort=_iso(_NOW - timedelta(days=index * 30)),
            )
            for index in range(6)
        ],
        active_workspace_id=DEFAULT_WORKSPACE_ID,
        group_row_limit=2,
        now=_NOW,
    )
    section = _chats(state)
    # Capped to 2 visible rows: r0 (today), r1 (30d old).
    assert [row.row_key for row in section.rows] == ["r0", "r1"]
    # Divider indices address the visible tuple and cannot exceed it.
    assert section.date_dividers == (
        (0, DATE_BUCKET_TODAY),
        (1, DATE_BUCKET_OLDER),
    )
    assert max(index for index, _ in section.date_dividers) < len(section.rows)


def test_collapsed_chats_section_has_no_dividers():
    state = build_console_conversation_browser_state(
        rows=[_row("a", "A", updated_sort=_iso(_NOW))],
        active_workspace_id=DEFAULT_WORKSPACE_ID,
        group_collapse_preferences={"section:chats": True},
        now=_NOW,
    )
    section = _chats(state)
    assert section.collapsed
    assert section.rows == ()
    assert section.date_dividers == ()


def test_empty_chats_section_has_no_dividers():
    state = build_console_conversation_browser_state(
        rows=[],
        active_workspace_id=DEFAULT_WORKSPACE_ID,
        now=_NOW,
    )
    assert _chats(state).date_dividers == ()


def test_dividers_follow_the_starred_first_display_order():
    # Starred rows sort ahead of unstarred ones, so buckets can repeat out
    # of chronological order; a divider appears at every bucket CHANGE.
    state = build_console_conversation_browser_state(
        rows=[
            _row(
                "starred-old",
                "Starred old",
                starred=True,
                updated_sort=_iso(_NOW - timedelta(days=30)),
            ),
            _row("plain-today", "Plain today", updated_sort=_iso(_NOW)),
        ],
        active_workspace_id=DEFAULT_WORKSPACE_ID,
        now=_NOW,
    )
    section = _chats(state)
    assert [row.row_key for row in section.rows] == ["starred-old", "plain-today"]
    assert section.date_dividers == (
        (0, DATE_BUCKET_OLDER),
        (1, DATE_BUCKET_TODAY),
    )


def test_divider_helper_is_pure_over_input_rows():
    rows = (
        _row("a", "A", updated_sort=_iso(_NOW)),
        _row("b", "B", updated_sort=_iso(_NOW - timedelta(days=2))),
    )
    first = console_conversation_date_dividers(rows, now=_NOW)
    second = console_conversation_date_dividers(rows, now=_NOW)
    assert first == second == ((0, DATE_BUCKET_TODAY), (1, DATE_BUCKET_THIS_WEEK))


def test_an_active_chat_outside_the_flat_lane_still_names_itself() -> None:
    """TASK-47870: the Conversations section read 'No active conversation.'
    while a chat was active, because the active chat lived in a named
    workspace (or was a character chat) and the summary only looked at the
    Default/unassigned rows the section lists."""
    named = build_console_conversation_browser_state(
        rows=(
            _row("other", "Other chat"),
            _row(
                "pacman",
                "Build me a Pac-Man game",
                workspace_id="ws-pacman",
                workspace_label="Pac-Man",
                selected=True,
            ),
        ),
        active_workspace_id="ws-pacman",
    )
    assert [row.title for row in _chats(named).rows] == ["Other chat"]
    assert named.selected_summary == "Build me a Pac-Man game - Pac-Man"

    character = build_console_conversation_browser_state(
        rows=(_row("aoi", "Tea with Aoi", character_id="7", selected=True),),
        active_workspace_id=None,
    )
    assert character.selected_summary == "Tea with Aoi"

    nothing = build_console_conversation_browser_state(
        rows=(_row("other", "Other chat"),), active_workspace_id=None
    )
    assert nothing.selected_summary == ""
