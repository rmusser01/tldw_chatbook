"""Pure presentation contracts for inert lasting Notes sync surfaces."""

from __future__ import annotations

from dataclasses import fields, replace
from datetime import UTC, datetime, timedelta, timezone

import pytest

from tldw_chatbook.Library import library_notes_lasting_sync_state as lasting_state
from tldw_chatbook.Library.library_notes_lasting_sync_state import (
    LastingSyncReviewRow,
    LastingSyncSetup,
    build_reconciliation_review,
    initial_lasting_sync_snapshot,
    set_setup_value,
)
from tldw_chatbook.Notes.notes_sync_conflicts import (
    ConflictComparison,
    ConflictSelection,
    NotesSyncConflictChoice,
)
from tldw_chatbook.Notes.notes_sync_models import (
    NOTES_SYNC_MANUAL_APPLY_ACTION_KINDS,
    NotesSyncAction,
    NotesSyncActionKind,
)
from tldw_chatbook.Notes.notes_sync_reconciler import (
    DeletionGroup,
    ManagedPlacementEffect,
    ManagedPlacementEffectKind,
    ReconciliationAttention,
    ReconciliationAttentionKind,
    ReconciliationItemSkip,
    ReconciliationPlan,
    ReconciliationSkip,
    ReconciliationSkipKind,
)
from tldw_chatbook.Widgets.Library.library_notes_add_from_files_canvas import (
    LibraryNotesAddFromFilesCanvas,
)


TOKEN = "a" * 64


def test_manual_apply_action_kind_contract_is_exact() -> None:
    assert NOTES_SYNC_MANUAL_APPLY_ACTION_KINDS == {
        NotesSyncActionKind.CREATE_NOTE,
        NotesSyncActionKind.UPDATE_NOTE,
        NotesSyncActionKind.CREATE_FILE,
        NotesSyncActionKind.UPDATE_FILE,
    }


def test_setup_defaults_to_bidirectional_and_requires_name_folder_and_local_scope() -> (
    None
):
    snapshot = initial_lasting_sync_snapshot(lasting_available=True)

    assert snapshot.phase == "choose"
    assert snapshot.setup.direction == "bidirectional"
    assert snapshot.setup.destination == "local"
    assert snapshot.setup.can_check is False

    snapshot = replace(snapshot, phase="configure")
    snapshot = set_setup_value(snapshot, "display_name", "Research [2026]")
    snapshot = set_setup_value(snapshot, "folder", "/tmp/research")
    snapshot = set_setup_value(snapshot, "note_scope_id", "local-notes")

    assert snapshot.setup.can_check is True
    assert snapshot.setup.validation_message == ""


def test_server_destination_is_visibly_unavailable_and_never_checkable() -> None:
    snapshot = replace(
        initial_lasting_sync_snapshot(lasting_available=True), phase="configure"
    )
    snapshot = set_setup_value(snapshot, "destination", "server")

    assert snapshot.setup.can_check is False
    assert snapshot.setup.server_available is False
    assert snapshot.setup.server_disabled_reason == (
        "Unavailable — server sync-folder capability not installed"
    )
    assert "local" in snapshot.setup.validation_message.casefold()


def test_setup_contract_rejects_global_winner_and_automatic_interval_policy() -> None:
    names = {field.name for field in fields(LastingSyncSetup)}

    assert "conflict_winner" not in names
    assert "auto_sync_minutes" not in names
    assert "auto_sync" not in names


def test_snapshot_has_no_transient_history_availability_gate() -> None:
    snapshot = initial_lasting_sync_snapshot(lasting_available=True)

    assert "history_available" not in {field.name for field in fields(type(snapshot))}


def test_review_projects_bounded_safe_attention_skip_and_managed_move_rows() -> None:
    plan = ReconciliationPlan(
        root_id="root-1",
        observation_token=TOKEN,
        safe_actions=(
            NotesSyncAction("act-1", NotesSyncActionKind.UPDATE_NOTE, "bind-1"),
        ),
        attention=(
            ReconciliationAttention(
                ReconciliationAttentionKind.CONFLICT,
                "both_sides_changed",
                "bind-2",
            ),
        ),
        skips=(ReconciliationSkip(ReconciliationSkipKind.OFFLINE, "root_offline"),),
        managed_placement_effects=(
            ManagedPlacementEffect(ManagedPlacementEffectKind.FILE_MOVE, "bind-3"),
        ),
        deletion_groups=(),
        page_size=2,
    )

    review = build_reconciliation_review(plan, page=1)

    assert (review.safe_count, review.attention_count, review.skip_count) == (1, 1, 1)
    assert review.observation_token == TOKEN
    assert review.page == 1
    assert review.page_count == 2
    assert any("Keep file" in row.choices for row in review.rows)
    assert any("Keep note" in row.choices for row in review.rows)
    assert any("Keep both" in row.choices for row in review.rows)
    assert any("Skip for now" in row.choices for row in review.rows)
    all_rows = review.rows + build_reconciliation_review(plan, page=2).rows
    assert any("filesystem move" in row.effect.casefold() for row in all_rows)
    assert all("/" not in row.item_id for row in review.rows)


def test_review_page_is_bounded() -> None:
    plan = ReconciliationPlan(
        root_id="root-1",
        observation_token=TOKEN,
        safe_actions=tuple(
            NotesSyncAction(
                f"act-{index}", NotesSyncActionKind.UPDATE_NOTE, f"b-{index}"
            )
            for index in range(5)
        ),
        attention=(),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(),
        page_size=2,
    )

    assert [row.item_id for row in build_reconciliation_review(plan, page=99).rows] == [
        "b-4"
    ]


def test_no_change_rows_never_enable_a_fictitious_apply() -> None:
    plan = ReconciliationPlan(
        root_id="root-1",
        observation_token=TOKEN,
        safe_actions=(
            NotesSyncAction("act-noop", NotesSyncActionKind.NO_CHANGE, "bind-1"),
        ),
        attention=(),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(),
    )

    review = build_reconciliation_review(plan)

    assert review.can_apply is False
    assert review.apply_blocker.value == "nothing_selected"


def test_no_change_beside_a_real_safe_action_keeps_apply_enabled() -> None:
    plan = ReconciliationPlan(
        root_id="root-1",
        observation_token=TOKEN,
        safe_actions=(
            NotesSyncAction("act-noop", NotesSyncActionKind.NO_CHANGE, "bind-1"),
            NotesSyncAction("act-real", NotesSyncActionKind.UPDATE_NOTE, "bind-2"),
        ),
        attention=(),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(),
    )

    assert build_reconciliation_review(plan).can_apply is True


def test_move_file_safe_action_does_not_enable_manual_apply() -> None:
    plan = ReconciliationPlan(
        root_id="root-1",
        observation_token=TOKEN,
        safe_actions=(
            NotesSyncAction("act-move", NotesSyncActionKind.MOVE_FILE, "bind-1"),
        ),
        attention=(),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(),
    )

    review = build_reconciliation_review(plan)

    assert review.can_apply is False
    assert (
        review.apply_blocker is lasting_state.LastingSyncApplyBlocker.NOTHING_SELECTED
    )


@pytest.mark.parametrize(
    ("reason_code", "effect"),
    [
        ("both_sides_changed", "Both file and note changed"),
        (
            "out_of_direction_change",
            "This change is outside the root direction",
        ),
    ],
)
def test_exact_content_conflicts_are_selectable(reason_code: str, effect: str) -> None:
    plan = ReconciliationPlan(
        root_id="root-1",
        observation_token=TOKEN,
        safe_actions=(),
        attention=(
            ReconciliationAttention(
                ReconciliationAttentionKind.CONFLICT,
                reason_code,
                "bind-1",
            ),
        ),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(),
    )

    row = build_reconciliation_review(plan).rows[0]

    assert row.effect == effect
    assert row.choices == (
        "Keep file",
        "Keep note",
        "Keep both",
        "Skip for now",
    )


@pytest.mark.parametrize(
    "reason_code",
    [
        "duplicate_authority",
        "out_of_direction_create",
        "out_of_direction_move",
        "out_of_direction_representation",
        "ambiguous_identity",
        "note_implied_filesystem_move",
    ],
)
def test_other_conflicts_are_not_selectable(reason_code: str) -> None:
    plan = ReconciliationPlan(
        root_id="root-1",
        observation_token=TOKEN,
        safe_actions=(),
        attention=(
            ReconciliationAttention(
                ReconciliationAttentionKind.CONFLICT,
                reason_code,
                "bind-1",
            ),
        ),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(),
    )

    row = build_reconciliation_review(plan).rows[0]

    assert row.effect == "Both file and note changed"
    assert row.choices == ("Keep file", "Keep note", "Keep both")


def test_managed_placement_conflict_is_not_selectable() -> None:
    plan = ReconciliationPlan(
        root_id="root-1",
        observation_token=TOKEN,
        safe_actions=(),
        attention=(
            ReconciliationAttention(
                ReconciliationAttentionKind.CONFLICT,
                "both_sides_changed",
                "bind-1",
            ),
        ),
        skips=(),
        managed_placement_effects=(
            ManagedPlacementEffect(
                ManagedPlacementEffectKind.FILE_MOVE,
                "bind-1",
            ),
        ),
        deletion_groups=(),
    )

    conflict_row = build_reconciliation_review(plan).rows[0]

    assert conflict_row.effect == "Both file and note changed"
    assert conflict_row.choices == ("Keep file", "Keep note", "Keep both")


def test_deletion_review_has_bounded_explicit_choices_and_no_global_winner() -> None:
    deletion = ReconciliationAttention(
        ReconciliationAttentionKind.DELETION_REVIEW,
        "file_missing",
        "bind-1",
    )
    plan = ReconciliationPlan(
        root_id="root:remote.v1",
        observation_token=TOKEN,
        safe_actions=(),
        attention=(),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(DeletionGroup((deletion,)),),
    )

    review = build_reconciliation_review(plan)

    assert review.attention_count == 1
    assert review.rows[0].choices == (
        "Restore missing sides",
        "Delete/archive counterparts",
        "Disconnect items",
    )
    assert "winner" not in repr(review).casefold()


def test_ordinary_root_rows_and_repr_do_not_carry_absolute_paths_or_content() -> None:
    snapshot = replace(
        initial_lasting_sync_snapshot(),
        setup=LastingSyncSetup(folder="/Users/private/Research"),
        review=replace(
            initial_lasting_sync_snapshot().review,
            observation_token="f" * 64,
        ),
    )

    assert "/Users/private" not in repr(snapshot.review)
    assert "/Users/private" not in repr(snapshot)
    assert "f" * 64 not in repr(snapshot)
    assert "note body" not in repr(snapshot.review)


def test_root_row_rejects_path_like_opaque_identifier() -> None:
    from tldw_chatbook.Library.library_notes_lasting_sync_state import (
        LastingSyncRootRow,
    )

    with pytest.raises(ValueError, match="root_id"):
        LastingSyncRootRow(
            "private/root",
            "Research",
            "paused",
            "resume_sync",
            "Ⅱ Paused",
            "Resume",
        )


def test_snapshot_rejects_unknown_phase_and_untyped_root_collection() -> None:
    with pytest.raises(ValueError, match="phase"):
        replace(initial_lasting_sync_snapshot(), phase="automatic")
    with pytest.raises(TypeError, match="roots"):
        replace(initial_lasting_sync_snapshot(), roots=[object()])


def test_review_rejects_mutable_choices_boolean_counts_and_unbounded_selection_cache() -> (
    None
):
    from tldw_chatbook.Library.library_notes_lasting_sync_state import (
        LastingSyncReview,
        LastingSyncReviewRow,
    )

    with pytest.raises(TypeError, match="choices"):
        LastingSyncReviewRow("bind-1", "attention", "Changed", ["Keep file"])
    with pytest.raises(ValueError, match="choices"):
        LastingSyncReviewRow("bind-1", "attention", "Changed", ("",))
    with pytest.raises(ValueError, match="choices"):
        LastingSyncReviewRow(
            "bind-1", "attention", "Changed", ("Keep file\nwithout review",)
        )
    with pytest.raises(ValueError, match="counts"):
        LastingSyncReview(safe_count=True)
    assert "selected_action_ids" not in {
        field.name for field in fields(LastingSyncReview)
    }


def test_setup_rejects_unknown_fields_instead_of_growing_policy_surface() -> None:
    with pytest.raises(ValueError, match="unknown setup field"):
        set_setup_value(initial_lasting_sync_snapshot(), "auto_sync_minutes", "5")


def test_conflict_review_projects_typed_selection_and_skip_only_apply_blocker() -> None:
    plan = ReconciliationPlan(
        root_id="root-1",
        observation_token=TOKEN,
        safe_actions=(),
        attention=(
            ReconciliationAttention(
                ReconciliationAttentionKind.CONFLICT,
                "both_sides_changed",
                "bind-1",
            ),
        ),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(),
    )

    unselected = build_reconciliation_review(plan)
    skipped = build_reconciliation_review(
        plan,
        selections=(ConflictSelection("bind-1", NotesSyncConflictChoice.SKIP),),
    )
    mutating = build_reconciliation_review(
        plan,
        selections=(ConflictSelection("bind-1", NotesSyncConflictChoice.KEEP_FILE),),
    )

    assert unselected.rows[0].conflict_eligible is True
    assert unselected.rows[0].selected_choice is None
    assert unselected.can_apply is False
    assert unselected.apply_blocker.value == "nothing_selected"
    assert skipped.rows[0].selected_choice is NotesSyncConflictChoice.SKIP
    assert skipped.rows[0].selected_label == "Selected: Skip for now"
    assert skipped.can_apply is False
    assert skipped.apply_blocker.value == "nothing_selected"
    assert mutating.rows[0].selected_label == "Selected: Keep file"
    assert mutating.can_apply is True
    assert mutating.apply_blocker.value == "none"


def test_conflict_row_and_snapshot_bound_review_labels_and_focus_request() -> None:
    row = LastingSyncReviewRow(
        "bind-1",
        "attention",
        "Both file and note changed",
        conflict_eligible=True,
        conflict_title="Release [red]note[/red]",
        conflict_relative_path="notes/release.md",
    )
    snapshot = replace(
        initial_lasting_sync_snapshot(),
        conflict_focus_binding_id="bind-1",
    )

    assert row.conflict_title == "Release [red]note[/red]"
    assert row.conflict_relative_path == "notes/release.md"
    assert snapshot.conflict_focus_binding_id == "bind-1"
    with pytest.raises(ValueError, match="conflict_title"):
        replace(row, conflict_title="x" * 161)
    with pytest.raises(ValueError, match="relative path"):
        replace(row, conflict_relative_path="../private.md")


def test_review_apply_blockers_derive_from_typed_plan_facts() -> None:
    base = dict(
        root_id="root-1",
        observation_token=TOKEN,
        safe_actions=(
            NotesSyncAction("act-1", NotesSyncActionKind.UPDATE_NOTE, "bind-safe"),
        ),
        attention=(),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(),
    )
    safe = build_reconciliation_review(ReconciliationPlan(**base))
    deletion = build_reconciliation_review(
        ReconciliationPlan(
            **{
                **base,
                "attention": (
                    ReconciliationAttention(
                        ReconciliationAttentionKind.DELETION_REVIEW,
                        "file_missing",
                        "bind-1",
                    ),
                ),
            }
        )
    )
    capability = build_reconciliation_review(
        ReconciliationPlan(
            **{
                **base,
                "skips": (
                    ReconciliationSkip(
                        ReconciliationSkipKind.CAPABILITY,
                        "write_capability_missing",
                    ),
                ),
            }
        )
    )

    assert safe.can_apply is True
    assert safe.apply_blocker.value == "none"
    assert deletion.can_apply is False
    assert deletion.apply_blocker.value == "deletion_review"
    assert capability.can_apply is False
    assert capability.apply_blocker.value == "root_or_capability"


def test_snapshot_conflict_projection_is_immutable_bounded_and_typed() -> None:
    assert hasattr(lasting_state, "LastingSyncReceiptRow")
    assert hasattr(lasting_state, "LastingSyncHistory")
    receipt_type = lasting_state.LastingSyncReceiptRow
    history_row_type = lasting_state.LastingSyncHistoryRow
    history_type = lasting_state.LastingSyncHistory
    comparison = ConflictComparison(
        binding_id="bind-1",
        note_title="Note",
        relative_path="note.md",
        note_version=1,
        note_updated_at=None,
        file_modified_ns=2,
        note_character_count=4,
        note_line_count=1,
        file_character_count=4,
        file_line_count=1,
        diff="",
        input_elided=False,
        output_elided=False,
    )
    receipt = receipt_type(
        "operation-1",
        "Note · note.md",
        NotesSyncConflictChoice.KEEP_FILE,
        "completed",
        True,
    )
    history_row = history_row_type(
        "operation-1",
        "Note · note.md",
        NotesSyncConflictChoice.KEEP_FILE,
        "completed",
        "2026-08-22T12:00:00+00:00",
        "2026-08-22T12:00:00+00:00",
        True,
    )
    snapshot = replace(
        initial_lasting_sync_snapshot(),
        comparison=comparison,
        receipts=(receipt,),
        history=history_type("root-1", (history_row,), 1, False),
    )

    assert snapshot.comparison is comparison
    assert snapshot.receipts == (receipt,)
    assert snapshot.history.rows == (history_row,)
    with pytest.raises(ValueError, match="bounded"):
        replace(snapshot, receipts=(receipt,) * 101)
    with pytest.raises(TypeError, match="history"):
        replace(snapshot, history=object())


def test_history_page_rejects_bool_and_offsets_outside_sqlite_integer_range() -> None:
    history_type = lasting_state.LastingSyncHistory
    largest_page = ((2**63 - 1) // 100) + 1

    assert history_type(page=largest_page).page == largest_page
    for invalid in (True, largest_page + 1, 10**100):
        with pytest.raises(ValueError, match="history page|SQLite"):
            history_type(page=invalid)


def test_receipt_unavailable_projection_is_an_exact_boolean() -> None:
    snapshot = initial_lasting_sync_snapshot()

    assert snapshot.receipts_unavailable is False
    assert replace(snapshot, receipts_unavailable=True).receipts_unavailable is True
    with pytest.raises(TypeError, match="receipts_unavailable"):
        replace(snapshot, receipts_unavailable=1)


def test_conflict_review_row_repr_does_not_expose_title_or_relative_path() -> None:
    row = LastingSyncReviewRow(
        "bind-1",
        "attention",
        "Both file and note changed",
        ("Keep file",),
        conflict_eligible=True,
        conflict_title="Private release title",
        conflict_relative_path="private/releases/note.md",
    )

    projected = repr(row)

    assert "Private release title" not in projected
    assert "private/releases/note.md" not in projected
    assert projected == "LastingSyncReviewRow(<private>)"


@pytest.mark.parametrize("field", ("conflict_title", "conflict_relative_path"))
@pytest.mark.parametrize("invalid", (0, False))
def test_conflict_review_labels_reject_falsey_non_strings(
    field: str, invalid: object
) -> None:
    values = {"conflict_title": "", "conflict_relative_path": ""}
    values[field] = invalid

    with pytest.raises((TypeError, ValueError)):
        LastingSyncReviewRow(
            "bind-1",
            "attention",
            "Both changed",
            conflict_eligible=True,
            **values,
        )


@pytest.mark.parametrize(
    "factory", (lasting_state.LastingSyncReview, lasting_state.LastingSyncHistory)
)
@pytest.mark.parametrize("invalid", (0, False))
def test_review_and_history_roots_reject_falsey_non_strings(
    factory: object, invalid: object
) -> None:
    with pytest.raises((TypeError, ValueError)):
        factory(root_id=invalid)


@pytest.mark.parametrize("invalid", (0, False))
def test_review_token_rejects_falsey_non_strings(invalid: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        lasting_state.LastingSyncReview(observation_token=invalid)


def test_empty_optional_review_and_history_identifiers_remain_valid() -> None:
    LastingSyncReviewRow("bind-1", "safe", "No change")
    lasting_state.LastingSyncReview()
    lasting_state.LastingSyncHistory()


def test_review_rows_carry_path_effect_and_destination() -> None:
    """task-32535 AC#1: a safe row names the file, the effect and where it lands."""
    from tldw_chatbook.Notes.notes_sync_runtime import RuntimeBindingLabel

    plan = ReconciliationPlan(
        root_id="root-1",
        observation_token=TOKEN,
        safe_actions=(
            NotesSyncAction("act-1", NotesSyncActionKind.CREATE_NOTE, "bind-1"),
            NotesSyncAction("act-2", NotesSyncActionKind.CREATE_NOTE, "bind-2"),
        ),
        attention=(),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(),
    )
    labels = {
        "bind-1": RuntimeBindingLabel(
            "bind-1", "Daily/2026-09-06.md", "2026-09-06", "Vault"
        ),
        "bind-2": RuntimeBindingLabel("bind-2", "README.md", "README", "Vault"),
    }

    review = build_reconciliation_review(plan, labels=labels)

    first, second = review.rows
    # "Vault", not "Vault / Daily": the only destination the product ships is
    # the root folder (task-32535 AC#4 as amended), and a pin showing a nested
    # one reads as evidence that nested destinations exist.
    assert (first.relative_path, first.effect, first.destination) == (
        "Daily/2026-09-06.md",
        "Create a Library note",
        "Vault",
    )
    assert " · ".join((first.relative_path, first.effect, first.destination)) == (
        "Daily/2026-09-06.md · Create a Library note · Vault"
    )
    assert (second.relative_path, second.destination) == ("README.md", "Vault")
    # A row without a label degrades to the effect alone, never to a wrong path.
    unlabeled = build_reconciliation_review(plan).rows[0]
    assert (unlabeled.relative_path, unlabeled.destination) == ("", "")
    assert "Daily" not in repr(review)


def test_item_skips_project_as_skipped_rows_with_reason_copy_and_count() -> None:
    """task-32535 AC#3: a per-file skip is a row with its path and reason."""
    from tldw_chatbook.Notes.notes_sync_reconciler import ReconciliationItemSkip

    plan = ReconciliationPlan(
        root_id="root-1",
        observation_token=TOKEN,
        safe_actions=(
            NotesSyncAction("act-1", NotesSyncActionKind.CREATE_NOTE, "bind-1"),
        ),
        attention=(),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(),
        item_skips=(
            ReconciliationItemSkip(".trash/Old idea.md", "obsidian_trash"),
            ReconciliationItemSkip("Templates/Daily.md", "obsidian_template"),
            ReconciliationItemSkip(".obsidian/app.json", "obsidian_config"),
            ReconciliationItemSkip("Inbox/Untitled.md", "empty_file"),
        ),
    )

    review = build_reconciliation_review(plan)

    assert review.skip_count == 4
    skipped = [row for row in review.rows if row.category == "skipped"]
    assert [(row.relative_path, row.effect, row.reason) for row in skipped] == [
        (".trash/Old idea.md", "Obsidian trash — skipped", "obsidian_trash"),
        ("Templates/Daily.md", "Obsidian template — skipped", "obsidian_template"),
        (".obsidian/app.json", "Obsidian configuration — skipped", "obsidian_config"),
        ("Inbox/Untitled.md", "Empty file — nothing to import", "empty_file"),
    ]
    assert len({row.item_id for row in skipped}) == 4
    assert all("/" not in row.item_id for row in skipped)
    # A per-file skip is not a root skip: it never blocks applying the rest.
    assert review.can_apply is True


def test_an_already_imported_file_reads_as_a_skip_that_names_the_other_path() -> None:
    """task-32605 AC#2: the review states what it will do about a file Import
    once already made a note from -- nothing -- instead of promising a create
    that would duplicate it, and the group heading counts them."""
    from tldw_chatbook.Notes.notes_sync_reconciler import ReconciliationItemSkip

    plan = ReconciliationPlan(
        root_id="root-1",
        observation_token=TOKEN,
        safe_actions=(
            NotesSyncAction("act-1", NotesSyncActionKind.CREATE_NOTE, "bind-1"),
        ),
        attention=(),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(),
        item_skips=(
            ReconciliationItemSkip("Daily/2026-09-07.md", "already_imported"),
            ReconciliationItemSkip("People/Sam.md", "already_imported"),
        ),
    )

    review = build_reconciliation_review(plan)

    skipped = [row for row in review.rows if row.category == "skipped"]
    assert [(row.relative_path, row.effect, row.reason) for row in skipped] == [
        (
            "Daily/2026-09-07.md",
            "Already imported by Import once \u2014 left as it is",
            "already_imported",
        ),
        (
            "People/Sam.md",
            "Already imported by Import once \u2014 left as it is",
            "already_imported",
        ),
    ]
    assert review.skip_count == 2
    # Every skipped row shares one "Skipped" heading (task-32535); the reason
    # is carried per row, which is where a mixed folder needs it.
    assert ("skipped", "", 2) in review.group_totals
    # The rest of the folder still applies: a per-file skip blocks nothing.
    assert review.safe_count == 1
    assert review.can_apply is True


def test_no_refusal_table_defines_a_key_twice() -> None:
    """Fix round 1: a duplicate literal key silently replaced shipped copy.

    task-32534 added `root_offline`, `root_unavailable` and
    `root_lease_unavailable` to `_CHECK_REFUSAL_COPY` without noticing they
    were already there. Python keeps the LAST literal, so
    `root_lease_unavailable` lost "Close any other Chatbook window using it"
    and started sending the reader to a Reconnect that cannot help. The dict
    object cannot show this -- the duplicate is gone by the time it exists --
    so the source is what has to be asserted.
    """
    import ast
    import inspect
    from collections import Counter

    module = ast.parse(inspect.getsource(lasting_state))
    duplicates = {}
    for node in ast.walk(module):
        if not isinstance(node, ast.Dict):
            continue
        keys = [k.value for k in node.keys if isinstance(k, ast.Constant)]
        repeated = sorted(key for key, count in Counter(keys).items() if count > 1)
        if repeated:
            duplicates[node.lineno] = repeated
    assert duplicates == {}, duplicates


def test_the_lease_refusal_still_names_the_other_window() -> None:
    """The copy the duplicate key destroyed. `root_lease_unavailable` is the
    "another Chatbook holds this folder" case; Reconnect cannot fix that."""
    copy = lasting_state._CHECK_REFUSAL_COPY["root_lease_unavailable"]
    assert "Close any other Chatbook window using it" in copy
    assert lasting_state._CHECK_REFUSAL_COPY["root_unavailable"].startswith(
        "That folder can't be read right now. Check that it still exists"
    )


@pytest.mark.parametrize(
    "reason",
    [
        "postcondition_failed",
        "stale_observation",
        "source_moved_on",
        "operation_needs_attention",
        "binding_authority_changed",
        "recovery_authority_changed",
        "operation_already_completed",
        "operation_root_mismatch",
        "file_observation_failed",
        "root_lease_required",
        "root_authority_mismatch",
        "root_direction_changed",
        "invalid_execution_result",
        "changed_since_resolution",
        "undo_expired",
        "stale_operation_token",
    ],
)
def test_recovery_refusals_read_as_plain_copy_with_a_forward_action(reason: str):
    """TASK-34000.2 AC#3 (review finding N-02): "Recovery failed — RuntimeError".

    `postcondition_failed` was missing from both tables, so the row fell
    back to the exception class and sent the reader to a Check that refused
    the same open entry. Every refusal Recovery can raise now has plain copy
    and a next action that moves forward -- never back to that loop.
    """
    failure, next_action = lasting_state.check_failure_row(
        RuntimeError(reason), root_id="root-1", verb="Recovery"
    )
    assert failure.startswith("Recovery failed — "), failure
    assert "RuntimeError" not in failure
    assert reason not in failure
    assert next_action in {"resolve_cleanup", "sync_now", "reconnect_folder"}
    assert next_action != "review_changes"
    assert reason in lasting_state._CHECK_REFUSAL_COPY


def test_the_row_phrase_table_and_the_refusal_copy_table_cover_the_same_codes() -> None:
    """TASK-34000.16 AC#4: a code with copy can never fall back to a class name."""
    assert set(lasting_state._CHECK_FAILURE_ROW) == set(lasting_state._CHECK_REFUSAL_COPY)
    for reason, (phrase, next_action) in lasting_state._CHECK_FAILURE_ROW.items():
        assert next_action in lasting_state._ROOT_NEXT_ACTIONS, reason
        assert phrase and "Error" not in phrase and "Refused" not in phrase, reason


def test_every_file_gate_reason_code_has_a_plain_skip_effect() -> None:
    """TASK-34000.16 AC#2: every per-file gate the walk can record has row copy."""
    from tldw_chatbook.Notes.notes_sync_filesystem import FILE_GATE_REASON_CODES

    assert FILE_GATE_REASON_CODES <= set(lasting_state._ITEM_SKIP_EFFECTS)
    assert set(lasting_state._FILE_GATE_SKIP_EFFECTS) == FILE_GATE_REASON_CODES


def test_file_gate_skips_project_as_rows_that_name_the_file_and_the_fix() -> None:
    """TASK-34000.16 AC#2: the row names the file, the cause and what to do."""
    plan = ReconciliationPlan(
        root_id="root-1",
        observation_token=TOKEN,
        safe_actions=(),
        attention=(),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(),
        item_skips=(
            ReconciliationItemSkip("latin1.md", "unsupported_encoding"),
            ReconciliationItemSkip("notes.md", "mixed_newlines"),
        ),
    )
    review = build_reconciliation_review(plan)
    skipped = [
        (row.relative_path, row.effect)
        for row in review.rows
        if row.category == "skipped"
    ]
    assert skipped == [
        ("latin1.md", "Not UTF-8 text — convert it to UTF-8 or move it out of the folder"),
        ("notes.md", "Mixed line endings — save it with one style"),
    ]
    assert review.skip_count == 2


@pytest.mark.parametrize(
    ("name", "shown"),
    [
        ("Icon\r", "Icon<U+000D>"),
        (
            "\U0001f469\u200d\U0001f4bb ideas.md",
            "\U0001f469<U+200D>\U0001f4bb ideas.md",
        ),
        (" a  b ", "<U+0020>a  b<U+0020>"),
        ("  ", "<U+0020><U+0020>"),
        ("sub/a\\b.md", "sub/a<U+005C>b.md"),
        ("\x1b[31mred", "<U+001B>[31mred"),
        # A byte that is no UTF-8, as a Linux disk can hold it.
        ("caf\udce9.md", "caf<U+DCE9>.md"),
        ("A:B test.md", "A<U+003A>B test.md"),
        # Only the first name can read as a drive; sync takes this colon.
        ("sub/A:B\r", "sub/A:B<U+000D>"),
        # Printable, but Notes reads it as a plain slash in a folder's name.
        ("A\uff0fB", "A<U+FF0F>B"),
    ],
)
def test_a_name_sync_cannot_use_is_shown_in_a_safe_form(name: str, shown: str) -> None:
    """TASK-66389: on the row and in the line that holds a migration."""
    plan = replace(
        _plan_with_gate_skips(),
        item_skips=(ReconciliationItemSkip(name, "nested_unsafe_name", bound=True),),
    )
    review = build_reconciliation_review(plan, activation=True, source="migration")
    assert [row.relative_path for row in review.rows] == [shown]
    assert review.activation_blockers == (
        f"{shown} · Its name has a character sync can't use, or a space at the "
        "start or end — rename it if it should sync",
    )


@pytest.mark.parametrize(
    ("name", "start", "end"),
    [
        ("a" + "\u200d" * 80 + "z.md", "a<U+200D>", "<U+200D>z.md"),
        ("A:" + "b" * 248 + "z.md", "A<U+003A>b", "bz.md"),
        (
            "a" * 120 + "\u200d" + "b" * 129 + "z.md",
            "a" * 50 + "…<U+200D>bb",
            "bz.md",
        ),
    ],
    ids=["joiners", "drive", "joiner-in-the-middle"],
)
def test_a_long_name_sync_cannot_use_does_not_break_the_review(
    name: str, start: str, end: str
) -> None:
    """TASK-66389: a code point takes eight characters, and a row name 255."""
    row = build_reconciliation_review(
        replace(
            _plan_with_gate_skips(),
            item_skips=(ReconciliationItemSkip(name, "nested_unsafe_name"),),
        )
    ).rows[0]
    assert row.relative_path.startswith(start)
    assert row.relative_path.endswith(end)
    # The review's own, much shorter cut still says what is wrong.
    line = LibraryNotesAddFromFilesCanvas._review_row_line(row)
    label = line.partition(" · ")[0]
    assert "<U+" in label and len(label) <= 56
    # A name that merely contains such text is no such row.
    other = replace(row, reason="", relative_path="<U+0041>" + "b" * 80 + ".md")
    assert "<U+" not in LibraryNotesAddFromFilesCanvas._review_row_line(other)


@pytest.mark.parametrize(
    "path",
    [
        "/".join(["folder " * 30 + "x"] * 19) + "/" + "\u200d" * 60 + "z.md",
        # The last 4094 characters of this one, as shown, begin inside "a..".
        "bb/a../" + ("x" * 200 + "/") * 19 + "y" * 107 + "/" + "\u200d" * 20 + "z.md",
    ],
    ids=["folders", "dots-at-the-cut"],
)
def test_a_long_path_to_a_name_sync_cannot_use_does_not_break_the_review(
    path: str,
) -> None:
    """A row takes 4096 characters in all: the folders above the name count too."""
    assert len(path) < 4096
    row = build_reconciliation_review(
        replace(
            _plan_with_gate_skips(),
            item_skips=(ReconciliationItemSkip(path, "nested_unsafe_name"),),
        )
    ).rows[0]
    assert len(row.relative_path) <= 4096
    assert row.relative_path.startswith("…/")
    assert row.relative_path.endswith("<U+200D>z.md")


def test_a_gate_code_root_refusal_row_never_shows_the_class_name() -> None:
    """TASK-34000.16 AC#4: the belt under the runtime's skip channel."""
    from tldw_chatbook.Notes.notes_sync_runtime import NotesSyncRootRefused

    failure, next_action = lasting_state.check_failure_row(
        NotesSyncRootRefused(
            "root_discovery_incomplete", reason_code="unsupported_encoding"
        ),
        root_id="root-1",
    )
    assert failure == "Check failed — some files there aren't UTF-8 text"
    assert next_action == "sync_now"


def _plan_with_gate_skips(*skips: tuple[str, str]) -> ReconciliationPlan:
    return ReconciliationPlan(
        root_id="root-1",
        observation_token=TOKEN,
        safe_actions=(),
        attention=(),
        skips=(),
        managed_placement_effects=(),
        deletion_groups=(),
        item_skips=tuple(ReconciliationItemSkip(path, code) for path, code in skips),
    )


def test_a_migration_review_with_a_refused_candidate_blocks_activation_by_name() -> None:
    """TASK-34000.16 fix round 1, I-2: Activate is blocked and the copy names the file."""
    plan = replace(
        _plan_with_gate_skips(("b.md", "mixed_newlines")),
        item_skips=(ReconciliationItemSkip("b.md", "mixed_newlines", bound=True),),
    )
    review = build_reconciliation_review(plan, activation=True, source="migration")
    assert review.source == "migration"
    assert review.activation_blockers == (
        "b.md · Mixed line endings — save it with one style",
    )
    assert review.can_activate is False


def test_a_setup_review_with_a_refused_file_still_activates() -> None:
    """A refused file in a NEW folder is never a candidate: Activate stays open."""
    plan = _plan_with_gate_skips(("latin1.md", "unsupported_encoding"))
    review = build_reconciliation_review(plan, activation=True, source="setup")
    assert review.activation_blockers == ()
    assert review.can_activate is True
    # And an Obsidian skip on a migration review is not a blocker either.
    obsidian = _plan_with_gate_skips((".obsidian/app.json", "obsidian_config"))
    assert build_reconciliation_review(
        obsidian, activation=True, source="migration"
    ).activation_blockers == ()


def test_the_migration_blocked_line_names_the_files_and_the_fix_and_stays_bounded() -> None:
    one = lasting_state.migration_activation_blocked_line(
        ("b.md · Mixed line endings — save it with one style",)
    )
    assert one == (
        "Activate is unavailable while 1 item there can't sync — fix or remove it, "
        "then Check again: b.md · Mixed line endings — save it with one style."
    )
    many = lasting_state.migration_activation_blocked_line(
        tuple(f"f{i}.md · Not UTF-8 text — convert it to UTF-8 or move it out of the folder" for i in range(5))
    )
    assert many.startswith("Activate is unavailable while 5 items there can't sync — fix or remove them, then Check again: ")
    assert many.endswith(" and 2 more.")
    assert "f2.md" in many and "f3.md" not in many


def test_the_migration_blocked_line_names_fewer_files_when_it_gets_too_long() -> None:
    """TASK-66389: over 512 characters the page refused its own status line.

    One name with an emoji grows by seven characters per hidden joiner, and three
    of them went over the limit.
    """
    names = [
        f"Journal/2026-12-{day} \U0001f469\u200d\U0001f4bb pairing.md"
        for day in range(3)
    ]
    plan = replace(
        _plan_with_gate_skips(),
        item_skips=tuple(
            ReconciliationItemSkip(
                f"{'Projects/' * 4}{name}", "nested_unsafe_name", bound=True
            )
            for name in names
        ),
    )
    review = build_reconciliation_review(plan, activation=True, source="migration")
    line = lasting_state.migration_activation_blocked_line(review.activation_blockers)
    assert len(line) <= 512
    assert "2026-12-1 " in line and line.endswith(" and 1 more.")

    long = lasting_state.migration_activation_blocked_line(
        ("x/" * 300 + "a.md · fix it",)
    )
    assert long == (
        "Activate is unavailable while 1 item there can't sync — fix or remove it, "
        "then Check again."
    )


def test_a_refused_file_that_is_not_a_candidate_is_a_skip_not_an_activation_blocker() -> None:
    """TASK-34000.16 fix round 2 (R2-2): only a BOUND refused file (a migrated
    note's own file) holds Activate; an unrelated refused file is a plain row."""
    plan = _plan_with_gate_skips(("c.md", "unsupported_encoding"))
    assert plan.item_skips[0].bound is False
    review = build_reconciliation_review(plan, activation=True, source="migration")
    assert review.activation_blockers == ()
    assert review.can_activate is True
    assert review.skip_count == 1


# --- TASK-34000.30 (N-35) -------------------------------------------------

_PLUS_TWO = timezone(timedelta(hours=2))


def _comparison(note_updated_at, file_modified_ns) -> ConflictComparison:
    return ConflictComparison(
        binding_id="bind-1",
        note_title="Note",
        relative_path="note.md",
        note_version=2,
        note_updated_at=note_updated_at,
        file_modified_ns=file_modified_ns,
        note_character_count=74,
        note_line_count=8,
        file_character_count=75,
        file_line_count=8,
        diff="",
        input_elided=False,
        output_elided=False,
    )


def test_comparison_times_read_as_local_minutes_and_name_the_newer_side() -> None:
    """AC#4: one local "YYYY-MM-DD HH:MM" form both sides, the newer marked.

    The review's own pair: 1791012703718513183 ns is
    2026-10-03T07:31:43.718513Z, five seconds after the note's 07:31:38.164
    UTC. Both read 09:31 at +02:00, and the FILE is still named newer --
    the case a minute-only comparison would get wrong.
    """
    note, file = lasting_state.comparison_time_lines(
        _comparison("2026-10-03T07:31:38.164000+00:00", 1791012703718513183),
        tz=_PLUS_TWO,
    )
    assert note == "updated 2026-10-03 09:31"
    assert file == "modified 2026-10-03 09:31 (newer)"


def test_comparison_times_cover_a_tie_and_an_unknown_note_time() -> None:
    """AC#4: a tie names neither side newer; an unknown time marks nothing."""
    same = datetime(2026, 10, 3, 7, 31, 38, 164000, tzinfo=UTC)
    ns = int(same.timestamp()) * 1_000_000_000 + 164_000_000
    assert lasting_state.comparison_time_lines(
        _comparison(same.isoformat(), ns), tz=_PLUS_TWO
    ) == ("updated 2026-10-03 09:31 (same time)", "modified 2026-10-03 09:31 (same time)")
    assert lasting_state.comparison_time_lines(
        _comparison(None, ns), tz=_PLUS_TWO
    ) == ("update time unknown", "modified 2026-10-03 09:31")


@pytest.mark.parametrize(
    "stored",
    ["2026-10-03T07:31:38", "2026-10-03T07:31:38Z", "2026-10-03 07:31:38+00:00"],
    ids=["naive-is-utc", "zulu", "space-separator"],
)
def test_a_stored_note_time_in_any_shape_never_reaches_the_screen_raw(
    stored,
) -> None:
    """Review Focus 1: every shape ``ConflictComparison`` admits reads as the
    same local minute (a file time of 1 ns makes the note the newer side)."""
    note, _file = lasting_state.comparison_time_lines(
        _comparison(stored, 1), tz=_PLUS_TWO
    )
    assert note == "updated 2026-10-03 09:31 (newer)"
    assert "T07" not in note and stored not in note


def test_an_unparseable_or_missing_time_parses_as_unknown() -> None:
    """Review Focus 1: ``ConflictComparison`` refuses junk, but a history row
    or a future caller may not -- the parser never hands raw text back."""
    assert lasting_state.parse_sync_timestamp("not a time") is None
    assert lasting_state.parse_sync_timestamp("") is None
    assert lasting_state.parse_sync_timestamp(None) is None


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("weird"),
        OSError(),
        KeyError("x"),
        type("NoteMissing", (RuntimeError,), {"reason_code": "note_missing"})(
            "note_missing"
        ),
    ],
    ids=["runtime", "os", "key", "uncopied-reason"],
)
def test_an_unrecognised_failure_never_names_its_exception_class(error) -> None:
    """AC#5: a plain sentence and a next action naming an on-screen control;
    the class stays in the log. RED on dev: "Check failed — RuntimeError."."""
    from loguru import logger

    messages: list[str] = []
    sink = logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")
    try:
        root_line = lasting_state.check_failure_line(error, root_id="root-1")
        setup_line = lasting_state.check_failure_line(error)
        failure, next_action = lasting_state.check_failure_row(
            error, root_id="root-1", verb="Recovery"
        )
    finally:
        logger.remove(sink)
    name = type(error).__name__
    for text in (root_line, setup_line, failure):
        assert name not in text, text
        assert "Error" not in text, text
    assert root_line.endswith("Press Check again to retry.")
    assert setup_line.endswith("then press Check changes.")
    assert failure == "Recovery failed — the cause wasn't recognized"
    assert next_action == "sync_now"
    assert any(f"error_type={name}" in message for message in messages)


_MINUS_EIGHT = timezone(timedelta(hours=-8))
#: 253402300800 s is 10000-01-01T00:00:00Z -- a file time btrfs and tmpfs can
#: store, and one ``datetime`` cannot represent.
_YEAR_10000_NS = 253402300800 * 1_000_000_000


@pytest.mark.parametrize(
    ("note_updated_at", "file_modified_ns", "tz", "expected"),
    [
        (
            "0001-01-01T00:00:00Z",
            1791012703718513183,
            _MINUS_EIGHT,
            ("updated 0001-01-01", "modified 2026-10-02 23:31 (newer)"),
        ),
        (
            "9999-12-31T23:30:00+00:00",
            1791012703718513183,
            _PLUS_TWO,
            ("updated 9999-12-31 (newer)", "modified 2026-10-03 09:31"),
        ),
        (
            "2026-10-03T07:31:38.164000+00:00",
            _YEAR_10000_NS,
            _PLUS_TWO,
            ("updated 2026-10-03 09:31", "modification time unknown"),
        ),
    ],
    ids=["year-1-note", "year-9999-note", "year-10000-file"],
)
def test_an_out_of_range_time_falls_back_instead_of_raising(
    note_updated_at, file_modified_ns, tz, expected
) -> None:
    """Task 5 review Minor 1: ``ConflictComparison`` admits any ISO text and
    any non-negative ns, so View comparison composed these and raised
    ``OverflowError``. A side the local zone cannot hold reads date-only; a
    file time ``datetime`` cannot hold reads unknown."""
    assert (
        lasting_state.comparison_time_lines(
            _comparison(note_updated_at, file_modified_ns), tz=tz
        )
        == expected
    )


def test_the_minute_label_never_raises_for_a_moment_the_zone_cannot_hold() -> None:
    """Task 5 review Minor 1: the history row's formatter too."""
    assert (
        lasting_state.local_minute_label(datetime(1, 1, 1, tzinfo=UTC), tz=_MINUS_EIGHT)
        == "0001-01-01"
    )
    assert (
        lasting_state.local_minute_label(
            datetime(9999, 12, 31, 23, 30, tzinfo=UTC), tz=_PLUS_TWO
        )
        == "9999-12-31"
    )


def test_the_activated_review_flag_must_be_a_boolean() -> None:
    """Task 5 review Minor 5: ``activated`` is checked like the other flags."""
    with pytest.raises(TypeError, match="flags"):
        lasting_state.LastingSyncReview(activated=1)
    assert lasting_state.LastingSyncReview(activated=True).history_reachable is True
    assert lasting_state.LastingSyncReview(source="setup").history_reachable is False
