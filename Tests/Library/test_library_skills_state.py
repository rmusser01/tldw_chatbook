from tldw_chatbook.Library.library_skills_state import (
    SkillBrowseScope,
    apply_skill_browse_result,
    begin_skill_browse,
    build_skill_browse_result,
    coerce_skill_editor_mode,
    reconcile_skill_allowed_tools,
    SkillEditorSupportingFile,
    build_skill_editor_state,
    build_skills_list_state,
    classify_skill_save_error,
    compose_skill_markdown,
    save_marks_needs_review,
    skill_allowed_tools_sequence,
    skill_flags_line,
    skill_invocation_copy,
    skill_name_shadows_builtin,
    skill_trust_requires_details,
)
from tldw_chatbook.Skills_Interop.skill_trust_models import SkillTrustBlockedError


def _ctx(available=(), blocked=()):
    return {"available_skills": list(available), "blocked_skills": list(blocked)}


def _summary(name, **over):
    base = {
        "name": name,
        "description": f"{name} desc",
        "argument_hint": None,
        "user_invocable": True,
        "disable_model_invocation": False,
        "trust_status": "trusted",
        "trust_blocked": False,
    }
    base.update(over)
    return base


def test_list_renders_trusted_and_blocked_with_glyphs():
    state = build_skills_list_state(
        _ctx(
            available=[_summary("alpha")],
            blocked=[
                _summary(
                    "bravo", trust_status="quarantined_modified", trust_blocked=True
                )
            ],
        ),
        query="",
        sort="name",
    )
    by_name = {r.name: r for r in state.rows}
    assert by_name["alpha"].trust_glyph == "✓" and by_name["alpha"].blocked is False
    assert by_name["bravo"].trust_glyph == "⚠" and by_name["bravo"].blocked is True
    assert state.count == 2


def test_list_marks_the_selected_skill_independently_of_focus():
    state = build_skills_list_state(
        _ctx(available=[_summary("alpha"), _summary("bravo")]),
        query="",
        sort="name",
        selected_name="bravo",
    )

    by_name = {row.name: row for row in state.rows}
    assert by_name["alpha"].selected is False
    assert by_name["bravo"].selected is True


def test_status_sort_puts_needs_review_first():
    state = build_skills_list_state(
        _ctx(
            available=[_summary("zeta")],
            blocked=[_summary("aardvark", trust_blocked=True)],
        ),
        query="",
        sort="status",
    )
    assert [r.name for r in state.rows] == ["aardvark", "zeta"]


def test_query_matches_name_and_description():
    state = build_skills_list_state(
        _ctx(
            available=[
                _summary("code-review", description="Review pull requests"),
                _summary("summarize", description="Shorten text"),
            ]
        ),
        query="pull",
        sort="name",
    )
    assert [r.name for r in state.rows] == ["code-review"]


def test_skill_browse_scope_is_local_bounded_and_fingerprints_full_scope():
    scope = SkillBrowseScope(query="  Needle  ", sort="STATUS", page=2)

    assert scope.backend == "local"
    assert scope.query == "Needle"
    assert scope.sort == "status"
    assert scope.page_size == 20
    assert scope.fingerprint != SkillBrowseScope(query="Needle", page=1).fingerprint


def test_skill_browse_result_validates_exact_page_and_source_wide_trust():
    scope = SkillBrowseScope(query="needle", sort="status", page=2)
    result = build_skill_browse_result(
        scope,
        {
            "skills": [_summary("skill-20", trust_blocked=True)],
            "count": 1,
            "total": 21,
            "limit": 20,
            "offset": 20,
            "blocked_total": 4,
            "first_blocked_skill_name": "blocked-alpha",
        },
        request_token=7,
    )

    assert result.page == 2
    assert result.total_items == 21
    assert result.blocked_total == 4
    assert result.first_blocked_skill_name == "blocked-alpha"
    assert result.items[0]["name"] == "skill-20"


def test_skill_browse_result_rejects_duplicate_or_inexact_page_rows():
    scope = SkillBrowseScope(page=1)
    duplicate = _summary("same")

    for skills, count, total in (
        ([duplicate, duplicate], 2, 2),
        ([_summary("only")], 1, 2),
    ):
        try:
            build_skill_browse_result(
                scope,
                {
                    "skills": skills,
                    "count": count,
                    "total": total,
                    "limit": 20,
                    "offset": 0,
                    "blocked_total": 0,
                    "first_blocked_skill_name": None,
                },
            )
        except ValueError:
            pass
        else:
            raise AssertionError("malformed Skill page must fail closed")


def test_skill_browse_result_rejects_contradictory_blocked_recovery_metadata():
    scope = SkillBrowseScope()

    try:
        build_skill_browse_result(
            scope,
            {
                "skills": [],
                "count": 0,
                "total": 0,
                "limit": 20,
                "offset": 0,
                "blocked_total": 0,
                "first_blocked_skill_name": "blocked-alpha",
            },
        )
    except ValueError:
        pass
    else:
        raise AssertionError("zero blocked total cannot expose a review target")


def test_skill_browse_result_applies_only_to_matching_loading_generation():
    scope = SkillBrowseScope()
    loading = begin_skill_browse(scope, request_token=3)
    late = build_skill_browse_result(
        scope,
        {
            "skills": [],
            "count": 0,
            "total": 0,
            "limit": 20,
            "offset": 0,
            "blocked_total": 0,
            "first_blocked_skill_name": None,
        },
        request_token=2,
    )

    assert apply_skill_browse_result(loading, late) is loading


def test_flags_line_variants():
    # task-418 copy pass: spell the invocability out instead of the bare
    # "user · agent" tokens (no legend existed anywhere in the UI).
    assert skill_flags_line(True, False) == "invocable: user & agent"
    assert skill_flags_line(True, True) == "invocable: user only"
    assert skill_flags_line(False, False) == "invocable: agent only"
    assert skill_flags_line(False, True) == "not invocable"


def test_skill_editor_mode_defaults_to_basic_and_accepts_only_known_values():
    assert coerce_skill_editor_mode(None) == "basic"
    assert coerce_skill_editor_mode("") == "basic"
    assert coerce_skill_editor_mode("expert") == "basic"
    assert coerce_skill_editor_mode("basic") == "basic"
    assert coerce_skill_editor_mode("advanced") == "advanced"


def test_skill_invocation_copy_treats_user_and_agent_as_independent_choices():
    assert (
        skill_invocation_copy(True, False) == "You and the agent can invoke this Skill."
    )
    assert skill_invocation_copy(True, True) == "Only you can invoke this Skill."
    assert (
        skill_invocation_copy(False, False) == "Only the agent can invoke this Skill."
    )
    assert skill_invocation_copy(False, True) == (
        "Reference only — neither you nor the agent can invoke this Skill."
    )


def test_skill_trust_details_expand_only_for_actionable_safety_state():
    assert skill_trust_requires_details("trusted", False, ()) is False
    assert skill_trust_requires_details("pending_review", False, ()) is True
    assert skill_trust_requires_details("trusted", True, ()) is True
    assert skill_trust_requires_details("trusted", False, ("scripts/check.py",)) is True


def test_skill_allowed_tools_sequence_preserves_order_duplicates_and_unknowns():
    assert skill_allowed_tools_sequence(
        "read_file, mystery, read_file, calculator"
    ) == (
        "read_file",
        "mystery",
        "read_file",
        "calculator",
    )


def test_skill_allowed_tools_stay_exact_until_the_picker_is_explicitly_edited():
    captured = ("read_file", "mystery", "read_file", "calculator")
    assert (
        reconcile_skill_allowed_tools(
            captured,
            selected=("calculator",),
            catalog_order=("calculator", "read_file", "write_file"),
            picker_changed=False,
        )
        == captured
    )


def test_skill_allowed_tools_reconcile_only_known_user_edits_losslessly():
    captured = ("read_file", "mystery", "read_file", "calculator")
    assert reconcile_skill_allowed_tools(
        captured,
        selected=("read_file", "write_file"),
        catalog_order=("calculator", "read_file", "write_file"),
        picker_changed=True,
    ) == ("read_file", "mystery", "read_file", "write_file")


def test_shadow_predicate():
    assert skill_name_shadows_builtin("calculator") == "calculator"
    assert skill_name_shadows_builtin("skills") == "skills"
    assert skill_name_shadows_builtin("code-review") is None


def test_save_marks_needs_review_only_when_currently_trusted():
    assert save_marks_needs_review("trusted", False) is True
    assert save_marks_needs_review("quarantined_modified", True) is False


def test_editor_state_splits_frontmatter_and_body():
    detail = {
        "name": "code-review",
        "description": "Review code",
        "argument_hint": "[path]",
        "allowed_tools": ["calculator"],
        "user_invocable": True,
        "disable_model_invocation": False,
        "context": "inline",
        "model": None,
        "version": 3,
        "trust_status": "trusted",
        "trust_blocked": False,
        "supporting_files": {"notes.md": "hello"},
        "content": "---\nname: code-review\ndescription: Review code\n---\nReview {{args}} now.",
    }
    state = build_skill_editor_state(detail)
    assert state.name == "code-review" and state.argument_hint == "[path]"
    assert state.allowed_tools_csv == "calculator"
    assert state.body.strip() == "Review {{args}} now."
    # No bundle_files on this detail -> falls back to supporting_files
    # (task-11: nested/binary listing only kicks in when bundle_files is
    # present), reduced to SkillEditorSupportingFile rows (is_text=True,
    # the fallback path's default -- it only ever carries decoded text).
    assert state.supporting_files == (
        SkillEditorSupportingFile(name="notes.md", size=5, is_text=True),
    )
    assert state.version == 3


def test_editor_lists_nested_and_marks_binary():
    from tldw_chatbook.Library.library_skills_state import build_skill_editor_state

    detail = {
        "name": "demo",
        "content": "body",
        "version": 1,
        "supporting_files": {"references/api.md": "# api\n"},
        "bundle_files": [
            {
                "path": "references/api.md",
                "size": 6,
                "executable": False,
                "is_text": True,
            },
            {
                "path": "assets/logo.png",
                "size": 2048,
                "executable": False,
                "is_text": False,
            },
        ],
        "trust_status": "trusted",
        "trust_blocked": False,
    }
    state = build_skill_editor_state(detail)
    names = [f.name for f in state.supporting_files]
    assert "references/api.md" in names
    assert "assets/logo.png" in names  # binary listed
    binary = next(f for f in state.supporting_files if f.name == "assets/logo.png")
    assert binary.is_text is False  # view-only marker


def test_compose_roundtrips_through_frontmatter_grammar():
    detail = {
        "name": "code-review",
        "description": "Review code",
        "argument_hint": None,
        "allowed_tools": None,
        "user_invocable": True,
        "disable_model_invocation": False,
        "context": "fork",
        "model": None,
        "version": 1,
        "trust_status": "trusted",
        "trust_blocked": False,
        "supporting_files": None,
        "content": "---\nname: code-review\ndescription: Review code\n---\nBody here.",
    }
    state = build_skill_editor_state(detail)
    text = compose_skill_markdown(state, body="New body {{args}}")
    assert text.startswith("---\n") and "name: code-review" in text
    assert text.rstrip().endswith("New body {{args}}")


def test_classify_outcomes():
    assert classify_skill_save_error(None, "local_skill_exists:x", None) == "exists"
    assert (
        classify_skill_save_error(None, "local_skill_version_conflict:x", None)
        == "version-conflict"
    )
    assert (
        classify_skill_save_error(
            None,
            "",
            SkillTrustBlockedError(
                skill_name="x",
                reason_code="skill_modified",
                trust_status="quarantined_modified",
            ),
        )
        == "trust-blocked"
    )
    assert classify_skill_save_error({"name": "x"}, "", None) == "ok"


def test_pure_module_has_no_forbidden_imports():
    import tldw_chatbook.Library.library_skills_state as mod

    with open(mod.__file__, encoding="utf-8") as handle:
        src = handle.read()
    for forbidden in (
        "textual",
        "sqlite3",
        "tldw_chatbook.DB",
        "tldw_chatbook.app",
        "httpx",
        "requests",
    ):
        assert forbidden not in src


def test_shadow_name_set_stays_in_sync_with_real_sources():
    """Drift guard: _SHADOWED_BUILTIN_NAMES must cover all real builtin/command names.

    This test fails when a new builtin tool/command isn't added to the shadow set
    -- update _SHADOWED_BUILTIN_NAMES in library_skills_state.py when it fires.

    TASK-13214 AC#3: the four sources are collected FIRST and asserted ONCE,
    so one source's gap can no longer mask another's -- the original
    three-assert version short-circuited in order, and the fleet-tools gap
    hid the video-command gap which hid the /research gap, serially, across
    three sightings.

    TASK-13214/F6: the builtin source is the GATE TABLE
    (`gateable_builtin_tools()`), not the live catalog -- `list_catalog()`
    omits gated-OFF tools, which is exactly how `expand_document` stayed
    invisible to this guard while every gate defaults OFF.
    """
    from tldw_chatbook.Agents.agent_models import RUNTIME_TOOL_NAMES
    from tldw_chatbook.Agents.tool_catalog import (
        BuiltinToolProvider,
        gateable_builtin_tools,
    )
    from tldw_chatbook.Chat.console_command_grammar import default_console_registry
    from tldw_chatbook.Library.library_skills_state import _SHADOWED_BUILTIN_NAMES

    sources = {
        "RUNTIME_TOOL_NAMES": set(RUNTIME_TOOL_NAMES),
        "BuiltinToolProvider catalog": {
            e.name for e in BuiltinToolProvider().list_catalog()
        },
        "gateable builtins (gate table, incl. gated-off)": {
            gate.tool_name for gate in gateable_builtin_tools()
        },
        "ConsoleCommandRegistry": set(default_console_registry().available_names()),
    }
    uncovered = {
        source: names - _SHADOWED_BUILTIN_NAMES
        for source, names in sources.items()
        if names - _SHADOWED_BUILTIN_NAMES
    }
    assert not uncovered, (
        "Shadow-guard drift -- ALL gaps across ALL sources (nothing masked): "
        f"{ {source: sorted(names) for source, names in uncovered.items()} }. "
        "Add them to _SHADOWED_BUILTIN_NAMES in "
        "tldw_chatbook/Library/library_skills_state.py -- do not accept this "
        "as a baseline failure (task-580)."
    )


def test_build_editor_state_marks_derived_description_and_keeps_field_empty():
    """task-419: when the SKILL.md frontmatter has NO description, the
    service derives one from the first body line for list display -- the
    editor must not echo that into the Description field as if the user
    had written it (a later save would ratchet it into the frontmatter)."""
    from tldw_chatbook.Library.library_skills_state import build_skill_editor_state

    state = build_skill_editor_state(
        {
            "name": "demo",
            "description": "First body line.",
            "content": "---\nname: demo\n---\nFirst body line.\nMore.",
        }
    )
    assert state.description == ""
    assert state.description_derived is True


def test_build_editor_state_keeps_real_frontmatter_description():
    from tldw_chatbook.Library.library_skills_state import build_skill_editor_state

    state = build_skill_editor_state(
        {
            "name": "demo",
            "description": "Real description.",
            "content": "---\nname: demo\ndescription: Real description.\n---\nBody.",
        }
    )
    assert state.description == "Real description."
    assert state.description_derived is False


def test_skill_trust_header_line_maps_postures():
    from tldw_chatbook.Library.library_skills_state import skill_trust_header_line

    assert skill_trust_header_line("needs_setup", 0)[1] == "setup"
    # task-32363: the banner states the precedence -- with no trust store
    # there is nothing to verify an approval against, so an approved skill
    # reads "needs review" beside an unapproved one and the list looks
    # wrong rather than unverifiable.
    assert skill_trust_header_line("needs_setup", 0)[0] == (
        'Skill trust isn\'t set up, so every skill you added reads "needs review" '
        "— built-in skills don't need it. Set it up to review and use yours."
    )
    # TASK-32954: built-in rows show ✓ (they skip the trust store), so the
    # banner must not claim they need review too.
    assert "built-in skills don't need it" in skill_trust_header_line("needs_setup", 0)[0]
    assert skill_trust_header_line("needs_resetup", 0)[1] == "resetup"
    assert "again after an update" in skill_trust_header_line("needs_resetup", 0)[0]
    assert skill_trust_header_line("unavailable", 0)[1] == "retry"
    assert skill_trust_header_line("locked", 0)[1] == "unlock"
    # ready + blocked skills -> review; ready + none -> quiet 'ready'
    assert skill_trust_header_line("ready", 3)[1] == "review"
    assert "3 skill" in skill_trust_header_line("ready", 3)[0]
    assert skill_trust_header_line("ready", 0)[1] == ""
    # error posture (corrupt/tampered manifest) -> still a header, with a
    # list-level recovery action (reuses "resetup" -- reset-then-bootstrap).
    assert skill_trust_header_line("error", 0)[1] == "resetup"
    assert "can't be verified" in skill_trust_header_line("error", 0)[0]
    # disabled/empty posture -> hidden
    assert skill_trust_header_line("", 0) is None


def test_console_command_names_are_treated_as_shadowing():
    """task-580 (AC#3): a skill named after a console command shadows it.

    `rewind` and `generate-image` were missing from the set, so a skill by
    either name was silently NOT recognised as shadowing a built-in, unlike
    every other command. Pinned by name rather than by re-deriving the
    registry, so this keeps failing if someone removes them.
    """
    from tldw_chatbook.Library.library_skills_state import skill_name_shadows_builtin

    for name in ("rewind", "generate-image"):
        assert skill_name_shadows_builtin(name) == name
        assert skill_name_shadows_builtin(f"  {name.upper()} ") == name


def test_plugin_owned_editor_preserves_typed_owner_and_unknown_trust():
    from tldw_chatbook.Library.library_skills_state import build_skill_editor_state

    state = build_skill_editor_state(
        {
            "name": "display:ambiguous",
            "plugin_owned": True,
            "plugin_installation_id": "installation-42",
            "plugin_component_id": "skill:read",
        }
    )
    assert state.plugin_installation_id == "installation-42"
    assert state.plugin_component_id == "skill:read"
    assert state.plugin_owned and state.trust_blocked
    assert state.trust_status == "plugin_managed"
    standalone = build_skill_editor_state({"name": "normal"})
    assert not standalone.plugin_owned
    assert standalone.trust_status == "trusted"


def test_editor_state_populates_supporting_file_contents_and_filters_non_str():
    from types import MappingProxyType

    import pytest

    detail = {
        "name": "demo",
        "content": "---\nname: demo\ndescription: d\n---\nbody",
        "supporting_files": {
            "references/api.md": "# api\n",
            "scripts/helper.py": "print('ok')\n",
            123: "non-str-key",
            "bad-val.txt": b"bytes-not-str",
            "none-val.txt": None,
        },
        "bundle_files": [
            {"path": "references/api.md", "size": 6, "is_text": True},
            {"path": "scripts/helper.py", "size": 12, "is_text": True},
            {"path": "assets/logo.png", "size": 2048, "is_text": False},
        ],
    }
    state = build_skill_editor_state(detail)
    assert isinstance(state.supporting_file_contents, MappingProxyType)
    assert dict(state.supporting_file_contents) == {
        "references/api.md": "# api\n",
        "scripts/helper.py": "print('ok')\n",
    }
    with pytest.raises(TypeError):
        state.supporting_file_contents["extra.md"] = "nope"  # type: ignore[index]

    empty_state = build_skill_editor_state({"name": "empty", "supporting_files": None})
    assert isinstance(empty_state.supporting_file_contents, MappingProxyType)
    assert dict(empty_state.supporting_file_contents) == {}

    malformed_state = build_skill_editor_state({"name": "bad", "supporting_files": ["not-a-dict"]})
    assert dict(malformed_state.supporting_file_contents) == {}


def test_build_supporting_file_draft_separates_text_and_binary():
    from types import MappingProxyType

    from tldw_chatbook.Library.library_skills_state import (
        SkillSupportingFileDraft,
        build_supporting_file_draft,
    )

    state = build_skill_editor_state(
        {
            "name": "demo",
            "content": "body",
            "supporting_files": {"references/api.md": "# api\n"},
            "bundle_files": [
                {"path": "references/api.md", "size": 6, "is_text": True},
                {"path": "assets/logo.png", "size": 2048, "is_text": False},
            ],
        }
    )
    draft = build_supporting_file_draft(state)
    assert isinstance(draft, SkillSupportingFileDraft)
    assert isinstance(draft.baseline, MappingProxyType)
    assert isinstance(draft.staged_contents, MappingProxyType)
    assert dict(draft.baseline) == {"references/api.md": "# api\n"}
    assert dict(draft.staged_contents) == {"references/api.md": "# api\n"}
    assert draft.deleted_paths == frozenset()
    assert draft.binary_files == (
        SkillEditorSupportingFile(name="assets/logo.png", size=2048, is_text=False),
    )
    assert draft.selected_path == ""


def test_stage_add_supporting_file_validates_and_checks_collisions():
    import pytest

    from tldw_chatbook.Library.library_skills_state import (
        build_supporting_file_draft,
        stage_add_supporting_file,
        stage_remove_supporting_file,
    )

    state = build_skill_editor_state(
        {
            "name": "demo",
            "content": "body",
            "supporting_files": {"scripts/Tool.py": "print(1)\n"},
            "bundle_files": [
                {"path": "scripts/Tool.py", "size": 9, "is_text": True},
                {"path": "assets/Logo.png", "size": 100, "is_text": False},
            ],
        }
    )
    draft = build_supporting_file_draft(state)

    # Strips whitespace and sets selected_path
    added = stage_add_supporting_file(draft, "  references/guide.md  ", "# Guide\n")
    assert added.selected_path == "references/guide.md"
    assert added.staged_contents["references/guide.md"] == "# Guide\n"
    assert "references/guide.md" not in draft.staged_contents  # pure/immutable

    # Rejects invalid paths and SKILL.md (any case)
    for bad_path in ("", "../escape.txt", "/abs/path.txt", "a\\b.txt", "SKILL.md", "sub/skill.MD"):
        with pytest.raises(ValueError):
            stage_add_supporting_file(draft, bad_path, "x")

    # Rejects NUL bytes
    with pytest.raises(ValueError, match="NUL"):
        stage_add_supporting_file(draft, "references/null.txt", "abc\x00def")

    # Rejects case-folded duplicate against active text or binary files
    with pytest.raises(ValueError):
        stage_add_supporting_file(draft, "scripts/Tool.py", "dup")
    with pytest.raises(ValueError):
        stage_add_supporting_file(draft, "scripts/tool.py", "case-dup")
    with pytest.raises(ValueError):
        stage_add_supporting_file(draft, "assets/logo.png", "bin-case-dup")

    # Deleting a baseline file then re-adding exact path un-deletes it;
    # re-adding with different casing is rejected as colliding with the deleted baseline path.
    removed = stage_remove_supporting_file(draft, "scripts/Tool.py")
    assert "scripts/Tool.py" in removed.deleted_paths
    with pytest.raises(ValueError):
        stage_add_supporting_file(removed, "scripts/tool.py", "wrong-case")
    restored = stage_add_supporting_file(removed, "scripts/Tool.py", "print(2)\n")
    assert "scripts/Tool.py" not in restored.deleted_paths
    assert restored.staged_contents["scripts/Tool.py"] == "print(2)\n"
    assert restored.selected_path == "scripts/Tool.py"


def test_stage_add_and_update_enforce_utf8_byte_and_count_limits(monkeypatch):
    import pytest

    from tldw_chatbook.Library import library_skills_state as state_mod
    from tldw_chatbook.Library.library_skills_state import (
        build_supporting_file_draft,
        stage_add_supporting_file,
        stage_update_supporting_file,
    )

    state = build_skill_editor_state(
        {
            "name": "demo",
            "content": "body",
            "supporting_files": {"a.txt": "hi"},
            "bundle_files": [
                {"path": "a.txt", "size": 2, "is_text": True},
                {"path": "b.bin", "size": 10, "is_text": False},
            ],
        }
    )
    draft = build_supporting_file_draft(state)

    # Multi-byte UTF-8 check: 4 chars * 3 bytes = 12 bytes
    monkeypatch.setattr(state_mod, "MAX_SUPPORTING_FILE_BYTES", 10)
    with pytest.raises(ValueError):
        stage_add_supporting_file(draft, "u.txt", "\u2603" * 4)
    with pytest.raises(ValueError):
        stage_update_supporting_file(draft, "a.txt", "\u2603" * 4)

    monkeypatch.setattr(state_mod, "MAX_SUPPORTING_FILE_BYTES", 100)
    monkeypatch.setattr(state_mod, "MAX_SUPPORTING_FILES_TOTAL_BYTES", 15)
    # 2 ("hi") + 10 (binary) + 4 ("abcd") = 16 > 15
    with pytest.raises(ValueError):
        stage_add_supporting_file(draft, "c.txt", "abcd")
    # Updating a.txt to 6 bytes -> 6 + 10 = 16 > 15
    with pytest.raises(ValueError):
        stage_update_supporting_file(draft, "a.txt", "123456")

    monkeypatch.setattr(state_mod, "MAX_SUPPORTING_FILES_TOTAL_BYTES", 1000)
    monkeypatch.setattr(state_mod, "MAX_SUPPORTING_FILES_COUNT", 2)
    # Currently 1 text + 1 binary = 2 -> adding another exceeds 2
    with pytest.raises(ValueError):
        stage_add_supporting_file(draft, "c.txt", "ok")


def test_stage_update_remove_select_and_delta_transitions():
    import pytest

    from tldw_chatbook.Library.library_skills_state import (
        build_supporting_file_draft,
        stage_add_supporting_file,
        stage_remove_supporting_file,
        stage_select_supporting_file,
        stage_update_supporting_file,
        supporting_file_delta,
        supporting_file_draft_dirty,
    )

    state = build_skill_editor_state(
        {
            "name": "demo",
            "content": "body",
            "supporting_files": {
                "a.md": "alpha",
                "b.md": "bravo",
                "c.md": "charlie",
            },
        }
    )
    draft = build_supporting_file_draft(state)
    assert supporting_file_delta(draft) == {}
    assert supporting_file_draft_dirty(draft) is False

    # Select transitions
    with pytest.raises(ValueError):
        stage_select_supporting_file(draft, "missing.md")
    draft = stage_select_supporting_file(draft, "b.md")
    assert draft.selected_path == "b.md"
    assert stage_select_supporting_file(draft, "").selected_path == ""

    # Update transitions + NUL/missing checks
    with pytest.raises(ValueError):
        stage_update_supporting_file(draft, "missing.md", "x")
    with pytest.raises(ValueError, match="NUL"):
        stage_update_supporting_file(draft, "b.md", "bad\x00")

    updated = stage_update_supporting_file(draft, "b.md", "bravo-2")
    assert updated.selected_path == "b.md"
    assert supporting_file_delta(updated) == {"b.md": "bravo-2"}
    assert supporting_file_draft_dirty(updated) is True

    # Reverting back to baseline makes delta empty and dirty False
    reverted = stage_update_supporting_file(updated, "b.md", "bravo")
    assert supporting_file_delta(reverted) == {}
    assert supporting_file_draft_dirty(reverted) is False

    # Remove non-selected preserves selection
    rem_c = stage_remove_supporting_file(updated, "c.md")
    assert rem_c.selected_path == "b.md"
    assert rem_c.deleted_paths == frozenset({"c.md"})
    assert supporting_file_delta(rem_c) == {"b.md": "bravo-2", "c.md": None}

    # Remove selected moves to next sorted remaining path (or previous if last)
    rem_b = stage_remove_supporting_file(draft, "b.md")
    assert rem_b.selected_path == "c.md"
    rem_c_last = stage_remove_supporting_file(rem_b, "c.md")
    assert rem_c_last.selected_path == "a.md"
    rem_a_empty = stage_remove_supporting_file(rem_c_last, "a.md")
    assert rem_a_empty.selected_path == ""

    # Adding then removing a new file does not mark it in deleted_paths or dirty
    with_new = stage_add_supporting_file(draft, "new.md", "hello")
    assert supporting_file_delta(with_new) == {"new.md": "hello"}
    after_rem_new = stage_remove_supporting_file(with_new, "new.md")
    assert "new.md" not in after_rem_new.deleted_paths
    assert supporting_file_delta(after_rem_new) == {}
    assert supporting_file_draft_dirty(after_rem_new) is False

    with pytest.raises(ValueError):
        stage_remove_supporting_file(draft, "nonexistent.md")


def test_next_starter_file_path_avoids_active_binary_and_deleted_collisions():
    import ast
    import pytest

    from tldw_chatbook.Library.library_skills_state import (
        build_supporting_file_draft,
        next_starter_file_path,
        stage_add_supporting_file,
        stage_remove_supporting_file,
    )

    state = build_skill_editor_state(
        {
            "name": "demo",
            "content": "body",
            "supporting_files": {
                "scripts/TOOL.py": "print('baseline')\n",
                "references/guide.md": "# existing\n",
            },
            "bundle_files": [
                {"path": "scripts/TOOL.py", "size": 18, "is_text": True},
                {"path": "scripts/tool-2.py", "size": 10, "is_text": False},
                {"path": "references/guide.md", "size": 11, "is_text": True},
            ],
        }
    )
    draft = build_supporting_file_draft(state)
    # Delete scripts/TOOL.py -> still collides via deleted_paths
    draft = stage_remove_supporting_file(draft, "scripts/TOOL.py")
    # Add scripts/tool-3.py in staged_contents
    draft = stage_add_supporting_file(draft, "scripts/tool-3.py", "x")

    py_path, py_body = next_starter_file_path(draft, "python")
    assert py_path == "scripts/tool-4.py"
    assert py_body.startswith("#!/usr/bin/env python3\n")
    assert "sys.argv[1:]" in py_body
    ast.parse(py_body)

    sh_path, sh_body = next_starter_file_path(draft, "shell")
    assert sh_path == "scripts/tool.sh"
    assert sh_body.startswith("#!/bin/sh\nset -eu\n")

    draft_with_sh = stage_add_supporting_file(draft, sh_path, sh_body)
    sh_path_2, _ = next_starter_file_path(draft_with_sh, "shell")
    assert sh_path_2 == "scripts/tool-2.sh"

    ref_path, ref_body = next_starter_file_path(draft, "reference")
    assert ref_path == "references/guide-2.md"
    assert ref_body.strip().startswith("#")

    with pytest.raises(ValueError):
        next_starter_file_path(draft, "unknown")  # type: ignore[arg-type]


def test_compose_skill_markdown_matches_render_skill_markdown():
    from tldw_chatbook.tldw_api.skills_schemas import render_skill_markdown

    detail = {
        "name": "code-review",
        "description": "Review code",
        "argument_hint": "[path]",
        "allowed_tools": ["calculator", "fs_read"],
        "user_invocable": False,
        "disable_model_invocation": True,
        "context": "fork",
        "model": "gpt-4o",
        "version": 2,
        "content": "---\nname: code-review\ndescription: Review code\n---\nOld body",
    }
    state = build_skill_editor_state(detail)
    composed = compose_skill_markdown(state, body="New body\n")
    rendered = render_skill_markdown(
        name="code-review",
        description="Review code",
        body="New body\n",
        argument_hint="[path]",
        allowed_tools=["calculator", "fs_read"],
        user_invocable=False,
        disable_model_invocation=True,
        context="fork",
        model="gpt-4o",
    )
    assert composed == rendered

    minimal_state = build_skill_editor_state({"name": "mini", "content": "body"})
    assert compose_skill_markdown(minimal_state, body="B") == render_skill_markdown(
        name="mini",
        description="",
        body="B",
    )


def test_stage_add_rejects_prefix_collisions_and_delta_emits_deletes_before_adds():
    import pytest

    from tldw_chatbook.Library.library_skills_state import (
        build_supporting_file_draft,
        stage_add_supporting_file,
        stage_remove_supporting_file,
        supporting_file_delta,
    )

    state = build_skill_editor_state(
        {
            "name": "demo",
            "content": "body",
            "supporting_files": {
                "scripts/tool.py": "print(1)\n",
                "notes": "flat-file\n",
            },
            "bundle_files": [
                {"path": "scripts/tool.py", "size": 9, "is_text": True},
                {"path": "notes", "size": 10, "is_text": True},
                {"path": "assets/logo.png", "size": 16, "is_text": False},
            ],
        }
    )
    draft = build_supporting_file_draft(state)

    # Prefix collisions against active text files (exact & case-folded, both directions)
    with pytest.raises(ValueError, match="prefix collision"):
        stage_add_supporting_file(draft, "scripts", "clash")
    with pytest.raises(ValueError, match="prefix collision"):
        stage_add_supporting_file(draft, "Scripts", "clash")
    with pytest.raises(ValueError, match="prefix collision"):
        stage_add_supporting_file(draft, "notes/sub.md", "clash")
    with pytest.raises(ValueError, match="prefix collision"):
        stage_add_supporting_file(draft, "NOTES/sub.md", "clash")

    # Prefix collisions against binary files (both directions)
    with pytest.raises(ValueError, match="prefix collision"):
        stage_add_supporting_file(draft, "assets", "clash")
    with pytest.raises(ValueError, match="prefix collision"):
        stage_add_supporting_file(draft, "ASSETS", "clash")
    with pytest.raises(ValueError, match="prefix collision"):
        stage_add_supporting_file(draft, "assets/logo.png/extra.txt", "clash")

    # Deleting scripts/tool.py allows adding "scripts", and delta emits deletes FIRST
    draft = stage_remove_supporting_file(draft, "scripts/tool.py")
    draft = stage_add_supporting_file(draft, "scripts", "now-a-file\n")
    draft = stage_add_supporting_file(draft, "a-first.md", "alpha\n")

    delta = supporting_file_delta(draft)
    assert delta == {
        "scripts/tool.py": None,
        "a-first.md": "alpha\n",
        "scripts": "now-a-file\n",
    }
    keys = list(delta.keys())
    assert keys[0] == "scripts/tool.py"
    assert delta[keys[0]] is None
    assert all(delta[k] is not None for k in keys[1:])


def test_library_skills_state_limits_match_schemas_and_import_is_lazy():
    import os
    import subprocess
    import sys
    from pathlib import Path

    from tldw_chatbook.Library import library_skills_state as state_mod
    from tldw_chatbook.tldw_api import skills_schemas

    assert state_mod.MAX_SUPPORTING_FILE_BYTES == skills_schemas.MAX_SUPPORTING_FILE_BYTES
    assert state_mod.MAX_SUPPORTING_FILES_COUNT == skills_schemas.MAX_SUPPORTING_FILES_COUNT
    assert (
        state_mod.MAX_SUPPORTING_FILES_TOTAL_BYTES
        == skills_schemas.MAX_SUPPORTING_FILES_TOTAL_BYTES
    )

    repo_root = str(Path(state_mod.__file__).resolve().parents[2])
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else repo_root
    )
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, tldw_chatbook.Library.library_skills_state; "
                "assert 'tldw_chatbook.tldw_api.skills_schemas' not in sys.modules, "
                "'library_skills_state eagerly imported tldw_api.skills_schemas'"
            ),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr or probe.stdout

