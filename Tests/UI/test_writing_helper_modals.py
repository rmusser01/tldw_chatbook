from __future__ import annotations

from typing import Any

import pytest
from textual.app import App, ComposeResult
from textual.containers import VerticalScroll
from textual.widgets import Button, Checkbox, Input, Static

from Tests.UI.consolidated_css import APP_STYLESHEETS


def _make_modal_app() -> App[None]:
    class _ModalApp(App[None]):
        CSS_PATH = [str(p) for p in APP_STYLESHEETS]

        def compose(self) -> ComposeResult:
            yield Static("base")

    return _ModalApp()


def _character_job(**overrides: Any) -> dict[str, Any]:
    job: dict[str, Any] = {
        "id": "job-char-1",
        "source": "local",
        "project_id": "proj-1",
        "kind": "character",
        "status": "ready",
        "title": "Elena Vance [Draft]",
        "prompt": "Draft a smuggler captain",
        "origin_scene_id": "scene-1",
        "provider_label": "openai:gpt-4o [fast]",
        "result_markdown": "",
        "result_payload": {
            "structured_valid": True,
            "draft": {
                "name": "Elena Vance",
                "role": "supporting",
                "personality": "Guarded and sharp [bold] [/red]",
            },
        },
    }
    job.update(overrides)
    return job


@pytest.mark.asyncio
async def test_dispatch_modal_research_sources_and_submission() -> None:
    from tldw_chatbook.Widgets.Writing.writing_helper_modals import (
        HelperDispatchResult,
        WritingHelperDispatchModal,
    )

    results: list[HelperDispatchResult | None] = []
    app = _make_modal_app()

    async with app.run_test() as pilot:
        long_prompt = "  " + ("x" * 520)
        app.push_screen(
            WritingHelperDispatchModal(
                kind="research",
                provider_label="openai:gpt-4o [test]",
                initial_prompt=long_prompt,
                has_active_scene=True,
            ),
            callback=results.append,
        )
        await pilot.pause()

        screen = app.screen
        assert isinstance(screen, WritingHelperDispatchModal)
        prompt_input = screen.query_one("#writing-helper-prompt", Input)
        assert screen.focused is prompt_input
        # [:500].strip() -> 2 leading spaces + 498 'x' chars -> 498 chars
        assert len(prompt_input.value) == 498

        # All 3 research sources checked and enabled
        assert screen.query("#writing-helper-sources")
        proj_cb = screen.query_one("#writing-helper-src-project", Checkbox)
        lib_cb = screen.query_one("#writing-helper-src-library", Checkbox)
        web_cb = screen.query_one("#writing-helper-src-web", Checkbox)
        assert proj_cb.value is True and proj_cb.disabled is False
        assert lib_cb.value is True and lib_cb.disabled is False
        assert web_cb.value is True and web_cb.disabled is False

        egress = screen.query_one("#writing-helper-egress-notice", Static)
        assert egress.display is True
        assert "openai:gpt-4o [test]" in str(egress.render())

        # Uncheck web, submit via Enter -> returns project + library
        web_cb.value = False
        prompt_input.value = "  tide tables  "
        await pilot.press("enter")
        await pilot.pause()
        assert results[-1] == HelperDispatchResult(
            prompt="tide tables", sources=("project", "library")
        )

        # Without active scene: project is unchecked & disabled; show_egress_notice=False hides notice
        app.push_screen(
            WritingHelperDispatchModal(
                kind="research",
                provider_label="openai:gpt-4o",
                has_active_scene=False,
                show_egress_notice=False,
            ),
            callback=results.append,
        )
        await pilot.pause()
        screen = app.screen
        proj_cb = screen.query_one("#writing-helper-src-project", Checkbox)
        lib_cb = screen.query_one("#writing-helper-src-library", Checkbox)
        web_cb = screen.query_one("#writing-helper-src-web", Checkbox)
        assert proj_cb.value is False
        assert proj_cb.disabled is True
        assert lib_cb.value is True
        assert web_cb.value is True
        assert not screen.query("#writing-helper-egress-notice") or (
            screen.query_one("#writing-helper-egress-notice", Static).display is False
        )

        screen.query_one("#writing-helper-prompt", Input).value = "harbor history"
        await pilot.click("#writing-helper-submit")
        await pilot.pause()
        assert results[-1] == HelperDispatchResult(
            prompt="harbor history", sources=("library", "web")
        )


@pytest.mark.asyncio
async def test_dispatch_modal_non_research_validation_block_and_cancel() -> None:
    from tldw_chatbook.Widgets.Writing.writing_helper_modals import (
        HelperDispatchResult,
        WritingHelperDispatchModal,
    )

    results: list[HelperDispatchResult | None] = []
    app = _make_modal_app()

    async with app.run_test() as pilot:
        # Character kind hides source checkboxes and egress notice
        app.push_screen(
            WritingHelperDispatchModal(
                kind="character",
                provider_label="anthropic:claude",
            ),
            callback=results.append,
        )
        await pilot.pause()
        screen = app.screen
        assert not screen.query("#writing-helper-sources")
        assert not screen.query("#writing-helper-egress-notice") or (
            screen.query_one("#writing-helper-egress-notice", Static).display is False
        )
        assert screen.query_one("#writing-helper-error", Static).display is False

        # Empty prompt shows inline error and stays open
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, WritingHelperDispatchModal)
        err = screen.query_one("#writing-helper-error", Static)
        assert err.display is True
        assert "Enter a topic or instruction." in str(err.render())

        # Valid prompt submits with empty sources tuple
        screen.query_one("#writing-helper-prompt", Input).value = "Harbor master"
        await pilot.press("enter")
        await pilot.pause()
        assert results[-1] == HelperDispatchResult(prompt="Harbor master", sources=())

        # World-info & custom also hide sources; Escape returns None
        for kind in ("world_info", "custom"):
            app.push_screen(
                WritingHelperDispatchModal(kind=kind, provider_label="local:ollama"),
                callback=results.append,
            )
            await pilot.pause()
            assert not app.screen.query("#writing-helper-sources")
            await pilot.press("escape")
            await pilot.pause()
            assert results[-1] is None

        # block_reason disables submit, renders block notice, and ignores Enter
        app.push_screen(
            WritingHelperDispatchModal(
                kind="custom",
                provider_label="Unconfigured",
                block_reason="No provider configured [check settings]",
                initial_prompt="Run check",
            ),
            callback=results.append,
        )
        await pilot.pause()
        screen = app.screen
        submit_btn = screen.query_one("#writing-helper-submit", Button)
        block_notice = screen.query_one("#writing-helper-block-notice", Static)
        assert submit_btn.disabled is True
        assert block_notice.display is True
        assert "No provider configured [check settings]" in str(block_notice.render())
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, WritingHelperDispatchModal)
        await pilot.click("#writing-helper-cancel")
        await pilot.pause()
        assert results[-1] is None


@pytest.mark.asyncio
async def test_review_modal_ready_character_and_duplicate_rename_and_disabled_save() -> None:
    from tldw_chatbook.Widgets.Writing.writing_helper_modals import (
        HelperReviewAction,
        WritingHelperReviewModal,
    )

    results: list[HelperReviewAction | None] = []
    app = _make_modal_app()

    async with app.run_test() as pilot:
        job = _character_job()
        app.push_screen(
            WritingHelperReviewModal(
                job=job,
                target_label="Scene: Harbor Dawn [1]",
                duplicate_name_warning="A character named 'Elena Vance' already exists",
            ),
            callback=results.append,
        )
        await pilot.pause()

        screen = app.screen
        assert isinstance(screen, WritingHelperReviewModal)
        scroll = screen.query_one("#writing-helper-review-scroll", VerticalScroll)
        assert screen.focused is scroll

        # Markup safety: Rich brackets rendered verbatim without MarkupError or stripping
        heading = screen.query_one("#writing-helper-review-heading", Static)
        meta = screen.query_one("#writing-helper-review-meta", Static)
        body = screen.query_one("#writing-helper-review-body", Static)
        dup_warn = screen.query_one("#writing-helper-duplicate-warning", Static)
        rename_input = screen.query_one("#writing-helper-rename-input", Input)
        save_btn = screen.query_one("#writing-helper-review-save", Button)

        assert "[Character] Elena Vance [Draft]" in str(heading.render())
        assert "Scene: Harbor Dawn [1]" in str(meta.render())
        assert "openai:gpt-4o [fast]" in str(meta.render())
        body_rendered = str(body.render())
        assert "[bold]" in body_rendered
        assert "[/red]" in body_rendered
        assert "already exists" in str(dup_warn.render())
        assert rename_input.value == "Elena Vance"
        assert str(save_btn.label) == "Save & Link"

        # Save with edited override name
        rename_input.value = "  Elena Voss  "
        await pilot.click("#writing-helper-review-save")
        await pilot.pause()
        assert results[-1] == HelperReviewAction(
            action="save", override_name="Elena Voss"
        )

        # Save with unchanged name -> override_name=None
        app.push_screen(
            WritingHelperReviewModal(
                job=_character_job(origin_scene_id=None),
                target_label="Project: Smuggler's Cove",
                duplicate_name_warning="Duplicate",
            ),
            callback=results.append,
        )
        await pilot.pause()
        save_btn = app.screen.query_one("#writing-helper-review-save", Button)
        assert str(save_btn.label) == "Save"
        await pilot.click("#writing-helper-review-save")
        await pilot.pause()
        assert results[-1] == HelperReviewAction(action="save", override_name=None)

        # World-info duplicate rename cleared to blank -> override_name=None
        world_job = {
            "id": "job-wi-1",
            "kind": "world_info",
            "status": "ready",
            "title": "Salt Guild",
            "prompt": "Draft lore",
            "provider_label": "openai:gpt-4o",
            "result_payload": {
                "structured_valid": True,
                "draft": {"name": "Salt Guild", "kind": "faction"},
            },
        }
        app.push_screen(
            WritingHelperReviewModal(
                job=world_job,
                target_label="Project",
                duplicate_name_warning="Duplicate lore",
            ),
            callback=results.append,
        )
        await pilot.pause()
        app.screen.query_one("#writing-helper-rename-input", Input).value = "   "
        await pilot.click("#writing-helper-review-save")
        await pilot.pause()
        assert results[-1] == HelperReviewAction(action="save", override_name=None)

        # save_disabled_reason disables Save and renders hint
        app.push_screen(
            WritingHelperReviewModal(
                job=_character_job(),
                target_label="Project",
                save_disabled_reason="Could not parse character fields [invalid JSON]",
            ),
            callback=results.append,
        )
        await pilot.pause()
        screen = app.screen
        assert not screen.query("#writing-helper-rename-input")
        assert screen.query_one("#writing-helper-review-save", Button).disabled is True
        hint = screen.query_one("#writing-helper-save-hint", Static)
        assert hint.display is True
        assert "Could not parse character fields [invalid JSON]" in str(hint.render())
        await pilot.click("#writing-helper-review-copy")
        await pilot.pause()
        assert results[-1] == HelperReviewAction(action="copy")


@pytest.mark.asyncio
async def test_review_modal_status_and_kind_variants() -> None:
    from tldw_chatbook.Widgets.Writing.writing_helper_modals import (
        HelperReviewAction,
        WritingHelperReviewModal,
    )

    results: list[HelperReviewAction | None] = []
    app = _make_modal_app()

    async with app.run_test() as pilot:
        # Ready research: Save Citations + Copy Brief + [S1] markup safety
        research_job = {
            "id": "job-res-1",
            "kind": "research",
            "status": "ready",
            "title": "Tide patterns",
            "prompt": "Check tides",
            "provider_label": "openai:gpt-4o",
            "result_markdown": "High tide arrives at dawn [S1] with [bold] surge.",
            "result_payload": {
                "citations": [{"tag": "S1", "source_title": "Almanac [1]", "url": "https://example.test"}]
            },
        }
        app.push_screen(
            WritingHelperReviewModal(job=research_job, target_label="Scene 1"),
            callback=results.append,
        )
        await pilot.pause()
        screen = app.screen
        assert str(screen.query_one("#writing-helper-review-save", Button).label) == "Save Citations"
        assert str(screen.query_one("#writing-helper-review-copy", Button).label) == "Copy Brief"
        assert "[S1]" in str(screen.query_one("#writing-helper-review-body", Static).render())
        await pilot.click("#writing-helper-review-save")
        await pilot.pause()
        assert results[-1] == HelperReviewAction(action="save", override_name=None)

        # Ready custom: Mark Done
        custom_job = {
            "id": "job-cust-1",
            "kind": "custom",
            "status": "ready",
            "title": "Pacing audit",
            "prompt": "Audit pacing",
            "provider_label": "openai:gpt-4o",
            "result_markdown": "Looks tight.",
        }
        app.push_screen(
            WritingHelperReviewModal(job=custom_job, target_label="Project"),
            callback=results.append,
        )
        await pilot.pause()
        await pilot.click("#writing-helper-review-mark-done")
        await pilot.pause()
        assert results[-1] == HelperReviewAction(action="mark_done")

        # Queued / Running: Cancel Job
        for active_status in ("queued", "running"):
            app.push_screen(
                WritingHelperReviewModal(
                    job={"id": f"j-{active_status}", "kind": "research", "status": active_status, "title": "Working", "prompt": "p", "provider_label": "openai:gpt-4o"},
                    target_label="Project",
                ),
                callback=results.append,
            )
            await pilot.pause()
            assert str(app.screen.query_one("#writing-helper-review-cancel", Button).label) == "Cancel Job"
            await pilot.click("#writing-helper-review-cancel")
            await pilot.pause()
            assert results[-1] == HelperReviewAction(action="cancel")

        # Failed / interrupted / cancelled: Retry + Discard
        for st in ("failed", "interrupted", "cancelled"):
            app.push_screen(
                WritingHelperReviewModal(
                    job={"id": f"j-{st}", "kind": "character", "status": st, "title": "Broken", "prompt": "p", "provider_label": "openai:gpt-4o", "error_message": "Timeout [504]"},
                    target_label="Project",
                    duplicate_name_warning="Should not show when not ready",
                    save_disabled_reason="Should not show when not ready",
                ),
                callback=results.append,
            )
            await pilot.pause()
            assert not app.screen.query("#writing-helper-rename-input")
            assert not app.screen.query("#writing-helper-save-hint")
            btn_id = "#writing-helper-review-discard" if st == "cancelled" else "#writing-helper-review-retry"
            expected_action = "discard" if st == "cancelled" else "retry"
            await pilot.click(btn_id)
            await pilot.pause()
            assert results[-1] == HelperReviewAction(action=expected_action)

        # Saved: Saved ✓ disabled + Delete
        app.push_screen(
            WritingHelperReviewModal(
                job=_character_job(status="saved"),
                target_label="Project",
            ),
            callback=results.append,
        )
        await pilot.pause()
        saved_btn = app.screen.query_one("#writing-helper-review-saved", Button)
        assert saved_btn.disabled is True
        assert str(saved_btn.label) == "Saved ✓"
        await pilot.click("#writing-helper-review-delete")
        await pilot.pause()
        assert results[-1] == HelperReviewAction(action="delete")

        # Esc closes with None
        app.push_screen(
            WritingHelperReviewModal(job=custom_job, target_label="Project"),
            callback=results.append,
        )
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert results[-1] is None
