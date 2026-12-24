"""Regression coverage for deterministic, complete modular CSS builds."""

import ast
from contextlib import suppress
from pathlib import Path
import json
import re

from Tests.private_profile import private_profile_test

import pytest
from textual.css.tokenize import tokenize

from tldw_chatbook.css import build_css as css_builder


_REPO_ROOT = Path(__file__).resolve().parents[2]
_CSS_ROOT = _REPO_ROOT / "tldw_chatbook/css"
_AGENTIC_SOURCE = _CSS_ROOT / "components/_agentic_terminal.tcss"
_SETTINGS_SOURCE = _CSS_ROOT / "components/_settings_splash_theme.tcss"
_BUNDLED_STYLESHEET = _CSS_ROOT / "tldw_cli_modular.tcss"

# TASK-25812/TASK-24459 + ADR-161 task 10: the build emits the bundle PLUS
# per-screen sheets split from the screen-owned sources (library, settings,
# evals, scheduling, watchlists). "Reaches the generated output" means the
# union -- a rule in a split sheet is exactly as live as one in the bundle
# (the agentic-derived sheets load via the owning screens' CSS_PATH; the
# feature sheets load via TldwCli._SCREEN_OWNED_ROUTE_CSS on first
# navigation). The console vocabulary rides the BUNDLE itself since task 10
# dissolved its (always-boot-parsed) generated sheet.
_GENERATED_SHEETS = (
    _BUNDLED_STYLESHEET,
    _CSS_ROOT / "screen_agentic_library.tcss",
    _CSS_ROOT / "screen_agentic_settings.tcss",
    _CSS_ROOT / "screen_feature_evals.tcss",
    _CSS_ROOT / "screen_feature_home.tcss",
    _CSS_ROOT / "screen_feature_kanban.tcss",
    _CSS_ROOT / "screen_feature_scheduling.tcss",
    _CSS_ROOT / "screen_feature_watchlists.tcss",
    _CSS_ROOT / "screen_feature_roleplay.tcss",
)


def _css_tokens(css: str) -> list[tuple[str, str]]:
    """Compare emitted rules/values independently of source prose and spacing."""
    return [(t.name, t.value) for t in tokenize(css, ("integrity", ""))
            if t.name != "whitespace"]


def _generated_css_text() -> str:
    return "\n".join(sheet.read_text(encoding="utf-8") for sheet in _GENERATED_SHEETS)


_LIBRARY_SCREEN_SOURCE = _REPO_ROOT / "tldw_chatbook/UI/Screens/library_screen.py"

#: ADR-161 task 10: the console vocabulary's source sheets (its generated
#: split sheet was dissolved into the bundle).
_CONSOLE_SOURCES = (
    _CSS_ROOT / "features/_console.tcss",
    _CSS_ROOT / "features/_console_panels.tcss",
)
#: The library vocabulary's source sheets (the split's modules).
_LIBRARY_SOURCES = (
    _CSS_ROOT / "features/_library.tcss",
    _CSS_ROOT / "features/_library_panels.tcss",
)
_SETTINGS_SOURCES = (_CSS_ROOT / "features/_settings.tcss",)


def _sources_text(paths) -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in paths)


def _detok(value: str) -> str:
    """Resolve the ADR-161 sizing-scale tokens to their literal values.

    The task-10 carve tokenized the moved vocabulary on arrival
    ($ds-space-N / $ds-size-N / $ds-percent-N / $ds-fr-N /
    $ds-{width,height}-full / $ds-{width,height}-fill), so app-tier text
    carries tokens where the fallback sources still carry literals. The
    1:1 token scales resolve mechanically; anything else passes through.
    """
    resolved = value
    for pattern, repl in (
        (r"\$ds-space-(\d+)", r"\1"),
        (r"\$ds-size-(\d+)", r"\1"),
        (r"\$ds-percent-(\d+)", r"\1%"),
        (r"\$ds-fr-(\d+)", r"\1fr"),
        (r"\$ds-width-full", "100%"),
        (r"\$ds-height-full", "100%"),
        (r"\$ds-width-fill", "1fr"),
        (r"\$ds-height-fill", "1fr"),
        (r"\$ds-height-auto", "auto"),
    ):
        resolved = re.sub(pattern, repl, resolved)
    return resolved

_LIBRARY_NOTES_COMPACT_GEOMETRY = {
    "#library-shell-grid.library-notes-compact #library-canvas": {
        "padding": "0",
        "margin": "0",
        "border": "none",
    },
    "#library-shell-grid.library-notes-compact": {
        "padding": "0",
        "margin": "0",
        "border": "none",
    },
    "#library-shell-grid.library-notes-compact #library-notes-canvas": {
        "height": "100%",
        "min-height": "0",
        "padding": "0",
        "margin": "0",
    },
    "#library-shell-grid.library-notes-compact #library-notes-authority": {
        "height": "2",
        "min-height": "2",
        "max-height": "2",
        "text-wrap": "wrap",
        "overflow": "hidden hidden",
    },
    "#library-shell-grid.library-notes-compact #library-notes-header": {
        "height": "1",
        "min-height": "1",
        "max-height": "1",
        "text-wrap": "nowrap",
        "text-overflow": "ellipsis",
    },
    "#library-shell-grid.library-notes-compact #library-notes-filter-row": {
        "height": "1",
        "min-height": "1",
        "max-height": "1",
    },
    "#library-shell-grid.library-notes-compact #library-notes-browse-actions": {
        "height": "1",
        "min-height": "1",
        "max-height": "1",
        "overflow-x": "hidden",
    },
    "#library-shell-grid.library-notes-compact #library-notes-sort-choices": {
        "height": "1",
        "min-height": "1",
        "max-height": "1",
        "overflow-x": "hidden",
    },
    "#library-shell-grid.library-notes-compact #library-notes-transfer-actions": {
        "height": "1",
        "min-height": "1",
        "max-height": "1",
        "overflow-x": "hidden",
    },
    "#library-shell-grid.library-notes-compact #library-notes-selection-actions": {
        "height": "1",
        "min-height": "1",
        "max-height": "1",
        "overflow-x": "hidden",
    },
    "#library-shell-grid.library-notes-compact #library-notes-status-row": {
        "height": "1",
        "min-height": "1",
        "max-height": "1",
    },
    "#library-shell-grid.library-notes-compact #library-notes-selection-status": {
        "height": "1",
        "min-height": "1",
        "max-height": "1",
    },
    "#library-shell-grid.library-notes-compact #library-notes-list": {
        "height": "1fr",
        "min-height": "0",
        "overflow-y": "auto",
        "overflow-x": "hidden",
    },
    "#library-shell-grid.library-notes-compact #library-note-heading": {
        "height": "1",
        "min-height": "1",
        "max-height": "1",
    },
    "#library-shell-grid.library-notes-compact #library-note-title-row": {
        "height": "1",
        "min-height": "1",
        "max-height": "1",
    },
    "#library-shell-grid.library-notes-compact #library-note-editor-region": {
        "height": "1fr",
        "min-height": "0",
        "overflow-y": "hidden",
        "overflow-x": "hidden",
    },
    "#library-shell-grid.library-notes-compact #library-note-body": {
        "height": "1fr",
        "min-height": "0",
        "max-height": "100%",
        "overflow-x": "hidden",
    },
    "#library-shell-grid.library-notes-compact #library-note-preview-region": {
        "height": "1fr",
        "min-height": "0",
        "max-height": "100%",
        "overflow-y": "auto",
        "overflow-x": "hidden",
    },
    "#library-shell-grid.library-notes-compact #library-note-preview-body": {
        "height": "auto",
        "min-height": "0",
        "border": "none",
        "overflow-y": "hidden",
        "overflow-x": "hidden",
    },
    "#library-shell-grid.library-notes-compact #library-note-status": {
        "height": "1",
        "min-height": "1",
        "max-height": "1",
        "text-wrap": "nowrap",
        "text-overflow": "ellipsis",
    },
    "#library-shell-grid.library-notes-compact .library-note-validation #library-note-status": {
        "height": "2",
        "min-height": "2",
        "max-height": "2",
        "text-wrap": "wrap",
    },
    "#library-shell-grid.library-notes-compact #library-note-primary-actions": {
        "height": "1",
        "min-height": "1",
        "max-height": "1",
        "overflow-x": "hidden",
    },
    "#library-shell-grid.library-notes-compact #library-note-conflict-region": {
        "height": "3",
        "min-height": "3",
        "max-height": "3",
    },
    "#library-shell-grid.library-notes-compact #library-note-conflict-copy": {
        "height": "2",
        "min-height": "2",
        "max-height": "2",
    },
    "#library-shell-grid.library-notes-compact #library-note-conflict-actions": {
        "height": "1",
        "min-height": "1",
        "max-height": "1",
        "overflow-x": "hidden",
    },
    "#library-shell-grid.library-notes-compact #library-note-delete-confirmation": {
        "height": "2",
        "min-height": "2",
        "max-height": "2",
    },
    "#library-shell-grid.library-notes-compact #library-note-delete-confirm-copy": {
        "height": "1",
        "min-height": "1",
        "max-height": "1",
        "text-wrap": "nowrap",
        "text-overflow": "ellipsis",
    },
    "#library-shell-grid.library-notes-compact #library-note-delete-actions": {
        "height": "1",
        "min-height": "1",
        "max-height": "1",
        "overflow-x": "hidden",
    },
    "#library-shell-grid.library-notes-compact #library-note-context-region": {
        "height": "1fr",
        "min-height": "0",
        "overflow-y": "auto",
        "overflow-x": "hidden",
    },
    # task-32177: #library-note-context-status was a dead duplicate of
    # #library-note-status (removed, not just hidden) -- its geometry entry
    # is gone with the widget.
    "#library-shell-grid.library-notes-compact #library-notes-create-heading": {
        "height": "1",
        "min-height": "1",
        "max-height": "1",
    },
    "#library-shell-grid.library-notes-compact #library-notes-create-viewport": {
        "height": "1fr",
        "min-height": "0",
        "overflow-y": "auto",
        "overflow-x": "hidden",
    },
    "#library-shell-grid.library-notes-compact #library-note-load-heading": {
        "height": "1",
        "min-height": "1",
        "max-height": "1",
    },
    "#library-shell-grid.library-notes-compact #library-note-loading": {
        "height": "1",
        "min-height": "1",
        "max-height": "1",
        "text-wrap": "nowrap",
        "text-overflow": "ellipsis",
    },
    "#library-shell-grid.library-notes-compact #library-note-load-state": {
        "height": "1fr",
        "min-height": "0",
        "overflow": "hidden",
    },
    "#library-shell-grid.library-notes-compact #library-note-loading-viewport": {
        "height": "1fr",
        "min-height": "0",
        "overflow-y": "auto",
        "overflow-x": "hidden",
    },
}


def _rule_body(css: str, selector: str) -> str:
    without_comments = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    body = None
    for match in re.finditer(
        r"(?P<selectors>[^{}]+)\{(?P<body>[^{}]*)\}", without_comments
    ):
        selectors = tuple(
            candidate.strip() for candidate in match.group("selectors").split(",")
        )
        if selector in selectors:
            body = match.group("body")
    if body is None:
        raise AssertionError(f"Missing CSS rule for {selector}")
    return body


@private_profile_test
def test_css_bundle_build_is_independent_of_wall_clock(
    request, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two identical source trees produce byte-identical app bundles."""
    css_dir = tmp_path / "css"
    css_dir.mkdir()
    (css_dir / "module.tcss").write_text("Screen { color: white; }\n")
    output = css_dir / "bundle.tcss"
    monkeypatch.setattr(css_builder, "CSS_MODULES", ["module.tcss"])

    class FirstClock:
        @staticmethod
        def now():
            return FirstClock()

        def strftime(self, _format: str) -> str:
            return "2026-08-29 01:00:00"

    class SecondClock(FirstClock):
        @staticmethod
        def now():
            return SecondClock()

        def strftime(self, _format: str) -> str:
            return "2026-08-29 02:00:00"

    monkeypatch.setattr(css_builder, "datetime", FirstClock, raising=False)
    css_builder.build_css(css_dir, output)
    first = output.read_bytes()
    monkeypatch.setattr(css_builder, "datetime", SecondClock, raising=False)
    css_builder.build_css(css_dir, output)

    assert output.read_bytes() == first


def _declarations(css: str, selector: str) -> dict[str, str]:
    """Return cascaded declarations for one literal selector."""
    without_comments = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    declarations = {}
    matched = False
    for match in re.finditer(
        r"(?P<selectors>[^{}]+)\{(?P<body>[^{}]*)\}", without_comments
    ):
        selectors = tuple(
            candidate.strip() for candidate in match.group("selectors").split(",")
        )
        if selector not in selectors:
            continue
        matched = True
        for raw in match.group("body").split(";"):
            if ":" not in raw:
                continue
            name, value = raw.split(":", 1)
            declarations[name.strip()] = value.strip()
    if not matched:
        raise AssertionError(f"Missing CSS rule for {selector}")
    return declarations


def _library_screen_default_css() -> str:
    """Read LibraryScreen's own CSS without importing the application.

    TASK-15450 renamed the attribute to ``BUNDLED_CSS``: the class no longer
    registers its own stylesheet source, it is lifted into the generated
    widget-defaults sheets at build time. Either name is accepted so this guard
    keeps working for classes that have not been consolidated.
    """
    wanted = {"DEFAULT_CSS", "BUNDLED_CSS"}
    module = ast.parse(_LIBRARY_SCREEN_SOURCE.read_text(encoding="utf-8"))
    for node in module.body:
        if not isinstance(node, ast.ClassDef) or node.name != "LibraryScreen":
            continue
        for statement in node.body:
            if not isinstance(statement, ast.Assign):
                continue
            if any(
                isinstance(target, ast.Name) and target.id in wanted
                for target in statement.targets
            ):
                value = ast.literal_eval(statement.value)
                assert isinstance(value, str)
                return value
    raise AssertionError("LibraryScreen widget CSS not found")


def _bundled_module(bundle: str, module_path: str) -> str:
    marker = f"/* ===== MODULE: {module_path} ===== */"
    assert marker in bundle
    return bundle.split(marker, 1)[1].split("/* ===== MODULE:", 1)[0].strip()


def _generated_agentic_css() -> str:
    """The agentic surfaces as the app actually loads them, post-carve.

    ADR-161 task 10 carved the agentic-terminal monolith into per-vocabulary
    sheets: the console vocabulary rides the bundle (its generated sheet was
    dissolved), while the library/settings vocabularies feed lazily-loaded
    per-screen sheets. Contracts about "the generated form of the agentic
    terminal" run against the union of those outputs.
    """
    bundle = _BUNDLED_STYLESHEET.read_text(encoding="utf-8")
    parts = [
        _bundled_module(bundle, "components/_agentic_terminal.tcss"),
        _bundled_module(bundle, "features/_console.tcss"),
        _bundled_module(bundle, "features/_console_panels.tcss"),
    ]
    for filename in css_builder.AGENTIC_SPLIT_SHEETS.values():
        parts.append((_CSS_ROOT / filename).read_text(encoding="utf-8"))
    return "\n".join(parts)


@private_profile_test
def test_library_notes_compact_source_module_is_exactly_bundled(request) -> None:
    """Every CSS token reaches its output; split sheets reproduce exactly.

    Pre-split this was `bundle section == source` for the agentic monolith.
    The carve (ADR-161 task 10) moved each vocabulary to its own source
    sheets, so the contract now runs per split over the COMMITTED outputs:
    each module's bundle section must retain the splitter's remainder tokens,
    and each split sheet must EXACTLY equal a fresh rebuild. Source prose is
    deliberately omitted from the boot bundle (ADR-161 close-out).
    """
    bundle = _BUNDLED_STYLESHEET.read_text(encoding="utf-8")

    import tempfile

    with tempfile.TemporaryDirectory() as rebuilt_dir:
        css_builder.build_screen_owned_sheets(_CSS_ROOT, Path(rebuilt_dir))
        for split in css_builder.SCREEN_OWNED_SPLITS:
            texts = [
                css_builder.module_text_as_built(_CSS_ROOT, m)
                for m in split.modules
            ]
            later = css_builder._later_module_selectors(
                _CSS_ROOT, split.modules[-1]
            )
            remainders, _ = css_builder.split_owned_modules(texts, split, later)
            for module, remainder in zip(split.modules, remainders):
                assert _css_tokens(_bundled_module(bundle, module)) == _css_tokens(remainder)
            for filename in split.sheets.values():
                committed = (_CSS_ROOT / filename).read_text(encoding="utf-8")
                rebuilt = (Path(rebuilt_dir) / filename).read_text("utf-8")
                assert committed == rebuilt, (
                    f"{filename} differs from a fresh "
                    "build_screen_owned_sheets -- regenerate with "
                    "build_css.py and commit the result"
                )


@private_profile_test
def test_console_bounded_sections_have_no_legacy_fractional_css_owner(request) -> None:
    """Only the bounded viewport may own direct-section scrolling geometry."""

    stylesheets = (
        _sources_text(_CONSOLE_SOURCES),
        _generated_agentic_css(),
    )

    for css in stylesheets:
        without_comments = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
        assert "#console-left-rail-body .console-rail-section-body" not in (
            without_comments
        )
        assert not re.search(
            r"(?:^|})[^{}]*\.console-rail-section-body[^{}]*\{"
            r"[^{}]*max-height\s*:\s*20%",
            without_comments,
            flags=re.DOTALL,
        )
        viewport = _declarations(css, ".console-bounded-section-viewport")
        assert viewport["overflow-y"] == "auto"
        assert viewport["overflow-x"] == "hidden"
        assert viewport["scrollbar-gutter"] == "stable"


@private_profile_test
def test_library_notes_compact_geometry_matches_fallback_source_and_bundle(
    request,
) -> None:
    stylesheets = (
        _library_screen_default_css(),
        _sources_text(_LIBRARY_SOURCES),
        _generated_css_text(),
    )

    for selector, expected in _LIBRARY_NOTES_COMPACT_GEOMETRY.items():
        declarations = [_declarations(css, selector) for css in stylesheets]
        for name, value in expected.items():
            # TASK-32765 deliberately lets the app's list introduction grow;
            # the standalone fallback and editor authority retain two rows.
            app_value = value
            if selector == "#library-shell-grid.library-notes-compact #library-notes-authority":
                app_value = {"height": "auto", "max-height": "100%"}.get(name, value)
            assert [
                _detok(declaration.get(name, ""))
                for declaration in declarations
            ] == [
                value,
                app_value,
                app_value,
            ], (selector, name, declarations)


@private_profile_test
def test_file_notes_error_ink_and_disabled_opacity_are_app_tier(request) -> None:
    stylesheets = (
        _AGENTIC_SOURCE.read_text(encoding="utf-8"),
        _generated_css_text(),
    )

    for css in stylesheets:
        git_error = _declarations(css, ".file-notes-git-commit-error")
        save_error = _declarations(css, "#file-notes-save-status.-error")
        # TASK-36528: plain ink on an error tint (Conflict's pair); the old
        # $text-error on $error-darken-3 painted 3.89:1 in textual-dark.
        # TASK-38715: the tint sits on an opaque $surface, not on whatever the
        # host paints; over litestep's mid-tone $background it read 3.54:1.
        # ANSI palette entries take no tint, so the ANSI themes paint $error.
        assert git_error["color"] == "$text"
        assert save_error["color"] == "$text"
        for declarations in (git_error, save_error):
            assert declarations["background"] == "$surface"
            assert declarations["background-tint"] == "$error 14%"
        for selector in (
            "App:ansi .file-notes-git-commit-error",
            "App:ansi #file-notes-save-status.-error",
        ):
            assert _declarations(css, selector)["background"] == "$error"
        disabled = _declarations(css, "LibraryFileNotesWorkspace Button:disabled")
        assert disabled["opacity"] == "100%"
        assert disabled["text-opacity"] == "100%"


def _missing_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    css_root = tmp_path / "css"
    module_path = css_root / "components/present.tcss"
    module_path.parent.mkdir(parents=True)
    module_path.write_text(".present { height: 1; }\n", encoding="utf-8")
    output_file = css_root / "bundle.tcss"
    output_file.write_text("known-good bundle\n", encoding="utf-8")
    monkeypatch.setattr(
        css_builder,
        "CSS_MODULES",
        ["components/present.tcss", "components/missing.tcss"],
    )
    return css_root, output_file


@private_profile_test
def test_build_css_rejects_a_missing_declared_module(
    request, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    css_root, output_file = _missing_fixture(tmp_path, monkeypatch)

    with pytest.raises(FileNotFoundError, match="components/missing.tcss"):
        css_builder.build_css(css_root, output_file)


@private_profile_test
def test_build_css_preserves_existing_output_when_a_module_is_missing(
    request, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    css_root, output_file = _missing_fixture(tmp_path, monkeypatch)

    with suppress(FileNotFoundError):
        css_builder.build_css(css_root, output_file)

    assert output_file.read_text(encoding="utf-8") == "known-good bundle\n"


@private_profile_test
def test_css_manifest_declares_only_existing_settings_source(request) -> None:
    assert "components/splash_viewer.css" not in css_builder.CSS_MODULES
    assert "components/_settings_splash_theme.tcss" in css_builder.CSS_MODULES
    assert [
        module
        for module in css_builder.CSS_MODULES
        if not (_CSS_ROOT / module).is_file()
    ] == []


@private_profile_test
def test_settings_splash_theme_rules_have_source_and_bundle_integrity(request) -> None:
    assert _SETTINGS_SOURCE.is_file()
    settings_source = _SETTINGS_SOURCE.read_text(encoding="utf-8")
    bundle = _generated_css_text()
    # The live, feature-scoped theme-editor + splash-viewer selectors remain.
    required_selectors = (
        # TASK-32948 PR 2: the editor tree moved to the picker; its header replaces the pin.
        "#settings-theme-editor-header",
        ".settings-theme-preview",
        ".settings-splash-gallery",
        "#settings-splash-card-list",
        "#settings-splash-preview-scroll",
        ".settings-splash-preview #splash-display",
        # TASK-32948 Task 7: picker layout.
        "#settings-theme-picker-columns",
        "#settings-theme-list",
    )

    for selector in required_selectors:
        assert selector in settings_source
        assert selector in bundle
    module_marker = "/* ===== MODULE: components/_settings_splash_theme.tcss ===== */"
    assert module_marker in bundle
    bundled_module = bundle.split(module_marker, 1)[1].split("/* ===== MODULE:", 1)[0]
    assert _css_tokens(bundled_module) == _css_tokens(settings_source)
    assert "(NOT FOUND)" not in bundle


@private_profile_test
def test_splash_theme_module_has_no_bare_or_generic_component_selectors(
    request,
) -> None:
    """The splash/theme module defines no app-wide component styles.

    TASK-394 regression lock: no bare type selectors and none of the relocated
    generic class names, in ANY selector position -- bare, compound (``.cls
    Button``), or grouped (``.cls, .x``) -- so a leak can't slip back as a
    compound selector.
    """
    source = re.sub(
        r"/\*.*?\*/", "", _SETTINGS_SOURCE.read_text(encoding="utf-8"), flags=re.DOTALL
    )
    # No bare type selectors (a rule/group whose token is an uppercase widget
    # name, e.g. VerticalScroll), including as the head of a grouped selector.
    assert not re.search(r"(?m)^[A-Z][A-Za-z]+\s*[\{,]", source), (
        "splash/theme module reintroduced a bare type selector"
    )
    # None of the relocated generic component classes -- matched as a selector
    # token anywhere (not as the prefix of a longer name like `.preview-panel-demo`).
    for cls in (
        # Historical TASK-394 name: dead elsewhere, still banned here.
        "setting-label",
        "section-header",
        "help-text",
        "action-buttons",
        "settings-section",
        "card-list",
        "preview-panel",
        "preview-container",
        "preview-content",
    ):
        assert not re.search(rf"\.{re.escape(cls)}(?![\w-])", source), (
            f".{cls} must live in the shared component module, not splash/theme"
        )


def _registry_class_owning_sheets() -> dict[str, str]:
    """Map each registered class selector to its ``patterns.json`` owning sheet.

    ADR-161: ``css/patterns.json`` is the single source of truth for where a
    catalog class is defined (family ``owning_sheet``, optionally overridden
    per class). Consolidation tasks keep relocating classes between sheets, so
    consumers resolve homes from the registry instead of hardcoding one shared
    sheet and going stale on the next move.
    """
    registry = json.loads(
        (_CSS_ROOT / "patterns.json").read_text(encoding="utf-8")
    )
    owning: dict[str, str] = {}
    for family in registry["families"].values():
        for cls, meta in family["classes"].items():
            owning[f".{cls}"] = meta.get("owning_sheet") or family["owning_sheet"]
    return owning


@private_profile_test
def test_relocated_shared_component_rules_are_present(request) -> None:
    """Relocated generic rules live in their owning sheet and reach the bundle.

    TASK-394's guarantee is unchanged: every rule moved out of a feature
    module must EXIST in the generated output (the silent-unstyled regression
    this locks). Where each class's definition lives is resolved from
    ``css/patterns.json`` (ADR-161 task 4 moved ``.section-header`` from
    ``_shared_components.tcss`` to the sections family's owning sheet;
    later consolidation tasks keep moving classes, so this test follows the
    registry rather than chasing edits). Classes not yet registered default
    to the legacy shared module.
    """
    bundle = _generated_css_text()
    owning_sheets = _registry_class_owning_sheets()
    for selector in (
        ".form-label",
        ".section-header",
        ".preview-panel",
        ".action-buttons",
    ):
        sheet_name = owning_sheets.get(selector, "components/_shared_components.tcss")
        sheet = _CSS_ROOT / sheet_name
        assert sheet.is_file(), (
            f"{selector}: registry owning sheet {sheet_name} does not exist"
        )
        assert selector in sheet.read_text(encoding="utf-8"), (
            f"{selector} must live in its owning sheet {sheet_name}"
        )
        assert selector in bundle
    # The app-wide scrollbar default now lives in core, not a feature module.
    core_base = (_CSS_ROOT / "core/_base.tcss").read_text(encoding="utf-8")
    assert re.search(r"(?m)^VerticalScroll\s*\{", core_base)


@private_profile_test
def test_console_inspector_handle_full_height_rule_reaches_generated_bundle(
    request,
) -> None:
    source = _sources_text(_CONSOLE_SOURCES)
    bundle = _generated_css_text()

    for css in (source, bundle):
        inspector_handle = _rule_body(css, ".console-inspector-rail-handle")
        assert "height: $ds-height-full;" in inspector_handle
        assert "min-height: $ds-size-12;" in inspector_handle
        assert "max-height: $ds-height-full;" in inspector_handle
        assert "background: $ds-surface-panel;" in inspector_handle


@private_profile_test
def test_library_modular_css_compact_shell_and_emergency_return_reach_bundle(
    request,
) -> None:
    """Production CSS owns the narrow box model and its visible return seam."""
    source = _sources_text(_LIBRARY_SOURCES)
    bundle = _generated_css_text()

    for css in (source, bundle):
        compact = _declarations(css, "#library-shell-grid.library-notes-compact")
        assert _detok(compact["padding"]) == "0"
        assert _detok(compact["margin"]) == "0"
        assert compact["border"] == "none"

        emergency_return = _declarations(css, "#library-emergency-return")
        assert _detok(emergency_return["width"]) == "100%"
        assert _detok(emergency_return["height"]) == "1"
        assert _detok(emergency_return["min-height"]) == "1"
        assert emergency_return["border"] == "none"


@private_profile_test
def test_console_edge_ownership_rules_reach_generated_bundle(request) -> None:
    """Source and bundle retain the edge-native Console shell contract."""
    source = _sources_text(_CONSOLE_SOURCES)
    bundle = _generated_css_text()

    for css in (source, bundle):
        grid = _declarations(css, "#console-workspace-grid")
        assert _detok(grid["padding"]) == "0"
        assert grid["border-top"] == "solid $ds-grid-line"
        assert grid["border-bottom"] == "solid $ds-grid-line"
        assert "border-left" not in grid
        assert "border-right" not in grid

        transcript = _declarations(css, "#console-transcript-region")
        assert transcript["border"] == "none"

        left = _declarations(css, "#console-left-rail:focus")
        assert "border" not in left
        assert left["outline"] == "none"

        transcript_focus = _declarations(
            css,
            "#console-transcript-region.console-transcript-region-focused #console-transcript-title",
        )
        assert transcript_focus["background"] == "$ds-focus-bg"
        assert transcript_focus["color"] == "$ds-focus-fg"
        assert transcript_focus["text-style"] == "bold underline"


@private_profile_test
def test_settings_category_rules_have_source_and_bundle_integrity(request) -> None:
    source = _sources_text(_SETTINGS_SOURCES)
    bundle = _generated_css_text()

    for css in (source, bundle):
        category_pane = _rule_body(css, "#settings-category-pane")
        assert "overflow-y: hidden;" in category_pane
        assert "overflow-x: hidden;" in category_pane

        category_list = _rule_body(css, "#settings-category-list")
        assert "height: $ds-height-fill;" in category_list
        assert "min-height: $ds-size-0;" in category_list
        assert "overflow-y: auto;" in category_list

        group_title = _rule_body(css, ".settings-category-group-title")
        assert "margin: $ds-space-0;" in group_title


# --- TASK-25812 split unit contracts (Qodo #2281 #3); ADR-161 task 10 keeps
# --- them on a locally-built spec: the production agentic-derived splits no
# --- longer include a console owner (dissolved into the bundle).


def _synthetic_agentic_split() -> "css_builder.ScreenOwnedSplit":
    """The pre-carve agentic split shape, for the unit contracts below."""
    return css_builder.ScreenOwnedSplit(
        modules=("components/_synthetic.tcss",),
        sheets={
            "console": "screen_synthetic_console.tcss",
            "library": "screen_synthetic_library.tcss",
            "settings": "screen_synthetic_settings.tcss",
        },
        prefixes={owner: (owner,) for owner in ("console", "library", "settings")},
        pinned=frozenset({"settings-input-label"}),
    )


@private_profile_test
def test_split_partition_is_lossless_and_ownership_is_conservative(request) -> None:
    """The splitter's classification rules, each on a minimal input.

    A block moves only when EVERY id/class token belongs to exactly one
    owner; anything ambiguous stays. These are the shapes that decide
    whether a rule silently vanishes from a surface, so each gets a named
    case rather than trusting the full-file run to cover them.
    """
    spec = _synthetic_agentic_split()
    css = (
        "/* header comment { brace inside comment } */\n"
        ".console-thing { color: red; }\n"
        ".library-thing > Button { color: blue; }\n"
        ".console-thing .library-thing { color: green; }\n"
        "Button { color: white; }\n"
        ".ds-panel .console-thing { color: black; }\n"
        ".settings-input-label { color: grey; }\n"
        "#settings-only { padding: 1; }\n"
        "/* tail comment */\n"
    )
    remainder, moved = css_builder.split_owned_module(css, spec)

    # Lossless: every byte lands in exactly one output.
    reassembled = sorted(
        remainder.splitlines()
        + [line for text in moved.values() for line in text.splitlines()]
    )
    assert reassembled == sorted(css.splitlines())

    assert ".console-thing { color: red; }" in moved["console"]
    assert ".library-thing > Button" in moved["library"]
    assert "#settings-only" in moved["settings"]
    # Multi-owner selector stays.
    assert ".console-thing .library-thing" in remainder
    # Bare TYPE subject stays.
    assert "Button { color: white; }" in remainder
    # A non-owner token anywhere pins the block to the bundle.
    assert ".ds-panel .console-thing" in remainder
    # Pinned cross-surface vocabulary stays even though it prefix-matches.
    assert ".settings-input-label" in remainder
    # Comments (including braces inside them) travel with the next block.
    assert "brace inside comment" in remainder + moved["console"]


@private_profile_test
def test_a_token_several_owners_claim_is_shared(request) -> None:
    """TASK-34000.30 N-36: two modal owners of one module both claim the
    ``-wide-viewport`` tier token, so each dialog's wide-tier rule leaves the
    boot bundle with that dialog's sheet. A shared token decides nothing:
    the block's other tokens name its owner. A block of shared tokens only,
    or one naming both owners, stays in the bundle."""
    spec = css_builder.ScreenOwnedSplit(
        modules=("features/_synthetic.tcss",),
        sheets={"alpha": "screen_modal_alpha.tcss", "beta": "screen_modal_beta.tcss"},
        prefixes={
            "alpha": ("alpha", "-wide-viewport"),
            "beta": ("beta", "-wide-viewport"),
        },
        pinned=frozenset(),
    )
    css = (
        "App.-wide-viewport #alpha-dialog { width: 85%; }\n"
        "App.-wide-viewport #beta-dialog { width: 85%; }\n"
        "App.-wide-viewport { color: red; }\n"
        "App.-wide-viewport #alpha-x #beta-y { color: blue; }\n"
    )
    remainder, moved = css_builder.split_owned_module(css, spec)

    assert "#alpha-dialog" in moved.get("alpha", "")
    assert "#beta-dialog" in moved.get("beta", ""), (
        f"beta's wide-tier rule stayed in the bundle: {remainder!r}"
    )
    assert "#beta-dialog" not in moved.get("alpha", "")
    assert "App.-wide-viewport { color: red; }" in remainder
    assert "#alpha-x #beta-y" in remainder


@private_profile_test
def test_split_demotes_moved_blocks_that_later_kept_blocks_tie_with(request) -> None:
    """Intra-module cascade-order safety, both directions.

    A moved block parses after the whole bundle. A KEPT block later in the
    module that shares its selector used to win the tie by source order and
    would now lose it -- so the moved block must be demoted. A kept block
    EARLIER keeps its relative order and must not cause demotion.
    """
    spec = _synthetic_agentic_split()
    # A tie needs the SAME selector (equal specificity); the incident case
    # was a comma group carrying the moved rule's exact selector.
    css = (
        ".console-a { color: red; }\n"
        ".mixed-tok, .console-a { color: blue; }\n"  # kept, LATER, exact tie
        ".console-b { color: green; }\n"
    )
    remainder, moved = css_builder.split_owned_module(css, spec)
    assert ".console-a { color: red; }" in remainder, (
        "moved block sharing a selector with a LATER kept block must be "
        "demoted or it wins a cascade tie it used to lose"
    )
    assert ".console-b" in moved["console"]

    css2 = (
        ".mixed-tok, .console-c { color: blue; }\n"  # kept, EARLIER
        ".console-c { color: red; }\n"
    )
    remainder2, moved2 = css_builder.split_owned_module(css2, spec)
    assert ".console-c { color: red; }" in moved2["console"], (
        "a kept block EARLIER in the module preserves relative order and "
        "must not force a demotion"
    )


@private_profile_test
def test_split_demotion_sees_later_modules(
    request, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cross-module cascade-order safety (Qodo #2281 #8).

    A selector collision with a module AFTER the split's last source in
    CSS_MODULES (features, utilities) must demote the moved block: those
    modules used to win the tie by bundle order and a screen sheet would
    now beat them.
    """
    spec = _synthetic_agentic_split()
    css_dir = tmp_path / "css"
    (css_dir / "utilities").mkdir(parents=True)
    (css_dir / "utilities" / "_overrides.tcss").write_text(
        ".console-x { color: white; }\n", encoding="utf-8"
    )
    css = ".console-x { color: red; }\n.console-y { color: green; }\n"
    # The synthetic module is not in the real manifest; give the later-
    # module scan a manifest that positions it before the override.
    monkeypatch.setattr(
        css_builder,
        "CSS_MODULES",
        [spec.modules[0], "utilities/_overrides.tcss"],
    )

    remainder, moved = css_builder.split_owned_module(css, spec, css_dir=css_dir)
    assert ".console-x" in remainder, (
        "a moved block colliding with a LATER module's selector must be "
        "demoted -- utilities exist to override anything"
    )
    assert ".console-y" in moved["console"]

    # Without a tree, only the intra-module pass applies.
    remainder_none, moved_none = css_builder.split_owned_module(css, spec)
    assert ".console-x" in moved_none["console"]


@private_profile_test
def test_split_sheets_carry_only_their_own_owners_rules(request) -> None:
    """No sheet holds another surface's tokens (Qodo #2281 finding 8).

    The union harnesses deliberately model the steady-state app, so they
    cannot catch a Console rule generated into the Library sheet -- a
    misplacement that would strand the rule behind the wrong screen's
    first-visit load. This checks ownership at the GENERATION level
    instead: every ``{owner}-`` prefixed token in a sheet belongs to that
    sheet's split owner, and no split's pinned cross-surface vocabulary
    appears in any generated sheet at all (it rides the bundle).
    """
    pinned_everywhere = {
        token
        for split in css_builder.SCREEN_OWNED_SPLITS
        for token in split.pinned
    }
    for split in css_builder.SCREEN_OWNED_SPLITS:
        owners = tuple(split.sheets)
        for owner, filename in split.sheets.items():
            path = _CSS_ROOT / filename
            assert path.is_file(), f"{filename} missing from css/"
            text = re.sub(
                r"/\*.*?\*/",
                "",
                path.read_text(encoding="utf-8"),
                flags=re.DOTALL,
            )
            selector_text = " ".join(
                match for match in re.findall(r"([^{}]+)\{", text)
            )
            tokens = set(re.findall(r"[#.]([A-Za-z0-9_-]+)", selector_text))
            for token in sorted(tokens):
                assert token not in pinned_everywhere, (
                    f"{filename}: pinned cross-surface token .{token} must "
                    "stay in the bundle -- regenerate with build_css.py"
                )
                for other in owners:
                    if other == owner:
                        continue
                    assert token != other and not token.startswith(
                        other + "-"
                    ), (
                        f"{filename}: token .{token} belongs to the {other} "
                        f"surface but was generated into the {owner} sheet"
                    )


# --- TASK-24459: screen-owned split contracts (evals + scheduling) ----------


def _split_spec(module: str) -> "css_builder.ScreenOwnedSplit":
    return css_builder._SPLITS_BY_MODULE[module]


@pytest.mark.parametrize(
    "module",
    [
        "components/_agentic_terminal.tcss",
        "features/_evals.tcss",
        "features/_scheduling.tcss",
        "features/_workflows.tcss",
        "features/_roleplay.tcss",
    ],
)
@private_profile_test
def test_screen_owned_module_is_exactly_partitioned(request, module: str) -> None:
    """Every byte of a screen-owned module reaches exactly one output.

    The same contract the agentic module carries: the bundle's module
    section must equal the splitter's remainder, and each committed sheet
    must EXACTLY equal a fresh rebuild (suffix checks accept stale CSS
    ahead of the expected tail -- Qodo #2281).
    """
    spec = _split_spec(module)
    source = css_builder.module_text_as_built(_CSS_ROOT, module)
    remainder, _ = css_builder.split_owned_module(source, spec, css_dir=_CSS_ROOT)

    bundle = _BUNDLED_STYLESHEET.read_text(encoding="utf-8")
    assert _css_tokens(_bundled_module(bundle, module)) == _css_tokens(remainder)

    import tempfile

    with tempfile.TemporaryDirectory() as rebuilt_dir:
        css_builder.build_screen_owned_sheets(_CSS_ROOT, Path(rebuilt_dir))
        for filename in spec.sheets.values():
            committed = (_CSS_ROOT / filename).read_text(encoding="utf-8")
            rebuilt = (Path(rebuilt_dir) / filename).read_text(encoding="utf-8")
            assert committed == rebuilt, (
                f"{filename} differs from a fresh build_screen_owned_sheets "
                "-- regenerate with build_css.py and commit the result"
            )


@private_profile_test
def test_screen_owned_splitter_multi_prefix_and_keep_shapes(request) -> None:
    """The scheduling spec's two prefixes are ONE owner; helpers stay.

    `scheduling-*` and `schedules-*` tokens both belong to the single
    scheduling sheet, so a selector mixing them still moves. A helper
    class with no owner prefix (`pane-hidden` -- composed only by
    scheduling screens today, but unprefixed) pins its block to the
    bundle, conservatively.
    """
    spec = _split_spec("features/_scheduling.tcss")
    css = (
        "#scheduling-list-pane { padding: 1; }\n"
        "#schedules-shell .scheduling-inspector-label { color: red; }\n"
        "#scheduling-detail-pane.pane-hidden { display: none; }\n"
        ".pane-hidden { display: none; }\n"
    )
    remainder, moved = css_builder.split_owned_module(css, spec)
    sheet = moved["scheduling"]
    assert "#scheduling-list-pane" in sheet
    assert "#schedules-shell .scheduling-inspector-label" in sheet, (
        "both prefixes belong to the one scheduling owner -- a mixed "
        "selector must still move"
    )
    assert "#scheduling-detail-pane.pane-hidden" in remainder, (
        "an unprefixed helper token anywhere in the selector pins the "
        "block to the bundle"
    )
    assert ".pane-hidden { display: none; }" in remainder


@private_profile_test
def test_cross_split_selector_overlap_refuses_to_build(
    request, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two lazy sheets carrying the same selector must fail the build.

    Their cascade order depends on which screen the user visits first --
    an ordering no audit can pin -- so `build_screen_owned_sheets` refuses.

    Today the demotion pass makes this state unreachable through the
    natural path: a moved unit colliding with ANY selector of a later
    split's module is demoted to the bundle first (verified by writing this
    test the natural way -- it did not raise). The guard is the backstop
    for when that analysis rots (a future intra-module-only demotion, a
    builder calling the splitter without `css_dir`), so it is exercised at
    its own level: `_build_one_split` stubbed to report overlapping moved
    selectors.
    """
    specs = (
        css_builder.ScreenOwnedSplit(
            modules=("features/_alpha.tcss",),
            sheets={"alpha": "screen_feature_alpha.tcss"},
            prefixes={"alpha": ("alpha",)},
            pinned=frozenset(),
        ),
        css_builder.ScreenOwnedSplit(
            modules=("features/_beta.tcss",),
            sheets={"beta": "screen_feature_beta.tcss"},
            prefixes={"beta": ("beta",)},
            pinned=frozenset(),
        ),
    )
    reported = {
        "features/_alpha.tcss": {"screen_feature_alpha.tcss": {".shared-x"}},
        "features/_beta.tcss": {"screen_feature_beta.tcss": {".shared-x"}},
    }
    monkeypatch.setattr(css_builder, "SCREEN_OWNED_SPLITS", specs)
    monkeypatch.setattr(
        css_builder,
        "_build_one_split",
        lambda css_dir, output_dir, split: reported[split.modules[0]],
    )
    with pytest.raises(AssertionError, match="cross-split selector overlap"):
        css_builder.build_screen_owned_sheets(tmp_path, tmp_path)

    # Mutation check the other direction: disjoint moved sets pass.
    reported["features/_beta.tcss"] = {
        "screen_feature_beta.tcss": {".beta-only"}
    }
    css_builder.build_screen_owned_sheets(tmp_path, tmp_path)


@private_profile_test
def test_screen_owned_sheets_are_wired_to_app_routes(request) -> None:
    """Every non-agentic split sheet is app-loaded by some route.

    A split whose sheet no route loads is dead CSS from the user's point
    of view: the bundle no longer carries the rules and nothing ever
    parses the sheet. Deliberately the APP's route map, not the screens'
    ``CSS_PATH``: Textual loads ``CSS_PATH`` under any app, including the
    UI-test harnesses that model the unstyled tier, and shipping the moved
    half of a module into those harnesses flipped three destination-shell
    geometry tests (2026-09-04). See ``TldwCli._ensure_screen_owned_css``.
    """
    from tldw_chatbook.app import TldwCli

    app_loaded = {
        name
        for names in TldwCli._SCREEN_OWNED_ROUTE_CSS.values()
        for name in names
    }
    for split in css_builder.SCREEN_OWNED_SPLITS:
        if any(name.startswith("screen_agentic_") for name in split.sheets.values()):
            continue  # TASK-25812 wiring: loaded via the owning screens' CSS_PATH
        for sheet_name in split.sheets.values():
            assert (_CSS_ROOT / sheet_name).is_file(), (
                f"{sheet_name} missing from css/"
            )
            if sheet_name in css_builder.MODAL_OWNED_SPLIT_SHEETS:
                continue  # its modal's CSS_PATH loads it (test below)
            assert sheet_name in app_loaded, (
                f"{sheet_name} is split off the bundle but no route in "
                "TldwCli._SCREEN_OWNED_ROUTE_CSS loads it -- the moved "
                "rules would never parse. Screens must NOT take it onto "
                "CSS_PATH instead (harness-tier contract; see this test's "
                "docstring)."
            )
    # And the inverse: the map names only sheets the build actually emits.
    emitted = {
        filename
        for split in css_builder.SCREEN_OWNED_SPLITS
        for filename in split.sheets.values()
    }
    for names in TldwCli._SCREEN_OWNED_ROUTE_CSS.values():
        for name in names:
            assert name in emitted, (
                f"_SCREEN_OWNED_ROUTE_CSS names {name}, which no split emits"
            )


@private_profile_test
def test_modal_owned_sheets_are_loaded_by_their_modal(request) -> None:
    """Each modal-owned split sheet is emitted, and its modal loads it.

    TASK-33628.2 / ADR-097: a rarely opened modal's rules can leave the boot
    bundle for a split sheet the modal's own ``CSS_PATH`` parses on first
    open. If that modal stopped loading the sheet, the moved rules would
    never parse and the modal would open unstyled -- the same dead-CSS
    failure the route-wiring test above guards for route sheets. A route
    must not load a modal's sheet either: that would parse it on a visit
    whether or not the modal ever opens.
    """
    import importlib

    from tldw_chatbook.app import TldwCli

    emitted = {
        filename
        for split in css_builder.SCREEN_OWNED_SPLITS
        for filename in split.sheets.values()
    }
    route_loaded = {
        name for names in TldwCli._SCREEN_OWNED_ROUTE_CSS.values() for name in names
    }
    assert css_builder.MODAL_OWNED_SPLIT_SHEETS, "registry unexpectedly empty"
    for sheet_name, (module, class_name) in (
        css_builder.MODAL_OWNED_SPLIT_SHEETS.items()
    ):
        assert sheet_name in emitted, f"{sheet_name}: no split emits it"
        assert sheet_name not in route_loaded, (
            f"{sheet_name} is modal-owned but a route loads it"
        )
        modal = getattr(importlib.import_module(module), class_name)
        css_path = modal.CSS_PATH
        entries = [css_path] if isinstance(css_path, (str, Path)) else list(css_path)
        assert _CSS_ROOT / sheet_name in {Path(entry) for entry in entries}, (
            f"{class_name}.CSS_PATH does not load {sheet_name}; its moved "
            "rules would never parse"
        )


@private_profile_test
def test_screens_do_not_take_owned_sheets_onto_css_path(request) -> None:
    """The harness-tier regression cannot quietly come back via CSS_PATH."""
    import importlib

    for screen_module, screen_name in [
        ("tldw_chatbook.UI.Screens.scheduling.schedules_workbench", "SchedulesWorkbench"),
        ("tldw_chatbook.UI.Screens.scheduling.workbench_host_screen", "WorkbenchHostScreen"),
        ("tldw_chatbook.UI.Screens.evals_screen", "EvalsScreen"),
        (
            "tldw_chatbook.UI.Screens.watchlists_collections_screen",
            "WatchlistsCollectionsScreen",
        ),
        ("tldw_chatbook.UI.Screens.personas_screen", "PersonasScreen"),
    ]:
        try:
            screen_cls = getattr(importlib.import_module(screen_module), screen_name)
        except ImportError as exc:  # optional-deps environments
            pytest.skip(f"{screen_module} unavailable here: {exc}")
        css_path = getattr(screen_cls, "CSS_PATH", None) or []
        # A bare str would be walked one character at a time and never match
        # (Roleplay frame B1 review): normalise like the modal check above.
        entries = [css_path] if isinstance(css_path, (str, Path)) else list(css_path)
        for entry in entries:
            assert "screen_feature_" not in str(entry), (
                f"{screen_name}.CSS_PATH loads {entry}: harnesses would "
                "style themselves with the moved half of the module (the "
                "2026-09-04 destination-shell flip); load via "
                "TldwCli._SCREEN_OWNED_ROUTE_CSS instead"
            )


@pytest.mark.ui
@pytest.mark.asyncio
@private_profile_test
async def test_schedules_visit_loads_the_screen_owned_sheet(
    request, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """First navigation to Schedules parses the split sheet; boot does not.

    The functional half of the app-seam contract: the sheet is absent from
    the app stylesheet at `_ui_ready` (that absence IS the boot-CSS win)
    and present after arriving at the route.
    """
    import asyncio

    # The child selected its private profile before importing config. Mutate
    # that selected profile rather than changing source identity after import.
    from tldw_chatbook.config import apply_settings_mutation_to_cli_config

    outcome = apply_settings_mutation_to_cli_config(
        {
            "first_run": {"setup_completed": True},
            "splash_screen": {"enabled": False},
            "general": {"default_tab": "chat"},
        }
    )
    assert outcome.fully_applied

    from tldw_chatbook.app import TldwCli

    sheet = str(_CSS_ROOT / "screen_feature_scheduling.tcss")
    app = TldwCli()
    async with app.run_test(size=(170, 48)) as pilot:
        while not getattr(app, "_ui_ready", False):
            await asyncio.sleep(0.01)
        for _ in range(20):
            await asyncio.sleep(0.05)
            await pilot.pause()
        assert not app.stylesheet.has_source(sheet, ""), (
            "the scheduling sheet must NOT ride the boot parse -- that "
            "deferral is the entire TASK-24459 byte win"
        )
        await pilot.press("ctrl+7")
        deadline = asyncio.get_running_loop().time() + 30.0
        while asyncio.get_running_loop().time() < deadline:
            await pilot.pause()
            if type(app.screen).__name__ == "SchedulesWorkbench":
                break
        assert type(app.screen).__name__ == "SchedulesWorkbench"
        assert app.stylesheet.has_source(sheet, ""), (
            "arriving at Schedules must load the split sheet, or the moved "
            "rules never style the real app"
        )


@pytest.mark.ui
@pytest.mark.asyncio
@private_profile_test
async def test_schedules_as_initial_tab_loads_the_screen_owned_sheet(
    request, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A configured `default_tab = schedules` boots with the sheet loaded.

    Qodo #2409 finding 2: the in-app navigation test above never exercises
    `_push_initial_screen`'s loading call -- deleting that call would leave
    a schedules-default user unstyled on every boot and no test would go
    red. This one boots through the real initial-push boundary.
    """
    import asyncio

    # The child selected its private profile before importing config. Mutate
    # that selected profile rather than changing source identity after import.
    from tldw_chatbook.config import apply_settings_mutation_to_cli_config

    outcome = apply_settings_mutation_to_cli_config(
        {
            "first_run": {"setup_completed": True},
            "splash_screen": {"enabled": False},
            "general": {"default_tab": "schedules"},
        }
    )
    assert outcome.fully_applied

    from tldw_chatbook.app import TldwCli

    sheet = str(_CSS_ROOT / "screen_feature_scheduling.tcss")
    app = TldwCli()
    async with app.run_test(size=(170, 48)) as pilot:
        while not getattr(app, "_ui_ready", False):
            await asyncio.sleep(0.01)
        for _ in range(20):
            await asyncio.sleep(0.05)
            await pilot.pause()
        assert type(app.screen).__name__ == "SchedulesWorkbench", (
            f"configured default tab did not land: {type(app.screen).__name__}"
        )
        assert app.stylesheet.has_source(sheet, ""), (
            "booting INTO Schedules must load the split sheet through "
            "_push_initial_screen, or a schedules-default user is unstyled"
        )


@private_profile_test
def test_stale_split_sheets_are_removed_when_their_module_leaves(
    request,
    tmp_path: Path,
) -> None:
    """A partial build must not leave a dead module's generated sheet behind.

    Qodo #2409 finding 3: `_build_one_split` skips absent modules, so a
    previously generated sheet would linger in css_dir for the app's route
    map to load -- rules whose module is no longer a build input.
    """
    css_dir = tmp_path / "css"
    stage = tmp_path / "stage"
    css_dir.mkdir()
    stage.mkdir()
    (css_dir / "screen_feature_evals.tcss").write_text(
        ".evals-ghost { color: red; }\n", encoding="utf-8"
    )
    # No features/_evals.tcss in this tree, nothing staged -> stale, removed.
    css_builder._remove_stale_split_sheets(css_dir, stage)
    assert not (css_dir / "screen_feature_evals.tcss").exists()

    # Present module keeps its sheet even when this build staged nothing
    # new for it (the builders would have raised before publish otherwise).
    (css_dir / "features").mkdir()
    (css_dir / "features" / "_evals.tcss").write_text(
        ".evals-live { color: blue; }\n", encoding="utf-8"
    )
    (css_dir / "screen_feature_evals.tcss").write_text(
        ".evals-live { color: blue; }\n", encoding="utf-8"
    )
    css_builder._remove_stale_split_sheets(css_dir, stage)
    assert (css_dir / "screen_feature_evals.tcss").exists()


def test_conversation_reader_action_row_rules_never_reach_the_boot_bundle() -> None:
    """TASK-34000.35 PF2 (review Minor 3): the reader's action-row rules, the
    wrap modifiers included, live only in the Library screen sheet.

    ``build_css._unit_owner`` keeps any rule with one unowned token (a bare
    ``-two-col`` modifier) in the boot bundle, and the boot byte budget has
    headroom enough to absorb it silently (M4: +143 B, still green). So the
    boot bundle is checked by SELECTOR: nothing there names the action row.
    """
    boot = re.sub(
        r"/\*.*?\*/", "", _BUNDLED_STYLESHEET.read_text(encoding="utf-8"),
        flags=re.DOTALL,
    )
    leaked = sorted(
        selector.strip()
        for selector in re.findall(r"([^{}]+)\{", boot)
        if re.search(r"library-conversation-(?:reader-)?actions", selector)
    )
    assert leaked == [], f"boot bundle carries the reader's action row: {leaked}"
    library = (_CSS_ROOT / "screen_agentic_library.tcss").read_text(encoding="utf-8")
    for modifier in (
        "library-conversation-actions-two-col",
        "library-conversation-actions-stacked",
    ):
        assert (
            f".library-conversation-reader-actions.{modifier}" in library
        ), f"{modifier} rule missing from the Library screen sheet"
