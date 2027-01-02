#!/usr/bin/env python3
"""
CSS Build Script for tldw_chatbook
Concatenates modular CSS files into a single file for Textual

These files are generated (TASK-15450 -- see ``widget_css.py`` for the why;
``css/CSS-MODULAR.md`` says what loads each one):

* ``tldw_cli_modular.tcss`` -- the app bundle, concatenated from ``CSS_MODULES``.
* ``widget_defaults_{self,scoped}.tcss`` -- the class-level ``BUNDLED_CSS``
  blocks, loaded by the app as two widget-defaults stylesheet sources in place
  of one source per widget class.
* ``screen_css_{self,scoped}.tcss`` -- the class-level ``BUNDLED_SCREEN_CSS``
  blocks, loaded as app CSS either side of the bundle, in place of the source
  Textual used to add (with a full cold reparse) on a modal's first open.
* ``screen_agentic_*``, ``screen_feature_*`` and ``screen_modal_*.tcss`` --
  single-owner rules split out of the ``SCREEN_OWNED_SPLITS`` modules, parsed
  on the owning screen's first visit (TASK-25812/TASK-24459).
"""

import dataclasses
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

try:
    # Normal package import (tests, `python -m`) -- no global side effects.
    from . import widget_css
except ImportError:  # pragma: no cover - only when run as a bare script
    # Direct script execution has no package context; add the sibling dir.
    sys.path.insert(0, str(Path(__file__).parent))
    import widget_css  # type: ignore[no-redef]

#: Output filenames for the consolidated widget-defaults stylesheets.
WIDGET_DEFAULTS_SELF_FILENAME = "widget_defaults_self.tcss"
WIDGET_DEFAULTS_SCOPED_FILENAME = "widget_defaults_scoped.tcss"

#: Output filenames for the consolidated screen/modal stylesheets.  These stay
#: *separate stylesheet files* rather than being concatenated into the bundle:
#: Textual accumulates ``$variable`` definitions per source, and a screen's CSS
#: is its own source today, so several of these blocks carry local ``$ds-*``
#: fallbacks ("so this CSS parses without the app bundle").  Concatenated into
#: the bundle those fallbacks redefine the real design tokens for every rule
#: after them -- measured: ``$ds-focus-bg`` went from ``#51677E`` to ``$surface``
#: across the app.  As separate sources they stay local, exactly as today.
#:
#: TASK-15993: that same "per-source" scope means every block CONSOLIDATED
#: INTO one of these two files also shares it with every other block in the
#: same file -- a block-local ``$ds-*`` fallback used to stay defined for
#: every block emitted after it here too, just narrowed from app-wide to
#: sheet-wide rather than eliminated. ``widget_css.render_stylesheets`` now
#: runs ``isolate_local_variables`` per block before emission, which inlines
#: and drops each block's own declarations so they cannot reach a later
#: block's text at all.
SCREEN_CSS_SCOPED_FILENAME = "screen_css_scoped.tcss"
SCREEN_CSS_SELF_FILENAME = "screen_css_self.tcss"

#: Content manifest for the generated sheets (TASK-18910). The boot-time
#: staleness check used to treat ANY input whose mtime moved past the build
#: as stale, so a branch switch / ``git checkout`` / stash pop -- which
#: rewrite mtimes without changing content -- cost a full synchronous
#: rebuild (~0.7 s: interpreter spawn + package AST scan) on the next boot.
#: The builder now records the sha256 of every input; the check treats an
#: mtime move as a hint to hash-check, and identical content is not stale.
#: Untracked by git on purpose: it describes the local build, not the repo.
BUILD_MANIFEST_FILENAME = ".css-build-manifest.json"


#: Streaming read size shared by the builder's hashing and the boot-time
#: staleness check's hashing (Qodo finding on PR #1831: one named constant,
#: not two hard-coded 65536s that can drift apart).
HASH_CHUNK_SIZE_BYTES = 65536


def _atomic_write_text(path: Path, content: str) -> None:
    """Publish generated text atomically for parallel readers/builders."""

    path.parent.mkdir(parents=True, exist_ok=True)
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = handle.name
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary_path, mode)
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass


def _file_sha256(path: Path) -> str:
    """Return the hex sha256 of a file's bytes (streamed)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_SIZE_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_build_manifest(css_dir: Path) -> None:
    """Record the content hash of every build input beside the sheets.

    Inputs are the ``CSS_MODULES`` plus every Python module carrying a
    ``BUNDLED_CSS``/``BUNDLED_SCREEN_CSS`` declaration (the same set
    ``iter_blocks`` walks). Keys are package-root-relative POSIX paths so the
    manifest stays valid across absolute checkout paths.

    Each entry records ``[sha256, mtime_at_build]``: the staleness check
    compares mtimes first and hashes only entries whose mtime moved, so the
    steady state (nothing edited) reads the manifest and stats the inputs
    without hashing anything.

    Args:
        css_dir: Root directory containing the modular stylesheets; the
            manifest is written beside the generated sheets it describes.

    Raises:
        OSError: If any input cannot be read or the manifest cannot be
            written.
    """
    package_root = css_dir.parent
    entries: dict[str, list] = {}
    for module in CSS_MODULES:
        source = css_dir / module
        if source.is_file():
            stat = source.stat()
            entries[f"css/{module}"] = [_file_sha256(source), stat.st_mtime]
    for attr in (widget_css.WIDGET_ATTR, widget_css.SCREEN_ATTR):
        for block in widget_css.iter_blocks(package_root, attr):
            key = block.module
            if key not in entries:
                source = package_root / key
                entries[key] = [_file_sha256(source), source.stat().st_mtime]
    manifest_path = css_dir / BUILD_MANIFEST_FILENAME
    _atomic_write_text(
        manifest_path, json.dumps(entries, indent=2, sort_keys=True) + "\n"
    )


def _manifest_inputs_changed_since(css_dir: Path) -> bool:
    """Return whether any manifest input's hash no longer matches the file.

    The just-written manifest records each input's hash as observed by
    ``write_build_manifest``; re-hashing immediately after the build and
    comparing detects an edit that landed between the build's reads of the
    sources and the manifest's reads. See ``main()`` for the publish-or-
    refuse contract.
    """
    manifest_path = css_dir / BUILD_MANIFEST_FILENAME
    try:
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True  # cannot verify: do not publish
    if not isinstance(entries, dict):
        return True
    if not entries:
        # Nothing was recorded (e.g. a test tree with no CSS inputs): an
        # empty manifest is vacuously consistent with the sheets, not a
        # race. Production manifests always carry the CSS_MODULES set.
        return False
    package_root = css_dir.parent
    for key, value in entries.items():
        if not isinstance(key, str) or not isinstance(value, list) or len(value) != 2:
            return True
        source = package_root / key
        try:
            if not source.is_file() or _file_sha256(source) != value[0]:
                return True
        except OSError:
            return True
    return False


#: Tie-breaker for the scoped widget-defaults source.  Textual's own default-CSS
#: sources sit at ``-(MRO depth)``, so any value below that floor makes the
#: scoped sheet lose every specificity tie -- which is exactly the set of ties
#: it only entered by having its scope selector written out.
SCOPED_DEFAULTS_TIE_BREAKER = -1_000_000

# Define the order of imports (based on dependencies)
CSS_MODULES = [
    # 1. Core - Foundation (no dependencies)
    "core/_variables.tcss",
    "core/_reset.tcss",
    "core/_base.tcss",
    "core/_typography.tcss",
    # 2. Layout - Structure (depends on core)
    "layout/_windows.tcss",
    "layout/_tabs.tcss",
    "layout/_sidebars.tcss",
    # ADR-161 task 10: the destination-* workbench wrappers consolidated
    # here from layout/_panes.tcss (deleted -- it contained only these
    # rules) plus the two destination-only rules that rode the
    # agentic-terminal monolith. Same manifest slot as _panes, so cascade
    # order for the surviving rules is unchanged.
    "layout/_destination.tcss",
    "layout/_containers.tcss",
    # 3. Components - Reusable UI (depends on core + layout)
    # ADR-161 task 9: the ds-primitives family's owning sheet (.ds-panel/
    # .ds-toolbar/.ds-field-row/.ds-info-callout/.ds-approval-card/
    # .ds-destination-header + .density-* variants), extracted from
    # components/_agentic_terminal.tcss and tokenized. FIRST among the
    # component sheets -- the atomic layer every other component family
    # composes from. Tie semantics of the move (task-9 review correction):
    # sheets BETWEEN this entry and the old monolith position could NOT
    # override these rules at equal specificity before the move and now can.
    # That is neutral in practice only because single-definition governance
    # keeps conflicting definitions from existing; it is not "exactly as they
    # did" ordering (the move was probe-verified computed-style-neutral).
    "components/_ds_primitives.tcss",
    "components/_buttons.tcss",
    "components/_forms.tcss",
    # ADR-161 task 4: the titled-section vocabulary's owning sheet
    # (.section-title/.section-header/.subsection-title winners). Inserted
    # directly after _forms.tcss per the consolidation plan; the rules it
    # carries moved OUT of later sheets (_shared_components and three
    # feature-sheet duplicates), so the surviving copies still later in
    # this manifest (features/_chat.tcss's .section-header variant,
    # stats_screen.css's screen copy) keep winning their shared properties
    # exactly as before the move.
    "components/_sections.tcss",
    "components/_lists.tcss",
    "components/_navigation.tcss",
    "components/_change_review.tcss",
    "components/_messages.tcss",
    "components/_dialogs.tcss",
    "components/_status.tcss",
    "components/_agentic_terminal.tcss",
    "features/_console_approvals.tcss",
    "components/_workbench.tcss",
    "components/_widgets.tcss",
    "components/stats_screen.css",
    # NOTE: "components/splash_viewer.css" was deleted in 778f75813 when the
    # splash viewer moved into Settings, but that commit wrote the replacement
    # styles directly into the GENERATED bundle instead of a source module —
    # every rebuild (including the app's boot-time mtime rebuild) silently
    # stripped the live Settings splash/theme-editor styling. The bundle-only
    # rules now live in _settings_splash_theme.tcss at this same manifest
    # position so cascade order is unchanged.
    "components/_settings_splash_theme.tcss",
    "components/_profile_interview.tcss",
    # TASK-394: generic, app-wide component styles moved OUT of the splash/theme
    # module. Kept at this manifest position (immediately after it) so the
    # bundle cascade is byte-for-byte equivalent for the relocated rules.
    "components/_shared_components.tcss",
    # 4. Features - Application Specific (depends on all above)
    # ADR-161 task 10: the agentic-surface vocabularies carved out of
    # components/_agentic_terminal.tcss (TASK-24451 closed). Adjacent and in
    # this order by design: the library split treats its two sheets as one
    # ordered stream (see split_owned_modules), and the carve validated
    # that intra-vocabulary comma-member tie order survives the move. The
    # console pair rides the bundle directly (its old generated sheet was
    # boot-parsed anyway -- see TldwCli.CSS_PATH history); the library pair
    # and _settings.tcss are the split SOURCES for the lazily-loaded
    # screen_agentic_{library,settings}.tcss sheets.
    "features/_console.tcss",
    "features/_console_side_chat.tcss",
    "features/_research_radar.tcss",
    "features/_console_panels.tcss",
    "features/_console_goals_tools.tcss",
    "features/_console_prompts.tcss",
    "features/_console_response_rules.tcss",
    "features/_library.tcss",
    "features/_library_panels.tcss",
    "features/_library_rag_panels.tcss",
    "features/_library_prompt_studio.tcss",
    "features/_library_notes_panels.tcss",
    "features/_library_artifacts.tcss",
    "components/_settings_personal_context.tcss",
    "features/_settings.tcss",
    "features/_plugins.tcss",
    "features/_home.tcss",
    "features/_chat.tcss",
    # task-577 T4: "features/_chat_tabs.tcss" removed -- every selector in it
    # (chat-tab-bar, .chat-tab, .chat-session, .close-tab-button,
    # .new-tab-button, .chat-sessions-container, .no-sessions-placeholder,
    # and the .chat-session-scoped chat-empty-state/chat-log/chat-input-area/
    # image-attachment-indicator variants) styled the retired
    # ChatTabContainer/ChatSession tabs subsystem (task-577 T2), composed
    # nowhere live (grep -rn confirmed zero id=/classes= compose sites).
    "features/_conversations.tcss",
    "features/_notes.tcss",
    "features/_media.tcss",
    # RAG UX v2 PR-2 Task 2: "features/_search-rag.tcss" removed -- an audit
    # found only 5 of its 104 selectors had live users. Three of those
    # (.action-button, .settings-section, .status-bar) were already shadowed
    # by same-name rules defined later in this manifest (_evaluation_unified.tcss,
    # _wizards.tcss), so dropping this sheet's copies is a no-op. The other two
    # (.action-spacer, .param-group) were this sheet's SOLE definitions with
    # live users (CodeRepoCopyPasteWindow, MediaViewerPanel) and were moved
    # verbatim to components/_shared_components.tcss to preserve them; both
    # rules were later removed again (TASK-38605) once those widgets
    # themselves were deleted.
    "features/_llm-management.tcss",
    # task-33244: "features/_tools-settings.tcss" removed -- it styled the
    # navigation-unreachable legacy Tools & Settings window, deleted along
    # with the window; the canonical Settings hub styles its own surfaces.
    "features/_ingest.tcss",
    # task-745: "features/_ingest_tldw_api_tabs.tcss" removed -- it styled the
    # standalone ingest window's tab strip and API form, deleted in task-684.4.
    # Every distinctive selector in that retired sheet has zero mount sites.
    # Its scoped ".hidden" rule had no surviving owner, and other sheets define
    # .hidden anyway; its unscoped ".window-title" rule was the only bundled
    # definition and moved to components/_shared_components.tcss.
    # NOTE: "features/_evaluation_v2.tcss" was removed from the tree back in
    # ac937dab ("f", Aug 2025) when the Evals dashboard was consolidated
    # into _evaluation_unified.tcss below; this manifest entry was left
    # dangling (build_css.py has warned "Missing module" on every build
    # since). No Python source references "_evaluation_v2" (grepped
    # tldw_chatbook/**/*.py) -- T169 dropped the stale entry rather than
    # restoring a file nothing needs.
    "features/_evaluation_unified.tcss",
    # PR3a Task 3: the new Console-styled three-pane Evals workbench's own
    # rail/pane rules. Distinct from _evaluation_unified.tcss above (the
    # retired card hub's legacy dashboard CSS, PR 3b's concern) -- no
    # selector overlap between the two files.
    "features/_evals.tcss",
    "features/_metrics.tcss",
    "features/_embeddings.tcss",
    "features/_splash.tcss",
    "features/_wizards.tcss",
    "features/_chatbooks.tcss",
    "features/_scheduling.tcss",
    "features/_code_repo.tcss",
    "features/_coding.tcss",
    "features/_tab_dropdown.tcss",
    "features/_watchlists.tcss",
    "features/_lab.tcss",
    "features/_research_workspace.tcss",
    "features/_logs.tcss",
    "features/_writing.tcss",
    "features/_workflows.tcss",
    "features/_calendar.tcss",
    # Roleplay frame B1: Roleplay's own vocabulary, split whole into
    # screen_feature_roleplay.tcss (see SCREEN_OWNED_SPLITS).
    "features/_roleplay.tcss",
    # ADR-418: Kanban board & modal vocabulary, split into
    # screen_feature_kanban.tcss (see SCREEN_OWNED_SPLITS).
    "features/_kanban.tcss",
    "features/config_search.tcss",
    "features/feature_alerts.tcss",
    # ADR-161 task 5: the pattern gallery's layout glue (dialog/nav preview
    # frames, speaker-accent switch). Family styling stays in the owning
    # component sheets the gallery composes.
    "features/_pattern_gallery.tcss",
    # 5. Utilities - Helpers and Overrides (can override anything)
    "utilities/_helpers.tcss",
    "utilities/_states.tcss",
    "utilities/_overrides.tcss",
]

#: TASK-25812 (owner decision 2026-08-31: "split-by-screen"): single-screen
#: rules are split OUT of the boot bundle and onto the owning screens'
#: ``CSS_PATH``. Measured 2026-08-30: the original agentic-terminal module
#: was 283 KB (32% of boot CSS bytes), 1,251 rules, and ~54 ms of the
#: ~191 ms pre-first-paint parse -- while ChatScreen, the first real
#: screen, is constructed ~1.5 s AFTER first paint. Textual loads a
#: screen's ``CSS_PATH`` lazily on first visit (``App._load_screen_css``),
#: so the moved rules parse then instead.
#:
#: ADR-161 task 10 (2026-09-14): the agentic-terminal monolith was carved
#: into per-vocabulary SOURCE sheets, and the splits now operate on those:
#: the LIBRARY vocabulary (features/_library.tcss +
#: features/_library_panels.tcss) and the SETTINGS vocabulary
#: (features/_settings.tcss) feed lazily-loaded generated sheets exactly as
#: the monolith did -- probe-verified selector-set-identical moves. The
#: CONSOLE vocabulary (features/_console.tcss + _console_panels.tcss) is
#: deliberately NOT split: its generated sheet always rode the boot parse
#: (TldwCli.CSS_PATH loads it eagerly because the Console is the initial
#: tab), so the split indirection was dropped and the bytes ride the
#: bundle directly. The Access, Delete receipt and Side Chat modals load their
#: own splits below. The monolith remainder is shared agentic-shell chrome.

#: Owner -> (token prefix, generated sheet). A rule block moves to a sheet
#: only when EVERY ``#id``/``.class`` token in its selector belongs to that
#: one owner; blocks naming several owners, none, or bare widget types stay
#: in the boot bundle. Split by SCREEN, never per-component: Textual's parse
#: cache is an ``LRUCache(64)`` per stylesheet and TASK-15450 measured 94
#: sources making every parse run fully cold (125-380 ms).
AGENTIC_SPLIT_SHEETS = {
    "library": "screen_agentic_library.tcss",
    "settings": "screen_agentic_settings.tcss",
}

#: Split sheets a MODAL screen loads through its own ``CSS_PATH`` on first
#: open (sheet -> ``(module, class)`` of that modal), as opposed to the
#: route-loaded sheets in ``TldwCli._SCREEN_OWNED_ROUTE_CSS``. Reserved for
#: rarely opened modals whose rules must not ride the boot parse (ADR-097's
#: "defer the cost"; Tests/Performance/test_boot_css_byte_budget.py: "a
#: rarely-opened modal's large sheet does not need to ride the boot bundle");
#: each adds one stylesheet source, parsed only once the modal
#: opens, so keep this list short (the LRUCache(64) note above).
MODAL_OWNED_SPLIT_SHEETS: dict[str, tuple[str, str]] = {
    "screen_modal_console_reasoning_prefill.tcss": (
        "tldw_chatbook.Widgets.Console.console_reasoning_prefill_modal",
        "ConsoleReasoningPrefillModal",
    ),
    "screen_modal_console_delete_receipt.tcss": (
        "tldw_chatbook.Widgets.Console.console_message_delete_receipt",
        "ConsoleMessageDeleteReceiptModal",
    ),
    "screen_modal_console_access.tcss": (
        "tldw_chatbook.Widgets.Console.console_access",
        "ConsoleAccessModal",
    ),
    "screen_modal_console_side_chat.tcss": (
        "tldw_chatbook.Widgets.Console.console_side_chat_modal",
        "ConsoleSideChatModal",
    ),
    "screen_modal_file_notes_history.tcss": (
        "tldw_chatbook.Widgets.Library.library_file_notes_workspace",
        "FileNotesHistoryDialog",
    ),
    "screen_modal_file_notes_git_diff.tcss": (
        "tldw_chatbook.Widgets.Library.library_file_notes_git_diff_dialog",
        "SessionGitDiffDialog",
    ),
    "screen_modal_console_prompts.tcss": (
        "tldw_chatbook.Widgets.Console.console_prompts_modal",
        "ConsolePromptsModal",
    ),
    # RadarDialog loads the same sheet.
    "screen_modal_research_radar.tcss": (
        "tldw_chatbook.UI.Watchlists_Modules.radar_explore",
        "DetailDialog",
    ),
}

#: Tokens that PREFIX-match an owner but are composed by widgets on OTHER
#: surfaces, so their rules must stay in the boot bundle. Found by auditing
#: every moved token against Python compose sites (2026-08-31):
#: `.settings-input-label` is yielded by
#: ``Widgets/Persona_Widgets/personas_policy_rules_editor.py`` -- moving it
#: to the Settings sheet would leave Personas' policy-rule labels unstyled
#: until Settings is first visited. Add a token here (with the compose site
#: that pins it) rather than weakening the classifier.
#: (ADR-161 task 10: the sixteen console-* pins from the Qodo review of
#: PR #2281 became moot when the console split was dissolved -- every
#: console rule but the Delete receipt's rides the boot bundle now -- and
#: the settings pin moved to the settings split below.)
SETTINGS_SPLIT_PINNED_TOKENS = frozenset({"settings-input-label", "personal-context-recovery-dialog"})

_SPLIT_HEADER = """/* ========================================
 * GENERATED FILE - DO NOT EDIT DIRECTLY
 * ========================================
 * {owner}-owned rules split out of {module}
 * by build_css.py (TASK-25812/TASK-24459). Loaded via the owning screen's
 * CSS_PATH, so these bytes are parsed on first visit instead of before
 * first paint. Edit {module} and re-run build_css.py.
 * ======================================== */

"""


@dataclasses.dataclass(frozen=True)
class ScreenOwnedSplit:
    """One set of bundle modules whose single-owner rules move to lazy
    screen sheets.

    TASK-24459 generalization of the TASK-25812 agentic split: the same
    conservative classifier (a block moves only when EVERY ``#id``/``.class``
    token in its selector belongs to one owner's prefix vocabulary), the same
    demotion pass against later cascade order, one spec per split. ADR-161
    task 10 made ``modules`` a tuple so a vocabulary split across two source
    sheets (ceiling limit) still feeds ONE generated sheet per owner: the
    classifier and demotion run over the concatenated unit sequence in
    ``CSS_MODULES`` order, so intra-vocabulary tie order is preserved.

    Attributes:
        modules: ``CSS_MODULES`` entries to split, in manifest order (kept
            adjacent in the manifest so nothing sits between siblings).
        sheets: Owner key -> generated sheet filename.
        prefixes: Owner key -> selector-token prefixes claiming that owner
            (a token matches when equal to a prefix or starting with
            ``prefix + "-"``).
        pinned: Tokens force-kept in the bundle even though they prefix-match
            an owner (composed by widgets on other surfaces).
    """

    modules: tuple[str, ...]
    sheets: dict[str, str]
    prefixes: dict[str, tuple[str, ...]]
    pinned: frozenset[str]


#: Every screen-owned split the build performs. Adding a module here requires
#: the owner audit the agentic split documented (see
#: ``SETTINGS_SPLIT_PINNED_TOKENS`` for the shape): verify each moved token's
#: compose sites live only on the owning screen, with repo-relative paths.
#: The build refuses cross-split selector overlap (see
#: ``build_screen_owned_sheets``), because two lazily-loaded sheets have
#: visit-order-dependent cascade order between them.
SCREEN_OWNED_SPLITS: tuple[ScreenOwnedSplit, ...] = (
    # PluginsScreen alone composes plugins-* (including its inline form).
    # Shared selectors and singular plugin-review/modal rules remain in the
    # boot remainder so standalone modals work before a Plugins route visit.
    ScreenOwnedSplit(
        modules=("features/_plugins.tcss",),
        sheets={"plugins": "screen_feature_plugins.tcss"},
        prefixes={"plugins": ("plugins",)},
        pinned=frozenset(),
    ),
    # ADR-161 task 10: the library vocabulary's split source (carved out of
    # the agentic-terminal monolith 2026-09-14). The generated sheet and its
    # moved selector set are IDENTICAL to the pre-carve agentic split's
    # library owner (asserted during the carve); lazily loaded by
    # LibraryScreen's CSS_PATH.
    # TASK-45801 / ADR-097: Input's placeholder, selection and cursor
    # component classes are claimed exactly (as the Roleplay split claims
    # `input--placeholder`), so the LIB-03 input rules #4023 wrote for this
    # sheet leave boot as their source comment says. task-32293 claims
    # OptionList's highlight class the same way. No other rule in these
    # modules names them, and each such selector is anchored by a library
    # id or the LibraryScreen type, which
    # Tests/UI/test_css_generated_comments.py keeps true.
    ScreenOwnedSplit(
        modules=(
            "features/_library.tcss",
            "features/_library_panels.tcss",
            "features/_library_rag_panels.tcss",
            "features/_library_prompt_studio.tcss",
            "features/_library_notes_panels.tcss",
            "features/_library_artifacts.tcss",
        ),
        sheets={"library": "screen_agentic_library.tcss"},
        prefixes={
            "library": (
                "library",
                "-wide-viewport",
                "input--placeholder",
                "input--selection",
                "input--cursor",
                "option-list--option-highlighted",
            )
        },
        pinned=frozenset(),
    ),
    # ADR-161 task 10: the settings vocabulary's split source. The
    # `settings-input-label` pin is the original TASK-25812 one: it is
    # composed by Widgets/Persona_Widgets/personas_policy_rules_editor.py,
    # so its rule must ride the boot bundle, not the lazy settings sheet.
    ScreenOwnedSplit(
        modules=(
            "components/_settings_personal_context.tcss",
            "features/_settings.tcss",
        ),
        sheets={"settings": "screen_agentic_settings.tcss"},
        # Hook review shares this existing lazy source with canonical Settings;
        # its own modal CSS_PATH loads it when opened from Console first.
        prefixes={
            "settings": (
                "settings",
                "personal-context",
                "console-hooks",
                "hook-review",
                "-wide-viewport",
            )
        },
        pinned=SETTINGS_SPLIT_PINNED_TOKENS,
    ),
    # TASK-24459: 39.7 KB of the 40.5 KB module is `evals-*`-pure; the two
    # non-pure blocks (`ds-recovery-callout`, `is-active` tokens) stay in
    # the bundle. EvalsScreen is the only compose surface -- every selector
    # consumer lives under UI/Evals/ or UI/Screens/evals_screen.py
    # (audited 2026-09-04 with repo-relative paths).
    ScreenOwnedSplit(
        modules=("features/_evals.tcss",),
        sheets={"evals": "screen_feature_evals.tcss"},
        prefixes={"evals": ("evals",)},
        pinned=frozenset(),
    ),
    # TASK-24459: the fastest-growing bundle module (5,994 -> 16,165 B in
    # the four days before 2026-09-04). Only the `scheduling-*`/`schedules-*`
    # pure half moves; helper classes the module also styles (`pane-hidden`,
    # `detail-value-row-*`, bare status classes like `.completed`) stay in
    # the bundle because their tokens carry no owner prefix -- the
    # conservative classifier keeps them without needing a pin list.
    ScreenOwnedSplit(
        modules=("features/_scheduling.tcss",),
        sheets={"scheduling": "screen_feature_scheduling.tcss"},
        prefixes={"scheduling": ("scheduling", "schedules")},
        pinned=frozenset(),
    ),
    # TASK-32601: defer workflow-owned ids/classes until route entry. Bare
    # types and shared helper classes remain in the boot bundle under the
    # existing conservative partition; no new loading mechanism is needed.
    # Exact-token consumer audit (2026-09-15, repo-relative paths): moved
    # tokens occur only in UI/Workflows_Modules/ and workflows_screen.py;
    # a no-owner negative control detects the same consumer hits.
    # TASK-38719: `-wide-viewport` is claimed as the Settings split claims
    # it, so the run dialogs' wide-tier rule loads with their base rule.
    ScreenOwnedSplit(
        modules=("features/_workflows.tcss",),
        sheets={"workflows": "screen_feature_workflows.tcss"},
        prefixes={"workflows": ("workflow", "workflows", "-wide-viewport")},
        pinned=frozenset(),
    ),
    # ADR-418 / ADR-097: defer Home-only (including Home Kanban column widget
    # and picker modal) and Kanban-only (F9 board + modals) styles until first
    # route visit so boot-parsed CSS stays within MAX_BOOT_PARSED_CSS_BYTES.
    # 2026-12-24 (batch merge of the armed PRs): the prefix was `home-kanban`
    # alone, so the rest of the Home vocabulary still rode the boot parse;
    # with PR #4099, #4226, #4298 and #4326 merged too, boot CSS measured
    # 609,308 B over the 608,090 B limit. Every `home-*` token is composed
    # only by UI/Screens/home_screen.py and Widgets/Home/, so the whole
    # vocabulary moves (606,428 B after).
    ScreenOwnedSplit(
        modules=("features/_home.tcss",),
        sheets={"home": "screen_feature_home.tcss"},
        prefixes={"home": ("home",)},
        pinned=frozenset(),
    ),
    ScreenOwnedSplit(
        modules=("features/_kanban.tcss",),
        sheets={"kanban": "screen_feature_kanban.tcss"},
        prefixes={"kanban": ("kanban",)},
        pinned=frozenset(),
    ),
    # Roleplay frame B1 (spec R18, G18): Roleplay's rules load on the first
    # visit to Roleplay. Narrow prefixes, never bare `personas`. Exact-token
    # compose-site audit (2026-10-03, repo-relative paths, control-checked):
    # `personas-header*`, `personas-library*` and `personas-work*` are composed
    # only in UI/Screens/personas_screen.py and Widgets/Persona_Widgets/; the
    # `roleplay-*` and `personas-more*`/`personas-try*` prefixes have no compose
    # site yet. `personas-library-rows` stays pinned in boot (its `:focus` rule,
    # Tests/UI/test_personas_library_rail_focus_outline.py). The last four
    # entries claim SHARED tokens exactly (DestinationHeader's fixed child
    # classes and Textual's `-active`), so Roleplay's copies of the inline
    # header and grip rules leave boot; legal only because every Roleplay
    # selector also carries a Roleplay token, which
    # Tests/UI/test_roleplay_stylesheet.py enforces (a bare `.-active` rule
    # here would restyle every app button after the first Ctrl+4).
    ScreenOwnedSplit(
        modules=("features/_roleplay.tcss",),
        sheets={"roleplay": "screen_feature_roleplay.tcss"},
        prefixes={
            "roleplay": (
                "roleplay-shell",
                "roleplay-rail",
                "roleplay-nav",
                "roleplay-items",
                "personas-header",
                "personas-library",
                "personas-work",
                "personas-more",
                "personas-try",
                "personas-policy",
                "personas-dict",
                "personas-lore",
                "personas-dict-tryit",
                "personas-lore-tryit",
                "workbench-header-title",
                "workbench-header-subtitle",
                "workbench-header-status",
                "-active",
                # Roleplay frame B2a (TASK-33910.3): OptionList's highlighted-row
                # component class, claimed exactly so the items list's
                # focus-only cursor rules (`.roleplay-items-list > ...`) leave
                # boot. A unit moves only when every token is Roleplay's, and
                # Tests/UI/test_roleplay_stylesheet.py keeps each selector
                # anchored by a Roleplay token (SHARED_CLAIMS).
                "option-list--option-highlighted",
                # Roleplay frame B2b (TASK-33910.4): Input's placeholder
                # component class, claimed exactly for the same reason: the
                # search placeholder's AA rules (`.roleplay-items-search >
                # .input--placeholder`) leave boot.
                "input--placeholder",
            )
        },
        pinned=frozenset({"personas-library-rows"}),
    ),
    # TASK-32187: the largest un-split bundle module (57,721 B). Its token
    # vocabulary is NOT a single `watchlists-*` prefix -- the screen's panes
    # and modals each carry their own (`sources-*` on the sources pane,
    # `items-*` on the items pane, `artifacts-*` on the artifacts pane,
    # `bpm-*`/`kbm-*`/`svm-*` on the briefing-preset / kept-briefings /
    # snapshot-view modals, `wl-*`, `inspector-*`, `overview-*`, `rules-*`),
    # which is why a naive single-prefix split moves almost nothing here.
    # Every one of those prefixes is spelled out instead, exactly as the
    # scheduling split already spells `("scheduling", "schedules")`.
    #
    # Owner audit 2026-09-09, repo-relative paths, all 132 moved tokens:
    # every compose site is under `tldw_chatbook/UI/Watchlists_Modules/` or
    # `tldw_chatbook/UI/Screens/watchlists_collections_screen.py`. Two
    # substring false positives were run down and cleared --
    # `library-collections-items-toolbar`
    # (`Widgets/Library/library_collections_capture_reader.py`) and
    # `settings-overview-card` (`UI/Screens/settings_screen.py`) are longer
    # ids that merely CONTAIN a moved token, not the token itself. The
    # Console's `watchlists-operation-*` cards are styled by
    # `features/_chat.tcss`, not this module, so they never enter the moved
    # set. The audit's filter was negative-controlled first (an owner glob
    # matching nothing flagged 128/132), because an earlier cross-surface
    # audit filtered ABSOLUTE paths and was silently vacuous
    # (see the pinned-token note above).
    ScreenOwnedSplit(
        modules=("components/_agentic_terminal.tcss",),
        sheets={"reasoning_prefill": "screen_modal_console_reasoning_prefill.tcss"},
        prefixes={
            "reasoning_prefill": (
                "reasoning-prefill", "reasoning-sections", "reasoning-section",
                "reasoning-actions", "reasoning-status",
            ),
        },
        pinned=frozenset(),
    ),
    # TASK-33628.2 / ADR-097: the message-Delete receipt is a rarely opened
    # Console modal, so its `console-delete-receipt*` ids leave the boot
    # bundle (which had 2 B of headroom when it landed) for a sheet its own
    # CSS_PATH loads on first open.
    ScreenOwnedSplit(
        modules=("features/_console.tcss",),
        sheets={"console_delete_receipt": "screen_modal_console_delete_receipt.tcss"},
        prefixes={"console_delete_receipt": ("console-delete-receipt",)},
        pinned=frozenset(),
    ),
    # TASK-659.1: only Access details uses these selectors. Keep the pinned
    # button in the initial status row by matching the dialog and screen only.
    ScreenOwnedSplit(
        modules=("features/_console_panels.tcss",),
        sheets={"console_access": "screen_modal_console_access.tcss"},
        prefixes={
            "console_access": (
                "console-access-dialog",
                "console-access-screen",
                "access",
                "-wide-viewport",
            ),
        },
        pinned=frozenset(),
    ),
    # TASK-38932: only the Side Question modal composes these IDs. Its
    # wide-tier rule also matches the App's viewport class.
    ScreenOwnedSplit(
        modules=("features/_console_side_chat.tcss",),
        sheets={"console_side_chat": "screen_modal_console_side_chat.tcss"},
        prefixes={"console_side_chat": ("console-side-chat", "-wide-viewport")},
        pinned=frozenset(),
    ),
    # TASK-48216: only the dialogs in UI/Watchlists_Modules/radar_*.py compose
    # these IDs. The pin is the Research Runs button (UI/Research_Window.py).
    ScreenOwnedSplit(
        modules=("features/_research_radar.tcss",),
        sheets={"research_radar": "screen_modal_research_radar.tcss"},
        prefixes={"research_radar": ("research-radar", "radar", "-wide-viewport")},
        pinned=frozenset({"research-radar"}),
    ),
    # TASK-45500.6 / ADR-097: ConsolePromptsModal (and its child Browse/Improve/
    # Mixins/Recipe views) is only mounted when opened, so its `console-prompts*`
    # and `console-mixins*` rules leave the boot bundle for a modal-owned sheet
    # loaded by ConsolePromptsModal.CSS_PATH on first open. Style-picker rules in
    # features/_console_prompts.tcss stay in the boot bundle automatically.
    ScreenOwnedSplit(
        modules=("features/_console_prompts.tcss",),
        sheets={"console_prompts": "screen_modal_console_prompts.tcss"},
        prefixes={
            "console_prompts": (
                "console-prompts",
                "console-mixins",
                "console-mixin-row",
                "console-mixin-toggle",
                "-narrow",
                "visible",
            )
        },
        pinned=frozenset(),
    ),
    # TASK-36386 / ADR-097: the File Notes revision-history dialog is a
    # rarely opened Library modal, so its `file-notes-history*` ids leave the
    # boot bundle for a sheet its own CSS_PATH loads on first open -- see
    # MODAL_OWNED_SPLIT_SHEETS. features/_notes.tcss holds no other rule.
    # Owner audit 2026-10-23, repo-relative paths: the moved ids are composed
    # only in Widgets/Library/library_file_notes_workspace.py
    # (FileNotesHistoryDialog). The pin is the workspace's own History
    # button (`#file-notes-history`, same file, LibraryFileNotesWorkspace):
    # it matches the prefix but is on screen whenever File Notes is, so a
    # rule naming it must ride the bundle.
    # TASK-38719: `-wide-viewport` is claimed too, so the dialog's wide-tier
    # rule loads with the rest of its sheet.
    # TASK-34000.30 N-36: the Session Git diff dialog is this module's second
    # modal owner, so its rules (wide tier included) leave the boot bundle
    # for its own sheet. Both owners claim `-wide-viewport`; a token several
    # owners claim is shared (see `_unit_owner`). Owner audit 2026-12-10,
    # repo-relative paths: the `file-notes-git-diff*` ids are composed only
    # in Widgets/Library/library_file_notes_git_diff_dialog.py
    # (SessionGitDiffDialog); no other source names the prefix.
    ScreenOwnedSplit(
        modules=("features/_notes.tcss",),
        sheets={
            "file_notes_history": "screen_modal_file_notes_history.tcss",
            "file_notes_git_diff": "screen_modal_file_notes_git_diff.tcss",
        },
        prefixes={
            "file_notes_history": ("file-notes-history", "-wide-viewport"),
            "file_notes_git_diff": ("file-notes-git-diff", "-wide-viewport"),
        },
        pinned=frozenset({"file-notes-history"}),
    ),
    ScreenOwnedSplit(
        modules=("features/_watchlists.tcss",),
        sheets={"watchlists": "screen_feature_watchlists.tcss"},
        prefixes={
            "watchlists": (
                "-wide-viewport",
                "watchlists",
                "watchlist",
                "wl",
                "artifacts",
                "sources",
                "items",
                "inspector",
                "overview",
                "rules",
                "bpm",
                "kbm",
                "svm",
            )
        },
        pinned=frozenset(),
    ),
    ScreenOwnedSplit(
        modules=("features/_writing.tcss",),
        sheets={"writing": "screen_feature_writing.tcss"},
        prefixes={
            "writing": (
                "writing",
                "-writing",
                "-measure",
                "-outline-hidden",
                "-agent-hidden",
            )
        },
        pinned=frozenset(),
    ),
    # Calendar screen-owned rules: parsed lazily on first F11 visit via
    # TldwCli._SCREEN_OWNED_ROUTE_CSS[TAB_CALENDAR].
    ScreenOwnedSplit(
        modules=("features/_calendar.tcss",),
        sheets={"calendar": "screen_feature_calendar.tcss"},
        prefixes={"calendar": ("calendar",)},
        pinned=frozenset(),
    ),
    # Research screen-owned rules (ADR-097): parsed lazily on first Research /
    # Research Workspace visit via TldwCli._SCREEN_OWNED_ROUTE_CSS.
    # Owner audit 2026-12-25: all 115 moved `research-*` tokens live strictly
    # in UI/Research_Workspace_Modules/, UI/Screens/research_workspace_screen.py,
    # UI/Screens/research_screen.py, and UI/Research_Window.py.
    ScreenOwnedSplit(
        modules=("features/_research_workspace.tcss",),
        sheets={"research": "screen_feature_research.tcss"},
        prefixes={"research": ("research",)},
        pinned=frozenset(),
    ),
)

_SPLITS_BY_MODULE: dict[str, ScreenOwnedSplit] = {
    module: split for split in SCREEN_OWNED_SPLITS for module in split.modules
}

_VARIABLE_DEF_RE = re.compile(r"^\$[\w-]+\s*:[^;{}]*;\s*$", re.M)
_SELECTOR_TOKEN_RE = re.compile(r"[#.]([A-Za-z0-9_-]+)")
_COMMENT_RE = re.compile(r"/\*.*?\*/", re.S)


def _split_top_level_units(text: str) -> list[str]:
    """Partition ``text`` into top-level units, losslessly.

    A unit is one top-level ``{...}`` block together with everything since
    the previous unit ended (comments and blank lines travel with the block
    they precede); text after the final block is its own tail unit. Brace
    counting skips ``/* ... */`` spans so a brace inside a comment cannot
    corrupt the partition.

    ``"".join(result) == text`` always -- the caller asserts it, because a
    splitter that silently drops CSS is exactly the incident class the
    ``_settings_splash_theme.tcss`` manifest note records.
    """
    units: list[str] = []
    depth = 0
    unit_start = 0
    i = 0
    length = len(text)
    while i < length:
        ch = text[i]
        if ch == "/" and text.startswith("/*", i):
            end = text.find("*/", i + 2)
            i = length if end == -1 else end + 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                # Include the trailing newline so the remainder file keeps
                # the exact spacing of the original.
                end = i + 1
                if end < length and text[end] == "\n":
                    end += 1
                units.append(text[unit_start:end])
                unit_start = end
                i = end
                continue
        i += 1
    if unit_start < length:
        units.append(text[unit_start:])
    return units


def _unit_owner(unit: str, split: ScreenOwnedSplit) -> str | None:
    """Which single owner a unit's selectors belong to, or ``None``.

    Only the text before the first ``{`` is inspected (the selector), with
    comments stripped first so prose cannot misclassify a block. A unit with
    no block (a tail comment) or whose tokens span owners stays in the
    bundle.
    """
    stripped = _COMMENT_RE.sub("", unit)
    brace = stripped.find("{")
    if brace == -1:
        return None
    selector = stripped[:brace]
    owners = set()
    for token in _SELECTOR_TOKEN_RE.findall(selector):
        if token in split.pinned:
            return None
        claimants = {
            owner
            for owner, prefixes in split.prefixes.items()
            if any(
                token == prefix or token.startswith(prefix + "-") for prefix in prefixes
            )
        }
        if not claimants:
            # A token belonging to no owner (e.g. `.ds-panel`) pins the
            # block to the bundle: it may match widgets on any screen.
            return None
        # TASK-34000.30 N-36: a token several owners claim (two modals'
        # `-wide-viewport`) is shared and decides nothing; the block's other
        # tokens name its owner. With one owner per split this is a no-op.
        if len(claimants) == 1:
            owners |= claimants
    if len(owners) == 1:
        return owners.pop()
    return None


def _unit_selector_set(unit: str) -> set[str]:
    """Whitespace-normalised selectors of a unit, comma members separately.

    Comments are stripped BEFORE locating the block's brace: a comment
    containing ``{`` ahead of the rule otherwise wins ``find("{")`` and the
    "selector" becomes comment prose (caught by the splitter's unit tests --
    the affected block was silently pinned to the bundle with garbage
    selector bookkeeping).
    """
    stripped = _COMMENT_RE.sub("", unit)
    brace = stripped.find("{")
    if brace == -1:
        return set()
    selector = stripped[:brace]
    return {" ".join(part.split()) for part in selector.split(",") if part.strip()}


def _later_module_selectors(css_dir: Path | None, after_module: str) -> set[str]:
    """Selectors of every ``CSS_MODULES`` entry AFTER ``after_module``.

    A moved block parses after the whole bundle, so an equal-specificity
    selector in a LATER module (features, utilities -- the latter documented
    as able to "override anything") would lose a tie it used to win. These
    selectors seed the demotion pass below so the protection is enforced at
    every build rather than by a one-time review audit.

    Args:
        css_dir: Root of the modular stylesheets, or ``None`` when the
            caller has no tree (pure-text unit tests) -- then no cross-module
            selectors are known and only the intra-module pass applies.
        after_module: The split module whose bundle position anchors "later".

    Returns:
        Whitespace-normalised selectors, comma members separately.
    """
    if css_dir is None:
        return set()
    selectors: set[str] = set()
    seen_target = False
    for module in CSS_MODULES:
        if module == after_module:
            seen_target = True
            continue
        if not seen_target:
            continue
        source = css_dir / module
        if not source.is_file():
            continue
        for unit in _split_top_level_units(source.read_text(encoding="utf-8")):
            selectors |= _unit_selector_set(unit)
    return selectors


def split_owned_modules(
    texts: list[str], split: ScreenOwnedSplit, later_selectors: set[str]
) -> tuple[list[str], dict[str, str]]:
    """Split a screen-owned split's modules into remainders + sheets.

    The unit sequences of every module in ``split.modules`` are processed as
    ONE ordered stream (manifest order), so a vocabulary split across two
    source sheets (ADR-161 task 10 ceiling split) keeps its intra-vocabulary
    tie order. The demotion pass seeds with selectors of every module AFTER
    the split's last sibling: siblings sit adjacent in the manifest, so
    nothing but the intra pass applies between them.

    Args:
        texts: Full source texts of ``split.modules``, in manifest order.
        split: The split spec (owners, prefixes, pins).
        later_selectors: Selectors of modules after the split's last module
            (``_later_module_selectors(css_dir, split.modules[-1])``).

    Returns:
        ``(remainders, {owner: moved_css})``: one remainder per input text
        and one concatenation per owner. Zip-joining the remainders and
        re-splitting per module reproduces the inputs exactly.

    Raises:
        AssertionError: If the partition is not lossless.
    """
    per_module_units = [_split_top_level_units(text) for text in texts]
    assert "".join("".join(u) for u in per_module_units) == "".join(texts), (
        f"{split.modules} split partition is not lossless -- refusing to "
        "build, because a lossy split silently drops live CSS"
    )
    units = [u for module_units in per_module_units for u in module_units]
    owners: list[str | None] = [_unit_owner(unit, split) for unit in units]

    # Cascade-order safety (found live: `#settings-category-pane`). A moved
    # block parses AFTER the whole bundle, so a kept block LATER in this
    # stream that shares a selector -- previously winning the tie by source
    # order -- would now lose to it. Demote any moved block whose selector
    # set intersects a later kept block's, iterating to a fixpoint because a
    # demotion makes that block "kept" for the ones before it. Different
    # owners cannot collide (each owner's selectors carry only its own
    # tokens), and kept-before-moved pairs keep their relative order, so
    # this is the only inversion the split can create within the stream.
    unit_selectors = [_unit_selector_set(unit) for unit in units]
    changed = True
    while changed:
        changed = False
        # Seeded with LATER modules' selectors (Qodo #2281 finding: the
        # intra-module pass alone was blind to features/utilities ties).
        kept_later: set[str] = set(later_selectors)
        for index in range(len(units) - 1, -1, -1):
            if owners[index] is not None and unit_selectors[index] & kept_later:
                owners[index] = None
                changed = True
            if owners[index] is None:
                kept_later |= unit_selectors[index]

    remainder_parts: list[list[str]] = [[] for _ in texts]
    moved: dict[str, list[str]] = {owner: [] for owner in split.sheets}
    bounds = []
    cursor = 0
    for module_units in per_module_units:
        bounds.append((cursor, cursor + len(module_units)))
        cursor += len(module_units)
    for index, (unit, owner) in enumerate(zip(units, owners)):
        module_index = next(
            mi for mi, (lo, hi) in enumerate(bounds) if lo <= index < hi
        )
        if owner is None:
            remainder_parts[module_index].append(unit)
        else:
            moved[owner].append(unit)
    return ["".join(parts) for parts in remainder_parts], {
        owner: "".join(parts) for owner, parts in moved.items()
    }


def split_owned_module(
    text: str, split: ScreenOwnedSplit, css_dir: Path | None = None
) -> tuple[str, dict[str, str]]:
    """Split ONE module's text per its split spec (single-text entry).

    Back-compat shape kept for the integrity tests' unit contracts: the
    given text is treated as the split's whole source stream, with demotion
    seeded from modules after the split's LAST sibling when ``css_dir`` is
    provided. Production builds use ``split_owned_modules`` over every
    module of the split; this entry is only exact for single-module splits
    (evals/scheduling/watchlists) or when the text already concatenates the
    full split source.
    """
    later: set[str] = set()
    if css_dir is not None:
        later = _later_module_selectors(css_dir, split.modules[-1])
    remainders, moved = split_owned_modules([text], split, later)
    return remainders[0], moved


def _module_variables_preamble(css_dir: Path, module: str) -> str:
    """Every top-level ``$var: value;`` visible to ``module`` in the bundle.

    Variable definitions inside one stylesheet source do not carry into
    another, so each split sheet must restate the definitions the module saw
    in the bundle: those of every module at or before it in ``CSS_MODULES``
    order (later definitions win, which re-ordering preserves).
    """
    defs: list[str] = []
    for bundle_module in CSS_MODULES:
        source = css_dir / bundle_module
        if source.is_file():
            defs.extend(_VARIABLE_DEF_RE.findall(source.read_text(encoding="utf-8")))
        if bundle_module == module:
            break
    if not defs:
        return ""
    return (
        "\n".join(defs)
        + "\n\n"
        # Terminate the preamble with an empty rule: several test contracts
        # scan `selector { body }` pairs with regexes that treat everything
        # since the last `}` as the selector, and with no closing brace
        # before the first real rule they swallow the whole preamble into
        # its selector and stop matching anything. Textual parses an empty
        # rule without complaint; the sentinel name matches nothing.
        + ".tldw-agentic-split-preamble-end { }\n\n"
    )


def _build_one_split(
    css_dir: Path, output_dir: Path, split: ScreenOwnedSplit
) -> dict[str, set[str]] | None:
    """Write one split's per-screen sheets; return moved selectors per sheet.

    Args:
        css_dir: Root directory containing the modular stylesheets.
        output_dir: Directory the sheets are written into (``css_dir`` in a
            real build; a temp dir when ``check_bundle_sync`` verifies).

    Returns:
        Mapping of sheet filename to the whitespace-normalised selectors it
        carries (for the cross-split disjointness guard), or ``None`` when
        the split's modules are absent from this build.
    """
    if not all(module in CSS_MODULES for module in split.modules):
        # The manifest is the authority on what this build contains: a tree
        # built from a patched/partial CSS_MODULES (the staleness test's
        # scratch checkout, an embedder vendoring a subset) simply has no
        # module to split. Skipping is correct there; a REAL missing module
        # is caught loudly by build_css()'s own missing-modules check.
        print(f"Screen-owned split skipped ({split.modules}): not in this build")
        return None
    texts = []
    for module in split.modules:
        source = css_dir / module
        if not source.is_file():
            print(f"Screen-owned split skipped ({split.modules}): not on disk")
            return None
        texts.append(module_text_as_built(css_dir, module))
    later = _later_module_selectors(css_dir, split.modules[-1])
    _, moved = split_owned_modules(texts, split, later)
    # Only core/_variables.tcss defines top-level variables today, so the
    # preamble is identical for any module position; anchor it to the LAST
    # sibling anyway ("visible to the module" semantics).
    preamble = _module_variables_preamble(css_dir, split.modules[-1])
    module_label = " + ".join(split.modules)
    moved_selectors: dict[str, set[str]] = {}
    for owner, filename in split.sheets.items():
        content = (
            _SPLIT_HEADER.format(owner=owner, module=module_label)
            + preamble
            + moved[owner]
        )
        _atomic_write_text(output_dir / filename, content)
        selectors: set[str] = set()
        for unit in _split_top_level_units(moved[owner]):
            selectors |= _unit_selector_set(unit)
        moved_selectors[filename] = selectors
    print(
        f"Screen-owned split complete ({module_label}): "
        + ", ".join(f"{owner}={len(moved[owner]):,}B" for owner in split.sheets)
    )
    return moved_selectors


def build_screen_owned_sheets(css_dir: Path, output_dir: Path) -> None:
    """Write every screen-owned split sheet (TASK-25812 + TASK-24459).

    Refuses to build when two sheets from DIFFERENT lazily-loaded splits
    carry the same selector: both sheets parse on first visit to their
    owning screens, so which rule wins a specificity tie would depend on
    which screen the user opened first -- a cascade order no audit can pin.

    Args:
        css_dir: Root directory containing the modular stylesheets.
        output_dir: Directory the sheets are written into.

    Raises:
        AssertionError: On cross-split selector overlap.
    """
    seen: dict[str, str] = {}
    for split in SCREEN_OWNED_SPLITS:
        moved_selectors = _build_one_split(css_dir, output_dir, split)
        if moved_selectors is None:
            continue
        for filename, selectors in moved_selectors.items():
            for selector in selectors:
                previous = seen.get(selector)
                if previous is not None and previous != filename:
                    raise AssertionError(
                        f"cross-split selector overlap: {selector!r} appears "
                        f"in both {previous} and {filename}; their cascade "
                        "order depends on screen visit order. Demote the "
                        "block in one split (pin a token) before building."
                    )
                seen[selector] = filename


_without_source_comments = widget_css.without_source_comments


def module_text_as_built(css_dir: Path, module: str) -> str:
    """Return a module's source with its build-time inserts applied.

    ``features/_console_approvals.tcss`` fills the ``/* @console-approvals */``
    slot in the agentic terminal module, so its rules keep their cascade slot.

    Args:
        css_dir: Root directory containing the modular stylesheets.
        module: Manifest path of the module, relative to ``css_dir``.

    Returns:
        The text the bundle builds from, before any screen-owned split.
    """
    content = (css_dir / module).read_text(encoding="utf-8")
    if module == "components/_agentic_terminal.tcss":
        content = content.replace(
            "/* @console-approvals */",
            (css_dir / "features/_console_approvals.tcss").read_text(encoding="utf-8"),
        )
    return content


def build_css(css_dir: Path, output_file: Path) -> None:
    """Concatenate declared CSS modules, retaining prose in source files only.

    Args:
        css_dir: Root directory containing the modular stylesheets.
        output_file: Generated bundle path.

    Raises:
        FileNotFoundError: If any declared module is missing. The existing
            output is left unchanged.
    """
    missing_modules = [
        module for module in CSS_MODULES if not (css_dir / module).is_file()
    ]
    if missing_modules:
        missing = ", ".join(missing_modules)
        raise FileNotFoundError(f"Missing declared CSS module(s): {missing}")

    # Header for the generated file
    header = """/* ========================================
 * GENERATED FILE - DO NOT EDIT DIRECTLY
 * ======================================== 
 * Generated: deterministic
 * 
 * This file is automatically generated by build_css.py
 * Edit the individual module files in core/, layout/, 
 * components/, features/, and utilities/ directories
 * ======================================== */

"""

    # Collect all CSS content
    combined_css = [header]

    # ADR-161 task 10: multi-module splits must classify their modules as
    # ONE ordered stream (see split_owned_modules), so every split's
    # remainders are precomputed here and the loop below consumes them.
    split_remainders: dict[str, str] = {}
    seen_split_ids: set[int] = set()
    for module in CSS_MODULES:
        split = _SPLITS_BY_MODULE.get(module)
        if split is None or id(split) in seen_split_ids:
            continue
        seen_split_ids.add(id(split))
        texts = [module_text_as_built(css_dir, m) for m in split.modules]
        later = _later_module_selectors(css_dir, split.modules[-1])
        remainders, _ = split_owned_modules(texts, split, later)
        for m, r in zip(split.modules, remainders):
            split_remainders[m] = r

    for index, module in enumerate(CSS_MODULES, start=1):
        print(f"Processing CSS module {index} of {len(CSS_MODULES)}")
        if module == "features/_console_approvals.tcss":
            # Extracted rules retain their original intra-component cascade slot.
            continue
        content = module_text_as_built(css_dir, module)
        if module in split_remainders:
            # TASK-25812/TASK-24459: only the multi-screen remainder rides
            # the boot bundle; the single-owner rules ship as the per-screen
            # sheets `build_screen_owned_sheets` writes, parsed on first
            # visit to the owning screen instead of before first paint.
            content = split_remainders[module]

        # Add module separator
        combined_css.append(f"\n/* ===== MODULE: {module} ===== */\n")
        combined_css.append(_without_source_comments(content))

        # Ensure there's a newline at the end
        if not content.endswith("\n"):
            combined_css.append("\n")

    # Write the combined CSS
    _atomic_write_text(output_file, "".join(combined_css))

    print("CSS build complete")
    print(f"Total size: {len(''.join(combined_css)):,} characters")


def design_token_preamble(css_dir: Path) -> str:
    """Read central token declarations for isolated widget-default builds.

    Args:
        css_dir: Root directory containing ``core/_variables.tcss``.

    Returns:
        Declarations in source order, ready for per-block variable isolation.
    """
    source = (css_dir / "core/_variables.tcss").read_text(encoding="utf-8")
    return "\n".join(_VARIABLE_DEF_RE.findall(source)) + "\n"


def build_widget_defaults(css_dir: Path, self_file: Path, scoped_file: Path) -> None:
    """Write the two consolidated widget-defaults stylesheets.

    Every class-level ``BUNDLED_CSS`` block in the package is lifted here so the
    app registers **two** widget-defaults stylesheet sources instead of one per
    widget class (TASK-15450).

    Args:
        css_dir: Root directory containing the modular stylesheets.
        self_file: Output path for the self-selector stream.
        scoped_file: Output path for the scope-prefixed stream.

    Raises:
        ValueError: If a ``BUNDLED_CSS`` declaration cannot be lifted.
    """
    blocks = widget_css.iter_blocks(css_dir.parent, widget_css.WIDGET_ATTR)
    # TASK-32816: Textual variables are per stylesheet source. Resolve the
    # central design tokens using the existing per-block isolation pass;
    # theme references remain dynamic and local fallbacks cannot leak. No
    # token preamble or additional stylesheet source is emitted at runtime.
    tokens = widget_css.resolve_variable_definitions(design_token_preamble(css_dir))
    own, scoped = widget_css.render_stylesheets(
        blocks,
        "Widget DEFAULT_CSS (widget-defaults tier), lifted from Python sources",
        variables=tokens,
        # TASK-15998: scope EVERY selector of a comma list, exactly as the
        # screen sheets below already do. Textual's scoped-DEFAULT_CSS parser
        # prefixes only the LAST selector of a comma list, so `A, .b {…}`
        # leaves `A` matching app-wide; while each class registered its own
        # source that leak went live only at the class's first mount, but
        # consolidation made these sheets live from boot. At the time of this
        # change the quirk was leaking 56 selectors across 6 classes (24 at
        # the TASK-15450 review -- the set had already grown silently). The
        # de-quirk was proven cascade-neutral before shipping, not assumed:
        # a computed-style diff between the quirked and de-quirked builds over
        # a 22-stop destination tour -- 9,449 node-states, including forced
        # :hover/:focus/:disabled sweeps and the Library notes/media/compact,
        # note-editor/sync/select/sort and nav-clip-ghost states that mount
        # the leaked selectors' targets -- found ZERO differences, and every
        # leaked selector's anchor id/class composes only inside its declaring
        # widget's subtree, so the added scope prefix cannot un-style anything.
        # The +1 specificity each rewritten selector gains is absorbed by the
        # scoped stream's tie-breaker exactly as for the screen sheets (see
        # `widget_defaults_sources`). Pinned at zero leaks by
        # Tests/UI/test_widget_css_consolidation.py::
        # test_generated_sheets_scope_every_selector.
        scope_every_selector=True,
    )
    # Filtering self versus scope-prefixed selectors can leave placeholder
    # blank lines after the final surviving rule.  Generated files must end in
    # exactly one newline so they remain compatible with `git diff --check`.
    own = own.rstrip() + "\n"
    scoped = scoped.rstrip() + "\n"
    _atomic_write_text(self_file, own)
    _atomic_write_text(scoped_file, scoped)
    print("Widget defaults build complete")
    print(
        f"Widget defaults: {len(blocks)} classes, "
        f"{len(own):,} + {len(scoped):,} characters"
    )


def widget_defaults_sources(
    css_dir: Path,
) -> list[tuple[tuple[str, str], str, int, str]]:
    """The consolidated widget-defaults sources, as ``_get_default_css`` wants them.

    Shared by the real app and by test harnesses that mount a consolidated
    widget, so both put these rules in the same cascade position. Each entry is
    ``(location, css, tie_breaker, scope)``; prepend them to the stack returned
    by ``super()._get_default_css()``.

    The self stream keeps tie-breaker 0 -- the position each class's own
    ``DEFAULT_CSS`` had. The scoped stream takes a tie-breaker below every other
    default-CSS source, because writing its scope selector out costs it one
    specificity point Textual's injected one did not, and it must therefore lose
    the ties that shift created. See ``widget_css.py``.

    Args:
        css_dir: The package's ``css`` directory.

    Returns:
        The sources, self stream first. A sheet that cannot be read is skipped
        rather than raising: an unstyled widget beats an app that will not boot.
    """
    sources: list[tuple[tuple[str, str], str, int, str]] = []
    for filename, tie_breaker in (
        (WIDGET_DEFAULTS_SELF_FILENAME, 0),
        (WIDGET_DEFAULTS_SCOPED_FILENAME, SCOPED_DEFAULTS_TIE_BREAKER),
    ):
        path = css_dir / filename
        try:
            css = path.read_text(encoding="utf-8")
        except OSError:
            continue
        sources.append(((str(path), filename), css, tie_breaker, ""))
    return sources


def screen_css_paths(css_dir: Path) -> tuple[Path, Path]:
    """The two screen/modal stylesheets, in cascade order.

    Order is the whole point, so it lives here rather than at each call site.
    The scope-prefixed sheet goes first (it must *lose* the specificity ties
    that writing its scope selector out created) and the self sheet last (where
    Textual appended a screen's class-level ``CSS`` on first open). The app
    slots the bundle between them; a test harness that has no bundle just uses
    the pair.

    Args:
        css_dir: The package's ``css`` directory.

    Returns:
        ``(scoped_first, self_last)``.
    """
    return (
        css_dir / SCREEN_CSS_SCOPED_FILENAME,
        css_dir / SCREEN_CSS_SELF_FILENAME,
    )


def build_screen_css(css_dir: Path, self_file: Path, scoped_file: Path) -> None:
    """Write the two consolidated screen/modal stylesheets.

    Every class-level ``BUNDLED_SCREEN_CSS`` block in the package is lifted here
    so a modal's first open no longer adds a stylesheet source -- which forced a
    full cold ``Stylesheet.reparse()`` and an app-wide restyle (TASK-15450).

    Unlike the widget defaults, these keep Textual's *app-CSS* origin tier, so
    the app loads them as ``CSS_PATH`` entries either side of the bundle.

    Args:
        css_dir: Root directory containing the modular stylesheets.
        self_file: Output path for the self-selector stream.
        scoped_file: Output path for the scope-prefixed stream.

    Raises:
        ValueError: If a ``BUNDLED_SCREEN_CSS`` declaration cannot be lifted.
    """
    blocks = widget_css.iter_blocks(css_dir.parent, widget_css.SCREEN_ATTR)
    own, scoped = widget_css.render_stylesheets(
        blocks,
        "Screen/modal CSS (app-CSS tier), lifted from Python sources",
        # These sheets are live from boot, where a screen's `CSS` only became
        # live once that screen was first opened. Textual's last-selector-only
        # scoping would therefore leak a modal's rules app-wide from startup, so
        # every selector is scoped here rather than reproducing that quirk.
        scope_every_selector=True,
    )
    own = own.rstrip() + "\n"
    scoped = scoped.rstrip() + "\n"
    _atomic_write_text(self_file, own)
    _atomic_write_text(scoped_file, scoped)
    print("Screen CSS build complete")
    print(
        f"Screen CSS: {len(blocks)} classes, {len(own):,} + {len(scoped):,} characters"
    )


def _remove_stale_split_sheets(css_dir: Path, stage: Path) -> None:
    """Delete generated split sheets whose source module left this build.

    Qodo #2409 finding 3: a split legitimately skips when its SOURCE module
    is absent (partial/scratch trees, vendored subsets) -- but a previously
    generated sheet then lingers in ``css_dir``, and the app's route map
    would happily load rules whose module is no longer a build input.
    Removes the stale destination for exactly that case; a sheet whose
    module IS present but failed to stage never reaches the publish loop
    at all (the builders raise and the publish aborts first).

    Args:
        css_dir: The live generated-sheet directory.
        stage: The staging directory the just-finished build wrote into.
    """
    for split in SCREEN_OWNED_SPLITS:
        if all((css_dir / module).is_file() for module in split.modules):
            continue
        for filename in split.sheets.values():
            if not (stage / filename).is_file():
                (css_dir / filename).unlink(missing_ok=True)


def main():
    """Main entry point."""
    # Get the CSS directory (where this script is located)
    css_dir = Path(__file__).parent

    # Output file
    output_file = css_dir / "tldw_cli_modular.tcss"

    # Qodo #2281 (build atomicity): every output is generated into a staging
    # directory first and swapped into place only after ALL builders
    # succeed. A mid-run failure -- widget extraction raising, a screen
    # block that cannot be lifted -- previously left a mixed generation on
    # disk (new bundle beside old sheets drops the moved agentic rules),
    # and both production entry paths log a failed build and continue, so
    # the app would boot on it. The stage lives inside css_dir so each
    # os.replace stays a same-filesystem atomic rename.
    #
    # Within the swap the order still encodes the loss-direction: split
    # sheets land before the bundle, so a crash mid-swap duplicates moved
    # rules in the old fat bundle rather than dropping them from the new
    # remainder bundle.
    import shutil

    stage = css_dir / ".css-build-stage"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir()
    try:
        build_screen_owned_sheets(css_dir, stage)
        build_css(css_dir, stage / output_file.name)
        build_widget_defaults(
            css_dir,
            stage / WIDGET_DEFAULTS_SELF_FILENAME,
            stage / WIDGET_DEFAULTS_SCOPED_FILENAME,
        )
        build_screen_css(
            css_dir,
            stage / SCREEN_CSS_SELF_FILENAME,
            stage / SCREEN_CSS_SCOPED_FILENAME,
        )
        publish_order = [
            # Split sheets land before the bundle (see the loss-direction
            # note above): a crash mid-swap duplicates moved rules in the
            # old fat bundle rather than dropping them from the new one.
            *(
                filename
                for split in SCREEN_OWNED_SPLITS
                for filename in split.sheets.values()
            ),
            output_file.name,
            WIDGET_DEFAULTS_SELF_FILENAME,
            WIDGET_DEFAULTS_SCOPED_FILENAME,
            SCREEN_CSS_SELF_FILENAME,
            SCREEN_CSS_SCOPED_FILENAME,
        ]
        for name in publish_order:
            staged = stage / name
            if staged.is_file():
                os.replace(staged, css_dir / name)
        _remove_stale_split_sheets(css_dir, stage)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    # Qodo finding on PR #1831 (build race): the sheets above were built
    # from one read of the sources and write_build_manifest re-reads them;
    # an edit between those reads would record NEW content in the manifest
    # while the sheets carry the OLD content -- and every later boot would
    # accept the stale sheets as current. Write the manifest, then re-hash
    # every input and refuse to keep it if any changed while the build ran:
    # the manifest then never describes content absent from the sheets.
    # (Deleting the just-written manifest on refusal keeps the NEXT boot on
    # the safe legacy mtime rule instead of a stale blessing.)
    write_build_manifest(css_dir)
    if _manifest_inputs_changed_since(css_dir):
        manifest_path = css_dir / BUILD_MANIFEST_FILENAME
        try:
            manifest_path.unlink()
        except OSError:
            pass
        raise RuntimeError(
            "CSS inputs changed while building (build raced an edit); "
            "the manifest was not published. Re-run build_css."
        )

    print(
        "\nCommit the regenerated sheets with your source change, then run "
        "./scripts/preflight.sh (see css/CSS-MODULAR.md)."
    )


if __name__ == "__main__":
    main()
