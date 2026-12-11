"""Pure contracts of the Roleplay frame state module (frame slice B1: the header).

No Textual app is mounted here (spec 5.7.1, "pure unit"): every rule of the
one-row header -- the unsaved predicate, the item fit, the degrade order, the
escaping of untrusted text -- is a plain function of plain values.
"""

from __future__ import annotations

import ast
import functools
import itertools
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.cells import cell_len

import tldw_chatbook.app  # noqa: F401  -- collection-time import (lessons-testing-evidence: Tests/UI RecoveryRequired at setup)
from Tests.UI.python_style_inventory import inventory_styles
from tldw_chatbook.UI.Navigation.character_conversation_navigation import (
    RoleplayDraftSnapshot,
)
from tldw_chatbook.UI.Persona_Modules import roleplay_frame_state as fs
from tldw_chatbook.Widgets.glyph_fallback import set_ascii_glyph_mode

MODULE = Path(fs.__file__)
ROOT = Path(__file__).resolve().parents[2]
MODES = ("characters", "personas", "dictionaries", "lore")

#: Every production module B1 changes. The repo-wide Python-style ratchet is
#: red on dev for other modules, so a failure-set diff could not see a NEW
#: offender here; this pin can (ADR-161's hard floor; B0's convention).
B1_PRODUCTION_MODULES = (
    "tldw_chatbook/UI/Persona_Modules/roleplay_frame_state.py",
    "tldw_chatbook/UI/Persona_Modules/roleplay_list_window_state.py",
    "tldw_chatbook/Widgets/Persona_Widgets/roleplay_item_list.py",
    "tldw_chatbook/UI/Persona_Modules/personas_preview_controller.py",
    "tldw_chatbook/UI/Persona_Modules/roleplay_draft_guard.py",
    "tldw_chatbook/UI/Screens/personas_screen.py",
    "tldw_chatbook/UI/Workbench/workbench_widgets.py",
)


@pytest.fixture
def ascii_mode():
    """Run one test with ASCII mode on and ALWAYS restore the off default."""
    set_ascii_glyph_mode(True)
    try:
        yield
    finally:
        set_ascii_glyph_mode(False)


def _snapshot(**overrides) -> RoleplayDraftSnapshot:
    values = {
        "form_dirty": False,
        "character_visual_dirty": False,
        "persona_visual_dirty": False,
        "attachments_dirty": False,
        "inflight_save_domains": (),
    }
    values.update(overrides)
    return RoleplayDraftSnapshot(**values)


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"form_dirty": True},
        {"character_visual_dirty": True},
        {"persona_visual_dirty": True},
        {"attachments_dirty": True},
        {"inflight_save_domains": ("character form",)},
        {"inflight_save_domains": ("Persona form",)},
    ],
    ids=lambda o: ",".join(o) or "clean",
)
def test_unsaved_predicate_is_the_aggregate_including_inflight_saves(overrides):
    """R24: one predicate, the aggregate snapshot; an in-flight save counts."""
    snapshot = _snapshot(**overrides)
    assert fs.roleplay_has_unsaved_work(snapshot) is (not snapshot.is_clean)
    assert fs.roleplay_has_unsaved_work(snapshot) is bool(overrides)


@pytest.mark.parametrize(
    "module_path", [MODULE, MODULE.with_name("roleplay_list_window_state.py")]
)
def test_the_module_imports_no_textual(module_path):
    """Pure (spec 5.11): no ``textual`` import anywhere in the module."""
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    imported = {
        node.module.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    } | {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "textual" not in imported


def test_kind_names_every_mode_and_the_new_item_while_creating():
    assert [fs.header_kind(mode) for mode in MODES] == [
        "Characters",
        "Personas",
        "Dictionaries",
        "Lore",
    ]
    creating = fs.RoleplayHeaderInputs(mode="personas", edit_mode="create")
    assert fs.header_item(creating) == "New persona"
    assert (
        fs.header_item(fs.RoleplayHeaderInputs(mode="characters", edit_mode="create"))
        == "New character"
    )
    viewing = fs.RoleplayHeaderInputs(mode="lore", item_name="Blackreach")
    assert fs.header_item(viewing) == "Blackreach"


def test_item_fit_keeps_the_whole_line_when_it_fits():
    assert fs.fit_header_item(("Detective Sam", False), 40) == "› Detective Sam"
    assert (
        fs.fit_header_item(("Detective Sam", True), 40) == "› Detective Sam · editing"
    )
    assert fs.fit_header_item(("", False), 40) == ""
    # ``FittedText``'s own default value, before the first paint pushes one.
    assert fs.fit_header_item("", 10) == ""


def test_item_fit_cuts_the_name_first_and_keeps_the_state_word():
    assert fs.fit_header_item(("Detective Sam", True), 20) == "› Detecti… · editing"
    # No room for even one character of the name: the state word survives,
    # so the header still reads "Characters · editing".
    assert fs.fit_header_item(("Detective Sam", True), 12) == "· editing"
    assert fs.fit_header_item(("Detective Sam", True), 5) == ""
    assert fs.fit_header_item(("Detective Sam", False), 8) == "› Detec…"
    assert fs.fit_header_item(("Detective Sam", False), 3) == ""


@pytest.mark.parametrize(
    "name",
    [
        "探偵サム・スペード",
        "Sam 🕵️ Spade",
        "Zero\u200bwidth\u200bname",
        "[/]",
        "x" * 300,
    ],
)
def test_item_fit_never_paints_past_its_width(name):
    for width, editing in itertools.product(range(0, 60), (False, True)):
        fitted = fs.fit_header_item((name, editing), width)
        assert cell_len(fitted) <= width, (name, width, fitted)


def test_item_fit_uses_ascii_markers_in_ascii_mode(ascii_mode):
    assert (
        fs.fit_header_item(("Detective Sam", True), 40) == "> Detective Sam - editing"
    )
    assert fs.fit_header_item(("Detective Sam", False), 10) == "> Detec..."


def test_ellipsize_measures_cells_and_resolves_the_glyph():
    assert fs.ellipsize_cells("abcdef", 6) == "abcdef"
    assert fs.ellipsize_cells("abcdef", 4) == "abc…"
    assert fs.ellipsize_cells("abcdef", 1) == ""
    assert fs.ellipsize_cells("探偵サム", 5) == "探偵…"


def _all_inputs():
    for mode, edit_mode, unsaved, blocked, source in itertools.product(
        MODES, ("view", "edit"), (False, True), (False, True), ("local", "server")
    ):
        yield fs.RoleplayHeaderInputs(
            mode=mode,
            edit_mode=edit_mode,
            item_name="A rather long character name for the header",
            unsaved=unsaved,
            provider_blocked=blocked,
            runtime_source=source,
            server_label="home-tldw.example.internal:8000"
            if source == "server"
            else "",
        )


def _required(view: fs.RoleplayHeaderView) -> int:
    return fs._required_cells(
        view.state.subtitle, (view.unsaved_chip, view.blocked_chip), view.status_plain
    )


def test_header_never_says_ready_and_always_names_the_kind():
    """RP-067: the false "Ready" badge is gone; the status is the data source."""
    for inputs in _all_inputs():
        for width in (40, 80, 120, 160, 220):
            view = fs.build_header_view(inputs, width)
            assert view.state.title == "Roleplay"
            assert view.state.subtitle == fs.header_kind(inputs.mode)
            assert view.status_plain != "Ready"
            assert view.state.status_label  # never empty: "Ready" never paints
            assert view.status_plain.startswith(
                "Local" if inputs.runtime_source == "local" else "Server"
            )
    # The composed state, before any input is gathered, already names both.
    for mode, source in itertools.product(MODES, ("local", "server")):
        state = fs.initial_header_state(mode, source)
        assert (state.title, state.subtitle) == ("Roleplay", fs.header_kind(mode))
        assert state.status_label == ("Local" if source == "local" else "Server")


def test_header_fits_from_65_columns_degrading_in_order():
    """Everything fits from 65 columns (the worst case's floor), and the
    degrade steps only ever shorten: status label, Settings, then "Server"."""
    for inputs in _all_inputs():
        previous = None
        for width in range(65, 261):
            view = fs.build_header_view(inputs, width)
            assert _required(view) <= width, (inputs, width, view)
            if previous is not None:
                # Wider never paints less.
                assert cell_len(view.status_plain) >= cell_len(previous.status_plain)
                assert cell_len(view.blocked_chip) >= cell_len(previous.blocked_chip)
            previous = view


def test_unsaved_chip_is_short_below_100_columns_and_absent_when_clean():
    dirty = fs.RoleplayHeaderInputs(mode="characters", unsaved=True)
    assert fs.build_header_view(dirty, 99).unsaved_chip == "Unsaved"
    assert fs.build_header_view(dirty, 100).unsaved_chip == "Unsaved changes"
    clean = fs.RoleplayHeaderInputs(mode="characters")
    assert fs.build_header_view(clean, 160).unsaved_chip == ""
    # Frame slice B3: where the long unsaved chip leaves no room, it yields
    # before the server label and the blocked chip do (R11's longer chip).
    tight = fs.RoleplayHeaderInputs(
        mode="dictionaries",
        unsaved=True,
        provider_blocked=True,
        runtime_source="server",
        server_label="home",
    )
    view = fs.build_header_view(tight, 100)
    assert (view.unsaved_chip, view.blocked_chip, view.status_plain) == (
        "Unsaved",
        "Chat provider not ready · Settings ›",
        "Server · read-only",
    )


def test_blocked_chip_shows_only_for_a_blocked_destination():
    """R11 (frame slice B3): one copy for every not-ready reason (a missing
    key, invalid settings, an unknown provider), never only "no provider";
    B1's "No chat provider" said that for each of them."""
    blocked = fs.RoleplayHeaderInputs(mode="characters", provider_blocked=True)
    assert fs.build_header_view(blocked, 160).blocked_chip == (
        "Chat provider not ready · Settings ›"
    )
    assert fs.build_header_view(blocked, 66).blocked_chip in {
        "Chat provider not ready · Settings ›",
        "Chat not ready ›",
    }
    ready = fs.RoleplayHeaderInputs(mode="characters")
    assert fs.build_header_view(ready, 160).blocked_chip == ""


def test_the_blocked_chip_reads_in_ascii_mode(ascii_mode):
    """The blocked chip: the separator and the "go there" mark follow the ASCII
    glyph mode, and the chip is measured in the cells it paints."""
    blocked = fs.RoleplayHeaderInputs(mode="characters", provider_blocked=True)
    assert fs.build_header_view(blocked, 160).blocked_chip == (
        "Chat provider not ready - Settings >"
    )
    assert fs._blocked_text(2) == "Chat not ready >"


def test_server_status_is_escaped_for_the_markup_header_but_measured_plain():
    """R33: the label is cut as plain text, then escaped for the markup-on chip."""
    inputs = fs.RoleplayHeaderInputs(
        mode="characters", runtime_source="server", server_label="[/]home"
    )
    view = fs.build_header_view(inputs, 160)
    assert view.status_plain == "Server: [/]home · read-only"
    assert view.state.status_label == "Server: \\[/]home · read-only"
    long_label = fs.RoleplayHeaderInputs(
        mode="characters", runtime_source="server", server_label="h" * 60
    )
    status = fs.build_header_view(long_label, 220).status_plain
    assert (
        cell_len(status) == cell_len("Server:  · read-only") + fs.SERVER_LABEL_MAX_CELLS
    )


def test_runtime_server_label_reads_the_label_then_the_id():
    def app(**state):
        return SimpleNamespace(
            runtime_policy=SimpleNamespace(state=SimpleNamespace(**state))
        )

    assert (
        fs.runtime_server_label(
            app(last_known_server_label=" home ", active_server_id="t-7")
        )
        == "home"
    )
    assert (
        fs.runtime_server_label(
            app(last_known_server_label=None, active_server_id="t-7")
        )
        == "t-7"
    )
    assert fs.runtime_server_label(app(last_known_server_label=object())) == ""
    assert fs.runtime_server_label(object()) == ""


def test_a_server_label_with_a_line_break_keeps_read_only_on_the_one_row():
    """The label can come from the server. On the one-row header a Static
    paints only its first line, so ``"home\\nevil"`` would paint
    ``Server: home`` and lose the ``· read-only`` authority word
    (DESIGN.md:115): every whitespace run reads as one space."""

    def app(**state):
        return SimpleNamespace(
            runtime_policy=SimpleNamespace(state=SimpleNamespace(**state))
        )

    label = fs.runtime_server_label(
        app(last_known_server_label=" home\nevil\t\r\nbox ")
    )
    inputs = fs.RoleplayHeaderInputs(
        mode="characters", runtime_source="server", server_label=label
    )
    view = fs.build_header_view(inputs, 160)
    assert view.status_plain.splitlines() == ["Server: home evil box · read-only"]
    assert label == "home evil box"
    assert fs.runtime_server_label(app(active_server_id="t\n7")) == "t 7"


@pytest.mark.parametrize(
    "name",
    ["Line one\nLine two", "Line one\tLine two", " Line one\r\n\t Line two "],
    ids=["newline", "tab", "mixed"],
)
def test_a_name_with_a_line_break_or_tab_paints_on_one_row(name):
    """A Static paints only a name's first line, and ``cell_len`` measures a
    newline as 0 cells: the header item reads every whitespace run as one
    space, so the whole name paints on the one row and fits by its cells."""
    inputs = fs.RoleplayHeaderInputs(mode="characters", item_name=name)
    assert fs.header_item(inputs) == "Line one Line two"
    item = fs.build_header_view(inputs, 160).item
    assert fs.fit_header_item(item, 40) == "› Line one Line two"
    assert fs.fit_header_item(item, 12) == "› Line one…"


def test_purpose_line_keeps_the_pre_move_copy():
    """Moved verbatim from the screen in B1 (F-033); B6 retires it."""
    assert fs.purpose_line("characters", 2) == "Characters — who the AI plays · 2"
    assert fs.purpose_line("personas", None) == "Personas — who you play in the chat."
    assert fs.mode_descriptor("unknown") == "unknown"


def test_the_pane_class_names_are_the_shell_parts_in_field_order():
    """(shell, nav, items, work, grip): B7 builds ``AdaptivePaneClasses`` from them."""
    assert fs.ROLEPLAY_PANE_CLASS_NAMES == (
        "roleplay-shell",
        "roleplay-nav",
        "roleplay-items",
        "roleplay-shell-work",
        "roleplay-shell-grip",
    )


async def test_the_leave_and_quit_guard_decides_on_the_same_predicate(monkeypatch):
    """R24/G4: TASK-33622.14's guard (leaving Roleplay, Ctrl+Q) asks the one
    predicate, never ``is_clean`` itself: with the predicate answering
    "nothing unsaved", a dirty aggregate passes without a prompt. Positive
    control: unpatched, the same aggregate asks, and Stay keeps the screen."""
    from tldw_chatbook.UI.Persona_Modules import roleplay_draft_guard as guard

    dirty = _snapshot(form_dirty=True)
    screen = SimpleNamespace(
        _aggregate_roleplay_draft_snapshot=lambda: dirty,
        state=SimpleNamespace(active_mode="characters"),
    )
    asked = []

    async def ask(prompt):
        asked.append(type(prompt).__name__)
        return None  # Stay

    assert await guard.confirm_roleplay_drafts(screen, ask) is False
    assert asked == ["RoleplayDraftNavigationDialog"]
    asked.clear()
    monkeypatch.setattr(guard, "roleplay_has_unsaved_work", lambda snapshot: False)
    assert await guard.confirm_roleplay_drafts(screen, ask) is True
    assert asked == []


def test_b1_production_modules_carry_no_python_style_violation():
    violations = {
        module: [
            (write.line, write.property, write.form)
            for write in inventory_styles((ROOT / module).read_text(encoding="utf-8"))
            if write.violation
        ]
        for module in B1_PRODUCTION_MODULES
    }
    assert {module: found for module, found in violations.items() if found} == {}


def test_degrade_order_is_pinned_at_each_step_boundary():
    """Worst case (long server label, blocked, longest kind): each degrade
    step is asserted at the widest width where it applies, and the previous
    step one cell wider. Order: drop the server label, drop "Settings", then
    show the bare "Server" (spec 1.3)."""
    inputs = fs.RoleplayHeaderInputs(
        mode="dictionaries",
        provider_blocked=True,
        runtime_source="server",
        server_label="home-tldw.example.internal:8000",
    )
    kind = fs.header_kind(inputs.mode)
    full = ("Server: home-tldw.example.internal:8000 · read-only", fs._blocked_text(0))
    forms = [
        full,
        ("Server · read-only", "Chat provider not ready · Settings ›"),
        ("Server · read-only", "Chat not ready ›"),
        ("Server", "Chat not ready ›"),
    ]
    needed = [
        fs._required_cells(kind, ("", blocked), status) for status, blocked in forms
    ]
    assert needed == sorted(needed, reverse=True)
    assert len(set(needed)) == len(needed)

    def painted(width):
        view = fs.build_header_view(inputs, width)
        return (view.status_plain, view.blocked_chip)

    for step, (form, need) in enumerate(zip(forms, needed, strict=True)):
        assert painted(need) == form, (step, need)
        if step:
            # One cell narrower than the previous step's need: this step.
            assert painted(needed[step - 1] - 1) == form, step
    # Below the last step's need nothing shortens further.
    assert painted(needed[-1] - 10) == forms[-1]
    assert fs.LAST_DEGRADE_STEP == len(forms) - 1


# ---- Frame slice B3: arrival and the controls that leave (spec 4.3, I2) ----

#: Every control on today's layout whose Enter leaves Roleplay (spec I2,
#: ruling R13), with the module that builds it: a rename there turns this red.
LEAVING_IDS = {
    "personas-start-chat": "Widgets/Persona_Widgets/personas_inspector_pane.py",
    "personas-attach-to-console": "Widgets/Persona_Widgets/personas_inspector_pane.py",
    "personas-conversation-resume": "UI/Screens/personas_screen.py",
    "personas-conversation-continue-console": "UI/Screens/personas_screen.py",
    "personas-conversation-back-source": "UI/Screens/personas_screen.py",
    "personas-conversation-open-library": "UI/Screens/personas_screen.py",
    "personas-header-blocked": "UI/Screens/personas_screen.py",
    "personas-preview-configure": "Widgets/Persona_Widgets/personas_preview_pane.py",
    "personas-preview-open-console": "Widgets/Persona_Widgets/personas_preview_pane.py",
}
#: The character Voice & Speech actions that leave carry a class and no id.
LEAVING_CLASSES = {
    "personas-character-tts-create",
    "personas-character-tts-preview",
    "personas-character-tts-dependency-primary",
    "personas-character-tts-dependency-advisory",
}
TTS_WIDGET = "Widgets/Persona_Widgets/personas_character_tts_widget.py"


@functools.cache
def _widget_names(
    path: Path,
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """What a module names the widgets it builds, read from its AST: the ids
    (``id=``, ``button_id=``, ``kwargs.setdefault("id", ...)``), the literal
    heads of ids built from an f-string (``f"personas-mode-{mode}"``) and
    the ``classes=`` tokens. A has_class() check or a query selector is not
    a name the widget carries, so it never counts. Cached: the screen
    module is parsed once, not once per leaving id it builds."""
    ids: set[str] = set()
    heads: set[str] = set()
    classes: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        value = None
        if isinstance(node, ast.keyword) and node.arg in ("id", "button_id"):
            value = node.value
        elif isinstance(node, ast.keyword) and node.arg == "classes":
            if isinstance(node.value, ast.Constant) and isinstance(
                node.value.value, str
            ):
                classes.update(node.value.value.split())
        elif (  # ``kwargs.setdefault("id", ...)`` in a widget's __init__
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "setdefault"
            and [type(arg) for arg in node.args] == [ast.Constant, ast.Constant]
            and node.args[0].value == "id"
        ):
            value = node.args[1]
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            ids.add(value.value)
        elif isinstance(value, ast.JoinedStr) and value.values:
            head = value.values[0]
            if isinstance(head, ast.Constant) and head.value:
                heads.add(head.value)
    return frozenset(ids), frozenset(heads), frozenset(classes)


def test_leaves_screen_ids_names_every_control_that_leaves():
    """Each leaving id is the ``id=`` its module gives the control, and each
    leaving class a ``classes=`` token on the TTS widget's buttons: a rename
    there turns this red, even where a has_class() check still names the
    old class (the text of the module is not the widget)."""
    assert fs.LEAVES_SCREEN_IDS == frozenset(LEAVING_IDS)
    assert fs.LEAVES_SCREEN_CLASSES == frozenset(LEAVING_CLASSES)
    package = ROOT / "tldw_chatbook"
    for widget_id, module in LEAVING_IDS.items():
        assert widget_id in _widget_names(package / module)[0], (widget_id, module)
    tts_classes = _widget_names(package / TTS_WIDGET)[2]
    assert LEAVING_CLASSES <= tts_classes, sorted(LEAVING_CLASSES - tts_classes)
    for widget_id in LEAVING_IDS:
        assert fs.leaves_screen(widget_id)
    for name in LEAVING_CLASSES:
        assert fs.leaves_screen(None, {"console-action-subdued", name})
    assert not fs.leaves_screen(fs.ARRIVAL_FOCUS_ID, {"personas-mode-chip"})
    assert not fs.leaves_screen(None)


def test_no_f6_stop_leaves_and_the_items_pane_starts_at_the_list():
    """R12, spec I2 and 4.4: F6's static targets name no id in
    LEAVES_SCREEN_IDS (a clean literal; dev's had Resume chat and Send to
    Console draft), and F6 into the items pane lands on the list, not the
    search box."""
    from tldw_chatbook.UI.Screens.personas_screen import PersonasScreen

    targets = PersonasScreen._WORKBENCH_FOCUS_TARGETS
    ids = [widget_id for target in targets for widget_id in target.preferred_focus_ids]
    assert ids and not [widget_id for widget_id in ids if fs.leaves_screen(widget_id)]
    items = next(t for t in targets if t.pane_id == fs.ITEMS_PANE_ID)
    assert items.preferred_focus_ids[0] == fs.ARRIVAL_FOCUS_ID


def test_arrival_target_and_auto_focus_name_the_same_widget():
    """R2 probe P-A: first paint (``AUTO_FOCUS``) and the Tab-from-nothing
    hook land on the same widget, the items list (spec 4.3)."""
    from tldw_chatbook.UI.Screens.personas_screen import PersonasScreen

    assert PersonasScreen.AUTO_FOCUS == f"#{fs.ARRIVAL_FOCUS_ID}"
    assert fs.ARRIVAL_FOCUS_ID == "personas-library-rows"
    # The hook itself, on a stand-in screen (no Textual app runs) where every
    # F6 stop and the kind chip are mounted and in the focus chain: of all
    # of them it lands on the list.
    targets = PersonasScreen._WORKBENCH_FOCUS_TARGETS
    stops = [w for target in targets for w in target.preferred_focus_ids]
    mounted = {f"#{w}": object() for w in [*stops, "personas-mode-characters"]}
    screen = SimpleNamespace(
        focus_chain=list(mounted.values()),
        query=lambda selector: [mounted[selector]] if selector in mounted else [],
        query_one_optional=lambda selector, *_: mounted.get(selector),
        state=SimpleNamespace(active_mode="characters"),
        _WORKBENCH_FOCUS_TARGETS=targets,
    )
    selector_of = {widget: selector for selector, widget in mounted.items()}
    landing = PersonasScreen.arrival_focus_target(screen)
    assert selector_of.get(landing) == f"#{fs.ARRIVAL_FOCUS_ID}"


# ---- Frame slice B3: the key projection's contexts and armed keys (spec 4.2, 4.6) ----

#: Where each control on today's layout sits: its ancestors' ids, nearest
#: first, up to the screen (what ``PersonasScreen._focus_facts`` reports).
_CONTENT = ("personas-workbench", "personas-shell", "screen-content")
_WORK = ("personas-detail-stack", "personas-work-area", *_CONTENT)
_LORE = ("personas-lore-tabs", "personas-lore-detail", *_WORK)
_PREVIEW = ("personas-preview-body", "personas-preview-pane", "personas-work-area")
WHERE = {
    "strip": ("personas-mode-strip", "personas-shell", "screen-content"),
    "items grip": ("personas-library-rail-handle", *_CONTENT),
    "inspector grip": ("personas-inspector-rail-handle", *_CONTENT),
    "items": ("personas-library-pane", *_CONTENT),
    "toolbar": ("personas-library-toolbar", "personas-library-pane", *_CONTENT),
    "marks": ("personas-library-marks", "personas-library-pane", *_CONTENT),
    "nomatch": ("personas-library-nomatch", "personas-library-pane", *_CONTENT),
    "inspector": ("personas-inspector-pane", *_CONTENT),
    "card": ("ccp-character-card-view", *_WORK),
    "char editor": ("ccp-character-editor-view", *_WORK),
    "persona editor": ("ccp-persona-editor-view", *_WORK),
    "lore entries": ("personas-lore-tab-entries", *_LORE),
    "lore tabs": _LORE,
    "dict entries": ("personas-dict-tab-entries", "personas-dictionary-detail", *_WORK),
    "preview": (*_PREVIEW, *_CONTENT),
    "transcript": ("personas-conversation-transcript-view", *_WORK),
    "persona select": ("personas-editor-mode", "ccp-persona-editor-view", *_WORK),
    "entry select": (
        "personas-lore-entry-position",
        "personas-lore-tab-entries",
        *_LORE,
    ),
    "header": (
        "personas-header-tail",
        "personas-header",
        "personas-shell",
        "screen-content",
    ),
    # The app's nav bar (MainNavigationBar has no id): outside the content.
    "nav bar": ("nav-destination-strip",),
    "nowhere": (),
}
#: (the context, widget id, where, role) on the three-pane layout.
CLASSIFIED = {
    "chip": ("NAV", "personas-mode-lore", "strip", "button"),
    "items grip": ("NAV", "personas-library-rail-open", "items grip", "button"),
    "inspector grip": (
        "NAV",
        "personas-inspector-rail-open",
        "inspector grip",
        "button",
    ),
    "search box": ("LIST_TEXT", "personas-library-search", "toolbar", "text"),
    "items list": ("LIST", "personas-library-rows", "items", "list"),
    "toolbar sort": ("LIST_BTN", "personas-library-sort", "toolbar", "button"),
    "toolbar new": ("LIST_BTN", "personas-library-new", "toolbar", "button"),
    "title import": ("LIST_BTN", "personas-library-import", "items", "button"),
    "items collapse": ("LIST_BTN", "personas-library-rail-collapse", "items", "button"),
    "marks clear": ("LIST_BTN", "personas-library-marks-clear", "marks", "button"),
    "also in": ("LIST_BTN", "personas-library-also-in-lore", "nomatch", "button"),
    "retry": ("LIST_BTN", "personas-library-retry", "items", "button"),
    "lore entries": ("ENTRIES", "personas-lore-entries-table", "lore entries", "list"),
    "dict entries": ("ENTRIES", "personas-dict-entries-table", "dict entries", "list"),
    "conversations": ("WLIST", "personas-conversations-list", "inspector", "list"),
    "chats filter": ("WORK_TEXT", "personas-conversations-search", "inspector", "text"),
    "inspector delete": ("WORK_BTN", "personas-delete", "inspector", "button"),
    "card edit": ("WORK_BTN", "personas-card-edit-character", "card", "button"),
    "editor name": ("WORK_TEXT", "personas-char-editor-name", "char editor", "text"),
    "editor switch": ("WORK_FORM", "personas-editor-enabled", "persona editor", "form"),
    "entry position": (
        "WORK_FORM",
        "personas-lore-entry-position",
        "lore entries",
        "form",
    ),
    "preview input": ("WORK_TEXT", "personas-preview-input", "preview", "text"),
    "editor menu": ("WORK_FORM", None, "persona select", "menu"),
    "entries menu": ("WORK_FORM", None, "entry select", "menu"),
    "lore tab": (
        "WORK_BTN",
        "--content-tab-personas-lore-tab-entries",
        "lore tabs",
        "other",
    ),
    "transcript": ("WORK_BTN", "personas-transcript-scroll", "transcript", "other"),
    "blocked chip": ("WORK_BTN", "personas-header-blocked", "header", "other"),
    "nav bar": ("NONE", "nav-home", "nav bar", "button"),
    "nothing focused": ("NONE", None, "nowhere", "none"),
}
#: The same controls where the layout hides their pane: (the context, the
#: control's name above, the layout). At 60 columns or fewer one stage shows.
_NARROW_LIST = fs.KeyLayout(compact=True, inspector_shown=False)
_NARROW_WORK = fs.KeyLayout(compact=True, items_shown=False, inspector_shown=False)
_NARROW_INSPECTOR = fs.KeyLayout(compact=True, items_shown=False)
HIDDEN = {
    "items collapsed": ("NONE", "items list", fs.KeyLayout(items_shown=False)),
    "inspector collapsed": (
        "NONE",
        "conversations",
        fs.KeyLayout(inspector_shown=False),
    ),
    "narrow list stage": ("LIST", "items list", _NARROW_LIST),
    "narrow, list hides work": ("NONE", "card edit", _NARROW_LIST),
    "narrow, list hides inspector": ("NONE", "conversations", _NARROW_LIST),
    "narrow work stage": ("WORK_BTN", "card edit", _NARROW_WORK),
    "narrow, work hides items": ("NONE", "items list", _NARROW_WORK),
    "narrow Inspector stage": ("WLIST", "conversations", _NARROW_INSPECTOR),
    "narrow, Inspector hides work": ("NONE", "card edit", _NARROW_INSPECTOR),
    "narrow, Inspector hides items": ("NONE", "items list", _NARROW_INSPECTOR),
}


@pytest.mark.parametrize("name", [*CLASSIFIED, *HIDDEN])
def test_focus_context_classifies_every_roleplay_control(name):
    """Spec 4.2 on today's layout: the chips and the rail grips are NAV (owner
    decision O2); any other items-pane control is LIST_BTN (outline 4); a
    control in a pane the layout hides holds no context (spec I1: no key acts
    on what the user cannot see)."""
    expected, control, layout = HIDDEN.get(name, (None, name, fs.KeyLayout()))
    context, widget_id, where, role = CLASSIFIED[control]
    focus = fs.FocusFacts(widget_id, WHERE[where], role)
    assert fs.focus_context(focus, layout) == (expected or context)


@pytest.mark.parametrize(
    "control", ["chip", "items grip", "items list", "search box", "card edit"]
)
def test_a_control_outside_the_screen_content_holds_no_context(control):
    """focus_context's first guard (spec 4.2): a control is NONE unless
    ``#screen-content`` is among its ancestors, whatever its own id or the
    Roleplay panes it sits in, so a widget outside the screen's content
    (the app's chrome) never arms a key; the projection fails closed."""
    _, widget_id, where, role = CLASSIFIED[control]
    inside = fs.FocusFacts(widget_id, WHERE[where], role)
    assert fs.focus_context(inside, fs.KeyLayout()) != "NONE"
    ancestors = tuple(a for a in WHERE[where] if a != fs.SCREEN_CONTENT_ID)
    outside = fs.FocusFacts(widget_id, ancestors, role)
    assert fs.focus_context(outside, fs.KeyLayout()) == "NONE"


#: The keys bound today and the contexts that arm each (spec 4.6; R7: the
#: entries and conversations lists arm only the kind keys and ``/``).
ARMED_IN = {
    "kind": {"NAV", "LIST", "ENTRIES", "WLIST"},
    "/": {"NAV", "LIST", "ENTRIES", "WLIST"},
    "n": {"NAV", "LIST"},
    "i": {"NAV", "LIST"},
    "del": {"LIST"},
    "m": {"LIST"},
    "s": {"LIST"},
    "space": {"LIST"},
}


@pytest.mark.parametrize("ctx", fs.FOCUS_CONTEXTS)
@pytest.mark.parametrize("key", list(ARMED_IN))
def test_letters_are_armed_only_on_navigation_contexts(key, ctx):
    """I5: a letter acts only on a navigation surface; never on a button, a
    text field or a form control (AC#4). The state is one where each key has
    something to act on (a cursor row, ``s`` a sortable kind, ``space`` a book
    kind)."""
    mode = "lore" if key == "space" else "characters"
    state = fs.KeyState(mode=mode, cursor_name="Isolde")
    assert fs.key_armed(key, ctx, state) is (ctx in ARMED_IN[key])


_ISOLDE = {"cursor_name": "Isolde"}
#: (the key, a list state where it has nothing to act on, one where it has).
UNAVAILABLE = {
    "s on a kind that does not sort": (
        "s",
        {**_ISOLDE, "mode": "lore"},
        {**_ISOLDE, "mode": "characters"},
    ),
    "space on a kind that is not a book": (
        "space",
        {**_ISOLDE, "mode": "characters"},
        {**_ISOLDE, "mode": "lore"},
    ),
    "space with no row": ("space", {"mode": "lore"}, {**_ISOLDE, "mode": "lore"}),
    "m with no row": ("m", {}, _ISOLDE),
    "del with no row and no marks": ("del", {}, {"marked": 1}),
}


@pytest.mark.parametrize("name", list(UNAVAILABLE))
def test_a_list_key_with_nothing_to_act_on_is_not_armed(name):
    """key_armed's availability clause (spec 4.6): on the list, which arms
    these keys, a key whose ``KeyRow.available`` flag is False is not armed,
    so check_action refuses it (``s`` on Lore books cycles no sort); the
    same key is armed once the state gives it something to act on."""
    key, without, with_it = UNAVAILABLE[name]
    assert fs.key_armed(key, "LIST", fs.KeyState(**without)) is False
    assert fs.key_armed(key, "LIST", fs.KeyState(**with_it)) is True


def _printable(key_name: str) -> bool:
    return len(key_name) == 1 or key_name in (
        "space",
        "slash",
        "left_square_bracket",
        "right_square_bracket",
    )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("ctx", ["LIST_TEXT", "WORK_TEXT"])
def test_no_printable_key_is_armed_while_typing(ctx, mode):
    """AC#3: while a text field holds focus no printable key is armed, so the
    field gets every letter (and the footer can never advertise one)."""
    state = fs.KeyState(mode=mode)
    printable = [row for row in fs.KEY_TABLE if any(map(_printable, row.keys))]
    assert printable  # the kind keys, m, s, space
    assert [row.key for row in printable if fs.key_armed(row.key, ctx, state)] == []
    hints = {hint.key for hint in fs.armed_keys(ctx, state)}
    assert hints.isdisjoint(row.chip for row in printable)


def test_armed_keys_name_the_list_verbs_from_the_state():
    """The list's chips follow its cursor row and kind (spec 4.6): ``m mark``
    or ``m unmark``; ``s sort`` only where the kind sorts; ``space on/off``
    only for book kinds; ``m`` and ``space`` only with a cursor row."""

    def hints(mode, **state):
        state.setdefault("cursor_name", "Isolde")
        return {
            hint.key: (hint.label, hint.available)
            for hint in fs.armed_keys("LIST", fs.KeyState(mode=mode, **state))
        }

    characters = hints("characters")
    assert characters["m"] == ("mark", True)
    assert characters["s"] == ("sort", True)
    assert characters["space"] == ("on/off", False)
    assert characters["c/p/d/l [ ]"] == ("kind", True)
    assert hints("characters", cursor_marked=True)["m"] == ("unmark", True)
    lore = hints("lore")
    assert lore["s"] == ("sort", False) and lore["space"] == ("on/off", True)
    empty = hints("lore", cursor_name=None)
    assert empty["m"] == ("mark", False) and empty["space"] == ("on/off", False)
    # ctrl+s is armed everywhere (bound screen-wide, owner decision O1); where
    # it presses a Save is ``editor_save``'s, read by the footer and F1 only.
    assert {hint.key for hint in fs.armed_keys("WORK_BTN", fs.KeyState())} == {
        "ctrl+f",
        "ctrl+n",
        "ctrl+s",
        "F6",
        "tab",
    }
    # NONE arms no context key; the screen-wide rows stay armed.
    assert {hint.key for hint in fs.armed_keys("NONE", fs.KeyState())} == {
        "ctrl+f",
        "ctrl+n",
        "ctrl+s",
        "F6",
        "tab",
    }
    assert fs.key_armed("no-such-key", "LIST", fs.KeyState()) is False


def test_n_and_ctrl_n_stay_armed_but_unadvertised_where_new_is_off():
    """ADR-299 task-1340 ("bound with guidance"): in server Characters
    ``+ New`` is off, so ``n`` stays armed in its contexts (a press says
    why) while the footer, F1 and the search box's ``after esc:`` chip name
    neither it nor Ctrl+N. ``i import`` stays (Import is offered in every
    kind), and books read ``n new book`` (spec 4.8 L5)."""
    off = fs.KeyState(**_CURSOR, create_allowed=False)
    items = _footer_focus("items list")
    assert fs.key_armed("n", "LIST", off) and fs.key_armed("n", "NAV", off)
    assert fs.key_armed("ctrl+n", "LIST", off)
    assert fs.footer_context("LIST", items, off).render() == (
        "enter open | / search | i import | c/p/d/l [ ] kind | m mark | s sort"
        " | F6 next pane"
    )
    keys = {key for key, _ in _help_rows(fs.help_state("LIST", items, off))}
    assert {"i", "/"} <= keys and keys.isdisjoint({"n", "ctrl+n"}), keys
    search = _footer_focus("search box")
    typing = fs.footer_context("LIST_TEXT", search, off).render()
    assert "after esc: c/p/d/l i |" in typing, typing
    lore = fs.KeyState(**_CURSOR, mode="lore")
    books = fs.footer_context("LIST", items, lore).render()
    assert "| n new book | i import |" in books, books


def test_del_leads_the_marks_line_and_is_f1_only_on_the_plain_list():
    """Owner decision O4, spec 4.8 L0/L4 and 4.9: ``del`` deletes the marks,
    else the cursor row. With rows marked the footer names its target right
    after the count (``del delete 2 marked``, exception 1); on the plain list
    the footer leaves it out (L0 teaches ``/ n i``, the kind keys, ``m s``)
    and F1's Now lists it once. In server Characters (read-only) it stays
    armed and nothing names it; with no row it is not armed."""
    items = _footer_focus("items list")
    plain = fs.KeyState(**_CURSOR)
    assert fs.key_armed("del", "LIST", plain)
    assert "del" not in fs.footer_context("LIST", items, plain).render()
    rows = _help_rows(fs.help_state("LIST", items, plain))
    assert [row for row in rows if row[0] == "del"] == [
        ("del", "delete row or marked (asks)")
    ]
    marked = fs.KeyState(**_CURSOR, marked=2)
    rows = _help_rows(fs.help_state("LIST", items, marked))
    assert [row for row in rows if row[0] == "del"] == [("del", "delete 2 marked")]
    read_only = fs.KeyState(**_CURSOR, marked=2, delete_allowed=False)
    assert fs.key_armed("del", "LIST", read_only)
    line = fs.footer_context("LIST", items, read_only).render()
    assert line.startswith("2 marked | m mark | esc clear marks | "), line
    rows = _help_rows(fs.help_state("LIST", items, read_only))
    assert "del" not in {key for key, _ in rows}
    assert not fs.key_armed("del", "LIST", fs.KeyState())
    assert not fs.key_armed("del", "LIST_BTN", plain)


def test_key_state_hashes_and_compares_its_save_buttons():
    """``KeyState`` is frozen, so it hashes; its ``save_buttons`` map takes
    part in equality but not in the hash (a dict cannot be hashed)."""
    shown = fs.KeyState(save_buttons={"personas-char-editor-save": True})
    assert hash(shown) == hash(fs.KeyState())
    assert shown != fs.KeyState()
    assert shown == fs.KeyState(save_buttons={"personas-char-editor-save": True})


def test_every_key_table_row_has_a_binding_on_personas_screen():
    """``KEY_TABLE`` is the one source the bindings, check_action, the footer,
    F1 and the guide read (spec I4): every key a row names is bound, to one of
    the row's actions, on the class that owns it."""
    from textual.actions import parse

    from tldw_chatbook.UI.Screens.personas_screen import PersonasScreen
    from tldw_chatbook.Widgets.Persona_Widgets.roleplay_item_list import (
        RoleplayItemList,
    )

    owners = {"screen": PersonasScreen, "list": RoleplayItemList}
    missing = []
    for row in fs.KEY_TABLE:
        bound = {}
        for binding in owners[row.owner].BINDINGS:
            for key in binding.key.split(","):
                bound.setdefault(key, set()).add(parse(binding.action)[1])
        for key in row.keys:
            if not bound.get(key, set()) & set(row.actions):
                missing.append(f"{row.key}: {key!r} -> {row.actions} on {row.owner}")
    assert missing == []
    assert len({row.key for row in fs.KEY_TABLE}) == len(fs.KEY_TABLE)


def test_slash_and_ctrl_f_are_priority_bindings():
    """``/`` and Ctrl+F focus the items search (spec 4.6, R9) as priority
    bindings: the App runs them before it forwards the next key, so a fast
    ``/isolde`` or Ctrl+F then ``isolde`` types into the box instead of
    reaching the list (``s`` sort, ``l`` Lore books). Each key has one
    binding on the screen class; the burst itself is pressed in the
    mounted keys file."""
    from tldw_chatbook.UI.Screens.personas_screen import PersonasScreen

    def bound(key):
        return [
            (binding.action, binding.priority)
            for binding in PersonasScreen.BINDINGS
            if key in binding.key.split(",")
        ]

    assert bound("slash") == [("roleplay_search", True)]
    assert bound("ctrl+f") == [("personas_search", True)]


# ---- Frame slice B3: the Escape ladder (spec 4.5; R4, R5; owner decision O3) ----

#: (the control's name in CLASSIFIED or a field below, the state, the rung's
#: number, label and target).
_FIELDS = {
    "char editor name": ("personas-char-editor-name", "char editor"),
    "char editor scenario": ("personas-char-editor-scenario", "char editor"),
    "persona editor name": ("personas-editor-name", "persona editor"),
    "lore entry keys": ("personas-lore-entry-keys", "lore entries"),
}
ESCAPE_CASES = {
    "resume, a work button": (
        "card edit",
        {"resume_opening": True},
        (2, "cancel", None),
    ),
    "resume, nothing focused": (
        "nothing focused",
        {"resume_opening": True},
        (2, "cancel", None),
    ),
    "resume, a work field": (
        "preview input",
        {"resume_opening": True},
        (2, "cancel", None),
    ),
    "resume, the list waits": (
        "items list",
        {"resume_opening": True},
        (10, "", "personas-mode-characters"),
    ),
    "no match, box clears first (D9)": (
        "search box",
        {"search_active": True, "no_match_showing": True},
        (8, "clear search", None),
    ),
    "matches, box leaves": (
        "search box",
        {"search_active": True},
        (3, "leave field", "personas-library-rows"),
    ),
    "empty box leaves": ("search box", {}, (3, "leave field", "personas-library-rows")),
    "chats filter": (
        "chats filter",
        {},
        (3, "leave field", "personas-conversations-list"),
    ),
    "character field -> Cancel (O3)": (
        "char editor name",
        {"editing": "character"},
        (3, "leave field", "personas-char-editor-cancel"),
    ),
    "character scenario -> Cancel": (
        "char editor scenario",
        {"editing": "character"},
        (3, "leave field", "personas-char-editor-cancel"),
    ),
    "persona field -> Cancel (O3)": (
        "persona editor name",
        {"editing": "persona"},
        (3, "leave field", "personas-editor-cancel"),
    ),
    "preview input -> its body": (
        "preview input",
        {},
        (3, "leave field", "personas-preview-pane"),
    ),
    "entry field -> its tab": (
        "lore entry keys",
        {},
        (3, "leave field", "personas-lore-tab-entries"),
    ),
    "transcript (R4)": (
        "conversations",
        {"transcript_open": True},
        (4, "back to chats", "personas-conversations-list"),
    ),
    "editor button": ("card edit", {"editing": "character"}, (5, "cancel edit", None)),
    "an editor's open menu (rung 1)": (
        "editor menu",
        {"editing": "persona", "editor_dirty": True},
        (1, "close menu", None),
    ),
    "a read view's open menu, ahead of resume": (
        "entries menu",
        {"resume_opening": True},
        (1, "close menu", None),
    ),
    "dirty editor button": (
        "editor switch",
        {"editing": "persona", "editor_dirty": True},
        (5, "cancel edit…", None),
    ),
    "work button": ("card edit", {}, (7, "to list", "personas-library-rows")),
    "work form": ("entry position", {}, (7, "to list", "personas-library-rows")),
    "entries list": ("lore entries", {}, (7, "to list", "personas-library-rows")),
    "conversations": ("conversations", {}, (7, "to list", "personas-library-rows")),
    "inspector button": (
        "inspector delete",
        {"marked": 3},
        (7, "to list", "personas-library-rows"),
    ),
    "list, search and marks": (
        "items list",
        {"search_active": True, "marked": 2},
        (8, "clear search", "personas-library-rows"),
    ),
    "toolbar, search -> the list": (
        "toolbar sort",
        {"search_active": True},
        (8, "clear search", "personas-library-rows"),
    ),
    "marks bar, search -> the list": (
        "marks clear",
        {"search_active": True, "marked": 1},
        (8, "clear search", "personas-library-rows"),
    ),
    "list, marks": ("items list", {"marked": 2}, (9, "clear marks", None)),
    "marks bar, marks": ("marks clear", {"marked": 1}, (9, "clear marks", None)),
    "list -> the kind chip": (
        "items list",
        {"mode": "lore"},
        (10, "", "personas-mode-lore"),
    ),
    "retry -> the kind chip": ("retry", {}, (10, "", "personas-mode-characters")),
    "chip (rung 11)": ("chip", {"marked": 2, "search_active": True}, None),
    "grip (rung 11)": ("items grip", {"editing": "character"}, None),
    "nothing focused": ("nothing focused", {"marked": 2}, None),
    "nav bar": ("nav bar", {"transcript_open": True}, None),
}


@pytest.mark.parametrize("name", list(ESCAPE_CASES))
def test_escape_rung_table(name):
    """Spec 4.5 on today's layout: first match wins, read against the pane
    that holds focus. D9 (R5) puts rung 8 ahead of rung 3 in a no-match box;
    an Edit field leaves to its editor's Cancel (O3), so two presses cancel;
    the chips and grips are rung 11 (nothing, check_action False)."""
    control, overrides, expected = ESCAPE_CASES[name]
    if control in _FIELDS:
        widget_id, where = _FIELDS[control]
        role = "text"
    else:
        _, widget_id, where, role = CLASSIFIED[control]
    focus = fs.FocusFacts(widget_id, WHERE[where], role)
    ctx = fs.focus_context(focus, fs.KeyLayout())
    rung = fs.escape_rung(ctx, focus, fs.KeyState(**overrides))
    got = None if rung is None else (rung.number, rung.label, rung.target_id)
    assert got == expected


@pytest.mark.parametrize("name", list(ESCAPE_CASES))
def test_escape_runs_first_only_from_a_text_field(name):
    """TASK-33910.53 (owner decision O-53): the priority Escape is armed only
    in a text field where a rung runs (2, 3 or 8), so the App leaves the field
    before it forwards a burst's next key. Everywhere else the non-priority
    Escape runs, and an open Select menu (rung 1) keeps its own Escape."""
    control, overrides, expected = ESCAPE_CASES[name]
    if control in _FIELDS:
        widget_id, where = _FIELDS[control]
        role = "text"
    else:
        _, widget_id, where, role = CLASSIFIED[control]
    focus = fs.FocusFacts(widget_id, WHERE[where], role)
    ctx = fs.focus_context(focus, fs.KeyLayout())
    rung = fs.escape_rung(ctx, focus, fs.KeyState(**overrides))
    in_field = role == "text"
    assert fs.escape_from_field(ctx, rung) is in_field
    assert not in_field or (rung is not None and rung.number in (2, 3, 8))


def test_the_dirty_cancel_label_uses_ascii_dots_in_ascii_mode(ascii_mode):
    focus = fs.FocusFacts("personas-card-edit-character", WHERE["card"], "button")
    state = fs.KeyState(editing="character", editor_dirty=True)
    rung = fs.escape_rung("WORK_BTN", focus, state)
    assert rung is not None and rung.label == "cancel edit..."


@pytest.mark.parametrize(
    ("count", "text"), [(1, "1 mark cleared"), (12, "12 marks cleared")]
)
def test_marks_cleared_toast_counts_in_words(count, text):
    assert fs.marks_cleared_toast(count) == text


# ---- Frame slice B3: the footer (spec 4.8; R23, R35) ----

#: Controls the footer cases need besides CLASSIFIED: (widget id, where, role).
_FOOTER_CONTROLS = {
    "editor generate": (
        "personas-char-editor-generate-first-message",
        "char editor",
        "button",
    ),
    "editor save": ("personas-char-editor-save", "char editor", "button"),
    "tryit sample": ("personas-lore-tryit-sample", "lore entries", "text"),
    "preview toggle": ("personas-preview-toggle", "preview", "button"),
    "inspector duplicate": ("personas-duplicate", "inspector", "button"),
}
_CURSOR = {"cursor_name": "Ada (Debugging Partner)"}
#: Character Edit with its Save shown and enabled (``PersonasScreen._key_state``).
_EDITING = {"editing": "character", "save_buttons": {"personas-char-editor-save": True}}
#: (the control, its button label, the state, the footer's own half). Each
#: line was read live at 120x36 and 160x45 on the golden profile (the
#: isolated live harness, spec 5.7.5), where the footer adds the global half (``F1 help · Ctrl+P palette · Ctrl+Q
#: quit``, ``F1 · Ctrl+P · Ctrl+Q`` on the longest lines at 120). The keys
#: bound after those captures (``/``, ``n``, ``i``) sit in their spec 4.8
#: slots: find, then create, after Escape and the context's own verbs and
#: before the kind keys (item 2: with no item verbs shown, the create chips
#: precede the kind chip). ``del`` shows only on the marks line (L4), where
#: it names its target; elsewhere F1 lists it (L0, "Marks announce their
#: target before del").
FOOTER_CASES = {
    "L0 list (arrival)": (
        "items list",
        "",
        _CURSOR,
        "enter open | / search | n new | i import | c/p/d/l [ ] kind | m mark"
        " | s sort | F6 next pane",
    ),
    "list with no cursor row": (
        "items list",
        "",
        {"search_active": True},
        "esc clear search | / search | n new | i import | c/p/d/l [ ] kind"
        " | s sort | F6 next pane",
    ),
    "L3 search active": (
        "items list",
        "",
        {**_CURSOR, "search_active": True},
        "enter open | esc clear search | / search | n new | i import"
        " | c/p/d/l [ ] kind | m mark | s sort | F6 next pane",
    ),
    "L4 two marked": (
        "items list",
        "",
        {**_CURSOR, "cursor_marked": True, "marked": 2},
        "2 marked | del delete 2 marked | m unmark | esc clear marks | enter open"
        " | c/p/d/l [ ] kind | F6 next pane",
    ),
    "L5 lore books": (
        "items list",
        "",
        {**_CURSOR, "mode": "lore"},
        "enter open | space on/off | / search | n new book | i import"
        " | c/p/d/l [ ] kind | m mark | F6 next pane",
    ),
    "NAV the active chip": (
        "chip",
        "",
        {"mode": "lore"},
        "/ search | n new book | i import | c/p/d/l [ ] kind | F6 next pane",
    ),
    "NAV another chip": (
        "chip",
        "",
        {},
        "enter switch kind | / search | n new | i import | c/p/d/l [ ] kind"
        " | F6 next pane",
    ),
    "NAV a grip": (
        "items grip",
        "",
        {},
        "enter show pane | / search | n new | i import | c/p/d/l [ ] kind"
        " | F6 next pane",
    ),
    "toolbar sort": ("toolbar sort", "Name", {}, "enter change sort | F6 next pane"),
    "marks bar Clear": (
        "marks clear",
        "Clear esc",
        {"marked": 1},
        "enter clear marks | esc clear marks | F6 next pane",
    ),
    "also in": (
        "also in",
        "Lore books (1)",
        {"search_active": True, "no_match_showing": True},
        "enter switch kind | esc clear search | F6 next pane",
    ),
    "T2 search box": (
        "search box",
        "",
        {},
        "typing in field | enter go to list | esc leave field"
        " | after esc: c/p/d/l n i | F6 next pane",
    ),
    "T2 nothing matches": (
        "search box",
        "",
        {"search_active": True, "no_match_showing": True},
        "typing in field | enter go to list | esc clear search | F6 next pane",
    ),
    "T1 editor field": (
        "editor name",
        "",
        _EDITING,
        "typing in field | esc leave field | ctrl+s save | F6 next pane",
    ),
    "editor button, unsaved": (
        "editor generate",
        "Generate",
        {**_EDITING, "editor_dirty": True},
        "ctrl+s save | enter generate | esc cancel edit… | F6 next pane",
    ),
    "editor Save": (
        "editor save",
        "Save",
        _EDITING,
        "ctrl+s save | enter save | esc cancel edit | F6 next pane",
    ),
    "chats filter": (
        "chats filter",
        "",
        {},
        "typing in field | esc leave field | after esc: c/p/d/l | F6 next pane",
    ),
    "preview input": (
        "preview input",
        "",
        {},
        "typing in field | enter send | esc leave field | F6 next pane",
    ),
    "Try-it sample": (
        "tryit sample",
        "",
        {},
        "typing in field | esc leave field | F6 next pane",
    ),
    "work button": (
        "preview toggle",
        "▸ Try a test chat (nothing saved)",
        {},
        "enter try a test chat | esc to list | F6 next pane",
    ),
    "inspector button": (
        "inspector duplicate",
        "Duplicate",
        {},
        "enter duplicate | esc to list | F6 next pane",
    ),
    "work form": ("entry position", "", {}, "esc to list | F6 next pane"),
    "an editor's open menu": (
        "editor menu",
        "",
        {"editing": "persona", "save_buttons": {"personas-editor-save": True}},
        "ctrl+s save | esc close menu | F6 next pane",
    ),
    "a read view's open menu": (
        "entries menu",
        "",
        {},
        "esc close menu | F6 next pane",
    ),
    "blocked chip": (
        "blocked chip",
        "",
        {},
        "enter open Settings | esc to list | F6 next pane",
    ),
    "conversations": (
        "conversations",
        "",
        {},
        "esc to list | / search | c/p/d/l [ ] kind | F6 next pane",
    ),
    "entries": (
        "lore entries",
        "",
        {},
        "esc to list | / search | c/p/d/l [ ] kind | F6 next pane",
    ),
    "a control the layout hides": ("title import", "Import…", {}, "F6 next pane"),
}
#: The cases read under another layout than the three panes.
_FOOTER_LAYOUTS = {"a control the layout hides": fs.KeyLayout(items_shown=False)}


def _footer_focus(control: str, label: str = "") -> fs.FocusFacts:
    if control in _FOOTER_CONTROLS:
        widget_id, where, role = _FOOTER_CONTROLS[control]
    else:
        _, widget_id, where, role = CLASSIFIED[control]
    return fs.FocusFacts(widget_id, WHERE[where], role, label)


@pytest.mark.parametrize("name", list(FOOTER_CASES))
def test_the_footer_names_each_context_in_its_order(name):
    """Spec 4.8 on today's layout, minus the keys not bound yet: a state chip
    and what resolves it lead, then Enter's verb, Escape by its rung, the
    context's own verbs, find (``/``), the kind keys, the list verbs and F6;
    while typing only non-printable keys show (item 3). Pinned from the live
    captures."""
    control, label, overrides, line = FOOTER_CASES[name]
    focus = _footer_focus(control, label)
    ctx = fs.focus_context(focus, _FOOTER_LAYOUTS.get(name, fs.KeyLayout()))
    context = fs.footer_context(ctx, focus, fs.KeyState(**overrides))
    assert context.source == "personas"
    assert all(action.available for action in context.actions)
    assert context.render() == line


#: States the armed-chip sweep reads every control under.
_SWEEP_STATES = (
    {},
    _CURSOR,
    {**_CURSOR, "mode": "lore"},
    {**_CURSOR, "mode": "personas", "search_active": True},
    {**_CURSOR, "cursor_marked": True, "marked": 3},
    {"editing": "persona", "editor_dirty": True},
    {"transcript_open": True, "resume_opening": True},
    {"search_active": True, "no_match_showing": True},
    {**_CURSOR, "create_allowed": False, "delete_allowed": False},
)


@pytest.mark.parametrize("state", _SWEEP_STATES, ids=lambda state: ",".join(state))
@pytest.mark.parametrize("control", list(CLASSIFIED))
def test_every_footer_chip_is_armed_where_it_shows(control, state):
    """I4, AC#3: advertised is a subset of armed. Each key-table chip in the
    footer is armed in the context it shows in, the Escape chip names the
    rung that will run, and no chip names a printable key while typing."""
    _, widget_id, where, role = CLASSIFIED[control]
    focus = fs.FocusFacts(widget_id, WHERE[where], role, "Edit")
    ctx = fs.focus_context(focus, fs.KeyLayout())
    key_state = fs.KeyState(**state)
    rows = {row.chip: row for row in fs.KEY_TABLE}
    rung = fs.escape_rung(ctx, focus, key_state)
    for action in fs.footer_context(ctx, focus, key_state).actions:
        if action.key in rows:
            assert fs.key_armed(rows[action.key].key, ctx, key_state), action
        elif action.key == "esc":
            assert rung is not None and action.label == rung.label
        else:
            assert action.key in ("", "enter", "ctrl+s"), action
        if ctx in ("LIST_TEXT", "WORK_TEXT"):
            assert action.key in ("", "enter", "esc", "ctrl+s", "F6"), action


@pytest.mark.parametrize(
    ("label", "chip"),
    [
        ("<", None),
        ("Back to card", "enter back to card"),
        ("Send to Console draft", "enter send to Console draft"),
        ("Delete…", "enter delete…"),
        ("Re\nlabel", "enter re label"),
        ("A" + "b" * 40, "enter a" + "b" * 22 + "…"),
        # An acronym keeps its case (no Roleplay button starts with one yet).
        ("TTS preview", "enter TTS preview"),
    ],
)
def test_enter_names_a_button_by_its_label_as_a_short_verb(label, chip):
    """The Enter chip repeats a work button's label as a verb on one line,
    cut so a long label never takes the footer; a symbol-only label (a rail
    collapse) names nothing, and only a leading capital that starts a word
    is lowered."""
    focus = fs.FocusFacts("personas-some-button", WHERE["card"], "button", label)
    context = fs.footer_context("WORK_BTN", focus, fs.KeyState())
    enter = [f"{a.key} {a.label}" for a in context.actions if a.key == "enter"]
    assert enter == ([chip] if chip else [])


# ---- Frame slice B3: F1 help from the projection (spec 4.9; RP-036) ----

_LOADED = {"loaded_name": "Captain Isolde Varga"}
#: (the control, the state, F1's title).
HELP_TITLES = {
    "the list, an item open": (
        "items list",
        {**_CURSOR, **_LOADED},
        "Roleplay keys — Characters · list (Captain Isolde Varga open)",
    ),
    "the search box, nothing open": (
        "search box",
        {"mode": "lore"},
        "Roleplay keys — Lore books · search",
    ),
    "a kind chip": (
        "chip",
        {"mode": "dictionaries"},
        "Roleplay keys — Chat dictionaries · kind strip",
    ),
    "a grip": ("items grip", {}, "Roleplay keys — Characters · pane grip"),
    "the items toolbar": (
        "toolbar sort",
        {},
        "Roleplay keys — Characters · items pane",
    ),
    "an editor field": (
        "editor name",
        {"editing": "character", **_LOADED},
        "Roleplay keys — Characters · editor (Captain Isolde Varga open)",
    ),
    "the Inspector": ("inspector delete", {}, "Roleplay keys — Characters · Inspector"),
    "the work pane": ("card edit", {}, "Roleplay keys — Characters · work pane"),
    "the entries": (
        "lore entries",
        {"mode": "lore"},
        "Roleplay keys — Lore books · entries",
    ),
    "the chats": ("conversations", {}, "Roleplay keys — Characters · chats"),
    "nothing focused": (
        "nothing focused",
        {},
        "Roleplay keys — Characters · nothing focused",
    ),
}


@pytest.mark.parametrize("name", list(HELP_TITLES))
def test_f1_names_the_kind_the_surface_and_the_open_item(name):
    """Spec 4.9: ``Roleplay keys — <Kind> · <focus surface> (<item> open)``."""
    control, overrides, title = HELP_TITLES[name]
    focus = _footer_focus(control)
    ctx = fs.focus_context(focus, fs.KeyLayout())
    assert fs.help_state(ctx, focus, fs.KeyState(**overrides)).title == title


def _help_rows(help_state) -> list[tuple[str, str]]:
    return [row for _, rows in help_state.groups for row in rows]


@pytest.mark.parametrize("state", _SWEEP_STATES, ids=lambda state: ",".join(state))
@pytest.mark.parametrize("control", list(CLASSIFIED))
def test_f1_lists_nothing_beyond_the_footer_and_no_key_twice(control, state):
    """I4 the other way round (spec 4.9 "truthful"): F1's Now holds only the
    footer's own chips, the keys the footer leaves to F1 (``del`` on the
    plain list) and rung 10's ``esc``; no key shows twice in F1; and each
    find row F1 lists is armed by ``key_armed``, check_action's question,
    not only by the flag F1 itself reads."""
    _, widget_id, where, role = CLASSIFIED[control]
    focus = fs.FocusFacts(widget_id, WHERE[where], role, "Edit")
    ctx = fs.focus_context(focus, fs.KeyLayout())
    key_state = fs.KeyState(**state)
    help_state = fs.help_state(ctx, focus, key_state)
    groups = dict(help_state.groups)
    now = next((rows for head, rows in groups.items() if head.startswith("Now (")), ())
    find = groups.get("Find and move", ())
    assert len(now) + len(find) == len(_help_rows(help_state))  # two groups only
    footer = fs.footer_context(ctx, focus, key_state).actions
    f1_only = {
        pair
        for row in fs.KEY_TABLE
        if row.group == "now" and not row.footer
        if fs.key_armed(row.key, ctx, key_state)
        for pair in row.help
    }
    rung = fs.escape_rung(ctx, focus, key_state)
    rung_ten = rung is not None and rung.number == 10
    allowed = {(a.key, a.label) for a in footer if a.key} | f1_only
    allowed |= {("esc", fs.KIND_STRIP_RUNG_HELP)} if rung_ten else set()
    assert [row for row in now if row not in allowed] == []
    keys = [key for key, _ in _help_rows(help_state)]
    assert len(keys) == len(set(keys)), keys
    find_rows = {
        pair: row
        for row in fs.KEY_TABLE
        if row.group == "find"
        for pair in (row.help or ((row.chip, row.label),))
    }
    for pair in find:
        assert pair in find_rows and fs.key_armed(find_rows[pair].key, ctx, key_state)


@pytest.mark.parametrize("state", _SWEEP_STATES, ids=lambda state: ",".join(state))
@pytest.mark.parametrize("control", list(CLASSIFIED))
def test_f1_includes_the_footer_and_lists_only_armed_keys(control, state):
    """I4 (spec 4.9 "truthful"): "Now" holds every key chip the footer shows
    here (the ones its width drops too) besides the find keys, which "Find
    and move" lists while they are armed; the Escape ladder stays prose."""
    _, widget_id, where, role = CLASSIFIED[control]
    focus = fs.FocusFacts(widget_id, WHERE[where], role, "Edit")
    ctx = fs.focus_context(focus, fs.KeyLayout())
    key_state = fs.KeyState(**state)
    help_state = fs.help_state(ctx, focus, key_state)
    rows = _help_rows(help_state)
    find = {row.chip: row for row in fs.KEY_TABLE if row.group == "find"}
    for action in fs.footer_context(ctx, focus, key_state).actions:
        if not action.key:
            continue
        if action.key in find:
            row = find[action.key]
            assert fs.key_armed(row.key, ctx, key_state), action
            assert set(row.help or ((action.key, action.label),)) <= set(rows)
        else:
            assert (action.key, action.label) in rows, action
    offered = {hint.key for hint in fs.armed_keys(ctx, key_state) if hint.available}
    for row in find.values():
        listed = set(row.help or ((row.chip, row.label),)) & set(rows)
        assert bool(listed) is (row.chip in offered), row.key
    rung = fs.escape_rung(ctx, focus, key_state)
    escapes = [label for key, label in rows if key == "esc"]
    assert escapes == ([rung.label or fs.KIND_STRIP_RUNG_HELP] if rung else [])
    notes = help_state.notes
    assert any(note.startswith("Escape never leaves Roleplay: ") for note in notes)


def test_the_help_title_puts_a_hostile_name_on_one_cut_line():
    """Untrusted (spec R33): a loaded name with a line break or one too long
    for the panel's title row is one line, cut with the ellipsis."""
    focus = _footer_focus("items list")
    name = "Line\nbreak " + "x" * 40
    title = fs.help_state("LIST", focus, fs.KeyState(loaded_name=name)).title
    assert "\n" not in title
    assert title.endswith(f"(Line break {'x' * 12}… open)")


# ---- Frame slice B3: Ctrl+S presses the visible Save (spec 4.6; O1, R10) ----

_CHAR_SAVE = "personas-char-editor-save"
_PERSONA_SAVE = "personas-editor-save"
_CHAR_SHOWN = {_CHAR_SAVE: True}
_PERSONA_SHOWN = {_PERSONA_SAVE: True}
_CHAR_VIEW = WHERE["char editor"]
_PERSONA_VIEW = WHERE["persona editor"]
#: The visual identity browser's action row (``PersonasVisualIdentityPackWidget``).
_VISUAL_ACTIONS = "personas-visual-identity-actions"
#: (widget id, its ancestors, the shown Saves, what Ctrl+S does: the pressed
#: id or the state chip). Each case's focus role is in ``SAVE_ROLES``.
SAVE_CASES = {
    "character field": (
        "personas-char-editor-name",
        _CHAR_VIEW,
        _CHAR_SHOWN,
        _CHAR_SAVE,
    ),
    "character Save": (_CHAR_SAVE, _CHAR_VIEW, _CHAR_SHOWN, _CHAR_SAVE),
    "character Cancel": (
        "personas-char-editor-cancel",
        _CHAR_VIEW,
        _CHAR_SHOWN,
        _CHAR_SAVE,
    ),
    "character visual identity (R10)": (
        "personas-visual-identity-save",
        (_VISUAL_ACTIONS, "personas-char-editor-visual-identity-host", *_CHAR_VIEW),
        _CHAR_SHOWN,
        fs.SAVE_NOTHING_CHIP,
    ),
    "character portrait performance (R10)": (
        "portrait-performance-import",
        ("portrait-performance-editor", *_CHAR_VIEW),
        _CHAR_SHOWN,
        fs.SAVE_NOTHING_CHIP,
    ),
    "persona field": (
        "personas-editor-name",
        _PERSONA_VIEW,
        _PERSONA_SHOWN,
        _PERSONA_SAVE,
    ),
    "persona Save": (_PERSONA_SAVE, _PERSONA_VIEW, _PERSONA_SHOWN, _PERSONA_SAVE),
    "persona switch": (
        "personas-editor-enabled",
        _PERSONA_VIEW,
        _PERSONA_SHOWN,
        _PERSONA_SAVE,
    ),
    # The persona editor mounts the same browser as the character's, so its
    # Save has the same id, under the persona's host.
    "persona shared visual identity": (
        "personas-visual-identity-save",
        (
            _VISUAL_ACTIONS,
            "personas-editor-shared-visual-identity-host",
            *_PERSONA_VIEW,
        ),
        _PERSONA_SHOWN,
        fs.SAVE_NOTHING_CHIP,
    ),
    "persona visual pack": (
        "personas-persona-visual-results",
        (
            "personas-persona-visual-body",
            "personas-editor-persona-visual-pack",
            *_PERSONA_VIEW,
        ),
        _PERSONA_SHOWN,
        fs.SAVE_NOTHING_CHIP,
    ),
    "persona tool policy": (
        "personas-policy-rules-list",
        ("personas-policy-rules-editor", *_PERSONA_VIEW),
        _PERSONA_SHOWN,
        fs.SAVE_NOTHING_CHIP,
    ),
    "the items list while editing": (
        "personas-library-rows",
        WHERE["items"],
        _CHAR_SHOWN,
        fs.SAVE_NOTHING_CHIP,
    ),
    "a kind chip while editing": (
        "personas-mode-lore",
        WHERE["strip"],
        _CHAR_SHOWN,
        fs.SAVE_NOTHING_CHIP,
    ),
    "the card (a read view)": (
        "personas-card-edit-character",
        WHERE["card"],
        {},
        fs.SAVE_NOTHING_CHIP,
    ),
    "a Save whose container is hidden": (
        "personas-char-editor-name",
        _CHAR_VIEW,
        {},
        fs.SAVE_NOTHING_CHIP,
    ),
    "a disabled Save": (
        "personas-char-editor-name",
        _CHAR_VIEW,
        {_CHAR_SAVE: False},
        fs.SAVE_NO_CHANGES_CHIP,
    ),
}
#: Each SAVE_CASES control's focus role, as ``_focus_role`` reads its widget:
#: the name fields are Inputs, the Enabled switch a Switch, the visual pack's
#: results an OptionList, the policy rules a ListView; the rest are Buttons.
SAVE_ROLES = {
    "character field": "text",
    "persona field": "text",
    "a Save whose container is hidden": "text",
    "a disabled Save": "text",
    "persona switch": "form",
    "persona visual pack": "list",
    "persona tool policy": "list",
    "the items list while editing": "list",
}


@pytest.mark.parametrize("name", list(SAVE_CASES))
def test_editor_save_contexts_by_editors(name):
    """O1, spec 4.6: Ctrl+S presses the visible, enabled Save of the editor
    that holds focus, from a field or a button of it; a self-saving section
    inside the view is elsewhere until B11 (R10, K22); elsewhere it presses
    nothing and names why. The footer shows ``ctrl+s save`` exactly where
    it presses, the typing line of a field included."""
    widget_id, ancestors, shown, expected = SAVE_CASES[name]
    focus = fs.FocusFacts(widget_id, ancestors, SAVE_ROLES.get(name, "button"))
    editing = "persona" if _PERSONA_SAVE in shown else "character"
    state = fs.KeyState(editing=editing if shown else "", save_buttons=shown)
    target = fs.editor_save(focus, state)
    pressed = expected in (_CHAR_SAVE, _PERSONA_SAVE)
    assert target == (
        fs.SaveTarget(expected) if pressed else fs.SaveTarget(None, expected)
    )
    ctx = fs.focus_context(focus, fs.KeyLayout())
    footer = fs.footer_context(ctx, focus, state)
    assert (("ctrl+s", "save") in [(a.key, a.label) for a in footer.actions]) is pressed


def test_a_stray_ctrl_s_chip_leads_the_footer():
    """Spec 4.8 L6: after a press that saves nothing, the state chip leads
    the footer line (until the next key or focus move)."""
    focus = _footer_focus("items list")
    state = fs.KeyState(**_CURSOR, stray_chip=fs.SAVE_NOTHING_CHIP)
    assert fs.footer_context("LIST", focus, state).render() == (
        "ctrl+s: nothing to save here | enter open | / search | n new | i import"
        " | c/p/d/l [ ] kind | m mark | s sort | F6 next pane"
    )


def test_f1_says_where_ctrl_s_works():
    """Spec 4.9 notes: where Ctrl+S works (O1)."""
    help_state = fs.help_state("LIST", _footer_focus("items list"), fs.KeyState())
    assert (
        "ctrl+s saves the character or persona editor you are in; anywhere "
        "else it does nothing."
    ) in help_state.notes


# ---- The fixtures above name only widgets the Roleplay screen builds ----

#: The modules that build the Roleplay screen's widgets, its chrome included.
#: ``roleplay_frame_state.py`` is left out: it names ids in its own tables, so
#: a fixture could agree with a typo there.
_ID_MODULES = (
    "UI/Screens/personas_screen.py",
    "UI/Navigation/base_app_screen.py",
    "UI/Navigation/main_navigation.py",
    "UI/Persona_Modules",
    "Widgets/Persona_Widgets",
)
#: Textual's TabbedContent names each tab ``--content-tab-<its pane's id>``.
_CONTENT_TAB = "--content-tab-"


def _built_ids() -> tuple[set[str], set[str]]:
    """The ids the Roleplay modules give widgets, and the literal heads of
    the ids they build from an f-string (``f"personas-mode-{mode}"``)."""
    package = ROOT / "tldw_chatbook"
    paths = []
    for name in _ID_MODULES:
        path = package / name
        paths += sorted(path.rglob("*.py")) if path.is_dir() else [path]
    ids: set[str] = set()
    heads: set[str] = set()
    for path in paths:
        if path != MODULE:
            module_ids, module_heads, _ = _widget_names(path)
            ids |= module_ids
            heads |= module_heads
    return ids, heads


def _fixture_ids() -> dict[str, set[str]]:
    """Every widget id the fixtures above name, with where each comes from."""
    named: dict[str, set[str]] = {}

    def add(source: str, *widget_ids: str | None) -> None:
        for widget_id in widget_ids:
            if widget_id:
                named.setdefault(widget_id, set()).add(source)

    for where, ancestors in WHERE.items():
        add(f"WHERE[{where!r}]", *ancestors)
    for name, (_, widget_id, _, _) in CLASSIFIED.items():
        add(f"CLASSIFIED[{name!r}]", widget_id)
    for name, (widget_id, _) in _FIELDS.items():
        add(f"_FIELDS[{name!r}]", widget_id)
    for name, (widget_id, _, _) in _FOOTER_CONTROLS.items():
        add(f"_FOOTER_CONTROLS[{name!r}]", widget_id)
    for name, (_, _, expected) in ESCAPE_CASES.items():
        add(f"ESCAPE_CASES[{name!r}]", expected[2] if expected else None)
    for name, (widget_id, ancestors, shown, _) in SAVE_CASES.items():
        add(f"SAVE_CASES[{name!r}]", widget_id, *ancestors, *shown)
    return named


def test_the_fixtures_name_only_ids_the_roleplay_screen_builds():
    """A fixture that names an id no widget has pins the projection against a
    layout that does not exist (the nav bar's ``main-navigation`` and a
    ``personas-shared-visual-identity-save`` stood in for real ids): every
    id the fixtures name is one the Roleplay modules give a widget."""
    ids, heads = _built_ids()

    def built(widget_id: str) -> bool:
        if widget_id.startswith(_CONTENT_TAB):
            return widget_id.removeprefix(_CONTENT_TAB) in ids
        return widget_id in ids or any(map(widget_id.startswith, heads))

    named = _fixture_ids()
    assert len(named) > 60  # the sweep reads the fixtures, not nothing
    assert {
        widget_id: sorted(sources)
        for widget_id, sources in named.items()
        if not built(widget_id)
    } == {}
