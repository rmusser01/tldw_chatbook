"""Guards for the ordered-candidate fast path on ``Stylesheet.apply``.

The fast path (``tldw_chatbook/Utils/textual_css_fastpath.py``) exists because
upstream ``apply`` recovers source order with
``filter(limit_rules.__contains__, reversed(self.rules))`` -- a walk of the
entire rule list on every call, which made styling one node cost
``O(total rules)``. On dev ``bc1e26ce60`` that was 7,335,029 ``RuleSet.__hash__``
calls in a single Console screen switch -- ~4,400 per apply over 1,667 applies,
of which 4,324 are the scan itself -- and CSS matching was the #1 sampled frame
during 399 ms event-loop stalls.

Two things have to stay true for that optimisation to be safe, and each has a
test here:

1. **It must not change what styling means.** ``test_fastpath_computes_identical
   _styles_for_every_node`` applies the stylesheet to every node of several real
   screens both ways and compares the resulting rule maps. This is the test that
   would catch a specificity or tie-breaking regression.
2. **It must keep matching the upstream implementation it delegates to.** The
   fast path hands upstream a pre-narrowed ``_rules`` list and relies on
   upstream reversing it. If upstream's candidate-selection line changes, that
   contract is void -- ``test_upstream_apply_still_has_the_shape_the_fastpath
   _assumes`` fails loudly on a Textual upgrade instead of letting styling drift
   silently.
"""

from __future__ import annotations

import asyncio
import inspect
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from textual.css.model import RuleSet
from textual.css.stylesheet import Stylesheet
from textual.css.match import _check_selectors as upstream_match

from Tests.private_profile import private_profile_test


def _scratch_env(monkeypatch: pytest.MonkeyPatch) -> None:
    home, data, config = (
        Path(os.environ[name]) for name in ("HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME")
    )
    for sub in (home, data, config):
        sub.mkdir(parents=True, exist_ok=True)
    config_file = Path(os.environ["TLDW_CONFIG_PATH"])
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text(
        "[first_run]\nsetup_completed = true\n\n[splash_screen]\nenabled = false\n"
    )
    monkeypatch.setenv("TLDW_TEST_MODE", "1")
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "css_fastpath")
    from tldw_chatbook.config import load_settings

    load_settings(force_reload=True)


def test_upstream_apply_still_has_the_shape_the_fastpath_assumes() -> None:
    """Pin the two upstream behaviours the delegation depends on.

    The fast path narrows ``self._rules`` to the candidate set in ascending
    source order and lets upstream do the rest. That is only equivalent while
    upstream (a) derives its candidates from ``rules_map`` keyed on
    ``node._selector_names``, and (b) recovers order by reversing
    ``self.rules``. Both appear as literal source below; if a Textual upgrade
    changes either, this test fails and the delegation must be re-reviewed.
    """
    source = inspect.getsource(
        getattr(Stylesheet.apply, "__wrapped__", Stylesheet.apply)
    )
    normalised = " ".join(source.split())

    assert "rules_map.keys() & node._selector_names" in normalised, (
        "Upstream Stylesheet.apply no longer derives candidates from "
        "rules_map & node._selector_names. The fast path in "
        "tldw_chatbook/Utils/textual_css_fastpath.py pre-computes exactly that "
        "set and must be re-reviewed against the new implementation."
    )
    assert "filter(limit_rules.__contains__, reversed(self.rules))" in normalised, (
        "Upstream Stylesheet.apply no longer recovers rule order by reversing "
        "self.rules. The fast path hands it a pre-ordered narrowed list and "
        "relies on that reversal; re-review "
        "tldw_chatbook/Utils/textual_css_fastpath.py before shipping."
    )


def test_cold_candidate_unions_hash_each_subject_index_only_once() -> None:
    """Different live shapes reuse bucket hashes while keeping every rule."""
    from tldw_chatbook.Utils.textual_css_fastpath import _ordered_candidates

    sheet = Stylesheet()
    sheet.add_source(".a, .b, .c { color: red; }\n" * 500)
    rules = sheet.rules
    assert len(rules) == 500
    # Build upstream's index before measuring only our cold candidate union.
    assert sheet.rules_map
    nodes = [
        SimpleNamespace(
            _selector_names={".a", ".b", ".c"},
            ancestors=(
                SimpleNamespace(
                    _css_type_names=frozenset({"Container"}),
                    id=None,
                    classes={f"shape-{i}"},
                ),
            ),
        )
        for i in range(10)
    ]
    single_bucket_node = SimpleNamespace(
        _selector_names={".a"},
        ancestors=(
            SimpleNamespace(
                _css_type_names=frozenset({"Container"}),
                id=None,
                classes={"shape-single"},
            ),
        ),
    )
    empty_bucket_node = SimpleNamespace(
        _selector_names={".never-matched"},
        ancestors=(),
    )
    calls = 0

    def entered(_code, _offset):
        nonlocal calls
        calls += 1

    monitor = sys.monitoring
    tool = next(i for i in range(1, 6) if monitor.get_tool(i) is None)
    monitor.use_tool_id(tool, "candidate-union-work")
    code = RuleSet.__hash__.__code__
    try:
        monitor.register_callback(tool, monitor.events.PY_START, entered)
        monitor.set_local_events(tool, code, monitor.events.PY_START)
        for node in nodes:
            candidates = _ordered_candidates(sheet, node)
            assert [id(rule) for rule in candidates] == [id(rule) for rule in rules]
        single_candidates = _ordered_candidates(sheet, single_bucket_node)
        assert [id(rule) for rule in single_candidates] == [id(rule) for rule in rules]
        assert _ordered_candidates(sheet, empty_bucket_node) == []
    finally:
        monitor.set_local_events(tool, code, 0)
        monitor.register_callback(tool, monitor.events.PY_START, None)
        monitor.free_tool_id(tool)

    assert calls <= 3 * len(
        rules
    ), f"subject buckets repeated Python hashes {calls} times"


@pytest.mark.ui
@pytest.mark.asyncio
@private_profile_test
async def test_fastpath_computes_identical_styles_for_every_node(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """Every node on every toured screen resolves to the same rules both ways.

    This is the fidelity check. A specificity or source-order regression in the
    fast path shows up here as a differing rule map, naming the node.
    """
    _scratch_env(monkeypatch)
    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.Utils.textual_css_fastpath import (
        install_stylesheet_fastpath,
        is_installed,
    )

    install_stylesheet_fastpath()
    assert is_installed(), "fast path failed to install"

    patched_apply = Stylesheet.apply
    upstream_apply = getattr(patched_apply, "__wrapped__", None)
    assert upstream_apply is not None, "fast path did not record the upstream apply"

    app = TldwCli()
    async with app.run_test(size=(170, 48)) as pilot:
        for _ in range(20):
            await asyncio.sleep(0.05)
            await pilot.pause()

        mismatches: list[str] = []
        checked = 0
        for key, expected in (
            ("ctrl+2", "ChatScreen"),
            ("ctrl+3", "LibraryScreen"),
            ("f4", "SettingsScreen"),
        ):
            await pilot.press(key)
            for _ in range(40):
                await pilot.pause()
                if type(pilot.app.screen).__name__ == expected:
                    break
            for _ in range(6):
                await asyncio.sleep(0.05)
                await pilot.pause()

            stylesheet = pilot.app.stylesheet
            for node in list(pilot.app.screen.query("*")):
                with patch("textual.css.stylesheet._check_selectors", upstream_match):
                    upstream_apply(stylesheet, node, animate=False)
                expected_rules = dict(node.styles.base.get_rules())
                patched_apply(stylesheet, node, animate=False)
                actual_rules = dict(node.styles.base.get_rules())
                checked += 1
                if expected_rules != actual_rules:
                    differing = {
                        name
                        for name in expected_rules.keys() | actual_rules.keys()
                        if expected_rules.get(name) != actual_rules.get(name)
                    }
                    mismatches.append(
                        f"{expected}: {type(node).__name__}"
                        f"#{node.id or '-'} differs on {sorted(differing)}"
                    )

        assert checked > 500, (
            f"only {checked} nodes compared -- the tour did not build real "
            "screens, so a passing result would prove nothing"
        )
        assert not mismatches, (
            f"{len(mismatches)} of {checked} nodes resolved to different styles "
            "under the fast path:\n" + "\n".join(mismatches[:20])
        )


def test_ancestor_requirements_only_claims_what_it_can_prove() -> None:
    """The rejection filter must be conservative in every ambiguous case.

    `rules_map` keys a rule under its RIGHTMOST selector, so `#panel Button`
    is a candidate for every Button in the app. The fast path rejects such a
    rule when the node has no ancestor carrying a required name -- which is
    only sound if subject compounds never become ancestor requirements.

    Each case below is a shape that previously either cost performance (a
    real requirement omitted) or would corrupt styling (a
    non-requirement reported as a requirement). The second kind is the
    dangerous one: `Button.foo` is ONE compound, so demanding an ancestor
    `.foo` would reject the very node that matches.
    """
    from textual.css.model import RuleSet
    from textual.css.parse import parse_selectors

    from tldw_chatbook.Utils.textual_css_fastpath import _static_requirements

    def requirements_for(css_selector: str):
        rule = RuleSet(list(parse_selectors(css_selector)))
        rule._post_parse()
        return tuple(ancestors for ancestors, subject in _static_requirements(rule))

    # An ancestor IS implied -- these are the ones worth rejecting.
    assert requirements_for("#panel Button") == ({"#panel"},)
    assert requirements_for(".message-actions Button") == ({".message-actions"},)
    assert requirements_for("#panel > Button") == ({"#panel"},)
    assert requirements_for("#panel Button:disabled") == ({"#panel"},)

    # No ancestor implied -- must be empty, or styling breaks.
    assert requirements_for("Button") == (set(),)
    assert requirements_for("#panel") == (set(),)
    assert requirements_for("Button.foo") == (
        set(),
    ), "one compound: the class is on the SUBJECT, not an ancestor"
    assert requirements_for("Button#thing.foo") == (set(),)
    # Single compounds led by an ID/class must also stay on the subject.
    assert requirements_for("#thing.foo") == (set(),), (
        "single compound led by an id: the id is on the SUBJECT; demanding "
        "it of an ancestor rejects the very node that matches"
    )
    assert requirements_for(".foo.bar") == (set(),)
    assert requirements_for("Widget Button") == ({"Widget"},)

    # A rule matches if ANY selector set matches, so a comma-separated rule is
    # only rejectable when EVERY set states an unmet requirement.
    assert requirements_for("#panel Button, Button") == ({"#panel"}, set())
    assert requirements_for("#a Button, #b Button") == ({"#a"}, {"#b"})

    # A rule with no selector sets states nothing, so it must be KEPT. The
    # rejection loop iterates the requirements and appends on the first
    # keepable one -- with an empty tuple it never appends, which would drop
    # the rule silently. Rejection has to be a decision, not a fall-through.
    empty = RuleSet([])
    empty._post_parse()
    assert _static_requirements(empty) == ()


@pytest.mark.ui
@pytest.mark.asyncio
@private_profile_test
async def test_filter_follows_a_class_added_to_an_ancestor_at_runtime(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """A rule scoped under `.foo` must apply the moment an ancestor gains it.

    The ancestor-name set is recomputed on every apply rather than cached,
    because ancestors gain and lose classes constantly at runtime
    (`-active`, `hidden`, ...). Caching it is the obvious "optimisation"
    here, and it would silently drop styles that have just become
    applicable -- a bug that no static fixture would catch, because it only
    appears after a class toggle.

    Asserts both directions: the scoped rule becomes a candidate when the
    ancestor gains the class, and stops being one when it loses it.
    """
    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.Utils.textual_css_fastpath import _ordered_candidates

    # Splash disabled (as the sibling fastpath test already does): this test
    # needs the main UI mounted, and the default splash now runs 7s
    # (TASK-30016) -- far past the poll window below.
    _scratch_env(monkeypatch)
    app = TldwCli()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        for _ in range(60):
            await pilot.pause(0.05)
            if len(list(app.screen.walk_children(with_self=True))) > 50:
                break
        nodes = list(app.screen.walk_children(with_self=True))
        assert len(nodes) > 50, (
            f"only {len(nodes)} nodes -- still on the splash screen, so a "
            "passing result would prove nothing"
        )

        target = next(
            (
                node
                for node in nodes
                if node.parent is not None and getattr(node, "_selector_names", None)
            ),
            None,
        )
        assert target is not None, "no node with a parent to decorate"
        parent = target.parent
        marker = "tldw-fastpath-runtime-marker"

        stylesheet = app.stylesheet
        stylesheet.add_source(
            f".{marker} {type(target).__name__} {{ color: red; }}",
            read_from=("test_filter_follows_runtime_class", ""),
        )
        stylesheet.parse()

        without = _ordered_candidates(stylesheet, target)
        parent.add_class(marker)
        with_class = _ordered_candidates(stylesheet, target)
        parent.remove_class(marker)
        after = _ordered_candidates(stylesheet, target)

        assert len(with_class) == len(without) + 1, (
            "adding the class to an ANCESTOR did not make the scoped rule a "
            f"candidate ({len(without)} -> {len(with_class)}); the filter is "
            "treating ancestor names as static and would drop styles that "
            "become applicable at runtime"
        )
        assert len(after) == len(without), (
            f"removing the ancestor class did not withdraw the rule "
            f"({len(with_class)} -> {len(after)})"
        )


#: TASK-25810 ratchet: ancestor-scoped rules whose SUBJECT is a bare common
#: type. Textual indexes each rule under its rightmost selector only, so
#: every one of these is a candidate for every widget of that type in the
#: app -- `#panel Button` costs all ~110 live Buttons a full selector
#: evaluation (the ancestor filter rejects most cheaply, but the candidate
#: set is still built). Measured 2026-08-30: these rules were 93% of all
#: per-node candidate work on a 502-node Console.
#:
#: NEVER RAISE this constant (ADR-097's ratchet discipline; the CSS byte
#: budget's history is three cycles of silent regrowth). On a breach:
#: re-key the new rule -- give its subject a class carried only by the
#: intended widgets (`#panel Button` -> `Button.panel-action`) -- instead of
#: widening the budget. When re-keying work lands, LOWER it to the new count.
#:
#: Pinned 2026-08-31 at measured 274 + 10 slack (ADR-097's convention:
#: enough headroom that one ordinary PR does not red the build, little
#: enough that regrowth forces the re-keying conversation). TIGHTENED
#: 2026-09-01 after the TASK-25812 split merged (`b62407e258`) and its
#: vocabulary pinning reorganised ten of these rules away: measured 264,
#: re-pinned at 264 + 10 so the freed headroom is banked, per the same
#: convention.
#: LOWERED 2026-10-22 (Roleplay frame B2a, TASK-33910.3; spec 2.12 item 1):
#: the ListView and its pager left PersonasLibraryPane, and with them three
#: counted rules (`#personas-library-rows ListItem Static`, the recovery
#: row's `Static`, `#personas-library-pagebar Button`). Measured 272 -> 269
#: on the slice head; pinned at the measurement, as the spec asks.
#: RE-MEASURED 2026-10-23 after the slice moved onto dev 5b5920b8e2: dev's
#: own count rose 272 -> 273 between 7700c63a68 and 5b5920b8e2 (not B2a's),
#: so the slice head measures 273 -> 270, the same three rules fewer; pinned
#: at that measurement, still 4 below dev's 274.
#: LOWERED 2026-10-29 (Roleplay frame B2b, TASK-33910.4; spec 2.12 item 1):
#: the old stacked toolbar left PersonasLibraryPane, and with it its two
#: counted rules (`#personas-library-toolbar Button, ...filterbar Button` and
#: the stacked-controls pair). Its harness fallback keys on classes and an
#: id. Measured 269 -> 267 on the slice head (dev 38c9d2edcf measures 269:
#: dev's own count fell 270 -> 269 after 38623632e9, not B2b's); pinned at
#: the measurement, as the spec asks.
#: Re-measured 2026-10-29 after moving B2b onto dev ff815f8559: dev's own
#: count rose 269 -> 270 (b212a59b24, TASK-33626.2, added
#: `AutoSpeakConsentModal #console-auto-speak-consent-modal Static`; not
#: B2b's), so the slice head measures 270 -> 268, the same two rules fewer;
#: pinned at the measurement (B2b Task 14, owner decision: expand limits,
#: never contort code, TASK-33910.4).
MAX_ANCESTOR_SCOPED_BARE_TYPE_RULES = 268

#: Anti-vacuity floor: the census walking a hollow stylesheet (bundle
#: missing, parse failure swallowed) must fail loudly, not pass at zero.
MIN_ANCESTOR_SCOPED_BARE_TYPE_RULES = 150

#: The type keys that are worth guarding: common enough that one scoped rule
#: taxes dozens-to-hundreds of live nodes. (`Widget` is excluded -- its one
#: rule is upstream's, and rare bespoke types are self-limiting.)
_GUARDED_TYPE_KEYS = (
    "Button",
    "Static",
    "Input",
    "Select",
    "Checkbox",
    "Vertical",
    "Horizontal",
    "VerticalScroll",
)


@pytest.mark.ui
@pytest.mark.asyncio
@private_profile_test
async def test_ancestor_scoped_bare_type_rule_count_is_a_ratchet(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """New CSS must not grow the bare-type-subject candidate tax.

    Counts, in the app's real parsed stylesheet, the rules that are (a)
    indexed under one of the common bare type keys and (b) ancestor-scoped
    (some selector set has a descendant/child hop, so the type is the
    subject and the scope rides an ancestor). These are exactly the rules
    the rightmost-selector index over-distributes.

    Counting the PARSED stylesheet rather than grepping .tcss text is
    deliberate: a 2026-08-29 dead-CSS sweep built on a text regex
    mis-parsed every selector and would have deleted live CSS. The parser
    is the only honest tokenizer for its own syntax.
    """
    from collections import Counter

    from tldw_chatbook.app import TldwCli

    _scratch_env(monkeypatch)
    app = TldwCli()
    async with app.run_test(size=(160, 45)) as pilot:
        await pilot.pause()
        assert not app.splash_screen_active, "CSS census is still on the splash screen"
        # Finish Console startup before the census can exit into teardown.
        async with asyncio.timeout(30):
            while not app._ui_ready:
                await pilot.pause(0.05)
        recovery_buttons = list(app.screen.query("#console-trace-actions Button"))
        # TASK-34350 added the context-limit hold's two actions to this card;
        # TASK-33621.20 its Library pause's "Send once without Library";
        # TASK-33621.4 also exposes the existing capture-policy choice.
        assert {button.id for button in recovery_buttons} == {
            "console-trace-save-send",
            "console-trace-retry",
            "console-trace-compact-send",
            "console-trace-send-uncompacted",
            "console-trace-change-policy",
            "console-trace-send-without",
            "console-trace-send-without-library",
            "console-trace-cancel",
        } and all(
            button.is_mounted for button in recovery_buttons
        ), "CSS census requires fully mounted Console recovery controls"
        rules_map = app.stylesheet.rules_map

        per_key: Counter = Counter()
        offenders: list[str] = []
        counted: set[int] = set()
        for key in _GUARDED_TYPE_KEYS:
            for rule in rules_map.get(key, ()):
                if id(rule) in counted:
                    continue  # a rule can index under several names
                if any(len(sset.selectors) > 1 for sset in rule.selector_set):
                    counted.add(id(rule))
                    per_key[key] += 1
                    if len(offenders) < 400:
                        offenders.append(f"[{key}] {rule.selectors}")

        total = sum(per_key.values())
        breakdown = ", ".join(f"{key}={count}" for key, count in per_key.most_common())

        print(f"\n[census] total={total} ({breakdown})")
        assert total >= MIN_ANCESTOR_SCOPED_BARE_TYPE_RULES, (
            f"census found only {total} ancestor-scoped bare-type rules "
            f"({breakdown}) -- below the anti-vacuity floor "
            f"({MIN_ANCESTOR_SCOPED_BARE_TYPE_RULES}). The census is walking "
            "a hollow stylesheet, not a real boot; a passing ratchet here "
            "would prove nothing."
        )
        assert total <= MAX_ANCESTOR_SCOPED_BARE_TYPE_RULES, (
            f"{total} ancestor-scoped bare-type-subject rules "
            f"(ratchet limit {MAX_ANCESTOR_SCOPED_BARE_TYPE_RULES}; "
            f"{breakdown}).\n"
            "Each of these is a style-apply candidate for EVERY widget of "
            "its type in the app, because Textual indexes rules by their "
            "rightmost selector only. Do not raise the constant (see the "
            "constant's comment and ADR-097's ratchet discipline): re-key "
            "the new rule instead -- give its subject a class carried only "
            "by the intended widgets, e.g. `#panel Button` -> "
            "`Button.panel-action` plus that class in compose().\n"
            "Newest offenders are easiest to find with: git diff on "
            "tldw_chatbook/css/ for selectors ending in a bare "
            f"{'/'.join(_GUARDED_TYPE_KEYS[:3])}... type.\n"
            "Sample of current offenders:\n  " + "\n  ".join(offenders[:15])
        )
