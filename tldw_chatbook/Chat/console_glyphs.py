"""Shared Console glyph language (spec §4)."""

from collections.abc import Mapping

# The two disclosure glyphs are defined once in the Textual-free kernel module
# Utils/Utils.py, which the shared rail widget that draws them imports too, and
# re-exported here so Console keeps one import site for its glyph vocabulary.
# They are not Console-specific -- Evals' library rail uses the same triangles.
# See ADR-034 and its 2026-11-28 amendment
# (backlog/decisions/034-shared-rail-disclosure-glyphs.md).
from tldw_chatbook.Utils.Utils import (  # noqa: E402
    GLYPH_COLLAPSED,  # noqa: F401 - intentional re-export (ADR-034): one import site for the glyph vocabulary
    GLYPH_EXPANDED,  # noqa: F401 - intentional re-export (ADR-034): one import site for the glyph vocabulary
)

GLYPH_HOOKS = "⚓"
GLYPH_ACTIVE = "▸"
GLYPH_IN_PROGRESS = "●"
GLYPH_DONE = "✓"
GLYPH_CLOSE = "✕"
GLYPH_COLLAPSE_LEFT = "◂"
GLYPH_COLLAPSE_RIGHT = "▸"

#: Per-source-type glyphs for RAG scope items (media vs. note) -- used by
#: ConsoleScopePickerModal's checkbox rows (rag-scope-narrowing spec §4).
GLYPH_SOURCE_MEDIA = "▦"
GLYPH_SOURCE_NOTE = "✎"

#: Temporary (never-saved) Console session tab marker. A dotted ring reads as
#: "outline of a thing, not the thing" -- deliberately unlike the solid run
#: markers above, which mean a run is happening. Decoded in the tab tooltip;
#: the 19-cell tab label has no room for a word.
GLYPH_TEMPORARY = "◌"

#: Voice capture is live (composer mic button's recording state and the inline
#: voice chip's timer head). CN-05 (TASK-2154.13): recording used to share
#: ``GLYPH_IN_PROGRESS``'s "●" with agent-run markers, one glyph with two
#: meanings in adjacent regions; "●" is now agent-run-only, and the ringed
#: dot reads as "the mic is on" without copying the run marker.
GLYPH_VOICE_RECORDING = "◉"

#: The voice pipeline is working WITHOUT capturing right now: model warmup /
#: preparing messages (prefixed by the screen) and transcribing phase
#: (composer voice chip). CN-05 (TASK-2154.13): these used to share
#: ``GLYPH_TEMPORARY``'s "◌" with temporary-session tabs; "◌" is now
#: temporary-only, and the half-filled circle reads as "in progress" rather
#: than "outline of a thing". TASK-2154.19 hangs ASCII fallbacks off both
#: voice glyphs, same as the rest of this vocabulary.
GLYPH_VOICE_WORKING = "◐"

#: task-31207: the dim placeholder drawn by a conversation row's icon control
#: when no custom icon is set -- an empty slot inviting the click that opens
#: the appearance picker.
GLYPH_APPEARANCE_PLACEHOLDER = "▢"

#: task-31207: what the icon control renders in ASCII-glyph mode. Arbitrary
#: user emoji cannot map meaningfully to ASCII (and emoji rendering is what
#: that mode exists to avoid), so a set icon degrades to a colored ``*`` and
#: the unset placeholder to a dim ``+`` -- two distinguishable affordances
#: without any font-dependent glyph.
GLYPH_APPEARANCE_ASCII_SET = "*"
GLYPH_APPEARANCE_ASCII_UNSET = "+"

#: Section-row status -> glyph, the ONE vocabulary every Console rail
#: section shares (TASK-32334; the fleet panel's own map moved here).
#: Unknown/empty statuses get no glyph from ``status_glyph``; call sites
#: that need a running default use ``STATUS_GLYPHS.get(status, GLYPH_IN_PROGRESS)``.
STATUS_GLYPHS = {
    "done": GLYPH_DONE,
    "running": GLYPH_IN_PROGRESS,
    "error": "✗",  # the fleet's failure mark (NOT GLYPH_CLOSE ✕, the
    "cancelled": "✗",  # close-button glyph); ASCII fallback "[X]"
    "stuck": "⚠",
    "blocked": "⚠",
}


def status_glyph(status: str) -> str:
    """Return the shared glyph for a section-row status, "" when none.

    Args:
        status: Row status class ("" means no status -> no glyph).

    Returns:
        The shared glyph for a known status, else "" (no glyph) -- callers
        prefix only when a glyph exists, so unknown and empty statuses
        render unmarked.
    """
    return STATUS_GLYPHS.get(str(status or ""), "")


QUEUE_REASON_FULL = "Queue full — manage it to make room"
CONSOLE_EMERGENCY_STOP_SEND_REASON = "Send held — emergency stop is on"
_SETUP_STRIP_COPY: Mapping[str, str] = {
    "subscription_pending": "Checking Claude subscription credential",
    "subscription_login": "Send blocked — log in with Claude Code",
    "credential_rejected": "Send blocked — key rejected; update the API key",
    "credential_missing": "Send blocked — add an API key to continue",
    "endpoint_not_saved": "Send blocked — save the endpoint to continue",
    "model_missing": "Send blocked — choose a model to continue",
    "provider_missing": "Send blocked — choose a provider to continue",
    "endpoint_unreachable": "Send blocked — retry the connection to continue",
    # TASK-34100.2 review F2/F6: names its fix; fits the strip whole (TASK-33005.7).
    "model_limits": "Send blocked — fix model limits to continue",
}
_SETUP_STRIP_FALLBACK = "Send blocked — finish provider setup to continue"
_FIXED_EM_DASH_REASON_CHROME = frozenset(
    {
        "Send blocked — resolve response recovery first",
        "Send blocked — delivering a sub-agent result",
        "Send blocked — wait for the active run to finish",
    }
)


def format_console_reason_chrome(text: str, *, dash: str = "—") -> str:
    """Apply ``dash`` to fixed Console blocker/queue chrome while preserving dynamic tails."""
    if not text or dash == "—":
        return text
    if (
        text in {QUEUE_REASON_FULL, CONSOLE_EMERGENCY_STOP_SEND_REASON, _SETUP_STRIP_FALLBACK}
        or text in _SETUP_STRIP_COPY.values()
        or text in _FIXED_EM_DASH_REASON_CHROME
    ):
        return text.replace("—", dash)
    if text.startswith("Send blocked — "):
        return f"Send blocked {dash} {text.removeprefix('Send blocked — ')}"
    if text.startswith("Send held — "):
        return f"Send held {dash} {text.removeprefix('Send held — ')}"
    return text
