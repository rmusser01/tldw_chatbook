"""The setup tracks: Quick and Full, their step ids, titles and order.

Pure data and one pure function; no Textual and no I/O (TASK-34100.20, the
setup core of ADR-217). ``tldw_chatbook.UI.Wizards.first_run_setup_state``
re-exports every name here for its older importers.
"""

from __future__ import annotations

from collections.abc import Mapping

TRACK_QUICK = "quick"
TRACK_FULL = "full"

STEP_WELCOME = "welcome"
STEP_PROVIDER = "provider"
STEP_MODEL = "model"
STEP_VOICE = "voice"
STEP_RAG = "rag"
STEP_SPEECH = "speech"
STEP_TOOLS = "tools"
#: Retired by TASK-34100.13 (fulltrack-05): the Notes step configured nothing.
#: Kept only so drafts saved at it still resume (see ``_RETIRED_DRAFT_STEPS``).
STEP_NOTES = "notes"
STEP_APPEARANCE = "appearance"
STEP_PROTECT = "protect-keys"
STEP_SUMMARY = "summary"

STEP_TITLES: Mapping[str, str] = {
    STEP_WELCOME: "Welcome",
    STEP_PROVIDER: "Provider",
    STEP_MODEL: "Model",
    STEP_VOICE: "Voice",
    STEP_RAG: "RAG",
    STEP_SPEECH: "Speech",
    STEP_TOOLS: "Tools",
    STEP_APPEARANCE: "Style",
    STEP_PROTECT: "Protect",
    STEP_SUMMARY: "Summary",
}


# TASK-1301: Speech transcription joins the FULL track only, right after RAG
# (both are optional model-setup steps) -- QUICK_TRACK stays byte-identical
# on purpose, see AC#1.
_FULL_TRACK = (
    STEP_WELCOME,
    STEP_PROVIDER,
    STEP_MODEL,
    STEP_VOICE,
    STEP_RAG,
    STEP_SPEECH,
    STEP_TOOLS,
    STEP_APPEARANCE,
    STEP_PROTECT,
    STEP_SUMMARY,
)
_QUICK_TRACK = (
    STEP_WELCOME,
    STEP_PROVIDER,
    STEP_MODEL,
    STEP_VOICE,
    STEP_PROTECT,
    STEP_SUMMARY,
)


def active_step_ids(track: str, *, key_entered: bool) -> tuple[str, ...]:
    """Resolve the ordered active step ids for a track.

    TASK-21148 (UAT N-6): STEP_PROTECT is always on both tracks. It used
    to join only once a key was entered, which moved the goalposts
    mid-flight — "Step 2 of 5" became "Step 3 of 6" the moment a key was
    typed. A stable total beats a shorter one; the Protect step itself
    renders a nothing-to-do state while no key exists.

    Args:
        track: TRACK_QUICK or TRACK_FULL (anything else falls back to full).
        key_entered: Retained for call-site compatibility; no longer gates
            any step.
    """
    del key_entered
    return _QUICK_TRACK if track == TRACK_QUICK else _FULL_TRACK
