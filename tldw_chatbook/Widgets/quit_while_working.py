"""The quit flow's answer for a modal that is still working (TASK-33622.15).

Ctrl+Q is a priority binding, so the app's quit flow runs while any modal is
open and asks each one's ``confirm_quit`` first (TASK-33622.10). Some modals
refuse to close while an operation they started is still running -- a fork
being committed, a policy change being applied, project skills being
imported. Escape is refused there, so quitting must not run past the
operation either: interrupting it can leave half-written work the user never
hears about.

Such a modal answers ``confirm_quit`` with ``refuse_quit_while_working``
while the operation runs. The first Ctrl+Q stops: nothing is lost, and the
user is told what is still running and that the next Ctrl+Q will work once
it finishes. The wording follows the first such refusal, ConsolePromptsModal's
apply (TASK-33622.10).

A later Ctrl+Q while the same operation still runs asks "Quit while still
working?" instead of refusing again. An operation can hang, or its flag can
stay set when the owner never answers (BulkSourcesModal's owner skips a
covered modal), and Escape is refused there too: a refusal with no way past
it would leave the app impossible to quit. The question defaults to Wait, so
quitting past the operation is only ever the user's explicit choice. It is
asked through ``confirm_quit_discarding_edits`` and so through
``await_quit_prompt``, the quit flow's one choke point.

While that question covers the modal, the modal cannot be dismissed
(``SafeModalDismissMixin`` dismisses only the top screen). So the modals
here that close themselves once their operation finishes keep a close made
under the question and finish it after Wait, as they would have uncovered,
instead of sitting over finished work with Escape still refused: the
portrait region editor's save, the fork
dialog, the Trace export, both personal-context reviews, the Watchlists
briefing schedule save, the Console Prompts apply and the session switcher's fallback-open and Library-recovery
closes through ``dismiss_safe_once_when_on_top``; ProfileInterviewScreen
through its own ``_close_with``, because its quit hook reads that close; and
the Console Prompts mix-in leave (a Discard, Close or Browse held for its
Library save) through the modal's own ``on_screen_resume``.

Known limits. Some modals call ``forget_quit_refusal`` when an operation
ends, so each operation gets its own first refusal. These include goal
launches, portrait region saves, response rule tests, saves or pin changes,
reasoning prefill saves, Console Prompts mix-in saves and Watchlists
briefing schedule saves. Every other caller
remembers the activity for the modal's lifetime, so after one refusal a
later operation with the same words in the same modal
asks on its first Ctrl+Q: the fork dialog, the message-Delete receipt, the
capture-policy and trace-privacy dialogs, the project-skills offer, both
export dialogs, the prompt collection manager, the buddy character review,
both personal-context reviews, BulkSourcesModal, the session switcher, the
Console Prompts apply and ProfileInterviewScreen.

The session switcher's character open reveals the chat synchronously as it
commits; under the question that reveal is refused, so the open rolls back
and the switcher explains "Open interrupted by quit confirmation" with
explicit exact-target Retry. Genuine open or rollback failures still show
"Could not open chat". And BulkSourcesModal's owner drops a batch's result
when anything covers the modal, this question included, so Wait can reveal
it still creating sources; Ctrl+Q there still asks and quits.

It is imported lazily from each ``confirm_quit`` (and, for
``forget_quit_refusal``, where the operation ends), so it never joins the
ADR-097 boot census.
"""

from __future__ import annotations

from typing import Any

#: Appended to every still-working notice: what the user does next.
QUIT_AGAIN_HINT = "Quit again once it finishes."
#: The notice's title.
STILL_WORKING_TITLE = "Still working"
#: The title of the question a repeated Ctrl+Q asks.
QUIT_ANYWAY_TITLE = "Quit while still working?"
#: Appended to that question: what quitting now risks.
QUIT_ANYWAY_RISK = "Quitting now may leave it unfinished."
#: The activity this screen last refused a quit for; set on the screen.
_REFUSED_ACTIVITY_ATTR = "_quit_refused_while_working"


async def refuse_quit_while_working(screen: Any, activity: str) -> bool:
    """Tell the user Ctrl+Q waits for ``activity``; ask on a repeated Ctrl+Q.

    Args:
        screen: The modal whose operation is still running.
        activity: One sentence naming what is still running, in the modal's
            own words, e.g. "The fork is still being created."

    Returns:
        False to stay. True only when a repeated Ctrl+Q asked and the user
        chose Quit anyway.
    """
    if getattr(screen, _REFUSED_ACTIVITY_ATTR, None) == activity:
        from .confirmation_dialog import confirm_quit_discarding_edits

        return await confirm_quit_discarding_edits(
            screen,
            f"{activity} {QUIT_ANYWAY_RISK}",
            title=QUIT_ANYWAY_TITLE,
            confirm_label="Quit anyway",
            cancel_label="Wait",
        )
    setattr(screen, _REFUSED_ACTIVITY_ATTR, activity)
    screen.notify(
        f"{activity} {QUIT_AGAIN_HINT}",
        title=STILL_WORKING_TITLE,
        severity="warning",
    )
    return False


def forget_quit_refusal(screen: Any) -> None:
    """Forget the activity ``screen`` last refused a quit for.

    Called where a modal's operation ends, so the first Ctrl+Q during its
    next operation says "still working" again instead of asking to quit
    anyway. Does nothing when no refusal is remembered.

    Args:
        screen: The modal whose operation just ended.
    """
    vars(screen).pop(_REFUSED_ACTIVITY_ATTR, None)
