"""Console message controller.

Extracted out of `ChatScreen` (wave-3 console decomposition, task 1): the
native Console transcript MESSAGE cluster -- serialize/restore, resume-tree
flattening, screen-state rehydration, the per-message save-as/edit/retry/
continue/regenerate/variant-navigation helpers, and `handle_console_message_
action`, the 294-line dispatcher that routes every transcript row action
button (copy/edit/save-as/retry/regenerate/variant/keep/feedback/toggle-
image/save-image/delete/continue/speak/speak-stop/review-changes).

This module follows the SAME binding rule waves 1-2 established (see
`dictation.py`'s `ConsoleDictationController.__init__` docstring for the
canonical statement; restated briefly here):

1. **Framework services** (`run_worker`, `push_screen`) live-read from the
   screen via `@property` on every access -- never snapshotted.
2. **Everything else this cluster depends on that is not its own state** is a
   NAMED keyword-only constructor callable, matching the design spec's rule
   that "a controller's dependencies are its signature". Each is a
   zero-arg (or narrowly-typed) callable the CALLER (`ChatScreen.__init__`)
   constructs as a late-binding lambda closing over `self` -- never a bound
   method passed directly (the same instance-patch staleness reason
   `ConsoleDictationController.__init__`'s docstring gives in full). The
   controller's own property of the SAME NAME as the original private
   method/attribute is a thin wrapper around the stored callable.
3. `app_instance` is a plain snapshot, for the same reason `dictation.py`
   snapshots it: every read here is a bare-attribute/`notify()`/
   `post_message()` call in the pre-move source, never through a call that
   could go stale.

**Controller-to-controller seams this cluster needed** (session and
workspace; messages belong to a session, which lives in workspace context):
saves read the session that owns the message from the chat store, not the
active one (TASK-38935). `active_session_is_ephemeral` routes through the
SCREEN's own `_console_active_session_is_ephemeral` delegation instead
(session.py's disclosed exception for `console_transcript.py`'s bare-name
reach) because the pre-existing test suite ALSO monkeypatches that screen-
level name directly (see `__init__`'s own docstring for this parameter).
`console_initial_session_title_for_workspace` reaches
`ConsoleWorkspaceController` directly (one moved body called
`self._workspace.X(...)`). The REVERSE seam -- `ConsoleWorkspaceController`
resuming a persisted conversation needs this cluster's own conversation-tree
flattener -- already existed as a named callable BEFORE this task
(`messages_from_conversation_tree_accessor`, wave-2 task 2); this task only
re-points that existing lambda at `self._message` instead of the screen.
Python resolves every one of these lambdas at CALL time, so construction
order between controllers never matters.

**`handle_console_message_action` is the wave's risk centre** (294 lines,
the largest constructor in this cluster as a direct consequence): it has NO
DOM access of its own, so nothing blocks the move, but it dispatches across
several clusters outside this controller (change-review, image-generation,
citation) -- each of those reaches becomes exactly one more named callable
here, never a back-door through `self.screen`.

**Dead bodies / delegation table**: this cluster's pre-move test suite
reaches an unusually large number of these methods directly by their
ORIGINAL private name -- `screen.handle_console_message_action(...)`,
`ChatScreen._serialize_console_message(...)`, `screen._select_console_
message_variant(...)`, etc, built up across many prior test-writing rounds
that predate this decomposition. Every one of those (17 of the 29 moved
`*message*`-named methods, plus none of the 7 non-matching helper functions
this cluster also owns exclusively) keeps a thin (<=3-line) delegation on
`ChatScreen` under its original name, forwarding to `self._message.X(...)`
(or, for the two state-free classmethods `_serialize_console_message`/
`_restore_console_message` and the staticmethod `_parse_console_message_
action_button_id`, to `ConsoleMessageController.X(...)` directly on the
class, since tests call those UNBOUND via `ChatScreen.X(...)` with no
instance). Three more moved methods keep their single in-repo staying
caller pointed at `self._message.X(...)` directly instead of a delegation
(`_active_console_transcript_has_messages`, `_console_message_excerpt`,
`_console_message_role_label` -- one staying caller each, no test
coupling, so a direct call-site edit was simpler than a delegation). The
full per-method table (moves clean / moves + delegation / moves + direct
call-site edit / stays, with reasons) is in the task-1 extraction report.

**Stays on `ChatScreen`, despite matching the `*message*` name pattern**:
- `_console_realtime_exit_message` -- the V4 realtime engine's own toast
  text, not `ConsoleChatMessage` state; `hands_free.py`/`session.py` already
  document the whole realtime engine as staying screen-owned this
  programme.
- `_console_imagegen_inflight_message_ids` -- image-generation in-flight
  bookkeeping keyed by message id, now owned with its session-keyed sibling
  by `ConsoleImageController`; it remains outside this message controller
  despite the name match.
- `_selected_console_message_inspector_rows` / `_clear_native_console_
  message_selection` -- real `query_one` DOM access.
- `handle_console_send_message` / `_send_console_message_from_visible_
  action` -- the latter does raw `query_one` DOM access (not through the
  established `_console_composer_or_none` accessor) and is composer/
  command-dispatch orchestration (command registry parsing, skill-blocked
  hints, the keyboard-capture draft stash shared with `on_key`, itself out
  of scope this wave) that only ever REACHES message creation by calling
  `_dispatch_console_draft_send` -> runtime custody ->
  `ConsoleChatController.submit_draft` (business logic already outside
  `ChatScreen`), none of which are `*message*`-named or move this task.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, TYPE_CHECKING
import asyncio
import inspect
import os
import sqlite3
import uuid

from loguru import logger
from tldw_chatbook.app_keep_alive import _raise_site
from tldw_chatbook.Utils.input_validation import escape_markup
from textual.widgets import Button

from ...Chat.console_chat_controller import (
    ConsoleChatController,
    ConsoleNoteDraft,
    ConsoleSubmitResult,
)
from ...Chat.console_chat_models import (
    ConsoleChatMessage,
    ConsoleMessageRole,
    ConsoleVariant,
    ConsoleVariantSet,
    MessageAttachment,
    message_id_from_dom_token,
)
from ...Chat.console_chat_store import (
    ConsoleChatStore,
    ConsoleThinkingCompatibilityError,
)
from ...Chat.console_chat_fork import ConsoleForkEligibility
from ...Chat.console_conversation_hydration import (
    console_messages_from_conversation_tree,
)
from ...Chat.console_command_grammar import (
    GENERATE_IMAGE_COMMAND_HANDLER_ID,
    GENERATE_VIDEO_COMMAND_HANDLER_ID,
)
from ...Chat.console_roleplay_identity import ConsoleMessagePresentation
from ...Chat.console_ephemeral import blocked_reason
from ...Chat.console_image_view import IMAGE_CACHE_MAX_ENTRIES
from ...Chat.console_message_actions import (
    ConsoleActionResult,
    ConsoleCanvasBlockReference,
    ConsoleMessageActionService,
    canvas_compile_repair_result,
    is_refused_echo,
    resolve_canvas_html_block,
)
from ...Chat.console_save_targets import (
    console_answer_note_title,
    console_chatbook_artifact_payload,
    console_note_provenance_keywords,
    derive_console_save_title,
    resolve_console_artifact_owner_request,
)
from ...Chat.console_session_settings import blank_console_session_settings
from ...Chat.message_metadata import MessageMetadata
from ...Chat.provider_usage import ProviderUsage
from ...Video_Generation.video_metadata import VideoGenerationMetadata
from ...config import get_cli_setting
from ...DB.ChaChaNotes_DB import CharactersRAGDBError
from ...Notes.notes_scope_service import ScopeType
from ...Widgets import Console as console_widgets


if TYPE_CHECKING:
    from tldw_chatbook.Audio.speech_presentation import SpeechPresentation
    from tldw_chatbook.TTS.audio_output_ownership import AudioOutputIntent

    from ..Screens.chat_screen import ChatScreen
    from ...Chat.console_message_delete import ConsoleDeleteScope
    from ...Widgets.Console.console_transcript import ConsoleThinkingEditRequested

#: Actions the message Delete flow (``message_delete``) owns end to end; the
#: confirm/cancel pair only exists on a row whose delete is pending. The flow
#: and its confirmation/receipt modules are imported at first use, never at
#: boot (ADR-097: they are not first-paint dependencies).
CONSOLE_DELETE_ACTION_IDS = frozenset({"delete", "delete-confirm", "delete-cancel"})

__getattr__ = console_widgets.__getattr__
logger = logger.bind(module="ChatScreen")


# -- Module-level pure helpers this cluster owns exclusively (see module
# docstring) -- moved verbatim from `chat_screen.py`, which no longer
# references either name for itself.


def _apply_console_message_attachments(
    message: ConsoleChatMessage,
    attachments: "Iterable[MessageAttachment]",
) -> None:
    """Set a message's attachments tuple and mirror position 0 into scalars.

    Mirrors ``ConsoleChatStore._set_message_attachments``'s invariant --
    every attachments mutation sets the tuple AND the scalar image fields
    (``image_data``, ``image_mime_type``, ``attachment_label``) together --
    for call sites that build or rehydrate ``ConsoleChatMessage`` objects
    directly (screen-state restore, saved-conversation resume), outside the
    store, where that helper isn't reachable.
    """
    rebased = tuple(
        replace(attachment, position=index)
        for index, attachment in enumerate(attachments)
    )
    message.attachments = rebased
    first = rebased[0] if rebased else None
    message.image_data = first.data if first else None
    message.image_mime_type = first.mime_type if first else None
    message.attachment_label = (
        first.display_name if first and first.display_name else None
    )


def transcript_gate_inputs(host: Any) -> tuple[Any, ...]:
    """This cluster's inputs to the screen's transcript sync gate.

    All change the transcript WITHOUT touching the store, so the store's
    display token cannot see them (TASK-47817 moved the first two here from
    ``ChatScreen._sync_native_console_transcript``):

    * The armed row-scoped delete confirmation (task-33628.2). Arming,
      re-arming, cancelling or clearing the pending delete flips the selected
      row's action bar (the confirm/cancel pair). A store-quiet arm used to be
      skipped as a token-equal no-op and the row froze pre-confirmation,
      because every later tick gated on the same token. The arm mirrors
      ``message_delete.pending_delete_scope``'s truth table -- the scope only
      renders while the pending id still matches it -- so a cleared pending
      id reopens the gate even when the scope object lags.
    * View original attempt toggles a preview this cluster owns: without it
      an idle Console never showed the original attempt.
    * Reading a reply aloud changes its header. Without it an idle Console
      kept "Playing" and Stop on a reply that had stopped (TASK-49943).

    getattr defaults: the controller initializes the pending id, the scope,
    the previews and the speech states, so their defaults only serve partial
    test doubles.
    ``_console_delete_arm_revision`` is created by ``message_delete`` on the
    first arm, so its ``0`` default is the real "never armed" value: keep it.

    Args:
        host: The Console message controller.

    Returns:
        ``(delete_arm, original_attempts, speech_states)``: frozen-dataclass
        and tuple equality over a few attribute reads, O(1) apart from the
        previews and the few spoken messages.
    """
    pending = getattr(host, "_pending_console_delete_message_id", None)
    scope = getattr(host, "_console_delete_scope", None)
    if scope is None or pending is None or scope.message_id != pending:
        scope = None
    delete_arm = scope, getattr(host, "_console_delete_arm_revision", 0)
    previews = getattr(host, "_console_original_attempt_previews", {})
    speech = getattr(host, "_console_speech_states", {})
    return delete_arm, tuple(sorted(previews.items())), tuple(sorted(speech.items()))


class ConsoleMessageController:
    """Owns the Console shell's native message-transcript cluster:
    serialize/restore, resume-tree flattening, screen-state rehydration,
    per-message save-as/edit/retry/continue/regenerate/variant navigation,
    and `handle_console_message_action`'s full action dispatch.

    `ChatScreen` constructs exactly one of these, in `__init__`, and keeps a
    `self._message` reference plus the delegation/call-site-edit table
    described in the module docstring.
    """

    def __init__(
        self,
        screen: "ChatScreen",
        *,
        app_instance: Any,
        chat_store_accessor: Callable[[], ConsoleChatStore],
        current_chat_store_accessor: Callable[[], ConsoleChatStore | None],
        ensure_console_chat_controller: Callable[[], Any],
        current_chat_controller_accessor: Callable[[], Any | None],
        generation_refusal_copy: Callable[[Any, str | None], str | None],
        sync_native_console_chat_ui: Callable[[], Any],
        active_session_is_ephemeral: Callable[[], bool],
        active_console_provider_model_display: Callable[[], tuple],
        console_initial_session_title_for_workspace: Callable[[str | None], str],
        console_change_review_run_id: Callable[[ConsoleChatStore, str], str | None],
        open_change_review: Callable[[str | None], None],
        start_console_transcript_sync_timer: Callable[[], None],
        clear_native_console_message_selection: Callable[[], None],
        regenerate_console_generation_variant: Callable[[str], Any],
        select_console_generation_variant: Callable[[Any, str], None],
        keep_console_generation_variant: Callable[[Any], None],
        handle_console_toggle_image_view: Callable[[str], None],
        invalidate_console_persisted_rows_cache: Callable[[], None],
        invalidate_console_fork_image_selections: (
            Callable[[Sequence[str]], None] | None
        ) = None,
        play_console_video: Callable[[str], Any] | None = None,
        save_console_video_copy: Callable[[str], Any] | None = None,
        regenerate_console_video_message: Callable[[str], Any] | None = None,
        request_console_chat_fork: Callable[[str], Any] | None = None,
        open_canvas_block: (
            Callable[[ConsoleCanvasBlockReference, str], Any] | None
        ) = None,
        prefill_canvas_repair: Callable[[str], Any] | None = None,
        resend_refused_echo: (
            Callable[[ConsoleChatMessage], Awaitable[str | None]] | None
        ) = None,
        composer_draft_accessor: Callable[[], str | None] | None = None,
        insert_prompt_text_into_composer: Callable[..., Any] | None = None,
    ) -> None:
        """Build the controller and bind everything its moved bodies need.

        Every one of the 35 method bodies below (29 of the pre-move
        `*message*`-named cluster, plus 6 exclusively-owned helpers whose
        names don't match that pattern -- `_apply_console_message_
        attachments`,
        `_serialize_console_variants`, `_restore_console_variants`,
        `_console_save_as_destinations`,
        `_clear_console_original_attempt_preview`) is a byte-for-byte copy
        of the pre-extraction `ChatScreen` method, EXCEPT: the four
        documented `self._session.X(...)`/`self._workspace.X(...)` seam
        call sites (dropping that prefix for a same-named property here,
        per the module docstring's "Controller-to-controller seams"
        section) and every `self.app.push_screen(...)` call site (dropping
        the `.app.` for the `push_screen` framework property below, the
        same transformation `session.py`'s own moved bodies already made).

        Args:
            screen: The Console screen. Used ONLY for the framework
                services (`run_worker`, `push_screen`) below. Zero
                `query_one`/`query` traffic reaches through `screen` here --
                every DOM-touching sibling of this cluster (`_selected_
                console_message_inspector_rows`, `_clear_native_console_
                message_selection`, `_send_console_message_from_visible_
                action`) stayed on `ChatScreen`; see the module docstring.
            app_instance: Snapshotted once, not re-read through `screen` --
                every reference in the moved bodies is a bare-attribute or
                `notify()`/`post_message()` call, never one that could
                observe a later `screen.app_instance` reassignment.
            chat_store_accessor: `ChatScreen._ensure_console_chat_store`,
                the general store accessor already shared by every other
                controller (see `session.py`'s identical parameter).
            current_chat_store_accessor: `ChatScreen._console_chat_store`'s
                bare-attribute-read shape (may be `None` pre-mount);
                distinct from `chat_store_accessor` for the same reason
                `session.py` keeps the two separate.
            ensure_console_chat_controller: `ChatScreen._ensure_console_
                chat_controller`.
            current_chat_controller_accessor: `ChatScreen._console_chat_
                controller`'s bare-attribute-read shape (may be `None`
                pre-mount, never lazily creates) -- used only by
                `_clear_console_original_attempt_preview`, distinct from
                `ensure_console_chat_controller` for the same reason
                `chat_store_accessor`/`current_chat_store_accessor` are
                kept separate.
            generation_refusal_copy: Existing controller activity and screen
                provider-readiness refusal, checked before text replay workers.
            sync_native_console_chat_ui: `ChatScreen._sync_native_console_
                chat_ui`, the big render/inspector re-sync bridge -- stays
                screen-owned (DOM), reached here as an async callable.
            active_session_is_ephemeral: `ChatScreen._console_active_session_
                is_ephemeral`, the screen's OWN disclosed delegation to
                `ConsoleSessionController` (see `session.py`'s docstring for
                why that delegation exists: `console_transcript.py`'s
                bare-name reach) -- routed through the screen rather than
                straight to `self._session` because the pre-existing test
                suite also monkeypatches it at that name (4 sites in
                `test_console_native_chat_flow_messages.py`).
            active_console_provider_model_display: `ChatScreen._active_
                console_provider_model_display`, a general screen helper
                (10 call sites across clusters) used only by
                `_save_console_message_as_chatbook` here.
            console_initial_session_title_for_workspace: `ConsoleWorkspace
                Controller._console_initial_session_title_for_workspace`
                (workspace <-> message seam), used only by `_append_native_
                console_system_message`.
            console_change_review_run_id: `ChatScreen._console_change_
                review_run_id` (DOM: reads the transcript's display model
                first) -- the change-review cluster stays screen-owned this
                wave.
            open_change_review: `ChatScreen._open_change_review` (`push_
                screen`) -- same cluster, same reason.
            start_console_transcript_sync_timer: `ChatScreen._start_console_
                transcript_sync_timer`, used by the four retry/continue/
                regenerate/edit-resend run launchers.
            clear_native_console_message_selection: `ChatScreen._clear_
                native_console_message_selection` (DOM), used only by
                `_continue_console_message`.
            regenerate_console_generation_variant: `ChatScreen._regenerate_
                console_generation_variant`, the image-generation cluster's
                own regenerate-append -- stays screen-owned this wave
                (image cluster explicitly out of scope), reached only from
                `handle_console_message_action`'s regenerate branch.
            select_console_generation_variant: `ChatScreen._select_console_
                generation_variant`, same cluster, same reason.
            keep_console_generation_variant: `ChatScreen._keep_console_
                generation_variant`, same cluster, same reason.
            handle_console_toggle_image_view: `ChatScreen._handle_console_
                toggle_image_view`, the image-VIEW cluster's own toggle --
                also out of scope this wave.
            invalidate_console_persisted_rows_cache: `ChatScreen._invalidate_
                console_persisted_rows_cache`, the conversation-browser
                cluster's cache invalidator (already a named callable on
                `session.py`), used only by `handle_console_message_
                action`'s delete branch.
            play_console_video: `ConsoleVideoController._play_console_video`,
                used by the video play action.
            save_console_video_copy: `ConsoleVideoController._save_console_
                video_copy`, used by the video save action.
            regenerate_console_video_message: `ConsoleVideoController._regenerate_
                console_video_message`, used by the video regenerate action.
            resend_refused_echo: TASK-33661 -- re-sends a refused, never-persisted
                echo through the screen's normal send path
                (`_dispatch_console_draft_send`); returns refusal copy or None.
                ``None`` leaves Resend on a refused echo refused.
        """
        self._screen = screen
        self.app_instance = app_instance
        self._chat_store_accessor = chat_store_accessor
        self._current_chat_store_accessor = current_chat_store_accessor
        self._ensure_console_chat_controller_fn = ensure_console_chat_controller
        self._current_chat_controller_accessor = current_chat_controller_accessor
        self._generation_refusal_copy = generation_refusal_copy
        self._sync_native_console_chat_ui_fn = sync_native_console_chat_ui
        self._active_session_is_ephemeral_fn = active_session_is_ephemeral
        self._active_console_provider_model_display_fn = (
            active_console_provider_model_display
        )
        self._console_initial_session_title_for_workspace_fn = (
            console_initial_session_title_for_workspace
        )
        self._console_change_review_run_id_fn = console_change_review_run_id
        self._open_change_review_fn = open_change_review
        self._start_console_transcript_sync_timer_fn = (
            start_console_transcript_sync_timer
        )
        self._clear_native_console_message_selection_fn = (
            clear_native_console_message_selection
        )
        self._regenerate_console_generation_variant_fn = (
            regenerate_console_generation_variant
        )
        self._select_console_generation_variant_fn = select_console_generation_variant
        self._keep_console_generation_variant_fn = keep_console_generation_variant
        self._handle_console_toggle_image_view_fn = handle_console_toggle_image_view
        self._invalidate_console_persisted_rows_cache_fn = (
            invalidate_console_persisted_rows_cache
        )
        self._invalidate_console_fork_image_selections_fn = (
            invalidate_console_fork_image_selections or (lambda _message_ids: None)
        )
        self._play_console_video_fn = play_console_video
        self._save_console_video_copy_fn = save_console_video_copy
        self._regenerate_console_video_message_fn = regenerate_console_video_message
        self._request_console_chat_fork_fn = request_console_chat_fork or (
            lambda _message_id: None
        )
        self._open_canvas_block_fn = open_canvas_block
        self._prefill_canvas_repair_fn = prefill_canvas_repair
        self._resend_refused_echo_fn = resend_refused_echo
        self._composer_draft_accessor = composer_draft_accessor
        self._insert_prompt_text_into_composer_fn = insert_prompt_text_into_composer
        self._last_rewind_undo_state: tuple[str, str | None, str] | None = None

        # This cluster's own state, moved verbatim from `ChatScreen.__init__`.
        # `ChatScreen` keeps proxy properties under the original attribute
        # names for the members an external widget (`console_transcript.py`,
        # `_console_speaking_message_id`) or a staying screen method still
        # reads/writes -- see `chat_screen.py`'s own "Message cluster state"
        # comment block for the exact list.
        self._console_message_action_service = ConsoleMessageActionService(
            canvas_enabled_reader=self._canvas_enabled,
            canvas_disabled_reader=self._canvas_disabled,
        )
        self._last_console_action: ConsoleActionResult | None = None
        self._pending_console_delete_message_id: str | None = None
        # TASK-33628.2: the scope the pending delete showed the user.
        self._console_delete_scope: ConsoleDeleteScope | None = None
        self._console_original_attempt_previews: Dict[str, str] = {}
        self._console_speaking_message_id: str | None = None
        self._console_speech_states: dict[str, str] = {}
        self._console_speech_request_generation = 0
        self._console_speech_lifetime_generation = 0
        self._console_speech_owner: Any | None = None
        self._active_console_speech = None
        self.audio_intent = None
        self._speech_presentation: SpeechPresentation | None = None
        self._speech_presentation_validator: Callable[[], bool] | None = None
        self._console_speech_pending_stop: tuple[str, int] | None = None
        self._pending_console_swipe_selection: str | None = None

    # -- Framework services (live-read via `@property`) --------------------

    def _canvas_enabled(self) -> bool:
        """Read the app-owned restart-latched Canvas execution gate."""

        runtime = getattr(self.app_instance, "console_runtime", None)
        reader = getattr(runtime, "canvas_enabled", None)
        if not callable(reader):
            return False
        try:
            return reader() is True
        except Exception:  # noqa: BLE001 - message actions fail closed
            return False

    def _canvas_disabled(self) -> bool:
        """Keep a temporary runtime backup refusal out of the action-service latch."""
        runtime = getattr(self.app_instance, "console_runtime", None)
        reader = getattr(runtime, "canvas_disabled", None)
        try:
            return not callable(reader) or reader() is not False
        except Exception:  # noqa: BLE001 - unavailable policy fails closed
            return True

    @property
    def run_worker(self) -> Any:
        """`Screen.run_worker`, bound. See `__init__`'s docstring for why
        this is a property rather than a value snapshotted once."""
        return self._screen.run_worker

    @property
    def push_screen(self) -> Any:
        """`Screen.app.push_screen`, bound. See `__init__`'s docstring."""
        return self._screen.app.push_screen

    # -- Named constructor dependencies -------------------------------------
    #
    # Each property below is a thin wrapper around a stored callable, kept
    # under the SAME name the original `ChatScreen` method/attribute used --
    # see `__init__`'s docstring. `_console_chat_store` is the one
    # bare-attribute-read shape (calls the accessor immediately and returns
    # the value); every other property returns the callable itself, matching
    # every other controller in this package.

    @property
    def _ensure_console_chat_store(self) -> Any:
        return self._chat_store_accessor

    @property
    def _console_chat_store(self) -> ConsoleChatStore | None:
        return self._current_chat_store_accessor()

    @property
    def _ensure_console_chat_controller(self) -> Any:
        return self._ensure_console_chat_controller_fn

    @property
    def _console_chat_controller(self) -> Any | None:
        return self._current_chat_controller_accessor()

    @property
    def _sync_native_console_chat_ui(self) -> Any:
        return self._sync_native_console_chat_ui_fn

    @property
    def _console_active_session_is_ephemeral(self) -> Any:
        return self._active_session_is_ephemeral_fn

    @property
    def _active_console_provider_model_display(self) -> Any:
        return self._active_console_provider_model_display_fn

    @property
    def _console_initial_session_title_for_workspace(self) -> Any:
        return self._console_initial_session_title_for_workspace_fn

    @property
    def _console_change_review_run_id(self) -> Any:
        return self._console_change_review_run_id_fn

    @property
    def _open_change_review(self) -> Any:
        return self._open_change_review_fn

    @property
    def _start_console_transcript_sync_timer(self) -> Any:
        return self._start_console_transcript_sync_timer_fn

    @property
    def _clear_native_console_message_selection(self) -> Any:
        return self._clear_native_console_message_selection_fn

    @property
    def _regenerate_console_generation_variant(self) -> Any:
        return self._regenerate_console_generation_variant_fn

    @property
    def _select_console_generation_variant(self) -> Any:
        return self._select_console_generation_variant_fn

    @property
    def _keep_console_generation_variant(self) -> Any:
        return self._keep_console_generation_variant_fn

    @property
    def _handle_console_toggle_image_view(self) -> Any:
        return self._handle_console_toggle_image_view_fn

    @property
    def _invalidate_console_persisted_rows_cache(self) -> Any:
        return self._invalidate_console_persisted_rows_cache_fn

    @property
    def _invalidate_console_fork_image_selections(self) -> Any:
        return self._invalidate_console_fork_image_selections_fn

    @property
    def _play_console_video(self) -> Any:
        if self._play_console_video_fn is None:
            raise RuntimeError("Console video play action is not wired")
        return self._play_console_video_fn

    @property
    def _save_console_video_copy(self) -> Any:
        if self._save_console_video_copy_fn is None:
            raise RuntimeError("Console video save action is not wired")
        return self._save_console_video_copy_fn

    @property
    def _regenerate_console_video_message(self) -> Any:
        if self._regenerate_console_video_message_fn is None:
            raise RuntimeError("Console video regenerate action is not wired")
        return self._regenerate_console_video_message_fn

    # -- Moved cluster methods (byte-for-byte except as documented above) --

    def _recent_console_image_messages(self, messages) -> list[Any]:
        """Return the most recent image-bearing messages, bounded to cache capacity.

        Mirrors the provider payload's most-recent-N image policy
        (``_provider_message_payloads``'s ``image_ids[-image_budget:]``).

        Excludes image-generation messages (non-empty ``generation_metadata``)
        -- those render as a ``"generation-card"`` row instead of the plain
        ``"image"`` row (see ``_build_generation_card_specs``), so including
        them here would double-render and burn a plain-image LRU slot under
        their bare message id for no row that ever reads it (TASK P2a-7).
        """
        # Bound the working set to the cache capacity so prep can never evict
        # what the transcript still shows (churn guard).
        image_messages = [
            message
            for message in messages
            if getattr(message, "image_data", None) is not None
            and not getattr(message, "generation_metadata", ())
        ]
        return image_messages[-IMAGE_CACHE_MAX_ENTRIES:]


    def _console_messages_from_conversation_tree(
        self,
        tree: dict[str, Any],
    ) -> list[ConsoleChatMessage]:
        """Build native Console messages from a persisted conversation tree.

        task-15860 Task 6: the walk itself moved to
        `Chat/console_conversation_hydration.py` so the launch wake -- which
        has to hydrate a conversation with no screen at all -- shares this
        policy instead of copying it. This method keeps its name and
        signature: eight test files call it directly.

        Task 8: flattens the ENTIRE tree (every node, all branches -- not just
        the ``children[-1]`` latest branch), each message carrying its
        ``persisted_message_id`` and persisted ``parent_message_id`` so the
        store can reconnect the full tree and pick the active branch from the
        stored active-leaf pointer.

        Parenthood is taken from the tree's own NESTING (the id of the node we
        recursed from), not the row's ``parent_message_id`` field: the real DB
        tree sets both consistently, but a node's structural position is the
        authoritative source and stays correct even for trees whose rows omit
        the field. A truly-empty node (no content and no image) is dropped but
        transparent to parenthood -- its children re-parent to the nearest kept
        ancestor -- so a skipped row never orphans a branch.
        """
        return console_messages_from_conversation_tree(
            tree, db=getattr(self.app_instance, "chachanotes_db", None)
        )

    @staticmethod
    def _serialize_console_variants(
        variants: ConsoleVariantSet | None,
    ) -> dict[str, Any] | None:
        """Return a JSON-safe snapshot of regenerated message variants."""
        if variants is None:
            return None
        return {
            "turn_id": variants.turn_id,
            "selected_index": variants.selected_index,
            "variants": [
                {"id": variant.id, "content": variant.content}
                for variant in variants.variants
            ],
        }

    @staticmethod
    def _restore_console_variants(payload: Any) -> ConsoleVariantSet | None:
        """Return regenerated message variants from a saved state payload."""
        if not isinstance(payload, dict):
            return None
        raw_variants = payload.get("variants")
        if not isinstance(raw_variants, list) or not raw_variants:
            return None
        variants: list[ConsoleVariant] = []
        for raw_variant in raw_variants:
            if not isinstance(raw_variant, dict):
                continue
            content = str(raw_variant.get("content") or "")
            variant_id = str(raw_variant.get("id") or uuid.uuid4())
            variants.append(ConsoleVariant(content=content, id=variant_id))
        if not variants:
            return None
        selected_index = payload.get("selected_index", 0)
        if not isinstance(selected_index, int):
            selected_index = 0
        selected_index = min(max(selected_index, 0), len(variants) - 1)
        return ConsoleVariantSet(
            turn_id=str(payload.get("turn_id") or uuid.uuid4()),
            variants=variants,
            selected_index=selected_index,
        )

    @classmethod
    def _serialize_console_message(
        cls,
        message: ConsoleChatMessage,
    ) -> dict[str, Any]:
        """Return a JSON-safe snapshot of a native Console transcript message."""
        role = message.role.value if hasattr(message.role, "value") else message.role
        return {
            "id": message.id,
            "role": role,
            "content": message.content,
            "turn_id": message.turn_id,
            "status": message.status,
            "persisted_message_id": message.persisted_message_id,
            "assistant_generation_state": getattr(
                message, "assistant_generation_state", None
            ),
            "feedback": message.feedback,
            "variants": cls._serialize_console_variants(message.variants),
            "image_mime_type": getattr(message, "image_mime_type", None),
            "attachment_label": getattr(message, "attachment_label", None),
            # Labels only -- bytes are dropped from screen-state snapshots
            # the same way the legacy `image_data` scalar always has been.
            # `getattr` (not `message.attachments`) tolerates plain-object
            # stand-ins (e.g. a bare SimpleNamespace) that predate the
            # `attachments` field, matching this method's existing
            # tolerance for `image_mime_type`/`attachment_label` above.
            "attachment_labels": [
                attachment.display_name
                for attachment in getattr(message, "attachments", ())
            ],
            # Normalized provider usage (Console cost ticker): carried as the
            # same JSON string persistence uses, so a screen-state round trip
            # (navigate away and back) keeps a turn's real cost instead of
            # silently zeroing it. `getattr` tolerates plain-object stand-ins
            # that predate the field, like the neighbours above.
            "usage_json": (
                usage.to_json()
                if (usage := getattr(message, "usage", None)) is not None
                else None
            ),
            # Structured message metadata (task-2364): same reasoning as
            # `usage_json` above -- a screen-state round trip that dropped
            # it would lose the interrupted flag and a voice row's
            # transcript status, silently re-stranding what this field
            # exists to record. task-3401.4: a video row's payload lives in
            # ``video_metadata`` (mutually exclusive with ``metadata``) and
            # is preferred here so the round trip cannot strand it either.
            "metadata_json": (
                video_metadata.to_json()
                if (video_metadata := getattr(message, "video_metadata", None))
                is not None
                else (
                    metadata.to_json()
                    if (metadata := getattr(message, "metadata", None)) is not None
                    else None
                )
            ),
        }

    @classmethod
    def _restore_console_message(cls, payload: Any) -> ConsoleChatMessage | None:
        """Return a native Console transcript message from a saved state payload."""
        if not isinstance(payload, dict):
            return None
        try:
            role = ConsoleMessageRole(str(payload.get("role") or "system"))
        except ValueError:
            role = ConsoleMessageRole.SYSTEM
        status = str(payload.get("status") or "complete")
        if status not in {"complete", "pending", "streaming", "stopped", "failed"}:
            status = "complete"
        feedback = payload.get("feedback")
        if feedback not in {None, "up", "down"}:
            feedback = None
        image_mime_type = (
            str(payload["image_mime_type"]) if payload.get("image_mime_type") else None
        )
        attachment_label = (
            str(payload["attachment_label"])
            if payload.get("attachment_label")
            else None
        )
        raw_labels = payload.get("attachment_labels")
        if isinstance(raw_labels, list):
            attachment_labels = [str(label) for label in raw_labels]
        else:
            # Legacy payloads (saved before `attachment_labels` existed)
            # carried at most one label -- the singular `attachment_label`.
            attachment_labels = [attachment_label] if attachment_label else []
        # Metadata-only: bytes were never serialized, so every reconstructed
        # attachment starts with `data=None` (refilled by
        # `_rehydrate_console_message_image`/`_rehydrate_console_message_attachments`
        # after restore). `image_mime_type` is the only mime carried across
        # a screen-state snapshot, so it stands in for every position until
        # per-attachment mime types come back from the DB.
        attachments = tuple(
            MessageAttachment(
                data=None,
                mime_type=image_mime_type or "",
                display_name=label,
                position=index,
            )
            for index, label in enumerate(attachment_labels)
        )
        return ConsoleChatMessage(
            role=role,
            content=str(payload.get("content") or ""),
            id=str(payload.get("id") or uuid.uuid4()),
            turn_id=(
                str(payload["turn_id"]) if payload.get("turn_id") is not None else None
            ),
            status=status,  # type: ignore[arg-type]
            persisted_message_id=(
                str(payload["persisted_message_id"])
                if payload.get("persisted_message_id") is not None
                else None
            ),
            assistant_generation_state=(
                str(payload["assistant_generation_state"])
                if payload.get("assistant_generation_state") is not None
                else None
            ),
            variants=cls._restore_console_variants(payload.get("variants")),
            feedback=feedback,  # type: ignore[arg-type]
            image_mime_type=image_mime_type,
            attachment_label=attachment_label,
            attachments=attachments,
            # `from_json` returns None for missing/legacy/corrupt payloads,
            # which is exactly the "no usage known" state.
            usage=ProviderUsage.from_json(payload.get("usage_json")),
            # Same degrade-never-raise contract for structured metadata.
            # task-3401.4: video rows hydrate into video_metadata instead
            # (the two shapes never co-write one row).
            metadata=(
                None
                if (
                    video_metadata := VideoGenerationMetadata.from_json(
                        payload.get("metadata_json")
                    )
                )
                is not None
                else MessageMetadata.from_json(payload.get("metadata_json"))
            ),
            video_metadata=video_metadata,
        )

    def _rehydrate_console_message_image(self, message: ConsoleChatMessage) -> None:
        """Refill image bytes dropped by screen-state restore (metadata-only).

        Screen-state restore only carries image metadata (mime type + label),
        never raw bytes, so a restored message that still points at an image
        has no bytes for the provider payload builder to attach even though
        its chip renders from metadata alone. Refetch the bytes from the
        ChaChaNotes DB using the message's persisted id; on any failure leave
        the message metadata-only so the chip still renders (graceful
        degradation) instead of raising.
        """
        if message.image_data is not None:
            return
        if not message.image_mime_type or not message.persisted_message_id:
            return
        db = getattr(self.app_instance, "chachanotes_db", None)
        try:
            row = (
                db.get_message_by_id(message.persisted_message_id)
                if db is not None
                else None
            )
        except Exception:
            logger.opt(exception=True).warning(
                "Console restore image rehydration DB lookup failed."
            )
            return
        if not row:
            return
        image_data = row.get("image_data")
        if image_data is None:
            return
        message.image_data = image_data
        message.image_mime_type = row.get("image_mime_type") or message.image_mime_type

    def _rehydrate_console_message_attachments(
        self, messages: list[ConsoleChatMessage]
    ) -> None:
        """Batch-refill ``message_attachments`` table rows for restored messages.

        ``_rehydrate_console_message_image`` (still called per message, see
        its own docstring/tests) already refilled the legacy position-0
        bytes into each message's scalar mirror; this pass runs ONE batched
        ``get_attachments_for_messages`` call covering every message in this
        restore, then folds the now-current scalar mirror plus any table
        rows (positions >= 1) back into each message's attachments tuple.
        Any failure (missing DB, unreachable batch call) leaves messages
        metadata-only -- graceful degradation, matching
        ``_rehydrate_console_message_image``'s own contract.
        """
        ids = [m.persisted_message_id for m in messages if m.persisted_message_id]
        rows_by_id: Dict[str, list[dict[str, Any]]] = {}
        if ids:
            db = getattr(self.app_instance, "chachanotes_db", None)
            getter = getattr(db, "get_attachments_for_messages", None)
            if callable(getter):
                try:
                    fetched = getter(ids)
                except Exception:
                    logger.opt(exception=True).warning(
                        "Console restore attachment batch fetch failed."
                    )
                    fetched = None
                if isinstance(fetched, dict):
                    rows_by_id = fetched

        for message in messages:
            if not message.attachments:
                continue
            entries = list(message.attachments)
            # Position 0 mirrors whatever `_rehydrate_console_message_image`
            # just refilled into the scalar fields (bytes included, when it
            # found a row).
            entries[0] = replace(
                entries[0],
                data=message.image_data,
                mime_type=message.image_mime_type or entries[0].mime_type,
            )
            extra_rows = (
                rows_by_id.get(message.persisted_message_id, [])
                if message.persisted_message_id
                else []
            )
            rows_by_position = {int(row.get("position", 0)): row for row in extra_rows}
            for index in range(1, len(entries)):
                row = rows_by_position.get(index)
                if row is None:
                    continue
                entries[index] = replace(
                    entries[index],
                    data=row.get("data"),
                    mime_type=row.get("mime_type") or entries[index].mime_type,
                    display_name=row.get("display_name") or entries[index].display_name,
                )
            _apply_console_message_attachments(message, entries)

    def _rehydrate_console_message_generation_metadata(
        self,
        store: "ConsoleChatStore",
        restored_messages_by_session: Dict[str, list[ConsoleChatMessage]],
    ) -> None:
        """Batch-refill ``generation_metadata`` for messages restored from screen state.

        Counterpart of ``_rehydrate_console_message_attachments`` for the
        generation-metadata sidecar: `restore_state` -- the tab-switch
        (in-memory) restore path -- does not itself hydrate
        `generation_metadata`, unlike `restore_persisted_session` (the
        DB-resume path), which drives this same
        `get_generation_metadata_for_messages` +
        `ConsoleChatStore.hydrate_generation_metadata` seam internally. One
        batched call covers every restored message across every restored
        session in this pass, then `hydrate_generation_metadata` is invoked
        once per session (it filters by that session's own tree-node
        persisted ids, so handing it the whole merged mapping is safe and
        avoids a second per-session round trip). Must run AFTER
        `store.restore_state(...)`, which is what populates the store's
        tree nodes (and therefore `persisted_message_id` lookups)
        `hydrate_generation_metadata` needs. Any failure (missing DB,
        unreachable batch call) leaves messages metadata-only -- graceful
        degradation, matching `_rehydrate_console_message_attachments`'s
        own contract.

        Args:
            store: The Console chat store just populated by `restore_state`.
            restored_messages_by_session: The same per-session message lists
                passed to `store.restore_state(...)`.
        """
        persistence = getattr(store, "persistence", None)
        getter = getattr(persistence, "get_generation_metadata_for_messages", None)
        if not callable(getter):
            return
        ids = [
            message.persisted_message_id
            for messages in restored_messages_by_session.values()
            for message in messages
            if message.persisted_message_id
        ]
        if not ids:
            return
        try:
            rows_by_message = getter(ids)
        except Exception:
            logger.opt(exception=True).warning(
                "Console restore generation-metadata batch fetch failed."
            )
            return
        if not isinstance(rows_by_message, dict):
            return
        for session_id in restored_messages_by_session:
            store.hydrate_generation_metadata(session_id, rows_by_message)

    def _native_console_messages(self) -> list[Any]:
        """Return messages for the active native Console session."""
        store = self._ensure_console_chat_store()
        if store.active_session_id is None:
            return []
        return store.messages_for_session(store.active_session_id)

    @staticmethod
    def _console_citation_message_body(message: Any) -> str:
        """Return the exact currently selected body for one Console message."""
        variants = getattr(message, "variants", None)
        if variants is not None:
            try:
                body = variants.current.content
            except (AttributeError, IndexError):
                body = getattr(message, "content", "")
        else:
            body = getattr(message, "content", "")
        return body if isinstance(body, str) else ""

    async def _append_native_console_system_message(
        self, message: str, *, session_id: str | None = None
    ) -> None:
        """Append a system message to native Console state and refresh the bridge.

        Task 4 (background-write audit): most callers are synchronous
        command handlers with no ``await`` between "the user's intended
        session" and this call, so the default (``session_id=None``,
        resolving whichever session is active RIGHT NOW via
        ``store.ensure_session``) is safe -- there is no gap in which the
        active session could have changed underneath them.

        A handler that spans a real await gap while already anchored to a
        specific session (e.g. `/generate-image`'s in-flight batch, tracked
        per session in ``_console_imagegen_inflight_sessions``) must pass
        that session's id explicitly instead -- re-resolving "active" at
        append time would let a session switch during the awaited work
        misattribute the row to whatever the user is looking at NOW rather
        than the session that actually produced it. Slash commands run in a
        worker (TASK-33622.16), so one that awaits before answering posts
        through ``command_handoff.append_command_output``, which passes the
        chat the command was sent from. The resync below is
        unconditional either way and stays harmless: it only ever renders
        the store's CURRENTLY active session, so a background session's
        just-appended row simply doesn't show until the user visits it
        (store-first discipline; no view write needs gating here beyond
        that existing pull-based rebuild).
        """
        store = self._ensure_console_chat_store()
        if session_id is not None:
            try:
                store.append_message(
                    session_id,
                    role=ConsoleMessageRole.SYSTEM,
                    content=message,
                )
            except KeyError:
                # Session vanished (closed) before its background operation's
                # outcome could be attributed to it -- nothing to append to.
                pass
        else:
            creating_blank_session = store.active_session_id is None
            app_config = getattr(self.app_instance, "app_config", {})
            if not isinstance(app_config, Mapping):
                app_config = {}
            settings = blank_console_session_settings(app_config)
            session = store.ensure_session(
                title=self._console_initial_session_title_for_workspace(
                    store.workspace_context.active_workspace_id
                ),
                workspace_id=store.workspace_context.active_workspace_id,
                settings=settings,
                canonical_settings_baseline=settings,
            )
            if creating_blank_session:
                generation = getattr(
                    self.app_instance,
                    "console_new_chat_default_generation",
                    0,
                )
                session.new_chat_default_generation = (
                    generation if type(generation) is int and generation >= 0 else 0
                )
            store.append_message(
                session.id,
                role=ConsoleMessageRole.SYSTEM,
                content=message,
            )
        await self._sync_native_console_chat_ui()

    def bind_speech_presentation(
        self, presentation: SpeechPresentation, validator: Callable[[], bool]
    ) -> Callable[[], bool]:
        """Retain one disposable visible owner, validated again on each read."""

        def is_current() -> bool:
            return self._speech_presentation is presentation and validator() is True

        presentation.set_transport("preparing")
        self._speech_presentation = presentation
        self._speech_presentation_validator = is_current
        return is_current

    def current_speech_presentation(self) -> SpeechPresentation | None:
        """Return only the exact presentation still belonging to this context."""
        validator = getattr(self, "_speech_presentation_validator", None)
        if validator is None:
            return None
        try:
            if validator() is True:
                return self._speech_presentation
        except Exception:  # noqa: BLE001 - stale observation must fail closed.
            logger.debug("Console speech presentation context unavailable")
        return None

    async def request_console_message_speech(
        self,
        message_id: str,
        outcome_callback: Callable[[bool], None] | None = None,
        expected_destination_fingerprint: str | None = None,
        retry_failed_auto: bool = False,
        audio_intent: AudioOutputIntent | None = None,
    ) -> bool:
        """Dispatch Manual Speak's exact trusted snapshot/event path."""
        from tldw_chatbook.Chat.console_speech import ConsoleSpeechSnapshotRejected
        from tldw_chatbook.Event_Handlers.TTS_Events.tts_events import (
            TTSMessageSpeechRequestEvent,
            TTSPlaybackLifecycle,
        )

        outcome_reported = False
        playback_lifecycle: TTSPlaybackLifecycle | None = None

        def report_outcome(ok: bool) -> None:
            nonlocal outcome_reported
            if outcome_reported:
                return
            outcome_reported = True
            if outcome_callback is None:
                return
            try:
                outcome_callback(ok is True)
            except Exception:
                return

        store = self._ensure_console_chat_store()
        try:
            speech_snapshot = store.issue_tts_message_speech_snapshot(
                message_id,
                presentation_context=self._screen._console_presentation_context(),
            )
        except ConsoleSpeechSnapshotRejected as error:
            self.app_instance.notify(str(error), severity="warning")
            report_outcome(False)
            return False
        except Exception:
            self.app_instance.notify(
                "Speech could not be requested. Try again.",
                severity="warning",
            )
            report_outcome(False)
            return False

        def validate_speech_snapshot(snapshot):
            return store.validate_tts_message_speech_snapshot(
                snapshot,
                presentation_context=self._screen._console_presentation_context(),
            )

        from tldw_chatbook.Event_Handlers.TTS_Events.tts_events import (
            begin_speech_intent,
        )

        if audio_intent is None:
            audio_intent = begin_speech_intent(self.app_instance)
        elif not audio_intent.is_current():
            report_outcome(False)
            return False

        request_generation = self._begin_console_speech_presentation(message_id)
        lifetime_generation = self._console_speech_lifetime_generation
        active_session_epoch = store.active_session_epoch()
        scope_token = getattr(self.app_instance, "chachanotes_db", None)

        def playback_is_current() -> bool:
            if getattr(self.app_instance, "chachanotes_db", None) is not scope_token:
                return False
            if (
                self._console_speech_request_generation != request_generation
                and getattr(self, "_active_console_speech", None)
                is not playback_lifecycle
            ):
                return False
            if self._console_speech_lifetime_generation != lifetime_generation:
                return False
            if store.active_session_id != speech_snapshot.session_id:
                return False
            if store.active_session_epoch() != active_session_epoch:
                return False
            try:
                validate_speech_snapshot(speech_snapshot)
            except Exception:
                return False
            return True

        from tldw_chatbook.Persona_Buddy.console_adapter import BuddyLifecycleEvent

        runtime = getattr(self.app_instance, "console_runtime", None)
        buddy_sink = getattr(runtime, "persona_buddy_sink", None)
        buddy_owner = f"speech:{uuid.uuid4().hex}"

        def report_playback(state: str) -> None:
            current = playback_is_current()
            if buddy_sink is not None and (
                (current and state == "playing") or state in {"stopped", "failed"}
            ):
                # Exact playback ownership outlives the visible session. A stale
                # stop acknowledgement releases only this request's voice lease.
                buddy_sink.publish(
                    BuddyLifecycleEvent(
                        source="voice",
                        owner=buddy_owner,
                        state="speaking" if state == "playing" else "idle",
                        terminal=state in {"stopped", "failed"},
                    )
                )
            active = getattr(self, "_active_console_speech", None)
            if state == "playing" and current:
                self._active_console_speech = playback_lifecycle
            if current and (
                self._console_speech_request_generation == request_generation
                or self._console_speech_owner is playback_lifecycle
            ):
                self._settle_console_speech_presentation(
                    message_id, self._console_speech_request_generation, state=state
                )
            elif (
                current
                and state == "playing"
                and self._console_speaking_message_id != message_id
            ):
                # The other row still owns the pending request and its presentation.
                self._console_speech_states[message_id] = state
                self._schedule_console_speech_state_sync()
            if state in {"failed", "stopped"}:
                if active is playback_lifecycle:
                    self._active_console_speech = None
                    if self._console_speech_owner is playback_lifecycle:
                        self._console_speech_owner = None
                        self._console_speaking_message_id = None
                    if current and self._console_speaking_message_id != message_id:
                        self._console_speech_states[message_id] = state
                        self._schedule_console_speech_state_sync()
                elif current and active is not None and active.is_current():
                    # A failed/prematurely cancelled replacement still has a
                    # healthy predecessor. Its exact Stop remains available.
                    self._console_speech_owner = active
                    self._console_speaking_message_id = active.message_id
                    self._console_speech_states[active.message_id] = active.state
                    self._speech_presentation = active.presentation
                    self._speech_presentation_validator = active.is_current
            if state == "stopped":
                report_outcome(True)
            elif state == "failed":
                report_outcome(False)

        ref = speech_snapshot.character_ref
        character_id = (
            int(ref.character_id)
            if ref is not None
            and ref.source == "local"
            and ref.character_id.isdecimal()
            else None
        )
        from tldw_chatbook.Audio.speech_presentation import (
            SpeechPresentation,
            SpeechPresentationOwner,
        )

        presentation = SpeechPresentation(
            SpeechPresentationOwner(
                buddy_owner,
                scope_token,
                speech_snapshot.session_id,
                active_session_epoch,
                character_id,
                message_id,
                None,
            )
        )
        self.bind_speech_presentation(presentation, playback_is_current)
        playback_lifecycle = TTSPlaybackLifecycle(
            message_id=message_id,
            request_id=request_generation,
            validator=playback_is_current,
            callback=report_playback,
            presentation=presentation,
        )
        self._console_speech_owner = playback_lifecycle
        self.audio_intent = audio_intent

        def report_generation_outcome(ok: bool) -> None:
            if ok is True:
                report_outcome(True)
            elif playback_lifecycle is not None:
                playback_lifecycle.report("failed")

        event = TTSMessageSpeechRequestEvent(
            speech_snapshot,
            validate_speech_snapshot,
            audio_intent=audio_intent,
            outcome_callback=report_generation_outcome,
            expected_destination_fingerprint=expected_destination_fingerprint,
            retry_failed_auto=retry_failed_auto,
            playback_lifecycle=playback_lifecycle,
            presentation=presentation,
        )
        try:
            posted = self.app_instance.post_message(event)
        except Exception:
            event.report_outcome(False)
            return False
        if posted is False:
            event.report_outcome(False)
            return False
        await self._sync_native_console_chat_ui()
        return True

    async def _dispatch_console_speech_stop_event(
        self,
        event: Any,
        *,
        post_first: bool = False,
    ) -> None:
        """Deliver one stop through the app handler with synchronous ack."""
        control = getattr(self.app_instance, "control_tts_playback", None)
        if not post_first and inspect.iscoroutinefunction(control):
            await control(event)
            return
        try:
            posted = self.app_instance.post_message(event)
        except Exception:
            posted = False
        if posted is not False:
            return
        handler = getattr(self.app_instance, "_tts_handler", None)
        handle = getattr(handler, "handle_tts_playback", None)
        if inspect.iscoroutinefunction(handle):
            try:
                await handle(event)
            except asyncio.CancelledError:
                raise
            except Exception:
                event.report_outcome(False)
            return
        event.report_outcome(False)

    def _begin_console_speech_presentation(self, message_id: str) -> int:
        """Show the new preparation while its predecessor retains the active output."""
        active = getattr(self, "_active_console_speech", None)
        prior = self._console_speech_owner
        if prior is not None and prior is not active:
            # Native start can already be committed while its first notification
            # is queued. Preserve that exact predecessor as a screen Stop target.
            handler = getattr(self.app_instance, "_tts_handler", None)
            if handler is not None and handler.holds_admitted_speech(prior) is True:
                self._active_console_speech = active = prior
        active_message_id = active.message_id if active is not None else None
        for other_id, state in tuple(self._console_speech_states.items()):
            if other_id == message_id:
                continue
            if other_id != active_message_id or state in {"stopped", "failed"}:
                self._console_speech_states.pop(other_id, None)
        self._console_speech_request_generation += 1
        self._console_speech_states[message_id] = "generating"
        self._console_speaking_message_id = message_id
        return self._console_speech_request_generation

    def _settle_console_speech_presentation(
        self,
        message_id: str,
        generation: int,
        *,
        state: str,
    ) -> bool:
        """Accept one playback-owner state for the current screen request."""
        if self._console_speech_request_generation != generation:
            return False
        current = self._console_speech_states.get(message_id)
        allowed = {
            "generating": {"playing", "stopped", "failed"},
            "playing": {"stopped", "failed"},
        }
        if state not in allowed.get(current, set()):
            return False
        self._console_speech_states[message_id] = state
        if state == "playing":
            self._console_speaking_message_id = message_id
        elif self._console_speaking_message_id == message_id:
            self._console_speaking_message_id = None
            self._console_speech_owner = None
        self._schedule_console_speech_state_sync()
        return True

    def invalidate_console_speech_context(self) -> asyncio.Task[None] | None:
        """Fence callbacks while retaining audio ownership until stop ack."""
        from tldw_chatbook.Event_Handlers.TTS_Events.tts_events import (
            TTSPlaybackEvent,
        )

        message_id = self._console_speaking_message_id
        owner = self._console_speech_owner
        active = getattr(self, "_active_console_speech", None)
        active_stop = (
            TTSPlaybackEvent("stop", active.message_id, playback_lifecycle=active)
            if active is not None and active is not owner
            else None
        )
        self._console_speech_lifetime_generation += 1
        if message_id is None:
            self._console_speech_states.clear()
            if active_stop is not None:
                return asyncio.create_task(
                    self._dispatch_console_speech_stop_event(
                        active_stop, post_first=True
                    )
                )
            return None
        generation = self._console_speech_request_generation
        store = self._ensure_console_chat_store()
        session_id = store.active_session_id
        session_epoch = store.active_session_epoch()
        lifetime_generation = self._console_speech_lifetime_generation
        pending = (message_id, generation)
        if self._console_speech_pending_stop == pending:
            return None
        self._console_speech_pending_stop = pending

        def context_is_current() -> bool:
            try:
                return bool(
                    self._ensure_console_chat_store() is store
                    and self._console_speech_lifetime_generation == lifetime_generation
                    and store.active_session_id == session_id
                    and store.active_session_epoch() == session_epoch
                )
            except Exception:
                return False

        def settle_invalidation_stop(accepted: bool) -> None:
            if self._console_speech_pending_stop != pending:
                return
            self._console_speech_pending_stop = None
            if self._console_speech_request_generation != generation:
                return
            if accepted:
                if context_is_current():
                    self._console_speech_states = {message_id: "stopped"}
                else:
                    self._console_speech_states.pop(message_id, None)
                if self._console_speech_owner is owner:
                    self._console_speech_owner = None
                if (
                    self._console_speaking_message_id == message_id
                    and self._console_speech_owner is None
                ):
                    self._console_speaking_message_id = None
            else:
                if context_is_current():
                    self._console_speech_states = {message_id: "failed"}
                else:
                    self._console_speech_states.pop(message_id, None)
                self._console_speech_owner = owner
                self._console_speaking_message_id = message_id
            self._schedule_console_speech_state_sync()

        stop_event = TTSPlaybackEvent(
            action="stop",
            message_id=message_id,
            playback_lifecycle=owner,
            outcome_callback=settle_invalidation_stop,
        )

        async def stop_owned_speech():
            if active_stop is not None:
                await asyncio.gather(
                    self._dispatch_console_speech_stop_event(
                        active_stop, post_first=True
                    ),
                    self._dispatch_console_speech_stop_event(
                        stop_event, post_first=True
                    ),
                )
            else:
                await self._dispatch_console_speech_stop_event(
                    stop_event, post_first=True
                )

        try:
            return asyncio.create_task(stop_owned_speech())
        except RuntimeError:
            stop_event.report_outcome(False)
            return None

    def reconcile_console_speech_context(self) -> None:
        """Stop playback when the active store/screen owner became stale."""
        owner = self._console_speech_owner
        if owner is not None and not owner.is_current():
            self.invalidate_console_speech_context()

    def _schedule_console_speech_state_sync(self) -> None:
        """Repaint a callback-driven state change without blocking its reporter."""
        try:
            task = asyncio.create_task(self._sync_native_console_chat_ui())
        except RuntimeError:
            return

        def _consume_result(done: asyncio.Task) -> None:
            try:
                done.result()
            except Exception:
                logger.warning("Console speech-state repaint failed")

        task.add_done_callback(_consume_result)

    async def handle_console_message_action(self, event: Button.Pressed) -> bool:
        """Route a transcript message action through the native action service.

        The dispatcher for the transcript's per-message buttons: it decodes
        the button id, then routes to the cluster that owns that action. It
        stays one method because the routing table IS the unit -- splitting
        it would relocate the switch, not remove it.

        Args:
            event: The `Button.Pressed` from a transcript message action
                button, whose id encodes `<action>-<message id>`.

        Returns:
            bool: True when the id parsed and the action was dispatched
                (the event is then stopped); False when the button is not a
                message action, leaving the event to propagate.
        """
        button_id = event.button.id or ""
        action_id = getattr(event.button, "console_action_id", None)
        message_id = getattr(event.button, "console_message_id", None)
        if not isinstance(action_id, str) or not isinstance(message_id, str):
            action_id, message_id = self._parse_console_message_action_button_id(
                button_id
            )
        if action_id is None or message_id is None:
            return False

        event.stop()
        failed_cleared = False
        for failed_id, state in tuple(self._console_speech_states.items()):
            if state == "failed":
                self._console_speech_states.pop(failed_id, None)
                failed_cleared = True
        if failed_cleared:
            self._schedule_console_speech_state_sync()
        store = self._ensure_console_chat_store()

        if action_id == "review-changes":
            # TASK-2030 (live-UAT headline defect): the ✎ summary row is a
            # display-only TOOL marker -- deliberately NOT a tree node -- so
            # `store.get_message` can NEVER resolve it, and the pre-dispatch
            # lookup below killed the row's own advertised affordance
            # ("review with `v`") with the not-found toast on every press.
            # The run id is display data already ON the rendered row:
            # resolve it from the transcript's display model, falling back
            # to the store for tree-node rows. Every other action keeps the
            # store resolution (and its failure toast) untouched.
            self._pending_console_delete_message_id = None
            run_id = self._console_change_review_run_id(store, message_id)
            if run_id is None:
                self.app_instance.notify(
                    "Console message action target no longer exists.",
                    severity="warning",
                )
                return True
            self._open_change_review(run_id)
            return True

        try:
            message = store.get_message(message_id)
        except KeyError:
            self.app_instance.notify(
                "Console message action target no longer exists.", severity="warning"
            )
            return True

        if action_id == "agent-run":
            self._pending_console_delete_message_id = None
            run_id = getattr(message.metadata, "delegated_run_id", None)
            if self._screen._agent._drill_into_console_agent_subagent(run_id or ""):
                self._screen._agent._reveal_agent_detail()
            else:
                self.app_instance.notify(
                    "This agent's run is no longer available.", severity="warning"
                )
            return True

        if action_id not in CONSOLE_DELETE_ACTION_IDS:
            self._pending_console_delete_message_id = None
        else:
            from .message_delete import handle_console_delete_action

            return await handle_console_delete_action(self, action_id, message_id)

        if action_id == "save-as":
            from .message import ConsoleSaveAsModal
            destinations = self._console_save_as_destinations(message)

            def _apply_save_as(destination: str | None) -> None:
                savers = {
                    "Note": self._save_console_message_as_note,
                    "Media": self._save_console_message_as_media,
                    "Prompt": self._save_console_message_as_prompt,
                    "Chatbook": self._save_console_message_as_chatbook,
                }
                saver = savers.get(destination or "")
                if saver is not None:
                    self.run_worker(
                        saver(message_id), exclusive=True, group="console-save-as"
                    )

            await self.push_screen(
                ConsoleSaveAsModal(
                    destinations=destinations,
                    message_role=self._console_message_role_label(message),
                    message_excerpt=self._console_message_excerpt(message),
                    ephemeral=self._console_active_session_is_ephemeral(),
                ),
                callback=_apply_save_as,
            )
            self._last_console_action = ConsoleActionResult(
                action_id=action_id,
                status="completed",
                visible_copy="Opened Save as destinations.",
            )
            return True

        if action_id == "capture-note":
            # task-32146 fix round 1: the registry decides at row-build
            # time whether this row is offered; check it again here, as
            # the regenerate image/video branches do, so a temporary
            # chat never reaches the note write whatever built the
            # button.
            note_blocked = blocked_reason(
                "capture-note",
                ephemeral=self._console_active_session_is_ephemeral(),
            )
            if note_blocked is not None:
                self.app_instance.notify(note_blocked, severity="warning")
                return True
            self.run_worker(
                self._capture_console_answer_as_note(message_id),
                exclusive=True,
                group="console-note-actions",
            )
            return True

        if action_id == "summarize-note":
            self.run_worker(
                self._summarize_console_span_as_note(message_id),
                exclusive=True,
                group="console-note-actions",
            )
            return True

        if action_id == "save-transcript-note":
            self.run_worker(
                self._save_console_transcript_as_note(message_id),
                exclusive=True,
                group="console-note-actions",
            )
            return True

        if action_id == "fork":
            eligibility = self.console_fork_eligibility(message_id)
            if not eligibility.eligible:
                self.app_instance.notify(eligibility.reason, severity="warning")
                return True

        presentation = self._console_message_presentation(message)
        result = self._console_message_action_service.dispatch(action_id, message)
        if result.clipboard_text is not None:
            result = replace(result, clipboard_text=presentation.content)
        if (
            action_id in {"edit", "continue", "speak"}
            and result.target_content is not None
        ):
            result = replace(result, target_content=presentation.content)
        if result.status == "canvas_repair_requested":
            repair = result.target_content
            if repair is None or self._prefill_canvas_repair_fn is None:
                self.app_instance.notify(
                    "Canvas repair is unavailable in this Console.", severity="warning"
                )
                return True
            try:
                applied = self._prefill_canvas_repair_fn(repair)
                if inspect.isawaitable(applied):
                    await applied
            except Exception as exc:  # noqa: BLE001 - leaving this handler ends the app
                logger.warning(
                    "Canvas repair prefill failed: {} at {}",
                    type(exc).__name__,
                    _raise_site(exc),
                )
                self.app_instance.notify(
                    "Canvas repair is unavailable in this Console.",
                    severity="warning",
                    markup=False,
                )
                return True
            self._last_console_action = replace(result, target_content=None)
            return True
        if result.status == "canvas_open_requested":
            reference = result.canvas_block_ref
            block = (
                resolve_canvas_html_block(message, reference)
                if reference is not None
                else None
            )
            if block is None or self._open_canvas_block_fn is None:
                self.app_instance.notify(
                    "That HTML block is no longer available.", severity="warning"
                )
                return True
            from ...Canvas.compiler import CanvasCompileError
            from ...Canvas.service import CanvasServiceError

            try:
                try:
                    opened = self._open_canvas_block_fn(reference, block.html)
                    if inspect.isawaitable(opened):
                        await opened
                except CanvasCompileError as exc:
                    result = canvas_compile_repair_result(
                        action_id, message, reference, exc
                    )
                    repair = result.target_content
                    if repair is None or self._prefill_canvas_repair_fn is None:
                        self.app_instance.notify(
                            "Canvas repair is unavailable in this Console.",
                            severity="warning",
                        )
                        return True
                    applied = self._prefill_canvas_repair_fn(repair)
                    if inspect.isawaitable(applied):
                        await applied
                    result = replace(result, target_content=None)
            except Exception as exc:  # noqa: BLE001 - leaving this handler ends the app
                # TASK-74633: only the service's messages are written to be shown;
                # any other may quote Canvas source.
                logger.warning(
                    "Canvas block open failed: {} at {}",
                    type(exc).__name__,
                    _raise_site(exc),
                )
                self.app_instance.notify(
                    str(exc)
                    if isinstance(exc, CanvasServiceError)
                    else "Canvas could not open that block. The chat may have "
                    "changed, or Canvas may be turned off.",
                    severity="warning",
                    markup=False,
                )
                return True
            self._last_console_action = result
            return True
        self._last_console_action = result
        if action_id == "fork" and result.status == "fork_requested":
            requested = self._request_console_chat_fork_fn(message_id)
            if inspect.isawaitable(requested):
                await requested
            return True
        if action_id == "view-original-attempt" and result.status == "completed":
            controller = self._ensure_console_chat_controller()
            original_attempt = controller.original_attempt_for_message(message_id)
            if original_attempt is None:
                self._console_original_attempt_previews.pop(message_id, None)
            elif message_id in self._console_original_attempt_previews:
                self._console_original_attempt_previews.pop(message_id, None)
            else:
                self._console_original_attempt_previews[message_id] = original_attempt
            await self._sync_native_console_chat_ui()
            return True
        if result.clipboard_text is not None:
            copy_to_clipboard = getattr(self.app_instance, "copy_to_clipboard", None)
            if callable(copy_to_clipboard):
                copy_to_clipboard(result.clipboard_text)
        if (
            action_id == "speak"
            and result.status == "completed"
            and not await self.request_console_message_speech(message.id)
        ):
            return True
        if action_id == "speak-stop" and result.status == "completed":
            # Reuses the legacy stop-button's exact plumbing (spec: "do not
            # invent a parallel audio-control path") -- safe to post
            # unconditionally, the app-level handler no-ops when nothing is
            # cached/playing for this message id.
            from tldw_chatbook.Event_Handlers.TTS_Events.tts_events import (
                TTSPlaybackEvent,
            )

            was_speaking = self._console_speaking_message_id == message.id
            stop_generation = self._console_speech_request_generation
            stop_owner = self._console_speech_owner
            active = getattr(self, "_active_console_speech", None)
            if (
                active is not None
                and active.message_id == message.id
                and not was_speaking
            ):
                stop_owner = active
            stop_pending = (message.id, stop_generation)
            if was_speaking:
                self._console_speech_pending_stop = stop_pending

            def settle_stop(accepted: bool) -> None:
                if not was_speaking:
                    return
                if self._console_speech_pending_stop != stop_pending:
                    return
                self._console_speech_pending_stop = None
                if self._console_speech_request_generation != stop_generation:
                    return
                if (
                    self._console_speech_owner is not None
                    and self._console_speech_owner is not stop_owner
                ):
                    return
                retryable_owner = bool(
                    not accepted
                    and stop_owner is not None
                    and stop_owner.state not in {"stopped", "failed"}
                    and self._console_speech_owner is stop_owner
                )
                if not retryable_owner:
                    self._console_speech_request_generation += 1
                    if self._console_speech_owner is stop_owner:
                        self._console_speech_owner = None
                    if self._console_speaking_message_id == message.id:
                        self._console_speaking_message_id = None
                self._console_speech_states[message.id] = (
                    "stopped" if accepted else "failed"
                )
                self._schedule_console_speech_state_sync()
                if accepted:
                    self.app_instance.notify(
                        result.visible_copy,
                        severity="information",
                    )

            stop_event = TTSPlaybackEvent(
                action="stop",
                message_id=message.id,
                playback_lifecycle=stop_owner,
                outcome_callback=settle_stop if was_speaking else None,
            )
            await self._dispatch_console_speech_stop_event(stop_event)
            return True
        if action_id == "edit" and result.status == "edit_requested":
            await self._open_console_message_edit_modal(
                message_id=message_id,
                content=result.target_content or "",
            )
            return True
        if action_id in {"retry", "resend"} and result.status == "completed":
            controller = self._ensure_console_chat_controller()
            # Gate BEFORE spawning: an exclusive console-run worker cancels the
            # in-flight run at creation time, before the controller's own
            # rejection can run -- the screen must refuse, like the submit path.
            target_session_id = controller.store.active_session_id
            refusal = self._generation_refusal_copy(controller, target_session_id)
            if refusal:
                self.app_instance.notify(refusal, severity="warning")
                return True
            # TASK-33661 review I2: a refused echo's resend awaits the send
            # path with no run state set yet, so a second press would pass the
            # gate above and its exclusive worker would cancel the first
            # mid-flight. Refuse while this session's resend worker is live.
            if action_id == "resend" and any(
                worker.name == "console-resend"
                and worker.group == f"console-run-{target_session_id}"
                and not worker.is_finished
                for worker in self._screen.workers
            ):
                self.app_instance.notify(
                    "Resend is already in progress.", severity="warning"
                )
                return True
            if action_id == "resend":
                self.run_worker(
                    self._resend_console_turn(controller, message_id),
                    name="console-resend",
                    exclusive=True,
                    group=f"console-run-{target_session_id}",
                )
                return True
            self.run_worker(
                self._retry_console_message(controller, message_id),
                exclusive=True,
                group=f"console-run-{target_session_id}",
            )
            return True
        if action_id == "regenerate" and result.status == "wip":
            if message.generation_metadata:
                # A generation message's regenerate ALWAYS appends one new
                # image variant -- never an LLM text sibling -- so it skips
                # the controller/run-state gate entirely (that gate exists
                # for chat runs; image generation has its own in-flight
                # guard, checked inside this call).
                #
                # F5 follow-up (task-9 review): this is a fourth door onto
                # the same disk-writing sink /generate-image's dispatch
                # gate covers -- it calls `run_generation_batch` directly
                # and never passes through `_dispatch_console_command`, so
                # it needs its own check against the same registry entry.
                image_blocked = blocked_reason(
                    GENERATE_IMAGE_COMMAND_HANDLER_ID,
                    ephemeral=self._console_active_session_is_ephemeral(),
                )
                if image_blocked is not None:
                    self.app_instance.notify(image_blocked, severity="warning")
                    return True
                await self._regenerate_console_generation_variant(message_id)
                return True
            if getattr(message, "video_metadata", None) is not None:
                # task-3401.5: a video message's regenerate rebuilds the
                # request from the persisted video facts and appends a NEW
                # video message (there are no variants to swap). Same
                # ephemeral gate as /generate-video's command path.
                video_blocked = blocked_reason(
                    GENERATE_VIDEO_COMMAND_HANDLER_ID,
                    ephemeral=self._console_active_session_is_ephemeral(),
                )
                if video_blocked is not None:
                    self.app_instance.notify(video_blocked, severity="warning")
                    return True
                await self._regenerate_console_video_message(message_id)
                return True
            controller = self._ensure_console_chat_controller()
            target_session_id = controller.store.active_session_id
            refusal = self._generation_refusal_copy(controller, target_session_id)
            if refusal:
                self.app_instance.notify(refusal, severity="warning")
                return True
            self.run_worker(
                self._regenerate_console_message(controller, message_id),
                exclusive=True,
                group=f"console-run-{target_session_id}",
            )
            return True
        if (
            action_id in {"variant-previous", "variant-next"}
            and result.status == "completed"
        ):
            landed_sibling_id: str | None = None
            if message.generation_metadata:
                self._select_console_generation_variant(message, direction=action_id)
            else:
                landed_sibling_id = self._select_console_message_variant(
                    message_id, direction=action_id
                )
            # task-501: keep the selection (and its action row) on the swapped
            # sibling so repeated `<`/`>` presses work without re-clicking the
            # row. The post-swipe view reaches the transcript asynchronously
            # (possibly coalesced), so hand the target off as a PENDING
            # selection the transcript applies at ingest time -- selecting
            # eagerly here would either miss its membership guard or be
            # cleared by reconciliation against the stale set. Other
            # selection-clearing actions ("continue" etc.) are untouched.
            if landed_sibling_id is not None:
                # Held on the screen (remount-proof); the sync below transfers
                # it onto whichever transcript instance receives the push.
                self._pending_console_swipe_selection = landed_sibling_id
            await self._sync_native_console_chat_ui()
            return True
        if action_id == "keep" and result.status == "completed":
            self._keep_console_generation_variant(message)
            await self._sync_native_console_chat_ui()
            self.app_instance.notify(result.visible_copy, severity="information")
            return True
        if (
            action_id in {"feedback-up", "feedback-down"}
            and result.status == "completed"
        ):
            feedback = "up" if action_id == "feedback-up" else "down"
            try:
                kept = store.set_message_feedback(message_id, feedback).feedback
            except ValueError as exc:
                self.app_instance.notify(str(exc), severity="warning")
                return True
            except (CharactersRAGDBError, sqlite3.Error) as exc:
                logger.warning(f"Console rating was not saved: {type(exc).__name__}")
                kept = None
            if kept != feedback:  # the database refused the write
                self.app_instance.notify("Could not save the rating.", severity="error")
                return True
            await self._sync_native_console_chat_ui()
            self.app_instance.notify(result.visible_copy, severity="information")
            return True
        if action_id == "toggle-image-view" and result.status == "completed":
            self._handle_console_toggle_image_view(message_id)
            await self._sync_native_console_chat_ui()
            return True
        if action_id == "save-image" and result.status == "completed":
            self.run_worker(
                self._save_console_message_image(message_id),
                exclusive=True,
                group="console-save-image",
            )
            return True
        if action_id == "video-play" and result.status == "completed":
            await self._play_console_video(message_id)
            return True
        if action_id == "video-save-copy" and result.status == "completed":
            self.run_worker(
                self._save_console_video_copy(message_id),
                exclusive=True,
                group="console-save-video",
            )
            return True
        if action_id == "continue" and result.status == "continue_requested":
            controller = self._ensure_console_chat_controller()
            target_session_id = controller.store.active_session_id
            refusal = self._generation_refusal_copy(controller, target_session_id)
            if refusal:
                self.app_instance.notify(refusal, severity="warning")
                return True
            self.run_worker(
                self._continue_console_message(controller, message_id),
                exclusive=True,
                group=f"console-run-{target_session_id}",
            )
            return True
        severity = "information" if result.status in {"completed", "wip"} else "warning"
        self.app_instance.notify(result.visible_copy, severity=severity)
        return True

    def console_fork_eligibility(self, message_id: str) -> ConsoleForkEligibility:
        """Return the store-owned frozen eligibility for one rendered boundary."""
        try:
            return self._ensure_console_chat_store().fork_eligibility(message_id)
        except (KeyError, ValueError):
            return ConsoleForkEligibility(False, "Message is not forkable.")

    def sync_selected_fork_eligibility(
        self, transcript: Any
    ) -> tuple[str | None, ConsoleForkEligibility | None]:
        """Push the selected row's current fork eligibility into a transcript."""
        selected_id = transcript.selected_message_id
        eligibility = (
            self.console_fork_eligibility(selected_id)
            if selected_id is not None
            else None
        )
        if selected_id is not None:
            transcript.set_fork_eligibilities({selected_id: eligibility})
        self._sync_delete_confirmation(transcript)
        return selected_id, eligibility

    def _sync_delete_confirmation(self, transcript: Any) -> None:
        """Show, refresh or clear the transcript's row-scoped delete confirmation.

        With no delete armed here and none shown on ``transcript`` there is
        nothing to sync -- every sync before the first Delete -- so the
        confirmation helpers are imported only once there is.

        Args:
            transcript: The ``ConsoleTranscript`` (or a test double) to update.
        """
        if (
            self._console_delete_scope is None
            and getattr(transcript, "_delete_scope", None) is None
        ):
            return
        from ...Widgets.Console.console_transcript_delete_confirmation import (
            show_delete_confirmation,
        )
        from .message_delete import pending_delete_scope

        show_delete_confirmation(transcript, pending_delete_scope(self))

    @property
    def console_pending_delete_copy(self) -> str:
        """Inspector copy for the pending, row-scoped delete confirmation."""
        from .message_delete import pending_delete_copy

        return pending_delete_copy(self)

    def _console_message_presentation(
        self, message: ConsoleChatMessage
    ) -> ConsoleMessagePresentation:
        """Delegate to the screen-owned active-session presentation resolver."""
        return self._screen._console_message_presentation(message)

    def _console_message_role_label(self, message: ConsoleChatMessage) -> str:
        """Return a user-facing role label for a Console transcript message."""
        return self._console_message_presentation(message).speaker_label

    def _console_message_content(self, message: ConsoleChatMessage) -> str:
        """Return the currently visible content for a Console transcript message."""
        return self._console_message_presentation(message).content

    def _console_message_excerpt(
        self,
        message: ConsoleChatMessage,
        *,
        max_length: int = 120,
    ) -> str:
        """Return a single-line excerpt for selected-message context surfaces."""
        normalized = " ".join(self._console_message_content(message).split())
        if len(normalized) <= max_length:
            return normalized
        return f"{normalized[: max(0, max_length - 1)].rstrip()}…"

    def _console_save_as_destinations(self, message: Any) -> list[Any]:
        """Return Save-as destinations available in the current app runtime.

        A temporary session blocks every destination outright: the write
        itself is the problem, so service readiness is moot and is never
        even checked in that case.
        """
        available_destinations: set[str] = set()
        unavailable_reasons: dict[str, str] = {}

        if self._console_active_session_is_ephemeral():
            # F4 (task-9 review): `blocked_reason` returns `str | None`;
            # every label above has a registry entry today, so this is
            # never None in practice, but `unavailable_reasons` is typed
            # `dict[str, str]` -- fall back to a generic sentence instead
            # of silently letting a future registry-key drift surface the
            # literal string "None" on the modal.
            for label in ("Chatbook", "Note", "Media", "Prompt"):
                unavailable_reasons[label] = (
                    blocked_reason(f"save-as-{label.lower()}", ephemeral=True)
                    or "Not available in a temporary chat."
                )
            return ConsoleMessageActionService(
                available_save_destinations=set(),
                unavailable_save_reasons=unavailable_reasons,
            ).save_as_destinations(message)

        notes_scope_service = getattr(self.app_instance, "notes_scope_service", None)
        if callable(getattr(notes_scope_service, "save_note", None)):
            available_destinations.add("Note")
        else:
            unavailable_reasons["Note"] = "Notes service is not ready in this session."

        media_db = getattr(self.app_instance, "media_db", None)
        if callable(getattr(media_db, "add_media_with_keywords", None)):
            available_destinations.add("Media")
        else:
            unavailable_reasons["Media"] = "Media library is not ready in this session."

        prompts_db = getattr(self.app_instance, "prompts_db", None)
        if callable(getattr(prompts_db, "add_prompt", None)):
            available_destinations.add("Prompt")
        else:
            unavailable_reasons["Prompt"] = (
                "Prompts service is not ready in this session."
            )

        chatbook_service = getattr(self.app_instance, "local_chatbook_service", None)
        if not callable(getattr(chatbook_service, "create_chatbook", None)):
            unavailable_reasons["Chatbook"] = (
                "Chatbook artifacts service is not ready in this session."
            )
        elif not ConsoleMessageActionService._is_assistant_message(message):
            unavailable_reasons["Chatbook"] = (
                "Only assistant responses can be saved as Chatbook artifacts."
            )
        else:
            available_destinations.add("Chatbook")

        return ConsoleMessageActionService(
            available_save_destinations=available_destinations,
            unavailable_save_reasons=unavailable_reasons,
        ).save_as_destinations(message)

    async def _save_console_message_image(self, message_id: str) -> None:
        """Write the selected message's attachments to disk.

        In-memory bytes are used first; any attachment still dataless (e.g.
        a metadata-only entry left by screen-state restore) falls back to
        one batched DB fetch -- the legacy `messages.image_data` column for
        position 0, `get_attachments_for_messages` for positions >= 1 --
        per the HARD interface contract split addressing.
        """
        from tldw_chatbook.Backup_Recovery.participants import run_finite_local_worker
        import mimetypes as _mimetypes
        from datetime import datetime as _datetime

        store = self._ensure_console_chat_store()
        try:
            message = store.get_message(message_id)
        except KeyError:
            self.app_instance.notify(
                "Console message no longer exists.", severity="warning"
            )
            return

        attachments = list(message.attachments)
        if not attachments and (
            message.image_data is not None or message.persisted_message_id is not None
        ):
            # Legacy/raw-constructed messages may carry the scalar image
            # fields without a populated attachments tuple; synthesize a
            # position-0 entry so the fallback below still covers them.
            attachments = [
                MessageAttachment(
                    data=message.image_data,
                    mime_type=message.image_mime_type or "image/png",
                    display_name=message.attachment_label or "",
                    position=0,
                )
            ]

        missing_positions = any(a.data is None for a in attachments)
        if missing_positions and message.persisted_message_id is not None:
            db = getattr(self.app_instance, "chachanotes_db", None)
            persisted_message_id = message.persisted_message_id

            def _fetch_persisted_attachment_data() -> dict[
                int, tuple[Any, Optional[str], Optional[str]]
            ]:
                fetched: dict[int, tuple[Any, Optional[str], Optional[str]]] = {}
                try:
                    row = (
                        db.get_message_by_id(persisted_message_id)
                        if db is not None
                        else None
                    )
                except Exception:
                    logger.opt(exception=True).warning(
                        "Console save-image DB fallback lookup failed."
                    )
                    row = None
                if row and row.get("image_data") is not None:
                    fetched[0] = (
                        row["image_data"],
                        row.get("image_mime_type"),
                        row.get("attachment_display_name"),
                    )
                getter = getattr(db, "get_attachments_for_messages", None)
                if callable(getter):
                    try:
                        batch = getter([persisted_message_id])
                    except Exception:
                        logger.opt(exception=True).warning(
                            "Console save-image attachment batch fetch failed."
                        )
                        batch = None
                    if isinstance(batch, dict):
                        for row_dict in batch.get(persisted_message_id, []) or []:
                            position = int(row_dict.get("position", 0))
                            fetched[position] = (
                                row_dict.get("data"),
                                row_dict.get("mime_type"),
                                row_dict.get("display_name"),
                            )
                return fetched

            fetched = await asyncio.to_thread(
                run_finite_local_worker, _fetch_persisted_attachment_data
            )
            if fetched:
                attachments = [
                    replace(
                        attachment,
                        data=fetched[attachment.position][0],
                        mime_type=fetched[attachment.position][1]
                        or attachment.mime_type,
                        display_name=fetched[attachment.position][2]
                        or attachment.display_name,
                    )
                    if attachment.data is None and attachment.position in fetched
                    else attachment
                    for attachment in attachments
                ]

        saveable = [a for a in attachments if a.data is not None]
        has_files = any(not a.is_image for a in saveable)
        if len(saveable) != len(attachments) or not saveable:
            self.app_instance.notify(
                "The complete attachment data is unavailable for this message.",
                severity="warning",
            )
            return

        def _write_images_to_disk() -> tuple[list[Path], Path]:
            from tldw_chatbook.Utils.path_validation import validate_path_simple

            save_location = validate_path_simple(
                os.path.expanduser(
                    get_cli_setting("chat.images", "save_location", "~/Downloads")
                )
            )
            save_location.mkdir(parents=True, exist_ok=True)
            base_name = f"console_image_{_datetime.now().strftime('%Y%m%d_%H%M%S')}"
            written: list[Path] = []
            from tldw_chatbook.Chat.attachment_metadata import portable_name

            for attachment in saveable:
                extension = (
                    _mimetypes.guess_extension(attachment.mime_type or "image/png")
                    or ".bin"
                )
                name = attachment.display_name
                if not name or not portable_name(name):
                    name = f"{base_name}{extension}"
                target = save_location / name
                stem, suffix = target.stem, target.suffix
                counter = 0
                while True:
                    try:
                        output = target.open("xb")
                    except FileExistsError:
                        counter += 1
                        target = save_location / f"{stem}_{counter}{suffix}"
                        continue
                    with output:
                        output.write(attachment.data)
                    break
                written.append(target)
            return written, save_location

        try:
            written, save_location = await asyncio.to_thread(_write_images_to_disk)
        except Exception as exc:
            logger.opt(exception=True).warning("Console save-image write failed.")
            self.app_instance.notify(
                f"Could not save attachment: {escape_markup(str(exc))}",
                severity="error",
            )
            return
        if len(written) == 1:
            kind = "File" if has_files else "Image"
            self.app_instance.notify(f"{kind} saved to {escape_markup(str(written[0]))}")
        else:
            kind = "attachments" if has_files else "images"
            self.app_instance.notify(
                f"Saved {len(written)} {kind} to {escape_markup(str(save_location))}"
            )

    async def save_console_selection_note(
        self, title: str, content: str, conversation_id: str | None = None
    ) -> str | None:
        """Save selected text through local Notes authority on a finite worker.

        Args:
            title: Derived note title.
            content: Full selected text with captured source provenance.
            conversation_id: Saved conversation the text came from, if any.

        Returns:
            The exact created note ID, or None when Notes is unavailable.
        """
        service = getattr(self.app_instance, "notes_scope_service", None)
        if service is None or not callable(getattr(service, "save_note", None)):
            return None
        user_id = self._console_notes_owner_id()
        local = service.local_notes_service
        template = getattr(local, "unified_db_template", None)
        expected_path = getattr(template, "db_path_str", None)
        expected_database = getattr(local, "_db_instances", {}).get(user_id)

        def save_local():
            from ...DB.base_db import operation_owned_connection

            # A first-use route opens its initial handle before the operation
            # context can observe it. Only that newly created route's worker
            # handle needs explicit retirement; borrowed handles stay borrowed.
            previous = getattr(local, "_db_instances", {}).get(user_id)
            database = local.notes_db(user_id)
            try:
                with (
                    operation_owned_connection(database),
                    local.bound_notes_db(user_id, database),
                ):
                    if (
                        service.local_notes_service is not local
                        or getattr(local, "unified_db_template", None) is not template
                        or (
                            expected_path is not None
                            and getattr(database, "db_path_str", None) != expected_path
                        )
                        or (
                            expected_database is not None
                            and database is not expected_database
                        )
                    ):
                        return None
                    result = service.save_note(
                        scope=ScopeType.LOCAL_NOTE.value,
                        title=title,
                        content=content,
                        user_id=user_id,
                        keywords=console_note_provenance_keywords(
                            conversation_id=conversation_id, message_id=None
                        ),
                    )
                    return (
                        asyncio.run(result) if inspect.isawaitable(result) else result
                    )
            finally:
                if previous is not database and not database.is_memory_db:
                    database.close()

        result = await asyncio.to_thread(save_local)
        note_id = result.get("id") if isinstance(result, Mapping) else result
        if not isinstance(note_id, str) or not note_id:
            return None
        from . import outputs_section

        outputs_section.request_refresh(self._screen)
        return note_id

    def open_console_selection_note(
        self, note_id: str, *, destination_current: Callable[[], bool] | None = None
    ) -> bool:
        """Request Library navigation to an already-created note.

        Args:
            note_id: Exact identifier returned by Notes creation.
            destination_current: Captured authority check for dispatch and retry.

        Returns:
            Whether the navigation request was accepted for dispatch.
        """
        from ...Constants import LIBRARY_NAV_CONTEXT_NOTE_ID, TAB_LIBRARY
        from ..Navigation.main_navigation import NavigateToScreen

        store = self._ensure_console_chat_store()
        source_session_id = store.active_session_id

        def source_is_current() -> bool:
            return (
                store.active_session_id == source_session_id
                and self._screen.is_mounted
                and self._screen.app.screen is self._screen
                and (destination_current is None or destination_current())
            )

        async def offer_if_current() -> None:
            if source_is_current():
                if destination_current is None:
                    await self._offer_captured_note_handoff(note_id)
                else:
                    await self._offer_captured_note_handoff(
                        note_id, current=source_is_current
                    )

        def completed(succeeded: bool) -> None:
            if succeeded:
                return
            self.app_instance.notify(
                f"Note saved ({escape_markup(note_id)}), but it could not be opened.",
                severity="warning",
            )
            if source_is_current():
                self.run_worker(
                    offer_if_current(),
                    group="console-selection-note-open",
                    exclusive=True,
                    exit_on_error=False,
                )

        return bool(
            self.app_instance.post_message(
                NavigateToScreen(
                    TAB_LIBRARY,
                    {LIBRARY_NAV_CONTEXT_NOTE_ID: note_id},
                    on_completion=completed,
                    is_current=(
                        source_is_current if destination_current is not None else None
                    ),
                )
            )
        )

    def _console_notes_owner_id(self) -> str:
        """Return the identity every Console note write is saved under.

        ``user_id`` becomes the row's ``client_id`` -- the author id sync
        attribution and optimistic locking read -- and the key under which
        ``Notes_Library`` caches one DB connection. It is NOT a
        visibility filter: the ``notes`` table has no owner column and
        ``list_notes`` has no owner clause, so Library ▸ Notes lists every
        note whatever id wrote it. ``_save_console_message_as_note`` used to
        pass ``current_user``, which nothing in the tree sets, so its notes
        carried the literal "default_user" as author and each write opened a
        second cached connection to the same file. task-32146 hoisted the
        one resolution here for all three Console note writers (fix round 1
        corrected this docstring: those notes were never invisible).
        """
        return getattr(self.app_instance, "notes_user_id", None) or "default_user"

    async def _capture_console_answer_as_note(self, message_id: str) -> None:
        """Capture one finished assistant answer as a Local Note (task-32146).

        The reverse of "Use in Console": the note is titled by the answer's
        own first line, carries the answer verbatim, and records the
        conversation and message it came from as keywords (AC#2). No LLM
        call and no clipboard -- unlike the two TASK-31759 span actions,
        this is a straight copy of one row.

        Args:
            message_id: Console transcript message to capture.
        """
        try:
            message = self._ensure_console_chat_store().get_message(message_id)
        except KeyError:
            self.app_instance.notify(
                "Console message action target no longer exists.",
                severity="warning",
            )
            return

        content = self._console_message_content(message)
        note_id = await self._write_console_note(
            title=console_answer_note_title(content),
            content=content,
            keywords=self._console_message_note_keywords(message_id),
            action_id="capture-note",
            saved_copy="Saved answer as Note.",
            target_message_id=message_id,
            target_content=content,
        )
        # A note that landed without a known id gets no receipt rather than
        # a hand-off that cannot resolve.
        if note_id is not None:
            await self._offer_captured_note_handoff(note_id)

    async def _offer_captured_note_handoff(
        self, note_id: str, *, current: Callable[[], bool] | None = None
    ) -> None:
        """Offer the receipt that lands on the note just captured.

        Uses the same ``LIBRARY_NAV_CONTEXT_NOTE_ID`` deep link Home's
        resume-latest control posts, so the Library notes editor opens on
        this note with its entry focus armed.

        Args:
            note_id: Id of the note created by the capture.
            current: Optional source guard for confirming and dispatching a retry.
        """
        from ...Constants import LIBRARY_NAV_CONTEXT_NOTE_ID, TAB_LIBRARY
        from ...Widgets.confirmation_dialog import ConfirmationDialog
        from ..Navigation.main_navigation import NavigateToScreen

        def report_retry(succeeded: bool) -> None:
            if not succeeded:
                self.app_instance.notify(
                    f"Note saved ({escape_markup(note_id)}). Open it in Library > Notes.",
                    severity="warning",
                )

        def _open_note(confirmed: bool | None) -> None:
            if not confirmed:
                return
            if current is not None and not current():
                report_retry(False)
                return
            request = NavigateToScreen(
                TAB_LIBRARY,
                {LIBRARY_NAV_CONTEXT_NOTE_ID: note_id},
                is_current=current,
                on_completion=report_retry if current is not None else None,
            )
            if not self.app_instance.post_message(request) and current is not None:
                request.report_completion(False)

        await self.push_screen(
            ConfirmationDialog(
                title="Saved to Notes",
                message="The note was saved in Library ▸ Notes.",
                confirm_label="Open note",
                cancel_label="Stay in Console",
            ),
            callback=_open_note,
        )

    async def _save_console_message_as_note(self, message_id: str) -> None:
        """Persist one selected Console message as a local Note."""
        notes_scope_service = getattr(self.app_instance, "notes_scope_service", None)
        save_note = getattr(notes_scope_service, "save_note", None)
        if not callable(save_note):
            self.app_instance.notify(
                "Save as Note is unavailable: Notes service is not ready.",
                severity="warning",
            )
            return

        try:
            message = self._ensure_console_chat_store().get_message(message_id)
        except KeyError:
            self.app_instance.notify(
                "Console message action target no longer exists.",
                severity="warning",
            )
            return

        content = self._console_message_content(message)
        chat_title, conversation_id, saved_id = self._console_message_source(message_id)
        title = derive_console_save_title(chat_title)
        try:
            result = save_note(
                scope=ScopeType.LOCAL_NOTE.value,
                title=title,
                content=content,
                note_id=None,
                version=None,
                # task-32146: was `current_user`, which nothing in the tree
                # sets -- every note this path saved carried the literal
                # "default_user" as its author id (sync attribution /
                # locking identity) and opened a second cached connection.
                # Never a visibility problem; see _console_notes_owner_id.
                user_id=self._console_notes_owner_id(),
                workspace_id=None,
                keywords=console_note_provenance_keywords(
                    conversation_id=conversation_id, message_id=saved_id
                ),
            )
            if inspect.isawaitable(result):
                result = await result
        except Exception as exc:
            logger.opt(exception=True).warning("Console save-as Note failed.")
            self.app_instance.notify(f"Save as Note failed: {exc}", severity="error")
            return
        if not result:
            self.app_instance.notify("Save as Note failed.", severity="error")
            return
        self._last_console_action = ConsoleActionResult(
            action_id="save-as-note",
            status="completed",
            visible_copy="Saved message as Note.",
            target_message_id=message_id,
            target_content=content,
        )
        # FB-07 (TASK-2154.17): success confirmations read as success.
        self.app_instance.notify("Saved message as Note.", severity="success")
        from . import outputs_section

        outputs_section.request_refresh(self._screen)

    async def _write_console_note(
        self,
        *,
        title: str,
        content: str,
        keywords: list[str],
        action_id: str,
        saved_copy: str,
        target_message_id: str | None = None,
        target_content: str | None = None,
    ) -> str | None:
        """Write one local Note through the notes seam; notify either way.

        The one save/notify tail behind the TASK-31759 span actions and
        task-32146's capture (fix round 1 folded capture's own copy of it
        in here): service lookup, ``save_note``, the failure toasts, and
        the ``_last_console_action`` receipt.

        Returns:
            The created note's id when the service reports one (it returns
            the created row whenever keywords are supplied), else ``None``
            -- for an unavailable service, a failed write, or a result
            carrying no id.
        """
        notes_scope_service = getattr(self.app_instance, "notes_scope_service", None)
        save_note = getattr(notes_scope_service, "save_note", None)
        if not callable(save_note):
            self.app_instance.notify(
                "Saving as a Note is unavailable: Notes service is not ready.",
                severity="warning",
            )
            return None
        try:
            result = save_note(
                scope=ScopeType.LOCAL_NOTE.value,
                title=title,
                content=content,
                note_id=None,
                version=None,
                # TASK-31759 review, corrected by task-32146 fix round 1:
                # the configured notes identity, NOT current_user (which
                # nothing sets). The id is the row's author/client_id and
                # the per-connection cache key -- not a visibility filter;
                # see _console_notes_owner_id.
                user_id=self._console_notes_owner_id(),
                workspace_id=None,
                keywords=keywords,
            )
            if inspect.isawaitable(result):
                result = await result
        except Exception as exc:
            logger.opt(exception=True).warning("Console note action failed.")
            self.app_instance.notify(
                f"Saving as a Note failed: {escape_markup(str(exc))}",
                severity="error",
            )
            return None
        if not result:
            self.app_instance.notify("Saving as a Note failed.", severity="error")
            return None
        self._last_console_action = ConsoleActionResult(
            action_id=action_id,
            status="completed",
            visible_copy=saved_copy,
            target_message_id=target_message_id,
            target_content=target_content,
        )
        self.app_instance.notify(saved_copy, severity="success")
        from . import outputs_section

        outputs_section.request_refresh(self._screen)
        note_id = result.get("id") if isinstance(result, Mapping) else None
        return note_id if isinstance(note_id, str) and note_id else None

    def _console_message_source(
        self, message_id: str
    ) -> tuple[str, str | None, str | None]:
        """Return the chat title, conversation id and saved id behind a message.

        The one definition of where a saved copy came from. The chat is the
        session that owns the message, never the active one, which the user
        may have switched. Call before the first ``await`` of a save. An id
        is None when not saved; an unknown message has no title or ids.
        """
        store = self._ensure_console_chat_store()
        try:
            persisted_message_id = store.get_message(message_id).persisted_message_id
            session_id = store.session_id_for_message(message_id)
        except KeyError:
            return "", None, None
        session = next((s for s in store.sessions() if s.id == session_id), None)
        return (
            str(getattr(session, "title", "") or "").strip(),
            getattr(session, "persisted_conversation_id", None),
            persisted_message_id,
        )

    def _console_message_note_keywords(self, message_id: str) -> list[str]:
        """Return the provenance keywords for a note made from one message."""
        _title, conversation_id, saved_id = self._console_message_source(message_id)
        return console_note_provenance_keywords(
            conversation_id=conversation_id, message_id=saved_id
        )

    def _save_console_note_draft(
        self,
        draft: "ConsoleNoteDraft",
        *,
        action_id: str,
        saved_copy: str,
        keywords: list[str],
    ) -> None:
        """Persist a controller-built note draft on the note worker group.

        Shared entry of the TASK-31759 More-menu note actions: the draft
        already carries title/content (and its provenance header);
        ``keywords`` record the source chat captured when the action began.
        """
        self.run_worker(
            self._write_console_note(
                title=draft.title,
                content=draft.content,
                keywords=keywords,
                action_id=action_id,
                saved_copy=saved_copy,
            ),
            exclusive=True,
            group="console-note-actions",
        )

    async def _summarize_console_span_as_note(self, message_id: str) -> None:
        """Summarize the active-path span up to message_id into a Note.

        The controller call is stateless with respect to compaction: no
        attempt ledger, no branch memory, and the /rewind context summary
        boundary is never moved (TASK-31759).
        """
        controller = self._console_chat_controller
        if controller is None:
            self.app_instance.notify(
                "Summarization is unavailable: Console is not ready.",
                severity="warning",
            )
            return
        keywords = self._console_message_note_keywords(message_id)
        draft = await controller.summarize_span_as_note(message_id)
        if isinstance(draft, ConsoleSubmitResult):
            self.app_instance.notify(
                draft.visible_copy or "Summarization was blocked.", severity="warning"
            )
            return
        self._save_console_note_draft(
            draft,
            action_id="summarize-note",
            saved_copy="Saved summary as Note.",
            keywords=keywords,
        )

    async def _save_console_transcript_as_note(self, message_id: str) -> None:
        """Save the formatted active-path span up to message_id as a Note."""
        controller = self._console_chat_controller
        if controller is None:
            self.app_instance.notify(
                "Saving as a Note is unavailable: Console is not ready.",
                severity="warning",
            )
            return
        draft = controller.build_transcript_note(message_id)
        if isinstance(draft, ConsoleSubmitResult):
            self.app_instance.notify(
                draft.visible_copy or "Saving the transcript was blocked.",
                severity="warning",
            )
            return
        self._save_console_note_draft(
            draft,
            action_id="save-transcript-note",
            saved_copy="Saved transcript as Note.",
            keywords=self._console_message_note_keywords(message_id),
        )

    async def _save_console_message_as_media(self, message_id: str) -> None:
        """Persist one selected Console message as a Library media item."""
        media_db = getattr(self.app_instance, "media_db", None)
        add_media = getattr(media_db, "add_media_with_keywords", None)
        if not callable(add_media):
            self.app_instance.notify(
                "Save as Media is unavailable: Media library is not ready.",
                severity="warning",
            )
            return

        try:
            message = self._ensure_console_chat_store().get_message(message_id)
        except KeyError:
            self.app_instance.notify(
                "Console message action target no longer exists.",
                severity="warning",
            )
            return

        content = self._console_message_content(message)
        title = derive_console_save_title(
            self._console_message_source(message_id)[0],
            role_label=self._console_message_role_label(message),
        )
        try:
            media_id, _media_uuid, save_message = add_media(
                title=title,
                media_type="plaintext",
                content=content,
                keywords=["console"],
            )
        except Exception as exc:
            logger.opt(exception=True).warning("Console save-as Media failed.")
            self.app_instance.notify(f"Save as Media failed: {exc}", severity="error")
            return
        if media_id is None:
            self.app_instance.notify(
                f"Save as Media failed: {save_message or 'no media record was created.'}",
                severity="error",
            )
            return
        self._last_console_action = ConsoleActionResult(
            action_id="save-as-media",
            status="completed",
            visible_copy="Saved message as Media.",
            target_message_id=message_id,
            target_content=content,
        )
        self.app_instance.notify(
            "Saved message as Media. It appears under Library ▸ Media.",
            severity="success",
        )

    async def _save_console_message_as_prompt(self, message_id: str) -> None:
        """Persist one selected Console message as a prompt in the Prompts library."""
        prompts_db = getattr(self.app_instance, "prompts_db", None)
        add_prompt = getattr(prompts_db, "add_prompt", None)
        if not callable(add_prompt):
            self.app_instance.notify(
                "Save as Prompt is unavailable: Prompts service is not ready.",
                severity="warning",
            )
            return

        try:
            message = self._ensure_console_chat_store().get_message(message_id)
        except KeyError:
            self.app_instance.notify(
                "Console message action target no longer exists.",
                severity="warning",
            )
            return

        from tldw_chatbook.DB.Prompts_DB import ConflictError

        content = self._console_message_content(message)
        conversation_title = self._console_message_source(message_id)[0]
        base_name = derive_console_save_title(conversation_title)
        details = (
            f"Saved from Console conversation: {conversation_title}."
            if conversation_title
            else "Saved from a Console conversation."
        )
        prompt_id = None
        saved_name = base_name
        try:
            for attempt in range(1, 10):
                saved_name = base_name if attempt == 1 else f"{base_name} ({attempt})"
                try:
                    prompt_id, _prompt_uuid, save_message = add_prompt(
                        name=saved_name,
                        author="Console",
                        details=details,
                        system_prompt=content,
                        keywords=["console"],
                        overwrite=False,
                    )
                except ConflictError:
                    continue
                if prompt_id is not None and "soft-deleted" in str(save_message or ""):
                    # Name collides with a soft-deleted prompt: nothing was
                    # saved, so keep probing suffixed names.
                    prompt_id = None
                    continue
                break
        except Exception as exc:
            logger.opt(exception=True).warning("Console save-as Prompt failed.")
            self.app_instance.notify(f"Save as Prompt failed: {exc}", severity="error")
            return
        if prompt_id is None:
            self.app_instance.notify(
                "Save as Prompt failed: a prompt with this name already exists.",
                severity="error",
            )
            return
        self._last_console_action = ConsoleActionResult(
            action_id="save-as-prompt",
            status="completed",
            visible_copy="Saved message as Prompt.",
            target_message_id=message_id,
            target_content=content,
        )
        self.app_instance.notify(
            f"Saved message as Prompt '{saved_name}' in the local Prompts library.",
            severity="success",
        )

    async def _save_console_message_as_chatbook(self, message_id: str) -> None:
        """Register one selected assistant message as a Chatbook artifact."""
        chatbook_service = getattr(self.app_instance, "local_chatbook_service", None)
        create_chatbook = getattr(chatbook_service, "create_chatbook", None)
        if not callable(create_chatbook):
            self.app_instance.notify(
                "Save as Chatbook is unavailable: Chatbook artifacts service is not ready.",
                severity="warning",
            )
            return

        try:
            message = self._ensure_console_chat_store().get_message(message_id)
        except KeyError:
            self.app_instance.notify(
                "Console message action target no longer exists.",
                severity="warning",
            )
            return

        if not ConsoleMessageActionService._is_assistant_message(message):
            self.app_instance.notify(
                "Only assistant responses can be saved as Chatbook artifacts.",
                severity="warning",
            )
            return

        content = self._console_message_content(message)
        provider: str | None = None
        model: str | None = None
        try:
            provider, model, _settings = self._active_console_provider_model_display()
        except Exception:
            logger.opt(exception=True).debug(
                "Console save-as Chatbook could not resolve provider/model context."
            )
        chat_title, conversation_id, saved_id = self._console_message_source(message_id)
        payload = console_chatbook_artifact_payload(
            title=derive_console_save_title(chat_title),
            message_text=content,
            message_role=self._console_message_role_label(message),
            conversation_id=conversation_id,
            message_id=saved_id,
            provider=provider,
            model=model,
        )
        coordinator = getattr(
            self.app_instance,
            "citation_artifact_ownership_coordinator",
            None,
        )
        owner_request = resolve_console_artifact_owner_request(
            coordinator=coordinator,
            persisted_message_id=message.persisted_message_id,
            message_text=content,
        )
        if owner_request is not None:
            payload["provenance_owner_request"] = owner_request
        try:
            result = create_chatbook(**payload)
            if inspect.isawaitable(result):
                await result
            if owner_request is not None and coordinator is not None:
                try:
                    from tldw_chatbook.Backup_Recovery.participants import (
                        run_finite_local_worker,
                    )

                    await asyncio.to_thread(
                        run_finite_local_worker, coordinator.reconcile_pending, limit=1
                    )
                except Exception:
                    logger.warning(
                        "Citation artifact reconciliation deferred: "
                        "artifact_reconciliation_failed"
                    )
        except Exception as exc:
            logger.opt(exception=True).warning("Console save-as Chatbook failed.")
            self.app_instance.notify(
                f"Save as Chatbook failed: {exc}", severity="error"
            )
            return
        self._last_console_action = ConsoleActionResult(
            action_id="save-as-chatbook",
            status="completed",
            visible_copy="Saved message as Chatbook artifact.",
            target_message_id=message_id,
            target_content=content,
        )
        self.app_instance.notify(
            "Saved message as a Chatbook artifact. It appears under Artifacts.",
            # FB-07 (TASK-2154) moved every Save-as confirmation to "success";
            # Chatbook was missed and kept "information" for four days because
            # the test that pinned all four destinations called a seam
            # decomposition wave 3 had already moved, so it never ran
            # (task-14920).
            severity="success",
        )
        from . import outputs_section

        outputs_section.request_refresh(self._screen)

    def _clear_console_original_attempt_preview(self, message_id: str) -> None:
        """Clear one screen preview and its controller-owned cached body."""
        self._console_original_attempt_previews.pop(message_id, None)
        controller = self._console_chat_controller
        if controller is not None:
            controller.clear_original_attempt(message_id)

    async def _open_console_message_edit_modal(
        self, *, message_id: str, content: str
    ) -> None:
        """Open the dedicated transcript edit modal for one Console message."""
        store = self._ensure_console_chat_store()
        from ...Chat.citation_key_first_use import ensure_fingerprint_key_off_loop

        session_id = store.active_session_id
        try:
            message = store.get_message(message_id)
        except KeyError:
            self.app_instance.notify(
                "Console message action target no longer exists.",
                severity="error",
            )
            return
        controller = self._console_chat_controller

        def target_is_current() -> bool:
            if (
                self._console_chat_store is not store
                or self._console_chat_controller is not controller
                or store.active_session_id != session_id
            ):
                return False
            try:
                return store.get_message(message_id) == message
            except KeyError:
                return False

        await ensure_fingerprint_key_off_loop(
            getattr(store.persistence, "citation_repository", None)
        )
        if not target_is_current():
            return
        can_resend = message.role is ConsoleMessageRole.USER
        clears_generation_provenance = bool(
            message.role is ConsoleMessageRole.ASSISTANT
            and (
                message.thinking is not None
                or message.opaque_thinking_json is not None
                or message.provider_continuation is not None
            )
        )

        def _apply_edit(result: console_widgets.ConsoleEditResult | None) -> None:
            if result is None or not target_is_current():
                return
            self._clear_console_original_attempt_preview(message_id)
            if not result.resend:
                try:
                    kept = store.update_message_content(message_id, result.text).content
                except (ValueError, ConsoleThinkingCompatibilityError) as exc:
                    self.app_instance.notify(str(exc), severity="warning")
                    return
                except KeyError:
                    self.app_instance.notify(
                        "Console message action target no longer exists.",
                        severity="error",
                    )
                    return
                except (CharactersRAGDBError, sqlite3.Error) as exc:
                    logger.warning(f"Console edit was not saved: {type(exc).__name__}")
                    kept = None
                if kept != result.text:  # the database refused the write
                    self.app_instance.notify(
                        "Could not save the edit. The message is unchanged.",
                        severity="error",
                    )
                    return
                self._last_console_action = ConsoleActionResult(
                    action_id="edit",
                    status="completed",
                    visible_copy="Edited message.",
                    target_message_id=message_id,
                    target_content=result.text,
                )
                self.run_worker(
                    self._sync_native_console_chat_ui,
                    exclusive=True,
                    group="console-sync",
                )
                self.app_instance.notify("Edited message.", severity="information")
                return
            controller = self._ensure_console_chat_controller()
            # Gate BEFORE spawning: an exclusive console-run worker cancels the
            # in-flight run at creation time, before the controller's own
            # rejection can run -- the screen must refuse, like the submit path.
            target_session_id = controller.store.active_session_id
            refusal = self._generation_refusal_copy(controller, target_session_id)
            if refusal:
                self.app_instance.notify(refusal, severity="warning")
                return
            self.run_worker(
                self._edit_resend_console_message(controller, message_id, result.text),
                exclusive=True,
                group=f"console-run-{target_session_id}",
            )

        from .message import ConsoleEditMessageModal

        await self.push_screen(
            ConsoleEditMessageModal(
                content=content,
                can_resend=can_resend,
                clears_generation_provenance=clears_generation_provenance,
            ),
            callback=_apply_edit,
        )

    def _console_thinking_edit_target(
        self, activity_id: str
    ) -> tuple[str, str, str] | None:
        """Resolve a thinking row's editable displayable block.

        Returns ``None`` when ``activity_id`` is not a projected thinking row
        or carries no displayable block; the caller decides how to respond.
        """
        from ...Widgets.Console.console_background_effect import (
            active_console_transcript,
        )

        try:
            transcript = active_console_transcript(self._screen)
        except Exception:
            return None
        if (
            transcript is None
            or transcript.thinking_owner_message_id(activity_id) is None
        ):
            return None
        return transcript.thinking_editable_block(activity_id)

    async def handle_console_thinking_edit_requested(
        self, event: "ConsoleThinkingEditRequested"
    ) -> None:
        """Open the block-scoped thinking edit modal (TASK-32312).

        Called by ``ChatScreen``'s ``@on(ConsoleThinkingEditRequested)``
        handler: the transcript posts the event from the thinking row's
        keyboard edit seam (mirroring copy, which has no action buttons
        either), and the screen resolves the displayable block from the
        display model because the display-only activity id can never
        resolve in the store.

        Args:
            event: Thinking-row edit request carrying the projected
                activity id of the selected disclosure row.
        """
        editable = self._console_thinking_edit_target(event.activity_id)
        if editable is None:
            self.app_instance.notify(
                "This thinking block cannot be edited.", severity="warning"
            )
            return
        owner_message_id, block_id, text = editable
        await self._open_console_thinking_edit_modal(
            owner_message_id=owner_message_id,
            block_id=block_id,
            text=text,
        )

    async def _open_console_thinking_edit_modal(
        self, *, owner_message_id: str, block_id: str, text: str
    ) -> None:
        """Open the block-scoped thinking edit modal for one displayable block."""
        store = self._ensure_console_chat_store()

        def _apply_edit(result: console_widgets.ConsoleThinkingEditResult | None) -> None:
            if result is None:
                return
            try:
                store.update_message_thinking_block(
                    owner_message_id,
                    block_id,
                    result.text,
                    expected_text=text,
                )
            except ValueError as exc:
                self.app_instance.notify(str(exc), severity="warning")
                return
            except ConsoleThinkingCompatibilityError as exc:
                self.app_instance.notify(str(exc), severity="warning")
                return
            except KeyError:
                self.app_instance.notify(
                    "Console message action target no longer exists.",
                    severity="error",
                )
                return
            except (CharactersRAGDBError, sqlite3.Error) as exc:
                logger.warning(f"Console thinking edit was not saved: {type(exc).__name__}")
                self.app_instance.notify(
                    "Could not save the thinking edit.",
                    severity="error",
                )
                return
            self._last_console_action = ConsoleActionResult(
                action_id="edit",
                status="completed",
                visible_copy="Edited thinking block.",
                target_message_id=owner_message_id,
                target_content=result.text,
            )
            self.run_worker(
                self._sync_native_console_chat_ui,
                exclusive=True,
                group="console-sync",
            )
            self.app_instance.notify(
                "Edited thinking block.", severity="information"
            )

        from .message import ConsoleEditThinkingModal

        await self.push_screen(
            ConsoleEditThinkingModal(text=text),
            callback=_apply_edit,
        )

    @staticmethod
    def _parse_console_message_action_button_id(
        button_id: str,
    ) -> tuple[str | None, str | None]:
        prefixes = (
            (
                "console-message-action-view-original-attempt-",
                "view-original-attempt",
            ),
            ("console-message-action-feedback-up-", "feedback-up"),
            ("console-message-action-feedback-down-", "feedback-down"),
            ("console-message-action-variant-previous-", "variant-previous"),
            ("console-message-action-variant-next-", "variant-next"),
            ("console-message-action-keep-", "keep"),
            ("console-message-action-review-changes-", "review-changes"),
            ("console-message-action-agent-run-", "agent-run"),
            ("console-message-action-save-as-", "save-as"),
            ("console-message-action-save-transcript-note-", "save-transcript-note"),
            ("console-message-action-summarize-note-", "summarize-note"),
            ("console-message-action-save-image-", "save-image"),
            ("console-message-action-video-play-", "video-play"),
            ("console-message-action-video-save-copy-", "video-save-copy"),
            ("console-message-action-toggle-image-view-", "toggle-image-view"),
            ("console-message-action-regenerate-", "regenerate"),
            ("console-message-action-continue-", "continue"),
            # The confirm/cancel pair must win over the bare delete prefix.
            ("console-message-action-delete-confirm-", "delete-confirm"),
            ("console-message-action-delete-cancel-", "delete-cancel"),
            ("console-message-action-delete-", "delete"),
            ("console-message-action-retry-", "retry"),
            ("console-message-action-resend-", "resend"),
            # speak-stop MUST be checked before speak -- "speak-" is itself
            # a prefix of "speak-stop-", so the more specific entry has to
            # win the ordered startswith() scan below (else a speak-stop
            # button id would mis-parse as action "speak" with message id
            # "stop-<real id>").
            ("console-message-action-speak-stop-", "speak-stop"),
            ("console-message-action-speak-", "speak"),
            ("console-message-action-copy-", "copy"),
            ("console-message-action-edit-", "edit"),
            ("console-message-action-fork-", "fork"),
        )
        for prefix, action_id in prefixes:
            if button_id.startswith(prefix):
                return action_id, message_id_from_dom_token(
                    button_id.removeprefix(prefix)
                )
        return None, None

    async def _retry_console_message(
        self,
        controller: ConsoleChatController,
        message_id: str,
    ) -> None:
        # TASK-343: without the sync timer these awaits run the whole
        # generation with zero on-screen feedback (the timer self-stops
        # when the run leaves an active status).
        self._start_console_transcript_sync_timer()
        result = await controller.retry_message(message_id)
        if result.accepted:
            # FB-07 (TASK-2154.17): a deliberate retry used to confirm at
            # "information" severity or stay silent; make the positive
            # confirmation explicit. The toast carries STATUS copy, never
            # `result.visible_copy` -- on an accepted retry that is the
            # recovered assistant text, which belongs in the transcript.
            # One toast per click on a failed row is not spam -- progress
            # then lives on the run-state surface.
            self.app_instance.notify(
                "Retrying failed response.",
                severity="success",
            )
        elif result.visible_copy:
            self.app_instance.notify(result.visible_copy, severity="warning")
        await self._sync_native_console_chat_ui()

    async def _resend_console_turn(
        self,
        controller: ConsoleChatController,
        message_id: str,
    ) -> None:
        """Re-run a broken last turn in place (TASK-33661, ``console_turn_resend``).

        A refused echo re-enters the normal send path, which starts the sync
        timer once its turn is in custody. Starting it here first let a tick
        stop the timer while the session still read blocked, so the resent
        turn ran unpolled and the transcript froze (live check, 2026-10-01).
        """
        from ...Chat.console_turn_resend import resend_turn

        try:
            refused_echo = is_refused_echo(controller.store.get_message(message_id))
        except KeyError:
            refused_echo = False
        if not refused_echo:
            self._start_console_transcript_sync_timer()
        result = await resend_turn(
            controller, message_id, resend_echo=self._resend_refused_echo_fn
        )
        if result.visible_copy and not result.accepted:
            self.app_instance.notify(result.visible_copy, severity="warning")
        await self._sync_native_console_chat_ui()

    async def _continue_console_message(
        self,
        controller: ConsoleChatController,
        message_id: str,
    ) -> None:
        self._start_console_transcript_sync_timer()
        result = await controller.continue_from_message(message_id)
        if result.visible_copy and not result.accepted:
            self.app_instance.notify(result.visible_copy, severity="warning")
        if result.accepted:
            self._clear_native_console_message_selection()
        await self._sync_native_console_chat_ui()

    async def _regenerate_console_message(
        self,
        controller: ConsoleChatController,
        message_id: str,
    ) -> None:
        self._start_console_transcript_sync_timer()
        result = await controller.regenerate_message(message_id)
        if result.visible_copy and not result.accepted:
            self.app_instance.notify(result.visible_copy, severity="warning")
        await self._sync_native_console_chat_ui()

    async def _edit_resend_console_message(
        self,
        controller: ConsoleChatController,
        message_id: str,
        new_content: str,
    ) -> None:
        # TASK-343: without the sync timer these awaits run the whole
        # generation with zero on-screen feedback (the timer self-stops
        # when the run leaves an active status).
        self._start_console_transcript_sync_timer()
        result = await controller.edit_and_resend_message(message_id, new_content)
        if result.visible_copy and not result.accepted:
            self.app_instance.notify(result.visible_copy, severity="warning")
        await self._sync_native_console_chat_ui()

    def apply_rewind_position(
        self,
        session_id: str,
        message_id: str,
        active_path: Sequence[str],
        index: int,
    ) -> bool:
        """Move the active cursor immediately before a selected prompt.

        Args:
            session_id: Console session whose active path should be updated.
            message_id: Selected prompt before which to place the cursor.
            active_path: Ordered message identifiers on the current active path.
            index: Position of ``message_id`` within ``active_path``.

        Returns:
            Whether the cursor moved. A pending reply refuses the move: the
            user is told, and the branch and the earlier undo state stay.
        """
        store = self._ensure_console_chat_store()
        previous_leaf_id = active_path[-1] if active_path else None
        draft_accessor = getattr(self, "_composer_draft_accessor", None)
        previous_draft = draft_accessor() if callable(draft_accessor) else None
        if previous_draft is None:
            composer_fn = getattr(self._screen, "_console_composer_or_none", None)
            composer = composer_fn() if callable(composer_fn) else None
            if composer is not None and callable(getattr(composer, "draft_text", None)):
                previous_draft = composer.draft_text()
        if previous_draft is None:
            session = next(
                (item for item in store.sessions() if item.id == session_id),
                None,
            )
            previous_draft = session.draft if session is not None else ""
        undo_state = (session_id, previous_leaf_id, previous_draft)
        if index > 0:
            if self._branch_move_refused(session_id, active_path[index - 1]):
                return False
        elif not store.set_active_path_before(session_id, message_id):
            # False with the path still there: the move was refused, not made.
            if store.active_leaf(session_id) is not None:
                self._warn_branch_move_refused(session_id)
                return False
            self._last_rewind_undo_state = undo_state
            self.app_instance.notify(
                "Rewound for this session, but the restart position could not be saved.",
                severity="warning",
                markup=False,
            )
            return True
        self._last_rewind_undo_state = undo_state
        self.app_instance.notify(
            "Rewound to selected prompt — run 'Console: Undo last rewind' (Ctrl+P) to restore previous position.",
            markup=False,
        )
        return True

    def _branch_move_refused(self, session_id: str, leaf_id: str) -> bool:
        """Move the active leaf; warn and return True when a pending reply refuses."""
        from ...Chat.console_dispatch_repository import branch_move_refused

        store = self._ensure_console_chat_store()
        if not branch_move_refused(store.set_active_leaf, session_id, leaf_id):
            return False
        self._warn_branch_move_refused(session_id)
        return True

    def _warn_branch_move_refused(self, session_id: str) -> None:
        """Say why the chat's branch cannot change now."""
        from ...Chat.console_dispatch_repository import pending_dispatch_refusal_copy

        controller = self._ensure_console_chat_controller()
        if controller.run_state_for(session_id).is_send_allowed:
            copy = pending_dispatch_refusal_copy(
                controller, session_id, before="changing branch"
            )
        else:  # a turn being saved may have no owner to look at yet
            copy = (
                "This chat is still working, here or in another window. "
                "Stop it or wait for it before changing branch."
            )
        self.app_instance.notify(copy, severity="warning", markup=False)
        self.run_worker(  # shows the other window's card
            self._sync_native_console_chat_ui(),
            exclusive=True,
            group="console-sync",
        )

    def undo_last_rewind(self) -> bool:
        """Restore the active leaf and composer draft captured before the last rewind."""
        state = getattr(self, "_last_rewind_undo_state", None)
        if state is None:
            self.app_instance.notify(
                "No recent rewind to undo.",
                severity="warning",
                markup=False,
            )
            return False
        session_id, previous_leaf_id, previous_draft = state
        store = self._ensure_console_chat_store()
        if store.active_session_id != session_id:
            self.app_instance.notify(
                "Switch back to the rewound tab to undo the last rewind.",
                severity="warning",
                markup=False,
            )
            return False
        controller = self._ensure_console_chat_controller()
        refusal = controller.send_refusal_copy(session_id)
        if refusal:
            self.app_instance.notify(refusal, severity="warning", markup=False)
            return False
        if previous_leaf_id is not None:
            try:
                if self._branch_move_refused(session_id, previous_leaf_id):
                    return False
            except (KeyError, ValueError):
                self._last_rewind_undo_state = None
                self.app_instance.notify(
                    "Previous rewind position no longer exists.",
                    severity="warning",
                    markup=False,
                )
                return False
        insert_fn = getattr(self, "_insert_prompt_text_into_composer_fn", None)
        if not callable(insert_fn):
            insert_fn = getattr(
                self._screen, "_insert_prompt_text_into_composer", None
            )
        if callable(insert_fn):
            insert_fn(previous_draft, replace=True)
        else:
            try:
                self._screen._insert_prompt_text_into_composer(
                    previous_draft, replace=True
                )
            except AttributeError:
                pass
        self._last_rewind_undo_state = None
        sync_coro = self._sync_native_console_chat_ui()
        if inspect.isawaitable(sync_coro):
            self.run_worker(
                sync_coro,
                exclusive=True,
                group="console-rewind-undo-sync",
            )
        self.app_instance.notify("Rewind undone.", markup=False)
        return True

    def _select_console_message_variant(
        self, message_id: str, *, direction: str
    ) -> str | None:
        """Move the active leaf across ``message_id``'s persisted siblings.

        Returns the target sibling's native id when the swipe moved (so the
        caller can re-select that row after the UI sync -- task-501: repeated
        ``<``/``>`` presses must not require re-clicking the row), or ``None``
        on a no-op at either end of the sibling list.

        ``message_id`` identifies the transcript ROW the swipe control was
        clicked on -- this may be off the CURRENT active leaf's own subtree
        (e.g. after a previous swipe landed deep inside a sibling's branch),
        so sibling lookup always resolves from ``message_id`` itself via
        ``store.siblings_at`` (works for off-path nodes too), never from
        ``store.active_leaf``. The target sibling's own most-recent
        descendant (``store._leaf_under``) becomes the new active leaf, so
        swiping back into a branch that was mid-conversation resumes at its
        deepest turn rather than snapping back to the fork point. A no-op at
        either end of the sibling list (nothing before the first / after the
        last) leaves the active leaf untouched -- the caller re-syncs the UI
        either way, which is harmless when nothing moved. A move a pending
        reply refuses warns the user and is a no-op too.
        """
        store = self._ensure_console_chat_store()
        siblings, index, count = store.siblings_at(message_id)
        if direction == "variant-previous":
            target_index = index - 1
        elif direction == "variant-next":
            target_index = index + 1
        else:
            return None
        if target_index < 0 or target_index >= count:
            return None
        target_sibling_id = siblings[target_index].id
        session_id = store.session_id_for_message(message_id)
        if self._branch_move_refused(session_id, store._leaf_under(target_sibling_id)):
            return None
        return target_sibling_id

    def _console_transcript_has_messages(self) -> bool:
        """Return whether the active Console transcript has user/session content.

        Dead code, pre-existing (task-1 extraction audit, wave-3): zero
        callers anywhere in the repository. Moved verbatim rather than
        fixed/removed -- behaviour changes are out of scope for this
        extraction; see the task-1 report.
        """
        if self._console_chat_store is not None:
            session_id = self._console_chat_store.active_session_id
            if session_id is not None and self._console_chat_store.has_messages(
                session_id
            ):
                return True

        return False

    def _active_console_transcript_has_messages(self) -> bool:
        """Return whether the active Console session's store transcript has messages."""
        store = self._console_chat_store
        if store is None:
            return False
        session_id = store.active_session_id
        if session_id is None:
            return False
        # TASK-24300: emptiness only -- no snapshot of the transcript needed.
        return store.has_messages(session_id)
