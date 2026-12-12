"""Settings confirmation, conflict review and results for enrolled personal libraries."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager, ExitStack
import json

from rich.markup import escape

from ...Sync_Interop.reading_control import ReadingUnavailable
from ...Widgets.confirmation_dialog import ConfirmationDialog


WORKSPACE_SYNC_ACTIONS = (
    ("Owned workspaces", "owned-workspaces", "workspace"),
    ("Research workspace sources", "research-workspace-sources", "source"),
    ("Research workspace Chat", "research-workspace-chat", "workspace Chat"),
    ("Research Chat details", "research-workspace-chat-details", "Chat detail"),
    ("Research Quick Notes", "research-quick-notes", "Quick Note"),
    ("Research Studio artifacts", "research-studio", "Studio artifact"),
    ("Research Studio files", "research-studio-files", "Studio file"),
)


@contextmanager
def _worker_connections(screen, *, content=False, prompts=False):
    from ..Screens.settings_screen import _workspace_worker_connection
    from ...DB.Library_Collections_DB import LibraryCollectionsDB

    repo = getattr(screen.app_instance, "collections_capture_repository", None)
    db = getattr(repo, "db", None)
    owns_connection = (
        isinstance(db, LibraryCollectionsDB)
        and not db.is_memory_db
        and getattr(db._thread_local, "conn", None) is None
    )
    with ExitStack() as stack:
        stack.enter_context(_workspace_worker_connection(screen))
        if owns_connection:
            stack.callback(db.close)
        if prompts:
            from ...DB.Prompts_DB import PromptsDatabase

            prompt_db = getattr(screen.app_instance, "prompts_db", None)
            if (isinstance(prompt_db, PromptsDatabase) and not prompt_db.is_memory_db
                    and getattr(prompt_db._local, "conn", None) is None):
                stack.callback(prompt_db.close_connection)
        if content:
            from ...DB.ChaChaNotes_DB import CharactersRAGDB
            from ...DB.Client_Media_DB_v2 import MediaDatabase

            for name, cls in (
                ("chachanotes_db", CharactersRAGDB),
                ("media_db", MediaDatabase),
            ):
                target = getattr(screen.app_instance, name, None)
                if (
                    isinstance(target, cls)
                    and not target.is_memory_db
                    and getattr(target._local, "conn", None) is None
                ):
                    stack.callback(target.close_connection)
        yield


def _capture(screen, purpose="bookmarks"):
    prompts = purpose in ("prompts", "prompts-review")
    sources = purpose.removesuffix("-review") == "research-workspace-sources"
    details = purpose.removesuffix("-review") == "research-workspace-chat-details"
    chat = details or purpose.removesuffix("-review") == "research-workspace-chat"
    quick_notes = purpose.removesuffix("-review") == "research-quick-notes"
    with _worker_connections(screen, prompts=prompts, content=sources or quick_notes or chat):
        control = screen.app_instance.reading_bookmark_sync
        if purpose.removesuffix("-review") == "research-studio-files":
            return control.capture_research_studio_files(review=purpose.endswith("-review"))
        if purpose.removesuffix("-review") == "research-studio":
            return control.capture_research_studio(review=purpose.endswith("-review"))
        if details:
            return control.capture_research_chat_details(review=purpose.endswith("-review"))
        if chat:
            return control.capture_research_chat(review=purpose.endswith("-review"))
        if quick_notes:
            return control.capture_quick_notes(review=purpose.endswith("-review"))
        if sources:
            return control.capture_research_sources(review=purpose.endswith("-review"))
        if prompts:
            return control.capture_prompts(review=purpose == "prompts-review")
        if purpose in ("owned-workspaces", "owned-workspaces-review"):
            return control.capture_workspaces(review=purpose == "owned-workspaces-review")
        if purpose in ("personal-collections", "personal-collections-review"):
            return control.capture_personal_collections(
                review=purpose == "personal-collections-review"
            )
        return (
            control.capture()
            if purpose == "bookmarks"
            else control.capture_content(review=purpose == "review")
        )


def _run(screen, action, decision=None):
    from ...Sync_Interop.reading_control import ReadingContentAction

    from ...Sync_Interop.prompt_contract import FEATURE as prompts_feature

    from ...Sync_Interop.research_chat_contract import DETAILS_FEATURE, FEATURE as chat_feature
    from ...Sync_Interop.research_quick_note_contract import FEATURE as quick_notes_feature
    from ...Sync_Interop.research_source_contract import FEATURE as sources_feature

    feature = getattr(getattr(action, "enrollment", None), "feature", None)
    with _worker_connections(
        screen,
        content=isinstance(action, ReadingContentAction) or feature in (sources_feature, quick_notes_feature, chat_feature, DETAILS_FEATURE),
        prompts=feature == prompts_feature,
    ):
        control = screen.app_instance.reading_bookmark_sync
        return asyncio.run(
            control.perform(action)
            if decision is None
            else control.perform(action, decision=decision)
        )


async def open_reading_dialog(screen, purpose="bookmarks"):
    """Take the account and library snapshot before showing the confirmation."""
    personal = purpose in ("personal-collections", "personal-collections-review")
    prompts = purpose in ("prompts", "prompts-review")
    workspaces = purpose in ("owned-workspaces", "owned-workspaces-review")
    sources = purpose.removesuffix("-review") == "research-workspace-sources"
    details = purpose.removesuffix("-review") == "research-workspace-chat-details"
    chat = details or purpose.removesuffix("-review") == "research-workspace-chat"
    quick_notes = purpose.removesuffix("-review") == "research-quick-notes"
    files = purpose.removesuffix("-review") == "research-studio-files"
    studio = files or purpose.removesuffix("-review") == "research-studio"
    subject = {
        "research-studio": "Studio artifact",
        "research-studio-files": "Studio artifact",
        "research-workspace-chat": "workspace conversation",
        "research-workspace-chat-details": "workspace conversation",
        "research-quick-notes": "workspace Quick Notes",
        "research-workspace-sources": "workspace source list",
        "owned-workspaces": "workspace", "prompts": "prompt",
        "personal-collections": "personal collection",
    }.get(purpose.removesuffix("-review"), "Reading List")
    try:
        if (
            not (prompts or workspaces or sources or quick_notes or chat or studio)
            and getattr(screen.app_instance, "collections_capture_repository", None)
            is None
        ):
            screen.app_instance.ensure_collections_capture_services()
        action = await asyncio.to_thread(_capture, screen, purpose)
        if purpose == "review" or purpose.endswith("-review"):
            rows = await asyncio.to_thread(_run, screen, action)
            if screen.is_mounted:
                await _review_dialog(screen, action, rows, subject=subject)
            return
    except ReadingUnavailable as exc:
        screen.app.notify(str(exc), severity="warning")
        return
    except Exception:
        screen.app.notify(
            "Sync could not open the local library or enrollment.",
            severity="warning",
        )
        return
    if not screen.is_mounted:
        return
    content = purpose == "content"
    enable = not action.selected
    what = {
        "research-studio": "Research Studio artifacts",
        "research-studio-files": "Research Studio files",
        "research-workspace-chat": "Research workspace Chat",
        "research-workspace-chat-details": "Research Chat details",
        "research-quick-notes": "Research Quick Notes",
        "research-workspace-sources": "Research workspace sources",
        "owned-workspaces": "owned workspaces",
        "prompts": "prompts and recipes",
        "personal-collections": "personal collections",
        "content": "Reading List content",
        "bookmarks": "Reading List bookmarks",
    }[purpose]
    label = f"Enable {what}" if enable else f"Sync {what}"
    home = escape(action.server)
    if files or (studio and getattr(action, "base", None) is not None):
        message = (
            f"Include saved audio overviews, video, presentations and images in Studio sync with {home}? "
            "The next sync includes earlier versions and replaced files in workspaces you own and share. Each file can be up to 128 MiB."
            if enable
            else f"Exchange Studio text, files, earlier versions and removals with {home}? "
            "This includes shared workspaces you own. Sync Media and workspace sources first for linked outputs."
        )
    elif studio:
        message = (
            f"Share saved summaries, reports, source comparisons, mind maps, timelines, data tables, flashcards and quizzes with {home}? "
            "The next sync includes earlier versions in workspaces you own and share. Study progress stays separate."
            if enable
            else f"Exchange saved Studio outputs, earlier versions and removals with {home}? "
            "Sync Media files and workspace sources first for outputs that cite them."
        )
    elif details or (chat and getattr(action, "base", None) is not None):
        message = (
            f"Include attachments, recorded tool calls, arguments, results and citation excerpts in Research Chat with {home}? "
            "This may share sensitive data with people in workspaces you own and share. Tools will not run. "
            "Transfer starts on the next Research Chat sync."
            if enable else f"Exchange Research Chat with {home}, including files, recorded tool arguments, "
            "results, citations and deletions? This includes shared workspaces you own."
        )
    elif chat:
        message = (
            f"Share text conversations and messages in workspaces you own with {home}? "
            "This includes shared workspaces. Existing access rules apply. Transfer starts on the next sync."
            if enable else f"Exchange workspace conversations, messages, edits and deletions with {home}? "
            "Sync Research Chat before Quick Notes that reference messages."
        )
    elif quick_notes:
        message = (
            f"Share Quick Note workspace links, tags and verified source and message references with {home}? "
            "This includes workspaces you own and share. Existing server permissions apply. Transfer starts on the next sync."
            if enable else f"Exchange Quick Note workspace links with {home}? Removing a server workspace "
            "entry keeps the Note in your library and in its other workspaces."
        )
    elif sources:
        message = (
            f"Share Research source membership, order, and selection for your owned workspaces with {home}? "
            "Changes to shared workspaces are visible to collaborators. Transfer starts on the next sync."
            if enable else f"Exchange Research source membership, order, and selection with {home}? "
            "Removing a source unlinks it from the workspace. Its Media item stays in the library."
        )
    elif workspaces:
        message = (
            f"Share the names, descriptions and archive state of your named workspaces with {home}? "
            "Edits to workspaces you own and share will be visible to collaborators. "
            "Transfer starts when you choose Sync owned workspaces."
            if enable else f"Exchange workspace names, descriptions and archive state with {home}? "
            "Edits to a shared workspace are visible to its collaborators."
        )
    elif prompts:
        message = (
            f"Share saved prompts and recipes with {home}, including their system and user text, "
            "definitions, keywords and trash state? Transfer starts when you next choose Sync prompts and recipes."
            if enable
            else f"Exchange saved prompts and recipes with {home} now? You can compare independent edits in Review prompt changes."
        )
    elif personal:
        message = (
            f"Share collection names, descriptions and ordered member references with {home}? "
            "Transfer starts when you next choose Sync personal collections."
            if enable
            else f"Exchange editable personal collections with {home} now? "
            "You can review any collections edited independently in both libraries."
        )
    elif content:
        if enable:
            message = (
                f"Share highlights and their annotations, linked Notes and Media references, saved searches, "
                f"and explicitly kept offline files with your personal library on {home}? "
                "Transfer starts the next time you choose Sync Reading List content."
            )
        else:
            message = (
                f"Exchange bookmarks, annotations, links, saved searches and kept files with {home} now? "
                "Independent edits will be available in Review Reading List changes."
            )
    else:
        message = (
            f"Link this local Reading List to your personal library on {home}? "
            "Manual sync will share URLs, titles, summaries, bookmark notes, status, favorites, tags and dates. "
            "Transfer starts when you next choose Sync Reading List bookmarks."
            if enable
            else f"Exchange bookmarks with {home} now? Both libraries can receive new bookmarks and edits."
        )

    async def confirm():
        screen._run_reading_bookmarks(action)

    screen.app.push_screen(
        ConfirmationDialog(
            title=label,
            message=message,
            confirm_label="Enable" if enable else "Sync",
            cancel_label="Cancel",
            confirm_callback=confirm,
        )
    )


async def _review_dialog(screen, action, rows, *, subject="Reading List"):
    from ..Workflows_Modules.library import ChoiceModal

    if not rows:
        screen.app.notify(f"There are no {subject} changes to review.")
        return
    options = []
    for index, row in enumerate(rows):
        record = row.get("record") or row.get("local") or {}
        if subject == "Studio artifact":
            record = (
                record.get("artifact")
                or (row.get("local") or {}).get("artifact")
                or record
            )
        label = (
            row.get("workspace_name")
            or record.get("name")
            or record.get("title")
            or record.get("quote")
            or row["id"]
        )
        reason = row["reason"].replace("_", " ")
        kind = record.get("artifact_type") or record.get("kind") or {
            "personal collection": "collection", "prompt": "prompt", "workspace": "workspace", "workspace source list": "workspace sources",
            "workspace conversation": "conversation",
            "workspace Quick Notes": "Quick Notes",
            "Studio artifact": "Studio artifact",
        }.get(subject, "bookmark")
        options.append(
            (
                f"{kind} · {str(label)[:80]} · {reason}",
                str(index),
            )
        )
    picked = await screen.app.push_screen_wait(
        ChoiceModal(f"Review {subject} changes", tuple(options))
    )
    if picked is None:
        return
    row = rows[int(picked)]
    actionable = row.get("actionable", True)

    def shown(value):
        if subject == "Studio artifact" and isinstance(value, dict):
            if value.get("deleted"):
                return "Removed from Studio"
            if value.get("history"):
                versions = [*value["history"], value["artifact"]]
                return "\n\n".join(
                    f"Version {number}{' (current)' if number == len(versions) else ''}\n"
                    + json.dumps(item, ensure_ascii=False, sort_keys=True, indent=2)
                    for number, item in reversed(list(enumerate(versions, 1)))
                )
            value = value.get("artifact", value)
        if subject == "workspace Quick Notes" and isinstance(value, dict) and "notes" in value:
            return _describe_quick_notes(value, row.get("note_titles", {}))
        if subject == "workspace source list" and isinstance(value, dict) and "sources" in value:
            return _describe_source_list(value, row.get("media_titles", {}))
        return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)

    missing = row["reason"] == "missing_from_home"
    missing_kind = {"personal collection": "collection", "Reading List": "bookmark"}.get(subject, subject)
    home_detail = (
        f"This {missing_kind} is missing from the home."
        if missing
        else shown(row.get("record"))
    )
    detail = f"Chatbook\n{shown(row.get('local'))}\n\nHome\n{home_detail}"
    if actionable and subject == "Studio artifact":
        detail = "Your choice applies to the entire history, including earlier files.\n\n" + detail
    if not actionable and subject == "Studio artifact":
        detail += "\n\nCheck the workspace, sync its sources, then retry Studio sync before choosing a version."
    if not actionable and subject == "prompt":
        detail += "\n\nResolve the named conflict in the Prompt Library, then sync again."
    if not actionable and subject == "workspace" and not missing:
        detail += "\n\nIf two workspaces use the same name, rename one in its library and sync again."
    if not actionable and subject == "workspace source list" and not missing:
        detail += "\n\nSync the owned workspace and its Media files, then run Research workspace source sync again."
    if not actionable and subject == "workspace conversation" and not missing:
        detail += "\n\nCheck the owned workspace and the original conversation, then sync Research Chat again."
    if not actionable and subject == "workspace Quick Notes" and not missing:
        detail += "\n\nSync the owned workspace and its Notes. Check any linked sources or messages, then retry."
    choices = (
        (("Keep Chatbook version", "local"), ("Use home version", "home"))
        if actionable
        else (("Close", "close"),)
    )
    if (
        actionable
        and subject == "Studio artifact"
        and (row.get("record") or {}).get("deleted")
    ):
        choices = (
            ("Save as a new Chatbook copy", "local"),
            ("Remove Chatbook copy", "home"),
        )
    if missing and actionable:
        choices = (("Restore Chatbook copy on home", "local"), ("Close", "close"))
    chosen = await screen.app.push_screen_wait(
        ChoiceModal(
            f"Compare {subject} versions", choices, detail=detail, scroll_detail=True
        )
    )
    if chosen in ("local", "home"):
        screen._run_reading_bookmarks(action, (row, chosen))


async def run_reading_action(screen, action, decision=None):
    try:
        message = await asyncio.to_thread(_run, screen, action, decision)
    except ReadingUnavailable as exc:
        screen.app.notify(str(exc), severity="warning")
    except Exception:
        screen.app.notify(
            "Sync stopped. Check the home connection and enrollment, then retry.",
            severity="warning",
        )
    else:
        screen.app.notify(message, timeout=12)


def _describe_quick_notes(record, titles):
    notes = []
    for note in record["notes"]:
        uid = note["note_id"]
        heading = f"{titles[uid]} ({uid})" if titles.get(uid) else uid
        details = [heading]
        for key in ("tags", "sources", "messages"):
            if note[key]:
                details.append(f"  {key.capitalize()} · {', '.join(note[key])}")
        notes.append("\n".join(details))
    return "\n\n".join(notes) or "No linked Notes"


def _describe_source_list(record, titles):
    selection = record["selection"]
    selected = set(selection or [])
    lines = ["Selection follows all sources" if selection is None else f"Selected sources: {len(selected)}"]
    for number, source in enumerate(record["sources"], 1):
        media = source["media_id"]
        selected_label = "selected" if selection is None or source["id"] in selected else "unselected"
        lines.append(f"{number}. {titles.get(media) or media} ({selected_label})")
    return "\n".join(lines)
