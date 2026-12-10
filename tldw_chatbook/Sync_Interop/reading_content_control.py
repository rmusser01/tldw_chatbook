"""Manual richer Reading List sync and witnessed Settings review."""

from . import reading_content_contract as children
from . import reading_contract as bookmarks
from .reading_control import ReadingUnavailable, remote_selection
from .reading_exchange import exchange


async def _verify_review(transport, scope, review, check, *, protocol=None):
    """Re-read the selected home version, including prior identities before adoption."""
    parent = protocol is None and review["domain"] == "bookmark"
    route = bookmarks.ROUTE if parent else children.ROUTE
    validate = bookmarks.validate_bookmark if parent else children.validate_content
    if protocol is not None:
        route, validate = protocol.ROUTE, protocol.validate_record
    scan = {k: v for k, v in scope.items() if not parent or k != "owner_epoch"}
    missing = protocol is not None and review.get("reason") == "missing_from_home"
    after, seen, found = None, set(), False
    home_local_only = 0
    while True:
        check()
        body = await transport.request(
            "POST", route + "/scan", json={**scan, "limit": 100, "after": after}
        )
        check()
        items, after, held = bookmarks.read_page(
            body, scope, after=after, limit=100, validate=validate
        )
        home_local_only += held
        for uid, head, record in items:
            if uid == review["id"]:
                found = head == review["head"] and record == review["record"]
                if not found:
                    raise ReadingUnavailable(
                        "The home version changed. Sync and review again."
                    )
                if review.get("previous_id") in (None, uid):
                    return
            elif uid == review.get("previous_id"):
                raise ReadingUnavailable(
                    "This Reading List entry already has a distinct home identity."
                )
        if after is None:
            break
        if after in seen:
            raise ValueError("The home repeated a sync continuation")
        seen.add(after)
    if missing and home_local_only:
        raise ReadingUnavailable("Some home records could not be read. Sync again before restoring this copy.")
    if not found and not missing:
        raise ReadingUnavailable("The reviewed home record is no longer available.")


async def perform_content(
    action, parents, owner, transport, identity, epoch, check, *, decision=None
):
    scope = {**identity, "owner_epoch": epoch}
    actual_epoch, selected = await remote_selection(
        transport, identity, route=children.ROUTE
    )
    check()
    if actual_epoch != epoch or owner.selected() != action.selected:
        raise ReadingUnavailable(
            "The Reading List content selection changed. Reopen Settings."
        )
    if not action.selected:
        if not selected:
            await remote_selection(
                transport,
                identity,
                route=children.ROUTE,
                enable=True,
                owner_epoch=epoch,
            )
            check()
        owner.enable()
        return "Reading List content enabled. Choose Sync Reading List content to exchange it."
    if not selected:
        raise ReadingUnavailable(
            "This device's Reading List content selection changed on the home."
        )
    if action.review:
        current = [
            dict(row, domain=domain)
            for domain, repo in (("bookmark", parents), ("content", owner))
            for row in repo.reviews()
        ]
        if decision is None:
            return current
        reviewed, choice = decision
        if (
            choice not in ("home", "local")
            or reviewed not in current
            or not reviewed.get("actionable", True)
        ):
            raise ReadingUnavailable(
                "The local version changed. Run Reading List sync and review again."
            )
        await _verify_review(transport, scope, reviewed, check)
        check()
        repo = parents if reviewed["domain"] == "bookmark" else owner
        from .reading_contract import ReadingBookmarkHold

        try:
            result = repo.resolve(
                reviewed["id"], reviewed["head"], reviewed["witness"], choice
            )
        except ReadingBookmarkHold:
            raise ReadingUnavailable(
                "The reviewed version changed or could not be installed. Sync and review again."
            ) from None
        if result == "held":
            raise ReadingUnavailable(
                "The reviewed item still needs attention. Sync and review again."
            )
        if result == "needs_bytes":
            return "Kept copy selected. Run Reading List content sync to verify and install the file."
        return "Saved the reviewed version. Run Reading List content sync to share the decision."
    parent = await exchange(
        parents, transport, **scope, check=check, review_bookmarks=True
    )
    result = await exchange(owner, transport, **scope, check=check, content=True)
    return (
        f"Bookmarks sent {parent.sent}, received {parent.received}. "
        f"Reading List content sent {result.sent}, received {result.received}. "
        f"Held on this device {parent.held + result.held}. Held on the home {result.home_local_only}."
    )
