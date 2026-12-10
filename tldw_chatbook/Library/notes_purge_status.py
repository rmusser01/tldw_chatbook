"""Library copy for a server-verified permanent Notes deletion."""

from collections import Counter


def confirmation_text(title: str, plan: dict) -> str:
    """Describe this single immutable decision, including its home and retained copies."""
    scope = plan["scope"]
    lines = [
        f"Permanently delete “{title}” from {scope['authority_id']} for account {scope['owner_id']} and every enrolled device?",
        "This includes active copies and unsent edits. Devices that are offline delete their copy when they reconnect. This cannot be undone.",
        "Files in synced folders stay on disk. Each device disconnects the file from the deleted Note.",
    ]
    affected = [
        f"{count} {kind.replace('_', ' ')}"
        for kind, count in plan["dependent_counts"].items()
        if count
    ]
    if affected:
        lines.append("Deletion also covers " + ", ".join(affected) + ".")
    for backup in plan["backups"]:
        kind = backup["class"].replace("_", " ").capitalize()
        if backup["state"] == "external_unmanaged":
            lines.append(f"{kind} copies are outside this library's control.")
        elif backup["expires_by"]:
            lines.append(f"{kind} copies may remain until {backup['expires_by']}.")
        else:
            lines.append(f"{kind} retention has no verified expiry.")
    lines.append("Enrolled restores check the deletion ledger before showing the Note.")
    return "\n\n".join(lines)


def progress_text(outcome: dict) -> str:
    """Report only progress the home and the enrolled replicas have acknowledged."""
    state = outcome.get("state")
    if state == "pending_home":
        return "Confirmation saved. Waiting for the home server to accept deletion."
    if state == "review_required":
        return "The deletion plan changed. Review the Note again before confirming."
    status = outcome.get("status")
    if not status:
        return "The home accepted deletion. Its current device progress is unavailable."
    counts = Counter(peer["state"] for peer in status["peers"])
    total = len(status["peers"])
    devices = "device" if total == 1 else "devices"
    parts = [
        f"{counts['owner_applied']} of {total} {devices} verified. The home accepted deletion."
    ]
    for code, label in (
        ("pending_online", "online and waiting to apply deletion"),
        ("pending_offline", "pending or offline"),
        ("revoked_unverified", "revoked and unverified"),
        ("unavailable", "unavailable"),
    ):
        if counts[code]:
            parts.append(f"{counts[code]} {label}.")
    if status["server_cleanup"] == "failed_retryable":
        parts.append("Home cleanup will retry.")
    elif status["server_cleanup"] != "complete":
        parts.append("Home cleanup is pending.")
    if status.get("managed_bytes") == "retained_shared":
        parts.append("Other records still use shared attachment bytes.")
    elif status.get("managed_bytes") == "retained_policy":
        parts.append(
            "Attachment access was removed. The home's retention policy keeps the stored bytes."
        )
    elif status.get("managed_bytes") == "pending":
        parts.append("Managed attachment cleanup is pending.")
    if status.get("membership_recovered") is False:
        parts.append(
            "The home could not verify the original device list after recovery."
        )
    return " ".join(parts)
