"""Canonical JSON used in personal-library receipts and review witnesses."""

from hashlib import sha256
import json


def encoded(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def fingerprint(value: object) -> str:
    """Hash exact field values independently of object key order."""
    return "sha256:" + sha256(encoded(value)).hexdigest()
