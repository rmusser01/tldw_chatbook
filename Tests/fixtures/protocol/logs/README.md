# Logs Protocol Fixtures (ADR-385 Rule 5 Step 2)

Canonical JSON fixtures shared by Python host tests (`Tests/Logs/test_logs_protocol.py`)
and Rust `ratatui` client tests (Step 3).

## Serialization & Framing Notes

- Every positive fixture is a complete `Canvas/control_protocol.py` `ControlMessage`
  envelope (`version`, `type`, `request_id`, `deadline_ms`, `payload`) encoded
  with canonical sorted keys.
- Live requests sent over `CanvasControlBroker` / `CanvasControlClient` must
  carry a positive epoch-ms `deadline_ms` (request fixtures use
  `FIXTURE_REQUEST_DEADLINE_MS = 1900000000000`); responses and push events
  carry `deadline_ms: null`.
- Optional request fields (`reseed` when `false`, `persist` when omitted) and
  optional response fields (`snapshot`, `copy`, `persisted`, `reason` when
  `None`) are omitted from serialized JSON (`#[serde(skip_serializing_if = ...)]`
  on the Rust side).
- `filter_text` length is bounded by `MAX_LOGS_FILTER_TEXT_CHARS = 1024`
  Unicode code points (Rust `str::chars().count()`, not UTF-8 byte length).

## Regenerating

```bash
python -m tldw_chatbook.Logs.protocol
```
