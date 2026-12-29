# Console Protocol Fixtures (ADR-385 Rule 4/5/8 & ADR-244)

Canonical JSON fixtures shared by Python host tests (`Tests/Chat/test_console_q6_protocol.py`) and Rust `shell-rs` client tests (`shell-rs/tests/console_protocol_fixtures.rs`).

## Serialization & Framing Notes

- Every positive fixture is a complete `Canvas/control_protocol.py` (v3) `ControlMessage` envelope (`version`, `type`, `request_id`, `deadline_ms`, `payload`) encoded with canonical sorted keys and LF line endings.
- Request fixtures carry `FIXTURE_REQUEST_DEADLINE_MS = 1900000000000`; responses and push events carry `deadline_ms: null`.
- `console.changed` push events are strictly content-free (carrying only `sequence` and optional `reset_required`); clients fetch appended reply text via `console.reply_tail.request` -> `console.reply_tail.response`.
- `after_offset`, `offset`, `max_chars`, and `total_chars` are counted in Unicode scalar values (Python `len(str)` / Rust `str::chars().count()`), not UTF-8 byte lengths; the Q6 fixtures include multi-byte UTF-8 text (`"Hello — 🌍, world!"`) to pin this boundary.

## Regenerating

```bash
python -m tldw_chatbook.Chat.console_protocol_fixtures
```
