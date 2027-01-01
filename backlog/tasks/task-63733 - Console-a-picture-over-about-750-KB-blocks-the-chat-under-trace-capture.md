---
id: TASK-63733
title: 'Console: a picture over about 750 KB blocks the chat under trace capture'
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 20:30'
labels:
  - console
  - trace
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
With trace capture on (the default), a message with a picture over about 750 KB stops at "Trace capture could not start". If the picture is in the first message, that one is sent and recorded without its request, and the next one is refused. The app accepts pictures up to 10 MB, on every model that takes pictures. The credential filter refuses any single text over 1,000,000 characters, and a picture travels as one long base64 text.

With PII redaction on, smaller pictures freeze the app instead: the address rule reads the base64 text and its time grows with the square of the size (about half a minute for 300 KB, three minutes for 700 KB, on a busy Mac).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A message with a picture over 750 KB, first or later in a chat, is sent and captured complete, and so is the message after it
- [x] #2 The same holds with PII redaction on, in a chat with project instructions, and on the agent and the direct path
- [x] #3 Rewriting a message with a large picture in place keeps its sent version, picture and text, in the trace
- [x] #4 A picture adds no noticeable wait to the credential and PII filters
- [x] #5 Any other text over the limit is still refused, and a picture over the limit that holds a known credential is left out whole
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce through the real controller, gateway and trace factory: picture first and later, PII off and on, with and without AGENTS.md.
2. Recognise a string that is one base64 picture and nothing else, and let it past both filters' text rules.
3. Keep the file bytes of a stored message copy out of the filters.
4. Check edit, delete, regenerate, in-place rewrite and custom PII rules.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A string that is one base64 picture and nothing else may now pass the credential filter's text limit. Raising the limit itself was no option: the text patterns take about a second per megabyte, on every send, for every picture in the chat.

- Credential filter: over the limit, a picture is searched for the known credentials only, and omitted whole if it holds one (a marker inside it would make it plain text over the limit for the next pass). Under the limit nothing changed. Pictures with text around them, SVG, unknown picture types and any other long text are still refused.
- PII redaction: pictures are not searched, and the address rule is skipped for text without an "@", which it cannot match. That also removes the wait for base64 inside a longer text. Custom rules get the message without its pictures, so a picture no longer uses up their 1 MiB input limit and takes the text out of the trace with it.
- What counts as a picture: the base64 text must be whole, its decoded start must be that of a PNG, JPEG, GIF, WebP, BMP, TIFF or HEIC file, and it may be no longer than the largest attachment (100 MB). Words or digits behind a picture header are searched like any other text.
- Stored copies: rewriting or deleting a sent message copies its sent version into the trace. The files in it are bare base64, so they now skip the filters and are put back after them. Before, a file over about 750 KB left the whole copy out. One copy is made for all turns that mask PII alike, instead of one per turn.
- A custom rule can mask a field name of that copy. The copy is then left out, as an unreadable copy was before; it does not stop the edit.
- Storage: editing or deleting a message with a large file now keeps that file in the trace, about 1.33 times its size, as it already did for smaller files.
- A chat that is already stuck: "Cancel" or "Send without capture" once, and the next messages are captured again. "Retry" is enough when the refused message is the one with the picture.
- A chat with custom PII rules and several pictures sent before this change may be refused once in the same way, because the trace held an omission where it now has the message.
- Not changed: a request that really cannot be checked (one text over 1,000,000 characters) still blocks the captured messages after it. That needs its own replacement rule in ADR-337.
- Tests: `test_console_project_instruction_traces.py` (real controller, gateway and trace; the committed test holds two cases, each on the agent and the direct path: first message without `AGENTS.md`, PII off, and later message with `AGENTS.md`, PII on. All eight combinations on both paths were run once and are not in the suite), `test_console_trace_credential_filter.py`, `test_console_trace_pii_masks.py`.
<!-- SECTION:NOTES:END -->
