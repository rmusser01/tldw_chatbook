# ADR-438 — Agent tool turn diagnostics

Status: Accepted for TASK-78366
Date: 2027-01-01

## Context

Issue #4711 shows a model turn finishing without a recorded tool step. A separate local reproduction produced a server parser error after visible commentary. Neither visible text nor a completed run tells us whether a call was recognized.

## Decision

Attach a closed protocol label, a normalized finish reason and a count of recognized calls to the existing diagnostic model lifecycle step when known. Keep these facts local to each call, including fallback requests. Project only validated facts from bounded diagnostic rows in the existing report reader under [ADR-358](358-bug-report-evidence-and-sharing.md). Legacy records stay readable. Do not persist raw finish strings, response text, schema names, arguments or reasoning in these fields.

Treat explicit tool format failures as unreadable replies. Keep permission review, provider selection and fallback policy unchanged. A progress sentence has no authority to start work. A normal text-only reply remains a reply. Never infer a call or retry by matching prose. Native tool support requires an endpoint and model configured for that protocol.

Retain the compact disclosure limit under [ADR-253](253-compact-discovery-before-plain-chat.md). Prefer verified serving capacity to guesses and explain the recovery when an unverified budget is exhausted.

## Alternatives

New recording and exporting raw responses would violate report scope. Automatically enabling native tools for all vLLM servers assumes a parser that the server may lack. Raising the unknown context limit risks overflowing small servers.
