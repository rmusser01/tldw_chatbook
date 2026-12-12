# ADR-404 Roleplay task actions and scope

Status: Accepted for TASK-33910.52, 2026-12-11

## Decision

Extend ADR-287 within the ADR-212 frame direction. The open work item owns the primary action and explanation of its effect. Supplemental details may collapse independently. Keep keyboard and mouse paths to the same guarded action. Preserve the existing destinations, the ADR-152 mode keys, ADR-299 focus rules and ADR-150/161 tokens and patterns.

The Console owns actual session state. Distinguish a new assistant session from a staged summary and human display name under ADRs 037, 046, 325 and 346. A stored resource, enabled conversation link and local sample are different evidence. Present the strongest supported claim only. Keep existing runtime inputs, permissions and retention. No automatic conversion of card copies to links or expansion of provider inputs.

## Alternatives and consequences

A permanently separate action column can hide the only usable action when the provider is blocked. A new project graph or automatic linking would change old conversations and disclosure scope. Prefer existing conversation links, explicit copy language and local diagnostics. Keep advanced tools available without requiring setup. Verify at small sizes and preserve draft ownership on failure. Further changes to runtime inclusion or persisted relationships need their own decision.

## Draft summary correction

Explicit Add to draft appends the sanitized, bounded summary to the editable native composer. The earlier staged reference used a notification label, and the native Library citation gate rejects card source types even with a corrected body (Chat/citation_evidence_models.py, reference_can_deliver). Keep that gate intact. Reuse the existing prompt paste path so the person can inspect, edit or undo before sending. Preserve prior text and separately staged evidence. Do not add attachments, hidden metadata or related lookups. Explain included fields before staging and mark partial text. Keep assistant identity, send controls and automatic behavior unchanged.
