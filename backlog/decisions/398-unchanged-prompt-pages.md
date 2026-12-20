# ADR-398 — Checking unchanged Prompt Library pages

Accepted December 12, 2026 for TASK-1602.25. Extends [Prompt Library ownership](381-prompt-library-artifact-sync.md), [automatic exchange](396-automatic-prompt-library.md) and [scoped enrollment reads](397-scoped-sync-profile-reads.md).

## Context

A quiet exchange of 201 saved recipes across three pages invoked the enrollment guard 1,629 times. It opened write transactions even for accepted records without a pending edit.

## Decision

Allow a native owner to identify unchanged entries within a single validated exchange page. Only the Prompt Library opts in. Use a bounded read transaction with fresh enrollment checks at both ends and a selection check inside. Compare the native row and exact portable text, keyword membership and Trash evidence against the accepted source, identity and receipt. For incoming records require the acknowledged head and matching payload. Every missing, pending, held, unsupported or uncertain entry still uses the existing individual operations. Count every validated home identity in the full inventory, including unchanged ones.

The result can only omit work for that snapshot. Never use it to authorize a transfer, overwrite a record, clear a review or acknowledge a mutation. Close the transaction before any network request. An edit after the snapshot remains visible on the next pass. No wire or schema change.

## Alternatives

Version comparisons alone can miss keyword changes. A cached cursor can miss a restored home. Batching writes would change failure and revocation boundaries. Retain the complete scan and the per-change checks.
