# ADR-424 — Show effective access for the selected Console chat

Renumbering-Provenance: Originally ADR-383. Renumbered to ADR-411 to avoid a collision with 383-console-audio-notifications.md. Renumbered from ADR-411 to ADR-414 after 411-llamacpp-runtime-ownership.md landed on dev. Renumbered from ADR-414 to ADR-417 after 414-static-typecheck-gate.md landed on dev. Renumbered from ADR-417 to ADR-424 because open PR #4331 also claims ADR-417.

Status: Accepted for TASK-659.1

The workspace can change after a turn captures its profile and folder authority. A preview based only on Settings could promise access a run never received. Calling dispatch guards to populate a status bar could schedule work or change enforcement state.

Keep a transient, session-owned reference to the admitted roots and composed provider availability for the lifetime of the stream. Read the current registry and cached SSH status off the UI thread. Compare them with admission, respecting identity, mode changes and retained exclusions. Report only labels, modes and exclusion counts. Always read live shell, grant and kill-switch state from their owners. Discard stale results on selection or run changes.

The pinned control and its keyboard-accessible details are observers. Existing Settings controls own policy changes and revocation. Do not persist this view, probe SSH, allocate scratch, resolve a new authority or display excluded names. An unreadable source yields unavailable. This extends the presentation of ADR-094, ADR-174, ADR-240 and ADR-325 without changing their authorization rules.

The run admission helper must retain exclusions from either registry metadata or a frozen working-folder snapshot. Otherwise a removal before the first tool call would relax that run and the comparison would lose the pending change. The observer never advances the retained set.
