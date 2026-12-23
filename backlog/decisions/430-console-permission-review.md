# ADR-430 Console permission review

Accepted 2026-12-11 for TASK-46171. Extends ADR-235, ADR-299 and ADR-332.

Use the existing captured request as the only source for proposed changes.
Present bounded, redacted replacement snippets, patch text or write content.
Reading the target to reconstruct a diff would exercise file access before consent.
Do not infer effects from an MCP tool name or promise that an edit will succeed.

Keep short closed choices for narrow panes and explain each supported choice
in the expanded menu. Apply remains explicit. Settings navigation leaves the
round pending. Use existing owner facts for repeated requests and grants.
Never infer a previous grant from a similar name or coalesce independent verdicts.

Printable commands require explicitly entering a visible review mode tied to
a mounted row in this generation. Drop mode on focus loss or replacement.
Global shortcuts could turn ordinary composer text into consent. Immediate
decisions remain single-call only in this mode. Use the existing submission
guards, deliberate review rules and feedback path.

Request text is hostile input. A path, tool name or preview can contain or
word-wrap into a line that reads like the card's own heading, profile or
scope. Draw a bar on every painted line of request text and keep trusted facts
in separate, unbarred widgets. Name patch targets with the parser that applies
the patch, not a second reading of its headers. Hide a whole preview when any
part looks like a secret; a patch's leading `+`/`-` column is removed for that
check, because it can hide a `password =` line from the scrubber.
A patch preview shows the lines the parser would apply, not the raw text, which
can open with a decoy hunk. Say `dry run` only for a tool that honours it.
