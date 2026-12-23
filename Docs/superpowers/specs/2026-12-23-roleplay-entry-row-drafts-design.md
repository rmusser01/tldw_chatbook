# Roleplay: ask before an in-item action drops unadded entry text

Task: TASK-33910.68. Builds on TASK-33910.67 (PR 4358). Approved by the owner
on 2026-12-23 ("Ask each time").

## Why

The lore book and dictionary entry forms always show some entry, so a new entry
is typed over an old one. Leaving the item asks about that text since
TASK-33910.67; picking another row, Delete, Move and Revert inside the item
still drop it silently.

## Approaches

1. **Ask Save / Discard / Stay each time (picked).** One question, already known
   from opening another item. Costs one dialog, only when text was typed.
2. Refuse with a message. Smallest, but the forms have no Clear button, so
   dropping text on purpose would need a new control.
3. Keep a draft per row. A new entry belongs to no row, and dictionary entry ids
   are positions, so a move or delete could tie a draft to another entry.

## Behaviour

- **Another row** (click, arrow keys, or a dictionary validation finding): the
  cursor goes back to the entry the form shows while the question is up. Save or
  Discard then goes to the picked row; Stay changes nothing.
- **Move up / down:** the question, then the move. A move that cannot happen
  (first row up, last row down) asks nothing.
- **Delete:** the question, then the delete. When the text is an edit to the
  entry being deleted, only Discard and Stay are offered.
- **Revert:** no second dialog. Its confirmation says the unadded text is lost;
  a Save first would be replaced by the revert.
- Only the entry text is asked about, saved or discarded. The Settings tab is
  left alone.
- Nothing typed, or a reload refilling the form: no question.
- A refused Save keeps the text, shows its reason and cancels the action.

## Non-goals

Per-row drafts, a Clear button, and the Add and Update buttons themselves.

## Left to the builder

`personas_screen.py` is near its size cap, so the flow lives in
`roleplay_draft_guard.py`. That module may not push a screen itself
(`test_quit_flow_prompt_choke_point.py`), so the screen hands it the prompt.
