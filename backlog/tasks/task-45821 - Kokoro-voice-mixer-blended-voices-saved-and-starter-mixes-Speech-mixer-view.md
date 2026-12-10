---
id: TASK-45821
title: 'Kokoro voice mixer: blended voices, saved and starter mixes, Speech mixer
  view'
status: In Progress
created_date: 2026-12-10 23:11
labels:
- tts
- speech
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Port soundglade/kokoro-voice-mixer (MIT) to chatbook, matching tldw_server PR #4466: people blend Kokoro voices into their own voice, and seven starter mixes ship by default, for those who want neither the stock voices nor voice cloning. This replaces the existing Voice Blends feature, which never produced a blended voice (two disconnected stores, silent af_bella fallback, audio layering on ONNX). Design: Docs/superpowers/specs/2026-12-10-kokoro-voice-mixer-design.md.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A Kokoro request whose voice is a recipe (e.g. af_nicole+af_aoede(0.2)) or a mix: ID speaks one blended voice on ONNX and PyTorch; unresolvable mixes and malformed recipes fail with a clear error instead of a fallback voice
- [ ] #2 Recipe grammar, validation verdicts and the seven starter mixes match tldw_server exactly
- [ ] #3 People can create, edit, rename, duplicate and delete saved mixes; deleted mixes leave voice lists but keep speaking where already stored
- [ ] #4 Blends saved by the old Voice Blends view become mixes without loss, and stored blend: selections keep working
- [ ] #5 Starter and saved mixes appear in every live Kokoro voice picker (playground, both audiobook pickers, Settings default voice), and a newly saved mix is selectable without restart
- [ ] #6 A Voice Mixer view (Speech sidebar row, Voice tools button, playground link when Kokoro is selected) lets people build, preview, surprise-me, save and use a mix
- [ ] #7 The old mixing switch, voice:weight grammar, audio-layering path and engine blend store are removed, with backup/recovery fence coverage preserved
- [ ] #8 Lab user guide documents the mixer, recipe syntax, starters (with MIT credit) and delete behaviour
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
