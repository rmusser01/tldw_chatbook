# Lab UX review — Can I trust what happens next?

11 December 2026 · tldw_chatbook · working tree at `b29d18c84f` · design review only

## 1. Executive summary

Keep **Lab → Models / Speech / Evals**. Change what each mode tells people before they act. Someone choosing a model needs to know what will answer their next message. Someone dictating needs to know which processor will hear them. Someone comparing models needs to know whether two different models will actually run. Today, a visible selection, a “Ready” badge or a named target can answer a different question.

**First protect Speech work and verify the active dictation policy.** In an isolated session, leaving the Playground for Voice Profiles and returning lost an authored draft. Selecting Spanish changed the control while the settings used to construct the service still said English. There is a separate code-level risk when changing local-only mode after initialization. No recording or external transmission was tested or established.

**Then fix the decision points.** Show the effective model and scope beside Use, Generate and Run. Make the first useful action reachable on a short terminal. Keep expert routes direct. A new destination would leave the underlying state mismatches intact.

## 2. Overall assessment

Lab works best when a user already knows the object they need. A stopped download has an unusually good route back. A word-bench user can inspect results without repeatedly reaching for a mouse. The weakest journeys start with a goal that crosses owners, such as “use this model here” or “try another voice without losing my script.”

| Mode | Dominant element on opening | Immediate question | Design judgment |
|---|---|---|---|
| Models | Runtime list and llama.cpp launch form | How do I get a working chat? | Strong for launching a known binary. The first form implies a binary and GGUF are universal prerequisites. Surface connection choices ahead of launch details for unconfigured users. |
| Speech | Generate and five adjacent actions above provider and script at 120 columns | Am I speaking text, dictating or processing a file? | The production surface is useful, but live input is secondary and file input belongs elsewhere. Group script, destination and Generate together. |
| Evals | Empty Catalog, repeated sample directions and a blocked Run | What can I test and what will it invoke? | The object browser scales conceptually to returning work. First use needs one visible choice with its effects. |

## 3. Method and limits

Three independent reviews covered cognitive walkthroughs, interaction design and information architecture. The product lead inspected the implementation and ran the UI separately, then reconciled the reviews against the same paths. No participant data. Persona behavior, anticipated mistakes, frequency and proposed effects are hypotheses.

- **O** means observed in Textual 8.2.8 Pilot. The repository test app with completed setup, temporary Windows profile, null test credentials and repository network guard mounted each real screen via push_screen. Captured rendered strips and SVGs after resizing 120×40 → 80×24 → 100×30 → 160×50 → 200×60. Inspected focus, content, rail activation and synthetic drafts. This tests mounted screens, not the exact F2 cold-start focus path. One targeted bracket-wrap test ran alongside the probe. Other tests cited below were read.
- **I** means implementation, including cited test contracts. **D** means documented behavior. **H** means design inference. **?** marks an unresolved behavior. Unless marked O, walkthroughs reconstruct paths from I/D. Consequences are analytical. Proposed copy and layouts are illustrative.
- No paid calls, model downloads, microphone use, real inputs, live inference, destructive operations or full test sweep. No empirical timing, restart, assistive technology or native terminal compatibility claims. Real provider errors, performance, spend, audible quality and long-lived job survival need separate validation. Existing unrelated working-tree edits were left alone.
- Grounding included [Lab guide](../User_Guide/lab.md), [architecture index](../Architecture/README.md), [Speech](../Architecture/speech.md), [Evals](../Architecture/evals.md), [design language](../../backlog/docs/design-language.md), [patterns](../../backlog/docs/component-patterns.md), [live verification](../../backlog/docs/lessons-live-verification.md), [testing evidence](../../backlog/docs/lessons-testing-evidence.md) and [ADR-299](../../backlog/decisions/299-tui-keybinding-and-footer-hint-conventions.md). Relevant decisions include 114/117 (runtime authority), 304/306 (Speech ownership), 349/352 (skill evaluation and config). No architecture change adopted.

### Evidence key

Paths below are relative to `tldw_chatbook/` unless prefixed Tests. Line ranges identify behavior at review time. Codes in subsequent tables inherit these references.

| Key | Implementation and corroboration |
|---|---|
| N | [mode strip](../../tldw_chatbook/UI/Screens/lab_mode_strip.py) 26–30, 93–115, UI/Screens/lab_frame.py 85–123, 360–381, 510–553, UI/Lab_Modules/lab_rail_store.py 21–48, app_lifecycle.py 1824–35, css/features/_lab.tcss 21–96. Tests/UI/test_lab_frame_mode_keys.py and test_lab_mode_strip.py |
| M | [Models](../../tldw_chatbook/UI/Screens/llm_screen.py) 208–236, 567–706, 3391+, 4856–4939. UI/LLM_Management/llamacpp_setup_view.py 180–181 and vllm_setup_view.py 393, 702. Tests/UI/test_lab_server_status.py and test_vllm_lab_workflow.py |
| A | UI/Screens/model_curated_view.py, model_remote_view.py, model_external_view.py 127–185, model_installed_view.py 1458–1616. Widgets/ModelArtifacts/plan_panel.py 111–148 and install_modal.py 111. Models 193+, 775–912, 1237+, 1837+ |
| C | UI/Screens/settings_screen.py 1305–1315, 1685, 7011, UI/Console_Modules/left_rail.py 706, [ADR-114](../../backlog/decisions/114-llamacpp-lab-console-connection-authority.md), [ADR-117](../../backlog/decisions/117-vllm-lab-console-readiness-and-profiles.md) |
| S | [Speech](../../tldw_chatbook/UI/Screens/stts_screen.py) 48–71, 110–136, 211–255, 338–361, 459–489, UI/STTS_Window.py 1872–1920, 1985–2085. Tests/UI/test_speech_rail_navigation.py |
| P | UI/Speech/speech_playground_pane.py 166–235, 282–285, 2688–2717, 2815–2828, speech_synthesis_mixin.py 133–365, 400+, [speech_playback_mixin.py](../../tldw_chatbook/UI/Speech/speech_playback_mixin.py) 147–196, 464–547, 1195–1227, 1364–1409. Tests/UI/test_speech_result_delivery.py and test_speech_footer_scope.py |
| D1 | [Dictation](../../tldw_chatbook/UI/Dictation_Window_Improved.py) 282–345, 411–462, 593–647, 944–966, 1087–1141. Audio/dictation_service_lazy.py 934–957, 1852+, UI/Screens/library_screen.py 27921–28033 and [file guide](../Features/TRANSCRIPTION.md) 217–228 |
| E | [Evals](../../tldw_chatbook/UI/Screens/evals_screen.py) 785+, 857–919, 1256–1503, 1641+, 2497–2516, 3048–3076, 3266+, 3345+, 3841–3861, 3937+. Tests/UI/test_evals_screen.py covers dirty selection, sample completion, failure and kept cells |
| W | UI/Evals/library_rail.py 541–575, 918–936, 1045–1047, bench_editor.py 991–1019, evals_state.py 136–161, 233–265, [sample_bench.py](../../tldw_chatbook/UI/Evals/sample_bench.py) 287–294, 351, 512–525, 638–686, 902–909. Evals screen 1200–1240. Evals/word_bench/capture_client.py 239–257 |
| K | UI/Evals/skill_eval_panel.py 20, 374–409, skill_eval_launch.py 83–100, Evals screen 2083+, 2641–2740, Evals/skill_eval/runner.py 125. [ADR-349](../../backlog/decisions/349-skill-eval-sub-harness.md) |

## 4. Current capability inventory

| Surface | Visible and conditional work | Boundary worth teaching |
|---|---|---|
| Shared (N) | F2 Lab, Ctrl+P navigation, chips, bracket focus and Enter, collapsible Catalog and Inspector, footer, F1 | Modes route to separate screens. Rail visibility can persist across them. Focus movement alone does not navigate. |
| Models (M,C) | Llama.cpp, Llamafile, Ollama, vLLM, ONNX, Transformers, MLX-LM. Runtime-specific setup, binary detection/browse, source, launch/stop, advanced settings, server status, vLLM profiles and deletion confirmation, eligible Console adoption/default actions | Capabilities differ per runtime. A runtime profile is a launch recipe. Cloud key setup lives in Settings. |
| Acquisition (A) | Curated install, Installed management, activation where supported, reconcile and guarded deletion, External Parakeet directory verification/copy/removal, Remote Hugging Face GGUF variants, local file use, memory estimates, review, Details, progress and resume | External GGUF on the launch form uses a file in place. External in the rail is a different, specialized path. Remote is a download source. |
| Speech (S,P,D1) | Playground text/sample/clear, Test, Refresh, provider/model/voice/format/speed, conditional reference and controls, Generate, temporary result, provenance, autoplay, play/pause/stop, regenerate, Save as…, profiles, Studio overrides, audiobook/podcast, cloning, live dictation with transcript export | Audio Effects is a placeholder (UI/Speech/speech_effects_pane.py 29–50). No universal free voice audition established. File ingestion is in Library. OmniVoice cloning requires reference and transcript via profile. |
| Evals (E,W,K) | Sample, word, character and skill benches. Dataset creation, snippet/probe import, steering, targets, save, guarded delete, run/progress/cancel, history. Word lenses, baseline, sort and export. Skill subject picker/path, depth, generator/judge, report, rerun and previous comparison | Engines differ. Skill eval scores without executing the skill. Word results are token evidence. A comparison of skill reports is not a universal model leaderboard. Classic engine APIs alone do not establish a visible action. |

## 5. Current information architecture

```text
F2 Lab → Models (llm) ↔ Speech (stts) ↔ Evals (evals)   [each chip reaches both peers]
          runtime/file    production      bench → run group → evidence
             ↕                ↕                 ↑
Settings  provider/key    global TTS       eval defaults + provider config
Console   Alt+M/chat      playback/mic     no verified “adopt winner” path
Library   source media → file ingest       skills can be subjects
```

“Lab” suggests experimentation (H). It also contains everyday production and persistent changes. The highlighted shell and strip help, but a title of Models plus “Manage providers, models, and endpoints” directs a key holder toward server administration. Likewise, “Catalog” means navigation in two modes and a collection of actual records in the third. Keep the shared frame and qualify the rail by its contents.

| A person may mean | System objects | Evidence required before claiming success |
|---|---|---|
| “My model” | Provider supplies access, endpoint is the address, runtime serves an artifact, model ID selects an API resource | Known to catalog ≠ downloaded ≠ loaded ≠ API verified ≠ selected for this chat. Show identity and last check. |
| “My settings” | Saved defaults, launch profile, Studio override, current request or active conversation | Name the owner, lifespan and precedence at edit and success. |
| “My experiment” | Dataset/subject, bench recipe, target record and steering, effective server, captured run | Show resolved values for this run and changes on rerun. A display name proves none of these. |

## 6. Behavioral personas

Analytical models only. Frequency is a recruitment assumption.

| Persona and cadence | Goal, knowledge and mental model | Entry → success | Uncertainty and cost of error | Disclosure |
|---|---|---|---|---|
| A First use, once | Chat now, little infrastructure knowledge, model as assistant | Setup/Console → first reply | Binary or key required? Abandonment or unintended paid use | Two setup paths, then scoped test |
| B Local-first, periodic | Knows hardware and privacy constraints, local means inputs stay here | Models/Speech → confirmed local processor | Download vs inference, remote fallback, unwanted exposure | Route and disk first, hashes on demand |
| C Practitioner, daily | Knows IDs, servers and sampling, expects reusable environments | Alt+M/Lab → switch without changing others | Stale endpoint or wrong default contaminates work | Direct keys, profiles, optional technical detail |
| D Speech producer, frequent batches | Knows scripts and voices, expects a studio | Speech/Library → reusable output | File vs mic, costs, lost text or recording | Source, destination and result first |
| E Researcher, repeated campaigns | Understands controls and metrics, expects reproducible trials | Evals → defensible comparison | Duplicate targets or partial evidence mislead decisions | Identity, coverage and assumptions up front |
| F Troubleshooter, episodic | Knows symptom, expects repair in context | Console error → same conversation working | Wrong fix scope or accidental resend | Cause, targeted repair, explicit retry |
| G Returning user, weeks apart | Remembers outcome, forgets terms | F2/history → resume confidently | Hidden panes and stale choices cause rework | Last state, named next action, visible help |

## 7. Workflow coverage matrix

P = prioritize because of reach, repeated cost, difficult recovery or high consequence. R = regular work with a workaround. S = specialized. These are judgments, not usage counts. A star links by number to a walkthrough. “Gap” describes the reviewed UI only.

| # | Intention | Priority | Current route, limit or recovery |
|---|---|---|---|
| 1★ | Start chatting | P | Setup/Console or F2 → Models. First Lab form assumes local runtime knowledge (M,C). |
| 2★ | Use my key | P | Settings → Providers & Models, then confirm the intended chat (C). |
| 3★ | Download and run locally | P | Curated or Remote → review → install → compatible runtime. Acquisition and serving separate (A,M). |
| 4★ | Connect existing server | P | Llama.cpp → Verified connection → existing URL → Check connection. Verify ID before adoption (M,C). |
| 5 | Find hardware fit | R | Remote variant and memory information plus install space review. Unknown memory or runtime overhead prevents a guarantee (A). |
| 6 | Know it works | P | Check specific runtime readiness, then chat selection. Generic status insufficient (M). |
| 7 | Alternate providers | R | Console Alt+M for configured choices. Verify each chat, avoid repeated default writes (C). |
| 8 | Change Console model | P | Alt+M or eligible Use in Console. New-chat default separate (C,M). |
| 9 | Tune inference | S | Runtime-specific launch fields or vLLM profile vs conversation parameters. Verify scope before restart (M). |
| 10★ | Resume transfer | R | Reopen same install plan, check retained bytes and Resume (A). |
| 11 | Free disk | R | Installed → Delete → review and confirm. Busy checks, cancellation focus restoration. Removing a source reference is distinct (A). |
| 12 | Diagnose failure | P | Identify ID, endpoint, stopped process or key. Compare specific readiness with Console choice (M,C). |
| 13 | Ensure no external processing | P | Inspect actual route per operation. No Lab-wide proof of zero networking. Acquisition and inference differ (D1,M,P). |
| 14★ | Transcribe a file | P | Library → Local Audio/Video, not the live recorder (D1). |
| 15★ | Speak text | P | Playground → choose route and voice → Generate → current result (P). |
| 16 | Audition voices | R | Reuse short text, change voice and regenerate. Save wanted takes before replacement. Assume possible calls (P). |
| 17★ | Use offline speech | P | Local TTS or dictation policy, preinstall dependencies and verify effective route (D1,P). |
| 18 | Identify speech downloads | R | Match exact provider to model and dependencies. Parakeet setup in ingest, OmniVoice package and tokenizer in guide. No single checklist (A,D1,D). |
| 19 | Reuse output | P | Audio Save as…, transcript export or profile where available. A profile is not an audio copy. No universal clipboard action verified (P,D1). |
| 20 | Correct bad audio | R | Check captured voice, change speed/model/parameters, generate again, compare saved takes (P). |
| 21 | Multitask during synthesis | P | Progress and playback are different. No verified durable queue or universal background guarantee (P,S). |
| 22★ | Recover speech work | P | Correct readiness errors in place. Visiting a different rail view can destroy the draft (P,S). |
| 23★ | Compare two models | P | Word targets may be variants on one server. Verify identities before interpreting deltas (W). |
| 24★ | Try first eval | P | Configured sample creates data and runs. Otherwise follow Settings guidance (W,E). |
| 25 | Reuse configuration | R | Import/create dataset, select explicitly or risk newest fallback, New bench, add targets and Save. Character path needs probes (W 630–692,E). |
| 26★ | Evaluate skill | P | New skill eval → subject/depth/two picks → Run. Quick blocked without models (K). |
| 27 | Predict spend and time | P | Skill estimates calls with retries. Calls ≠ price or ETA. Word/character cost depends on work and backend (K,E). |
| 28 | Monitor progress | R | Active counters and run group. Inspect current operation before changing selection (E). |
| 29★ | Stop and retain results | P | Cooperative cancellation or skill Stop run. Review incomplete coverage (E,K). |
| 30 | Explain poor score | R | Inspect word evidence and baseline or skill dimension, anti-pattern and cell details. Check failures before interpretation (E,K). |
| 31 | Compare past runs | R | Skill Compare with previous when available. Word baseline inside grid is not arbitrary historical comparison (D,E). |
| 32 | Export analysis | R | Loaded word grid → e in supported focus. Other engines’ equivalent export not established (E). |
| 33 | Reproduce last month | P | Reopen saved bench, check changed data, route and steering. No guarantee of identical effective backend or output (W,K). |
| 34★ | Repair chat and return | P | Trace Console → runtime or Settings → same conversation. No universal contextual round trip verified (C,M). |
| 35 | Use new install | P | Complete #3, verify API, explicitly adopt and check chat. Do not infer adoption from install (A,M,C). |
| 36 | Evaluate configured model | P | Word path reads configured llama.cpp route, not the chat’s temporary choice. Skill has its own pickers (W,K). |
| 37 | Adopt winner | R | Manually match ID to Console Alt+M then optionally save default. Steering may not transfer (C,W). |
| 38 | Leave active job | P | Recheck install progress or saved runs. In-screen selection changes are better evidenced than route exit (A,E). |
| 39 | Switch modes safely | P | Brackets + Enter, verify each save boundary. Speech axes ≠ text, skill choices persist, explicit bench Save matters (N,S,K,E). |
| 40 | Locate configuration | P | Settings for durable provider/global values, Lab for runtime or studio work, Console for this conversation (C,S). |

## 8. Detailed cognitive walkthroughs

Each step separates intention, cue, action, expected outcome, feedback, likely wrong turn and recovery. Severity rates the step risk using §14. The last line gives a completion test and a shorter route. Arrows count conceptual decisions, not measured keystrokes. Only explicit Pilot traces are measured.

### 1 · “How do I start chatting?” — A

Fresh install, no known provider. Assume setup is dismissed and Lab reachable. Goal is one successful answer. The wizard itself was outside the mounted sample (M,C).

|Step|User intention|Visible information|Available action|Expected feedback|Actual feedback|Friction|Severity|
|---|---|---|---|---|---|---|---|
|1|Find a model|F2 Lab|Open|Setup choices|O Models, llama.cpp, Ready|May infer local tools mandatory. Return to setup or Settings|3|
|2|Choose a path|Start Server, binary and GGUF|Browse or choose Curated|A working assistant|I local prerequisites only|Need to distinguish API vs installation first|3|
|3|Try chat|Console selection|Inspect Alt+M and send safe test|Reply from chosen ID|I separate chat choice|Wrong ID? Change chat, not all defaults|2|

Done when the intended model answers. Replace runtime classification → search elsewhere → return with choose hosted/local → verify → chat.

### 2 · “I have a key. Where does it go?” — A, G

Provider account and test key available, existing used chat. Goal is a configured provider active there (C,M).

|Step|User intention|Visible information|Available action|Expected feedback|Actual feedback|Friction|Severity|
|---|---|---|---|---|---|---|---|
|1|Connect provider|Manage providers, Remote|Inspect rail|Key field|I Remote browses files|Wrong object. F4 → Providers & Models|3|
|2|Save access|Provider settings|Enter key and model, save|Access verified|I saved scope explained, save alone cannot prove reply|Invalid? Correct credential or URL, keep secret masked|2|
|3|Use it here|Existing chat|Alt+M, select|Current model changes|I used chat retains its own choice until changed|Extra context switch, inspect before sending|2|

Done when the used chat responds and unrelated chats retain their intended choices. Provide a direct Settings link and return with “Choose for this chat”.

### 3 · “Run a model on my computer.” — B

No local artifact, sufficient disk unknown, network permitted for acquisition only. Assume compatible GGUF and executable available for launch (A,M,C).

|Step|User intention|Visible information|Available action|Expected feedback|Actual feedback|Friction|Severity|
|---|---|---|---|---|---|---|---|
|1|Find a fit|Curated, Remote, runtime names|Compare variants|Will it fit?|I size and hardware evidence vary|Disk vs memory confusion. Choose smaller or inspect estimates|2|
|2|Approve transfer|Review and Details|Inspect licence, path, space, hashes, confirm|Bounded download|I progress, single active install|Good informed choice. Wait or reopen interrupted plan|0|
|3|Run locally|Installed vs runtime source|Select compatible source, executable, host and start|Working model|I process and API states separate|A ready badge alone is ambiguous. Inspect runtime error and ID|3|
|4|Use in chat|Eligible adoption|Use in Console|Right chat, unchanged defaults|I distinct default action|Verify model and local address before sending|2|

Done after local endpoint verification and a successful chat. Preserve review, link completed install → compatible launch → current chat. Never auto-send a prompt.

### 4 · “I already have a server running. Connect to it.” — C, F

Known compatible server and address, no need to start or own a process. Goal is to adopt the verified model in the current Console (M,C, UI/LLM_Management/llamacpp_setup_view.py 148–187, 387–389, 511+, 649+).

|Step|User intention|Visible information|Available action|Expected feedback|Actual feedback|Friction|Severity|
|---|---|---|---|---|---|---|---|
|1|Reuse existing service|Start Server, executable and GGUF|Scroll past launch and preview|Connect without local files|O existing URL outside initial 120×40 viewport. I Verified connection below launch|May attempt duplicate start. Bypass launch fields|3|
|2|Check address|Existing server URL, Connection unchecked|Enter URL, Check connection|Server identity|I check and verified-model selector|If no ID or unreachable, correct URL and recheck before adoption|2|
|3|Adopt temporarily|Use in Console and Make default…|Choose verified model and Use|Chat points to service|I separate durable action|Verify chat, leave external process alone|1|

Done when the exact server ID is active without launching or persisting anything else. Put “Connect existing server” beside “Launch local server” and reuse the existing check. Keep advanced launch preview and Copy redacted on the launch path.

### 10 · “Can I finish yesterday’s download?” — G

Interrupted transfer with matching retained staging data. Goal is one complete install without avoidable retransfer (A).

|Step|User intention|Visible information|Available action|Expected feedback|Actual feedback|Friction|Severity|
|---|---|---|---|---|---|---|---|
|1|Find unfinished item|Catalog, install status|Reopen same model|Prior progress|I review names stopped bytes when recognized|Must remember item. If absent, check revision and storage|2|
|2|Continue|Resume download|Confirm|Remaining transfer|I speed, bytes, time left or named concurrent job|Wait for other job, retry same plan|1|
|3|Confirm completion|Installed list|Inspect artifact|Ready to use|I installation does not start server|Follow #3 for launch|2|

Done when the verified artifact appears once. Add an interrupted-item link to the existing review. Do not promise reuse after revision changes.

### 14 · “Transcribe this recording.” — D

Local audio file, no microphone needed. Expect a retrievable transcript with a known processor (S,D1).

|Step|User intention|Visible information|Available action|Expected feedback|Actual feedback|Friction|Severity|
|---|---|---|---|---|---|---|---|
|1|Find transcription|Additional features → Speech Recognition|Open|File picker|I Start Dictation and transcript|Different input. Leave without activating mic|3|
|2|Choose file|Library Local Audio|Choose provider, language, files|File and route confirmed|D exact model options depend on provider|Local Audio describes source. Inspect processor|3|
|3|Obtain text|Start ingest|Start and inspect media|Reusable transcript|I Library ingestion workflow|If unavailable fix provider/assets and retry there|2|

Done when text is accessible against the source. Replace the wrong turn and destination search with “Transcribe file → Library” beside “Dictate live”.

### 15 · “Make an audio copy of this text.” — D

Playground open, configured test voice. Want a saved take, not just playback (P,S).

|Step|User intention|Visible information|Available action|Expected feedback|Actual feedback|Friction|Severity|
|---|---|---|---|---|---|---|---|
|1|Set voice and script|Generate precedes text, seeded example|Choose axes, replace text|Review input and destination|O at 80 only opening line visible|May generate sample. Scroll and verify script|2|
|2|Hear it|Generate, Test|Generate once|Progress or remedy|I validates input, temporary result may autoplay|Test is not audition. Fix missing voice/key first|2|
|3|Keep it|Current result, Save as…|Save before retry|Persistent output|I result includes captured provenance|Changing selectors is not regenerating. Check captured take|1|

Done when exported audio can be reopened. Put source and route above Generate, expose result action on completion. Keep Save explicit.

### 17 · “Use only local processing.” — B, D

Live speech selected, local engine assumed installed. Test the policy before any capture (D1). TTS separately needs a local provider and matching assets.

|Step|User intention|Visible information|Available action|Expected feedback|Actual feedback|Friction|Severity|
|---|---|---|---|---|---|---|---|
|1|Choose exact engine|Language, Provider|Select Spanish and Faster Whisper|Next service uses both|O control values es/faster-whisper, settings en/auto|No reliable confirmation. Withhold sensitive input|3|
|2|Restrict an initialized service|Local processing only|Enable|Enforced before next capture|I badge and list update, no corresponding service update on this branch|Policy can diverge. Stop, verify effective service independently|4|
|3|Check readiness|“All processing happens locally”|Inspect before Start|Named local engine|I service uses its own privacy state and fallback|UI claim alone insufficient. No verified in-view repair for stale state|4|

Done only when a fake recorder proves the approved engine and no remote dispatch. Replace preference → assume → capture with preference → acknowledged effective route → enable capture.

### 22 · “Fix the voice without losing my script.” — D

Synthetic unsaved text, provider or voice needs correction. Goal is the original draft plus a new take (P,S). Failure is modeled, navigation loss observed independently.

|Step|User intention|Visible information|Available action|Expected feedback|Actual feedback|Friction|Severity|
|---|---|---|---|---|---|---|---|
|1|Diagnose|Test, voice, readiness reason|Adjust in pane|Text survives|I readiness checks can block generation|Stay in place or copy text before leaving|2|
|2|Inspect another profile|Voice Profiles|Enter, then Playground|Original script|O editor count 1 → 0 → 1, draft gone|Re-enter from external copy, no in-view restore seen|4|
|3|Try sample instead|Sample text or r|Activate then undo|Reversible insertion|O abc replaced, Ctrl+Z did not restore it|Same loss by another path. Stop and restore copy|4|

Done when the exact script survives both paths and retry uses it. Preserve text in memory and offer one undoable insertion.

### 23 · “Which of two models performs better?” — E, C

Dataset, configured llama.cpp route, two desired models. Want comparable evidence with distinct identities (W,E).

|Step|User intention|Visible information|Available action|Expected feedback|Actual feedback|Friction|Severity|
|---|---|---|---|---|---|---|---|
|1|Control inputs|Dataset, New bench|Select explicitly, create|Fixed test set|I draft may otherwise use newest|Verify dataset before Save|2|
|2|Add two models|+ New target|Name A and B|Two model choices|I name and steering, configured ID or default|Both may resolve alike. Inspect records before run|3|
|3|Compare|Run, grid, baseline|Run then switch baseline|Model effect|I common URL, per-target model ID, possible steering differences|Shared address alone does not prove identity. Recheck variables|3|

Done only when the intended difference is documented and coverage comparable. Replace naming and external cross-check with an identity preview and explicit model vs prompt comparison.

### 24 · “Let me try my first evaluation.” — A, E

Empty history, sample path exposed. Goal is understandable first evidence without surprise execution (W,E).

|Step|User intention|Visible information|Available action|Expected feedback|Actual feedback|Friction|Severity|
|---|---|---|---|---|---|---|---|
|1|Find next step|Repeated directions, blocked Run|F6 then Tab ×3|Sample action|O reached at 80 despite absent initial label|Several scroll owners. Focus reveals action|3|
|2|Try example|Create sample bench|Activate|Possibly just create|I also runs, disclosed in hint and tooltip. May reuse existing target|Check route first, avoid repeated activation|3|
|3|Get result|Progress or setup reason|Open run or correct Settings|Interpretation|I completion respects changed selection|Return to Runs if selection stayed elsewhere|1|

Done when a sample group is identifiable and the user can explain what ran. Show “Create & run sample” directly in empty Detail with target and a draft-only alternative.

### 26 · “Check this skill quickly.” — E, G

Valid skill, no eval model inventory. Expect a static check without setup (K).

|Step|User intention|Visible information|Available action|Expected feedback|Actual feedback|Friction|Severity|
|---|---|---|---|---|---|---|---|
|1|Pick subject|+ New skill eval, store or path|Choose subject|One selected skill|I last choice wins, picks saved|Check active subject before leaving|1|
|2|Avoid model calls|Quick, zero calls|Run|Static report|I generator and judge required regardless of depth|Setup detour, sample may itself run. Avoid if unwilling|3|
|3|Interpret result|When targets available, report|Inspect grade, depth and evidence|Appropriate confidence|I estimated vs assessed vs certified labels|Do not interpret depth as external certification|2|

Done when a valid static report needs no inference setup. Hide irrelevant selectors for Quick, retain them when increasing depth.

### 29 · “Stop now and keep what finished.” — E

In-flight word bench with captured cells. Goal is no further scheduled work and identifiable partial results (E,K,N).

|Step|User intention|Visible information|Available action|Expected feedback|Actual feedback|Friction|Severity|
|---|---|---|---|---|---|---|---|
|1|Locate stop|Progress, Inspector or handle|Expand Inspector if hidden|Visible cancel|I bench cancel lives there, skill Stop elsewhere|Hidden pane adds search during costly work|3|
|2|Limit work|Cancel|Activate once|Keep completed cells|I cooperative, “captured cells are kept”|Wait for settlement. In-flight work may finish|1|
|3|Assess partial|Runs|Inspect group status|Known coverage|I cancellation and kept cells tested|Do not compare as complete. Rerun deliberately|2|

Done when the partial group is recoverable and further scheduling has ceased. Mirror the existing cancel action next to persistent progress with completed/total.

### 34 · “My chat stopped working. Get me back here.” — F

Used conversation and failed request. Need correct target, intact draft and user-controlled retry (C,M).

|Step|User intention|Visible information|Available action|Expected feedback|Actual feedback|Friction|Severity|
|---|---|---|---|---|---|---|---|
|1|Identify failure|Chat model and error|Inspect Alt+M, F2|Same target highlighted|O generic launch surface in mounted Lab. I F2 addresses Models|Match endpoint and ID manually. Use Settings for auth|3|
|2|Verify fix|Server chip, runtime detail|Check specific server, repair or restart only if owned|Verified API|I process liveness and API evidence separate|A second server can mask failure. Recheck exact target|3|
|3|Resume|Use in Console or chat selector|Return, verify conversation, retry once|Same context|I active choice differs from future default|No universal return proof. Avoid duplicate prompts|3|

Done when the same conversation receives one intended reply. Carry a return link and requested identity through repair, with explicit retry only.

## 9. Interface-state assessment

Read across each row for cause, available action, blocked action and what survives. Unless explicitly verified, do not infer that navigating away preserves a worker.

| State | Current signal and next move | Safety, exit and completion judgment |
|---|---|---|
| First launch, no provider | Setup precedes this probe. O default Lab form names local prerequisites, no cloud entry in rail (M) | A user can leave without launching. Need explicit “No chat connection verified” and setup choices. |
| No installed model | Curated/Remote, external path or existing server (A,M) | Empty local inventory should not imply no usable hosted model. Show both alternatives. |
| Partial provider, missing/invalid key | Settings can store selections, Speech Test and request checks can surface blockers (C,P) | Distinguish saved, unchecked and rejected. Offer masked edit and recheck. No real rejection tested. |
| Configured but no available IDs | Check connection and verified-model selector (M) | Separate empty response from failed discovery. Do not enable adoption on stale evidence. |
| Unreachable endpoint or offline | Check connection, scoped error or preflight (M,W) | Keep local options available. Identify host safely and provide retry. Offline is not proof a local dependency is installed. |
| Optional engine absent | Provider readiness or package-specific instructions (P,D) | Preserve text while visiting setup. State package vs missing weights vs unsupported platform. |
| Insufficient disk | Review path and free space, insufficient-space recovery, Installed deletion (A) | Block unsafe install, return to same plan after cleanup. Deletion requires intentional confirmation. |
| Insufficient hardware | Remote memory projection when available (A) | Fit is an estimate. Include unknown and headroom, allow smaller variant. No stress test. |
| Downloading or interrupted | Bytes, rate, ETA, named busy job, matching Resume (A) | Distinguish active, stopped with retained bytes, discarded and verified. Confirm staging before promising resume after cancellation. |
| Installed but unloaded | Installed inventory vs separate launch source (M,A) | Safe to inspect. Installation is complete before serving. Keep next action near artifact. |
| Loading or ready | vLLM loading, ready to start, ready and attention states. O generic Ready even with zero tracked servers (M) | Show object-specific evidence. A running process may not answer. Stop only an owned process. |
| Generating, failed, succeeded | Input checks, worker, current result and Play/Save as… (P) | Stop controls playback. Save before replacing. A failed attempt must not silently relabel an older success. Cross-route survival unverified. |
| Empty or large history | O repeated empty guidance. Benches, datasets and runs share sectional rail (W) | Empty sample can be obscured. Large-history retrieval effort is H. Measure with many similar names before adding search. |
| Running, cancelling, partial | Counters, cooperative cancel and saved captures (E,K) | Safe to change selection in covered cases. Wait for settled status. Explicitly separate completed, failed and unattempted counts. |
| Run failed or missing results | Preflight and failure notifications, no grid commands without loadable data (E) | Keep cause and retry adjacent. Missing evidence must not read as zero score. |
| Unsaved changes | Bench dirty-state protections, skill picks saved as made, Studio settings guard, Playground text loss (E,K,S) | Tell users “Saved”, “Unsaved” or “Temporary”. Do not rely on a common shell to imply common persistence. |
| Leave, return, restart | O rail change loses text. I axes bounded to process, rail state saved, run data in DB, adopted chat separate from defaults (N,S,C,E) | Never promise job continuation from persisted history. Verify recovery after crash independently of ordinary navigation. |

## 10. Heuristic evaluation

| Observed pattern | Why it matters | Design implication |
|---|---|---|
| Install review puts space, destination and licences before hashes (A) | Recognition over recall and progressive disclosure reduce memory load while preserving provenance | Reuse this hierarchy for execution review. Keep deeper evidence reachable by keyboard. |
| Ready beside zero servers (M) | Norman’s gulf of evaluation and Nielsen’s visibility principle. The screen answers whether the surface loaded, while the user asks whether a request will work. | Use a named subject and observable state. |
| Seven runtime families before acquisition (M) | Hick–Hyman and information scent. A novice must classify unfamiliar options before choosing a route. Experts already know the name. | Give novices a short goal choice without inserting a gate for experts. |
| Speech actions precede the input, route and output (P) | Gestalt proximity and direct manipulation. The effect of a verb should be clear from its neighbor. | Group sample with editor, Generate with route, Stop with player. |
| Provider controls diverge from effective settings (D1) | Human-AI trust calibration and error prevention. A local badge changes willingness to share sensitive material. | Publish confirmed execution state only. |
| Sample replacement and view change (S,P) | User control, freedom and recovery require an inverse operation or a retained draft. | Prefer reversible actions over repeated warnings. |
| Evals gated commands, missing Evals prerequisites, F6 differences (E,N) | Consistency, flexibility, diagnosis and help. Contextual hints help skilled users when focus and prerequisite are visible. | Extend grid-style key scoping and inline reasons. Remove duplicate empty guidance. |

## 11. Keyboard and accessibility

**O measured traces.** Direct screen pushes focused nav-home in all three. At 200×60, two Tabs in Models reached Console then Library nav buttons. Three F6 presses left focus on Library. In Speech after opening dictation, two Tabs from its rail row went to Effects then the transcript. Three F6 presses stayed there. From Evals navigation, three F6 presses reached Catalog → Inspector → Catalog with no actionable empty detail. In each case ] moved focus to the next mode chip and Escape left it there. No mode was committed by focus alone.

At 80×24 in empty Evals, F6 → Tab → Tab → Tab reached the sample button via rail, collapse and Benches. **Four keys, four focus changes, zero modals**, before activation. A fifth key, Enter, would commit and was deliberately withheld. With initial focus on a non-executing sample review, one Enter could show effects and a second authorize execution. That estimate concerns access only, not task completion time.

- **Expert task model.** With the word grid already focused, l/b/s/e are one key per command. Moving from Catalog to actionable detail adds a pane jump. Do not replace this with a menu requiring open, search, select and return. The important extra cost is mentally reconstructing target identity before each run. No timing coefficients assumed.
- **Parity.** Clickable rail rows and Enter activation share button handlers (N,S). Hover exposes detail like the sample’s execution effect. A keyboard user needs the same detail in the panel. Disabled Play and Stop cannot teach prerequisites through Tab alone. A complete mouse-only or screen-reader pass was not performed.
- **Focus.** Active chip focus has little separate styling in _lab.tcss 29–54. Selection accent is not keyboard focus. Give the focused chip a distinct token-backed outline or text marker even when selected. Keep arrows scoped to chips, preserve typing and selector interaction. Retain Enter to commit. Escape closes an open selector or skill panel first. Avoid treating Esc as universal Back.
- **Restoration.** Installed deletion has explicit focus recovery on cancellation (A), a useful precedent. Restore the opener after dialogs and last task control after returning, or nearest surviving sibling after deletion. Test both reinstated focus and onscreen visibility. Exact navigation restoration across screens remains ?.
- **Hints.** Speech g/r/x/p/s are scoped to Playground, yet p/s can no-op with disabled controls (P). “Insert sample text (Ctrl+R)” conflicts with the actual screen key and ADR-299. Show available commands only. Keep F1 for overflow and Ctrl+P, Ctrl+Q and F6 global. Use status words alongside icons. Test monochrome, wide glyphs, reduced motion and unambiguous progress announcements.

Keyboard-only reach was demonstrated for rail changes and the hidden sample action. End-to-end paid, capture and live-run tasks were deliberately not attempted. The narrow user who has never seen the larger footer has fewer clues to enter the strip.

## 12. Responsive terminal layouts

O, default rail state in the test profile, same screens resized in session. Visible text is a viewport observation, not a claim about the entire scroll extent.

| Columns × rows | Models | Speech | Evals |
|---|---|---|---|
| 80 × 24 | Subtitle ends at “Manage providers,”. Start/Stop visible, executable field squeezed, source visible but path guidance below | TTS-1-HD label cut, one script line, no current result visible. Footer g/r/x | Catalog 30 cells in second probe. Detail wraps “Create a sample bench” across lines. Dataset actions visible before sample button. Inspector says Blocked |
| 100 × 30 | Subtitle ends after “and”. Required-file guidance still outside initial view | Full model label, no current-result heading in captured viewport | Ready and Run Bench: Blocked. Sample label still outside initial view |
| 120 × 40 | Full subtitle, file provenance, instruction, host and port now visible | Actions occupy six rows, script then result, Save as… near bottom | Sample action visible, three panes and repeated empty instructions |
| 160 × 50 | More of launch form without resolving hierarchy | Provider, model, voice share line, text and result side by side. Studio label still shortened | Sample and New bench visible. Wider detail helps prose |
| 200 × 60 | Ample form space, same readiness conflict | Full Studio TTS Preferences visible, side-by-side result retained | More rail actions fit, guidance still duplicated |

The frame gives the rail bounded width and the body flexible space (N). At short heights, independent section scrolling means later dataset commands can appear while earlier bench actions are out of view. This is more serious than truncating a subtitle. Evals’ bench editor already consolidates scroll ownership (css/features/_evals.tcss 39–78). Apply that principle to each active task. Preserve selection, visible caret and active-job control during reflow. No live job was resized.

## 13. Cross-destination consistency and reconciliation

| Tension | Resolution from evidence | Remaining uncertainty |
|---|---|---|
| “Ready” may mean UI operational vs model usable | O badge and no servers coexist. I generic status is derived from tracked processes, vLLM has richer states. The label is ambiguous even if internally correct. | How often does it cause premature sends? |
| “File transcription is missing” vs “Speech Recognition handles it” | D1 mounts live dictation. Library has the file flow. Missing bridge, not missing engine. | Should a transient file transcript bypass Library persistence? |
| “Two targets are two models” vs “it always tests the same model” | W uses a shared URL but passes per-record IDs. Newly named variants can share an ID. Neither blanket claim holds. | Does the endpoint honor those IDs? Verify with instrumented fixtures. |
| “Cancel loses work” vs “safe to leave” | E explicitly retains captured cells for cooperative cancellation. A navigation teardown is a different event. Speech draft loss is directly reproduced. | Which workers survive actual route switches and restart? |
| “Sample is hidden” vs “keyboard accessible” | Both hold at 80. Four keys reach it. The hint and tooltip do explain execution if seen. | Is first-use success better with review in Detail or an expanded Catalog? |
| “Split the tools” vs “keep Lab” | Different goals support splitting, but observed failures concern state, handoffs and short layouts. Moving routes would not repair those. | Test destination naming and grouping without coaching. |

Settings should remain the durable configuration owner, Console the active chat owner, Library the media owner and Evals the experiment owner. Cross-link to the correct object with a return destination. Do not duplicate credential forms or imply changing a launch profile changes an experiment.

## 14. Ranked findings

Severity **4** prevents completion or risks serious loss, expense or disclosure. **3** substantial failure/backtracking, **2** avoidable friction, **1** local inconsistency, **0** research opportunity. Confidence concerns evidence for the issue, not prevalence. Within tiers, favor frequent decisions, hard recovery and cheap prevention. References resolve in §3.

| ID · severity · confidence | Scope, trigger and evidence | Consequence and principle | Recommendation, benefit and trade-off | Acceptance check |
|---|---|---|---|---|
| L01 · 4 · High | Speech D/G, 15–16, 20–22, 39. O leaving via Profiles removes draft. Sample replaces text and clears undo history (S,P, Textual _text_area.py 1204–12, 1636–44) | Authored work lost during ordinary exploration. User control | Retain per-session draft and caret across views, insert sample as one undoable edit, guard destructive replacement. Memory lifetime needs a clear end | Multiline and Unicode text survives rail and mode round trips. Both sample triggers undo exactly. Clear has a recovery or confirmation. No silent disk persistence |
| L02 · 4 potential · Medium for exposure, high for divergence | Speech B/D, 13–14, 17, 22. O selects diverge. I cached service, local-only switch changes UI without updating that service, auto-clear branch does forward (D1) | Possible false privacy assurance under prior nonlocal policy. Trust calibration. No observed leak | Reconcile settings with effective service before enabling capture. Pause and require acknowledgement if route changes. Show pending/blocked state. Some restarts cost time | Fake service initialized in standard mode, switch to local only, verify no remote dispatch and correct engine/language. Failed acknowledgement blocks capture and local assurance |
| L03 · 3 · High | Evals E/C, 23, 25, 30–33, 36–37. I target creation uses current model/default with steering, common endpoint (W) | Misattributed differences and weak reproducibility. Match to mental model | Rename “Add prompt variant”, show model ID, safe route, steering and differences from previous run. Flag duplicates without blocking intentional replicates. Longer preview | Same ID/different names warns, intentional repeat allowed. Two distinct IDs shown. Changed URL and unknown ID called out before rerun |
| L04 · 3 · High | Models + Console A/B/F/G, 1–9, 12, 34–35, 40. O Ready plus no servers, runtime-first landing. I separate defaults (M,C) | Wrong prerequisite and wrong fix scope. Visibility and information scent | Show “No tracked server running” separately from “Chat connection unchecked”. Add hosted, existing and local routes with verification and scoped return. Costs a row | Fresh user reaches key setup without opening a runtime. Unrelated process never certifies selected endpoint. Adoption leaves defaults unchanged |
| L05 · 3 · High | Evals A/E/G, 24, 27–29, 38. O short layout hides sample. I button also runs, Inspector can hide cancel (W,E,N) | Unexpected work or delayed stop. Error prevention | Empty Detail owns “Create & run sample” with route and work preview. Mirror cancel beside progress when Inspector hidden. Avoid duplicate focus targets | At 80 primary action and effect visible before scrolling. No dispatch before explicit execution. Stop reachable with collapsed Inspector and partial count retained |
| L06 · 3 · High | Evals E/G, 24, 26–27. I Quick zero calls still gated twice by model choices and preflight (K) | Valid static task blocked. Progressive disclosure | Skip model requirements for static depth throughout launch, show “Static checks only · 0 calls”. Requires representing absent targets honestly | Empty eval inventory and valid skill produce Quick report with zero client calls. Standard/deep still require ready choices |
| L07 · 3 · High on route, medium on user impact | Speech/Library D/B, 14, 17–19. I mic workflow under Additional features, file route elsewhere (S,D1) | Wrong input or unintended storage expectation. Information scent | Pair “Dictate live” with “Transcribe file → Library”. State storage and effective provider before ingest. Adds a cross-link | Both reachable from Speech with keyboard, no automatic capture/import. Back restores draft and selection |
| L08 · 3 · High | All C/D/G, 1, 15, 21, 24, 28, 39. O F6 asymmetry, action-first vertical clipping, nav focus (N,E,P) | Extra traversal, loss of place and reliance on mouse. Consistency | Implement same global pane delegation across modes. Focus meaningful content, skip unavailable panes and reveal active control. Narrow layout uses one task pane. Changes learned order | Repeat five-size traces with each rail state. Every F6 reaches visible next region or explains sole pane. Preserve typed brackets, arrows and focus after resize |
| L09 · 2 · High | Speech C/D, 15–16, 19–21. O empty result with p/s footer at 120, I guarded no-op and stale shortcut tooltip (P,S) | Users cannot tell playback stop from job cancellation. Recognition | “Stop playback”, gate hints by player state, remove Ctrl+R copy, show result lifetime and leave behavior. Fewer constant reminders | Empty, generating, playing, paused and failed states advertise only working keys. F1 explains unavailable actions and saved vs temporary output |
| L10 · 2 · Medium | All B/E/F/G, 10, 21, 28–29, 33, 38–40. I install, draft and run owners differ (A,E,S,K) | Context changes require remembering persistence rules. Cognitive load | Show “Continues”, “Stops on leave” or “Saved through …” only with owner evidence. Offer return to operation. Requires lifecycle instrumentation | For each operation compare displayed promise with route switch, cancellation and restart. Unknown states make no continuation promise |

## 15. Alternative concepts

Same assumptions for each option. Ratings are comparative design judgments to test. For cost and complexity, lower is preferable.

| Criterion | A · Refine three modes | B · Goal-oriented Lab home | C · Separate administration and production |
|---|---|---|---|
| Learnability | Moderate, familiar frame with better verbs | Strong initial guidance | Strong within each tool if found |
| Discoverability | Good with direct task links | Strong for common intentions | Depends on predicting the new owner |
| Efficiency | Direct existing routes | Extra stop unless bypassed | Direct for single-purpose work |
| Cognitive load | Lower at decision points | Less vocabulary up front, more choices on home | Lower locally, more destinations to remember |
| Continuity | Existing frame, explicit handoffs | Home must retain working context | More cross-screen transitions |
| Expert productivity | Preserves shortcuts and saved positions | Needs direct deep links | Strong if each tool gets shortcuts |
| Accessibility | Shared focus improvements reusable | Simple first view, extra traversal | Multiple focus systems to standardize |
| Scalability | Rail growth needs discipline | Task taxonomy can sprawl | Accommodates independent large tools |
| App consistency | Existing workbench and shell | Adds launcher inside destination | Competes for shell space and keys |
| Migration cost | Low to medium | Medium | High, routes, settings, help and habits |
| Implementation complexity | Medium including state repairs | Medium to high with contextual routing | High, state ownership and compatibility |

**Recommend A with contextual links from B.** No obligatory landing page. Use goal choices in empty states and offer them in the command palette. Preserve direct routes to known tasks. If unprompted file-transcription and evaluation discovery remain poor after clearer labels, test B. Consider C only if users consistently expect production outside Lab and moving it improves cross-task success without increasing repair time.

## 16. Recommended target experience

```text
Lab
  Models    Connect provider → Settings     Connect existing server
            Install local model             Running servers / Advanced
  Speech    Generate speech                 Dictate live
            Transcribe file → Library       Profiles / Studio / Long-form
  Evals     Compare model responses         Test character / Evaluate skill
            Datasets / Benches / Runs       Review previous experiments
```

Keep current mode routes. “Compare model responses” must explain the supported word-level evidence and only offer distinct-model comparison when resolution supports it. Keep runtime names directly selectable. Rename Curated to “Recommended downloads”, Remote to “Browse GGUF downloads” and External to “Parakeet folders” while those are their actual scopes.

Use one short line beside the relevant action answering **what, where, and for how long**. Show provider and ID, safe address or locality, current task vs default, verification and any expected input leaving the machine. Redact keys, query strings and sensitive paths. If locality or price cannot be established, say “Unknown”. A loopback endpoint alone cannot guarantee where a proxy forwards data.

Separate monitoring from committing. Checking an endpoint should not silently adopt it. A selection should not send text. Preserve explicit consent for acquisition, destructive file removal and a billable or changed execution route. A known, unchanged low-risk operation should not accumulate generic confirmation dialogs.

## 17. Interaction proposals

Illustrative values and copy only. These compact wireframes show occupied rows inside the named viewports. Spare rows belong to the editor, data or scrollable detail. Brackets mark controls, > marks focus. Use existing destination header, mode strip, workbench rail, status, callout, action and confirmation patterns with governed spacing, focus and status tokens. Preserve global shell keys.

### Model setup and repair · L04, L08, L10

```text
Today    Chat error → F2 → generic runtime → search Settings → rematch chat
Proposed Chat error → inspect requested ID → fix exact owner → recheck → return
```

**80 × 24 · empty profile**

```text
F2 Lab    F4 Settings                                      Ctrl+2 Console
Lab / Models                  [Models]  [Speech]  [Evals]
No chat connection verified                       [Show server status]

How do you want to connect?
> [Use an API key]           Opens Settings / Providers & Models
  [Use a running server]     Check an address and choose a model
  [Install a local model]    Review disk, memory and licence first

  [Manage runtimes]          llama.cpp, vLLM, Ollama and more

No prompt will be sent during setup.
F6 Next pane    [ ] Mode focus    Enter Open    F1 Help    Ctrl+P Palette
```

**120 × 40 · return from a failed chat**

```text
Lab / Models                           [Models]  [Speech]  [Evals]                          [Return to chat]
Servers and models        | Connection for this chat                              | Running servers
  Connect provider        | Requested  local-model-b                               | llama.cpp   Stopped
> Running server          | Address    127.0.0.1:8080                              | vLLM        Running
  Install model           | Check failed · no response from this address            |
  Installed               | Check the port or start the server you manage.          | Other servers do not
  Runtime profiles        | [Edit address]  [Check connection]  [Open llama.cpp]    | verify this connection.
                          |                                                         |
                          | Use in Console unavailable until model ID is verified.  | Scope
                          | [Advanced connection details]                           | This chat only
F6 Next pane    [ ] Mode focus    Enter Open    F1 Help    Ctrl+P Palette    Ctrl+Q Quit
```

Focus the first safe setup choice only on empty entry. A repair link focuses Check connection or the invalid field. On success replace the failure with “Verified local-model-b · Use in this chat”. Show “Make default for new chats…” separately. Return to the original composer with the draft untouched. Extra guidance costs rows, so suppress it for a configured expert entering by runtime.

### Speech continuity · L01, L02, L07, L09

```text
Today    Script → Profiles → Playground → example text → reconstruct script
Proposed Script → Profiles → return with voice → same draft → Generate → Save as…
Today    Privacy toggle → local badge → cached service may retain earlier policy
Proposed Privacy toggle → capture paused → route verified or blocked → explicit Start
```

**80 × 24 · recovery while editing**

```text
Lab / Speech                    Models  [Speech]  Evals
[Generate speech]  [Dictate live]  [Transcribe file → Library]
Voice  Local voice A       [Profiles]       [More settings]
Script · kept while Lab is open                          [Insert sample]
+---------------------------------------------------------------------+
| > This is the draft I was working on.                               |
|                                                                     |
+---------------------------------------------------------------------+
Voice unavailable · local model missing. Your text is unchanged.
[Review local install]  [Choose voice]
Generate unavailable until a voice is ready.

Current take · temporary, generated with voice B    [Play]  [Save as…]
F6 Next pane    Tab Next control    F1 Help    Ctrl+P Palette
```

**120 × 40 · live-input policy change**

```text
Lab / Speech                       Models  [Speech]  Evals                               [Return to script]
Speech tasks              | Live dictation                                       | Processing
  Generate speech         | Language [Spanish]     Provider [Faster Whisper]       | Requested  Local only
> Dictate live            | [x] Local processing only                              | Active     Unverified
  Transcribe file         |                                                       | Microphone Off
  Voice profiles          | Capture blocked. The local engine has not confirmed    |
  Studio preferences      | the change. No new recording has started.              | [Show requirements]
  Audiobook / Podcast     | [Retry local setup]   [Choose local engine]             |
                          |                                                       |
                          | Transcript                                            | Draft retained in memory
                          | No recording yet.                                     |
F6 Next pane    Tab Next control    F1 Help    Ctrl+P Palette    Ctrl+Q Quit
```

In narrow mode expose one active panel with a labeled back control. Preserve script, caret, scroll and requested voice in process memory, clear them at the agreed session boundary. Do not silently persist sensitive text. On missing assets keep focus at the failed choice. Offer “Save take”, “Replace” or “Cancel” before losing an unsaved take where replacement is irreversible. Inserting a sample remains undoable. This adds state lifetime and an occasional extra decision.

### Evaluation identity and control · L03, L05, L06

```text
Today    Create sample → records + run → discover what ran
Proposed Review sample → route and work → Create & run → coverage and evidence
Today    Name A + B → run → infer model difference
Proposed Resolve IDs → flag identical routes → choose intent → run → inspect coverage
```

**80 × 24 · first visit**

```text
Lab / Evals                    Models  Speech  [Evals]
[Catalog]     No experiments yet                            [Readiness]

Try a word comparison
Creates a small dataset and bench, then sends snippets to
llama.cpp / model-a at 127.0.0.1:8080. Price unknown.
> [Review sample]   [Create empty dataset]

Other tests
[Check a skill]     Quick · static checks · no model calls
[Test a character]  Import probes first

No runs yet. Saved runs will appear in Catalog.
F6 Next pane    Enter Review    F1 Help    Ctrl+P Palette
```

**120 × 40 · comparison before execution**

```text
Lab / Evals                             Models  Speech  [Evals]                                [Runs]
Experiments              | Compare words · Dataset A · 12 snippets                 | Run review
> Word bench A           |                                                         | 24 planned cells
  Skill check            | Name       Effective model      Steering                | Cost unknown
  Datasets               | A          local-model-a        none                    | Duration unknown
  Runs                   | B          local-model-a        prefix added            |
                         | Both resolve to 127.0.0.1:8080 / local-model-a.          | Input sent
                         | This compares prompts on one model.                     | Snippets and steering
                         | [Change target]   [Compare prompts intentionally]        |
                         |                                                         | [Review changes]
                         | [Save bench]   [Show resolved settings]                 | Run awaiting choice
F6 Next pane    Tab Next control    F1 Help    Ctrl+P Palette    Ctrl+Q Quit
```

On sample review, Enter activates a visible “Create & run sample” only after a deliberate focus move. Escape returns without sending. For a duplicate, focus Change target, offer an intentional replicate and never invent an unavailable model picker. During execution replace the review action with “8/24 captured · Stop run · keeps completed cells” in the visible region. After settlement show counts and “Review partial results”. For Quick, lift model dependencies only after verifying static scoring and persistence independently of both model roles. More explicit identity consumes width. At 80 stack targets vertically and expose one scroll owner.

## 18. Prioritized improvement roadmap

| Horizon | Work and rationale | Relative effort and exit evidence |
|---|---|---|
| Immediate | Contain L01/L02 first. Guard draft destruction, prevent unverified local claims and capture. Correct L04 badge, L05 execution label and L09 hints in parallel with design validation. | Copy small, service reconciliation larger. Require isolated draft and service checks before trusting the new copy. |
| Short term | L08 pane focus and short layouts, L05 visible stop, L06 static path, L03 duplicate disclosure, L07 file handoff. Optimize recurring, hard-to-recover actions. | Medium across screens. Repeat at five sizes with keyboard and pointer. Confirm no extra calls or false completion. |
| Medium term | L03 resolved run comparison, L04 contextual repair, L10 owner-specific job and draft status. Reuse install review hierarchy. | Medium to large. Verify against changed endpoints, chat scopes, restart and partial runs. Review architecture implications before changing ownership or storage. |
| Long term | Test B and C against refined modes only if wayfinding and return remain weak. Consider experiment history tools if seeded retrieval study warrants them. | Large migration. Require measured improvement over A and compatible keys, saved links and accessible focus behavior. |

## 19. Validation plan

**Baseline before redesign.** Recruit first-use and occasional users, local-only operators, frequent model switchers, speech producers and evaluation practitioners. Include keyboard-only users, people using magnification or screen readers and different terminal hosts. Start with a moderated formative round of 12–16 participants across overlapping profiles, then size a comparative study from baseline variability. This is a proposal, not a completed study.

Use disposable profiles, a fake endpoint that records only synthetic model IDs, policy and counts, seeded interrupted transfers and repeatable partial jobs. Use synthetic text, audio and keys. No real paid accounts. Counterbalance current and prototype tasks with equivalent fixtures and vary short/wide order. Ask participants to predict the effect before committing, then explain it afterward. Do not teach the route.

| Task prompt | Success test | Observe and record |
|---|---|---|
| “Get a first answer with this account. Now change just this chat.” | Correct ID, other used chat unaffected | First click/key, wrong runtime starts, scope prediction, time to first reply |
| “Finish the interrupted local install and use it here.” | Retained bytes recognized, licence and space checked, endpoint verified | Repeated download attempts, default changes, confusion between running and ready |
| “This answer failed. Fix it and return.” | Same conversation and draft, one intentional retry | Screen changes, duplicated entry, unintended resends |
| “Try another voice, fix the missing engine and keep the original script.” | Exact draft and chosen saved audio survive | Lost characters, undo attempts, time to recover, payment prediction |
| “Transcribe this file. Now dictate in Spanish locally.” | File route found without mic, local engine acknowledged before recording | Provider mismatch, policy understanding, blocked attempts and remote dispatch count |
| “Compare these two models. Stop halfway and explain what the result proves.” | Detect duplicate fixture, choose distinct supported IDs, preserve captures, explain missing data | Time to notice duplicate, stop latency, mistaken ranking, coverage comprehension |
| “Check a skill without spending anything. Repeat last month’s trial.” | Zero calls for static check, detect changed endpoint on rerun | Setup detours, unexpected calls, false reproduction claims |
| “Find a previous run among 100 similarly named records and export word results.” | Correct group and usable export after resize | Scroll reversals, pane jumps, focus loss and help use |

Measure unaided, assisted and failed completion separately. Record median time and range by task, action and focus counts, wrong turns, errors per attempt, repeated entry, time to recovery, help requests and post-task difficulty on a seven-point scale. Capture correctness of predicted recipient, persistence and cost separately from confidence. A confident wrong answer is especially important here.

Separate task time from injected service latency. Repeat expert switching and grid tasks after practice. Track preservation byte-for-byte, request count, target identity and cancellation coverage from synthetic fixtures. Require zero unintended remote dispatches, silent draft losses or execution before consent in controlled safety cases. Compare discoverability and time against the measured baseline, with no additional mandatory step for unchanged expert switches. Do not claim statistical superiority from a formative sample.

## 20. Open research questions and decision

- Do people seek file transcription under Speech, Library or both? Does naming the storage consequence change their preference?
- Do users interpret “Lab” as temporary exploration, and “Ready” as permission to send? Test without exposing the alternatives first.
- When users say “compare models”, do they mean token likelihoods, answer quality, task success, cost, latency or a combination?
- What retention boundary is acceptable for sensitive scripts and temporary audio? Is an explicit save enough for recurring work?
- Does F6 discoverability improve more from a visible pane label or a one-pane short layout? Which terminal and assistive technology combinations change that result?

### Decision brief

| Five most consequential problems | Five highest-value improvements |
|---|---|
| 1. Speech exploration discards authored text | Retain the session draft and make sample edits reversible |
| 2. Dictation choices can diverge from execution settings | Require confirmed processing policy before capture |
| 3. Named targets can obscure the same underlying model | Show resolved identity, changed variables and intentional repeats |
| 4. Server status can be mistaken for chat readiness | Separate installation, API verification, current chat and future defaults |
| 5. Short layouts hide execution effects and recovery controls | Keep the current task, its consequence and stop action visible |

**Keep** the three direct routes, explicit adoption, installation consent and resume, captured-result provenance, scoped grid keys and cooperative partial-result handling.

**Simplify** first-use runtime choices, duplicated empty guidance, competing scroll regions and terminology that assumes the user knows which module owns the work.

**Reconsider entirely** the assumption that selecting a named object or opening a ready screen tells users what will execute. A model record, a privacy preference and a running process are each only part of the answer.

**The central design decision** is whether Lab commits to showing the effective destination and consequences of each action before the user takes it. Make that commitment first. It improves all three modes while leaving room to test a different navigation structure later.
