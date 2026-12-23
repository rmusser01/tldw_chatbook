# ADR-367: Watchlists owns saved article listening state

Date: 2026-11-15
Status: Accepted architecture; recorded Windows-first backend qualified, portable expansion deferred
Issue: [#2864](https://github.com/rmusser01/tldw_chatbook/issues/2864)
Design: [article listening](../../Docs/superpowers/specs/2026-11-15-watchlist-article-listening-design.md)
Plan: [implementation plan](../../Docs/superpowers/plans/2026-11-15-watchlist-article-listening.md)
Related: ADR-029, ADR-033, ADR-040, ADR-051, ADR-150, ADR-161, ADR-304

## Context

Users need to listen to saved Watchlists article text, queue a brief's cited
excerpts, interrupt that queue with one article, and resume at the saved position.
The queue and both playback positions must survive restart without autoplay.

SubscriptionsDB owns local items and briefing provenance. Its schema is version 3
at the design baseline. Existing cast synthesis already chunks long text and
produces WAVs, but cast audio is script-owned and cannot represent article queues.
SimpleAudioPlayer owns legacy file playback; Console streaming PCM and the media
pipeline have separate outputs. Windows external-player handoff has no owned
completion, stop, or seek contract. Re-synthesized speech may have different
timing, so a bookmark cannot safely refer to newly generated audio.

## Decision

1. **Persist domain state in SubscriptionsDB.** Add purpose-specific listening
   session, entry, and article-audio records through the next transactional
   migration. One resumable brief queue and at most one foreground interruption
   exist per active-user profile. The session stores cursor, return intent,
   transport state and revision; each entry owns its offset. A standalone article
   uses the same session model with no queue. Do not introduce a second manifest
   or a root application-state object.
2. **Bind state to saved content and authority.** Admit a bounded snapshot of
   speech-prepared text using explicit local authority and validated saved
   citation provenance. Capture runtime-policy revision and fence away/back
   changes as well as profile changes. The first release does not fetch full
   pages or resolve server IDs against local tables. Listening never marks an
   item read. Change reports remain unavailable with a reason.
3. **Persist reconstructible voice identity.** Store only allowlisted nonsecret
   effective voice settings and stable profile/reference revision and digest
   bindings. Fetch credentials and authorized reference material through existing
   admission services at request time. A changed/unavailable frozen dependency
   pauses pending synthesis; an explicit voice change resets affected bookmarks.
   No raw request objects, reference paths, credentials, or reference payloads are
   copied into listening records. Existing consent/lifetime policy remains in force.
4. **Bookmarks name retained audio.** Store a PCM frame offset with artifact
   digest/sample rate. Cache identity includes profile, source item, text,
   converter, voice and dependencies. Only readings of the same item share an
   artifact. Keep profile-private WAV files under `article_audio`, with validated
   relative keys, temporary publication, validation and atomic finalization.
   Missing/corrupt audio requires explicit regeneration at zero. Completed queues
   stay completed until explicit Play again.
5. **Use controlled output with symmetric ownership.** Add the smallest shared
   output-admission boundary across existing file, streaming-PCM and media
   adapters. Owner tokens fence late starts, callbacks and cleanup. A transfer
   revokes the old owner's start authority, checkpoints where relevant, and
   confirms silence before granting a new owner. Failed termination retains
   blocked ownership; Paused is not evidence that an unresponsive process stopped.
   External-app handoff requires explicit takeover acknowledgement because its
   silence cannot be observed. Unrelated audio leaves Watchlists manually paused.
6. **Qualify ffplay before depending on it.** The candidate controlled WAV path
   uses installed ffplay, safe argument lists, owned process lifetime, `-ss`, and
   bounded transient `-stats` observations. Its output is a compatibility adapter,
   not a promised machine protocol. Native qualification must establish seek
   accuracy within 250 ms, short clips, final content, completion, stale/invalid
   telemetry, and Stop during startup on the supported Windows build. The first
   delivery is Windows-only; Linux/macOS stay unsupported until independently
   qualified. Simulation, SDL dummy output and process exit alone cannot establish
   audible playback. Separate endpoint-loopback evidence from acoustic/listener
   evidence. If qualification fails, revisit this backend before dependent
   persistence/UI implementation. Keep the promised resume semantics.
7. **Checkpoint atomically and restore manually.** Update both entry bookmarks,
   foreground state, cursor and return intent in one revision-checked transaction.
   Checkpoint at most once per second while playing and on explicit transitions.
   A crash may repeat one checkpoint interval plus observation latency. Restore
   unfinished sessions paused and completed sessions completed, with no synthesis
   on startup. Only successful foreground completion or explicit Skip returns
   automatically to a previously playing queue.
8. **Serialize publication and destructive mutation.** One nonblocking private
   profile lock owns listening transport and synthesis when no stronger existing
   profile ownership applies. Destructive deletion, restore and cleanup join that
   boundary or fail busy. Recheck source existence and generation in the final
   publication transaction. Native inference that outlives cancellation retains
   its cleanup owner but loses publication/playback authority immediately.
9. **Preserve existing data ownership.** Global item/source deletion invalidates
   its text/audio derivatives. Removing membership or deleting a watchlist does
   not delete surviving sources. Deleting a brief retires its queue and leaves a
   still-valid unrelated foreground reading standalone. Keep unavailable entries
   where required to preserve queue order. Use best-effort deletion without a
   forensic-erasure claim.
10. **Integrate backup and bounds with existing owners.** Extend
    `subscriptions.assets` and its core dependency, staging, detached layout,
    schema census and restore/relocation contracts together. Listening writers
    participate in backup quiescence. Protect referenced audio; unreferenced cache
    defaults are seven days and 512 MiB LRU. Explicit text, request/chunk and
    aggregate audio-memory bounds prevent an article from bypassing per-response
    limits. No speculative prefetch or new application runtime dependency is
    required. A qualification-only capture helper may be isolated outside the
    application's environment and must not enter packaged dependencies.

## Windows-first delivery scope, 2026-11-23

The user selected a Windows-first delivery after review of PR #3741. The release
gate now requires the retained Windows 21-case endpoint matrix, its separate
listener confirmation, and a passing startup-Stop control using the current
WASAPI packet capture and fixed-tail profile. Preserve all existing thresholds.
Linux/macOS results remain unqualified and do not block this first delivery;
the portable gate remains open. Do not advertise or start controlled article
listening on those platforms, including before any synthesis request. Ordinary
existing playback keeps its current platform support.

The initial controlled adapter accepts only validated PCM16 stereo 48 kHz WAVs
with the qualified 250 ms trailing-zero policy. Article preparation must normalize
other provider output to that shape before publication, count conversion copies
against the existing memory bound, and bind the bookmark/digest to the resulting
retained artifact. Qualifying additional formats or platforms is later capability
work, not an implicit consequence of this Windows pass.

TASK-41177 owns exact logical-EOF Resume (no player launch), Stop during padding
(never a natural-completion callback), and startup cancellation/owner transfer
regressions. TASK-41180 owns their session/queue transitions. Only after the
Windows gate and review fixes pass may TASK-41177 begin; storage/UI tasks keep
their existing dependency order. This scope change supersedes earlier statements
that Linux/macOS qualification blocks all dependent implementation.

The current-profile three-round startup-Stop supplement passed on source
`1128d94be2`: all packet/prelaunch/post-Stop RMS values were zero, Stop requests
occurred 20.079–22.168 ms after launch, maximum process retirement was 4.507 ms,
and every owned player/capture retired. The initial noisy attempt and subsequent
two-pass/one-unqualified attempt remain preserved; the unmatched nonzero PCM in
that latter row has no attributed source. The diagnostic repeat added numerical
packet RMS observations only, without changing the matcher or grader. The
[Windows release gate](../../Docs/Testing/evidence/watchlist-article-audio/windows-first-release-gate.json)
therefore passes for the recorded build/route/shape. The portable gate remains
unqualified. TASK-41177 may begin under this scope; it still must qualify its
actual adapter and all production ownership transfers before completion.

## Production output contract, 2026-11-23 continuation

The user authorized the controlled adapter, complete production wiring and repair
of the local pytest bootstrap workflow. This continues TASK-41177 beyond its
isolated lease increment. Storage, synthesis orchestration and listening UI keep
their later task boundaries. This record was renumbered from provisional 366 to
367 after dev reserved 366 for CI; the playback evidence itself is unchanged.

- The app owns one admission service. Issue an exact intent ticket at the play
  action, before asynchronous preparation/probe or synthesis intended to play.
  A slow older preparation cannot displace a newer intent. Prepare/validate before
  physical takeover; exact logical EOF needs no player or replacement lease.
- Keep lease authority decisions on the app loop and publish retained work before
  eager callbacks can enter. A one-way thread-safe revocation flag is latched on
  replacement, exact Stop/release and shutdown. A worker checks it at its spawn
  commitment point. Already-committed native work stays owned until it returns
  and its late resource is checked/retired; cancellation never invents absence.
  A controlled start also checks that the exact lease holds that run's bound
  retirement callback. Retain each cleanup task by identity while it settles;
  a retry or confirmation attempt cannot let an earlier waiter grant authority.
- Controlled preparation binds a full physical-file digest, source-frame bookmark,
  content/physical frame counts, PCM16 stereo 48 kHz and versioned 250 ms zero
  padding. Keep a read pin on the exact file and its path ancestry through launch
  and playback, excluding writes, replacement and ancestor redirection. Reuse the
  Windows native path layer with a narrow read-sharing pin; preserve its existing
  default behavior. Recheck private artifact authority on the pinned ancestry.
  Pin and hash the qualified executable too; no unqualified wrapper is executed.
  Pathname consumers must use stable physical volume ancestry, or refuse aliases
  whose DOS-device mapping is outside the retained pins. Check auxiliary handle
  closes and retain ambiguous process births instead of assuming no child.
  For this Windows-only controlled command, use a narrow private CreateProcessW
  launcher with retained PROCESS_INFORMATION and an explicit inherited-handle
  allowlist. Popen hides the birth result behind potentially raising pipe/thread
  cleanup, preventing clean rejection from being distinguished from unknown birth.
  Preserve its argument-list quoting, Unicode environment and checked wait/close
  behavior; ordinary players keep their existing adapters. Native version probes
  reject the extended `\\?\Volume{GUID}` executable spelling with error 87 but
  accept the equivalent `\\.\Volume{GUID}` spelling. Derive that executable
  spelling only from the pinned physical volume identity; retain full ancestry
  pins and qualify the actual WAV consumer path independently.
- Promote only the bounded stdlib progress parser. Keep physical progress distinct
  from the clamped logical bookmark. Natural completion requires corroborating
  advancing, current/fresh source clocks into validated padding, plausible elapsed
  progression and spontaneous checked zero exit, with no Stop/revocation. A last
  stats sample or exit alone is insufficient. Weak evidence is Uncertain; Stop in
  padding is Stopped. The actual adapter's classifier must pass native short,
  near-EOF, resume, EOF and deliberately early-exit controls before activation.
  Validate adjacent as well as cumulative clock progression. Observe the startup
  deadline independently of a pending native spawn, revoke further starts on
  expiry, and keep physical custody until any late birth is checked and retired.
- Reaping ffplay is separate from endpoint silence. Qualify a bounded post-reap
  settling policy with actual old-source end versus successor onset, using the
  production adapter. The candidate 250 ms settling guard was evaluated under
  the unchanged 1.5 s Stop bound; the adapter measurements below qualify it only
  for the recorded Windows profile. Runtime
  retirement combines positive native custody/cleanup and that qualified policy;
  it is not per-run acoustic measurement or a hard real-time/all-device guarantee.
  Default Windows routing policy and the tested executable/PCM shape define the
  first software capability; physical evidence remains scoped to its tested host.
  Explicit alternate/dummy SDL/device routes stay unsupported.
- Successful OS delegation, including unproven wmplayer launcher lifetimes and
  external video opens, records an unresolved in-memory handoff epoch. Before
  any later in-app output, require explicit user acknowledgement that external
  playback has stopped. A newer delegation invalidates older acknowledgements;
  no timer, launcher exit, unmount or artifact deletion clears it. Consecutive
  explicit external opens keep working and accumulate the epoch. Retain/reap only
  owned launcher handles; never kill an unrelated user's media application.
- Lease the entire exact speculative duplex session while its device may render.
  Takeover retires that session through existing close evidence/quarantine rather
  than permanently closing the runtime supervisor. Ordinary PCM and media/file
  adapters must retain uncertain native handles and request checked closes.
  Native workers and process/stream waits run off the UI loop.
- Video-only probes do not displace sound. Audible media joins before every launch
  and seek; checked retirement precedes replacement. The pre-existing Windows
  inherited-fd audio limitation must refuse before takeover until independently
  supported; injected orchestration tests are not native video-audio evidence.
- Approved shutdown closes admission before cancelling producers or tearing down
  views. Exact cleanup cannot target another app/run, including quick quit and
  direct unmount. Do not use process-name scans or killall as retirement proof.

## Windows fixed-tail profile: endpoint qualification passed, portable gate open

The Windows follow-up evaluates **250 ms of local zero PCM appended once to the
retained WAV**, after all original content frames. It does not request more speech
from the provider, regenerate audio on Resume, or relax the 250 ms seek / 20 ms
qualification tail oracles.

- Preserve original content frames unchanged. Record logical content frame count,
  physical WAV frame count, padding frames and padding-policy identity separately.
  The retained artifact digest covers the physical padded file.
- Entry bookmarks and displayed duration use logical content frames. Resume uses
  the saved frame divided by sample rate against the identical retained WAV;
  never add the seek offset twice or offer padding as narrated content.
- Natural completion requires the owned player to finish the validated padded
  artifact. A last statistics sample or crossing logical content duration is not
  sufficient evidence of drain. Stop remains an interruption, not natural EOF.
- This experiment uses PCM16 stereo at 48 kHz on the recorded Windows build and
  default-render route. It does not qualify other WAV shapes, other output
  devices, macOS/Linux, or acoustic/listener output. The TASK-41177 controls below
  separately test exact logical-EOF resume and interruption inside padding.
- At the tested shape, padding adds 12,000 frames / 48,000 bytes per file. Apply
  existing physical-file/cache and aggregate-memory bounds to those bytes too.

The capture setup is a qualification tool concern, not an application dependency.
A focused same-WAV control measured 46-56 ms live matching work and up to 49 ms
receive backlog; the small requested 480-frame capture buffer was actually 1,056
frames (22 ms) and reported a discontinuity. A requested/actual 4,800-frame
capture buffer (100 ms), still emitting 480-frame reads, showed no discontinuities
in that control and passed a same-file Stop/resume. This supports the safer
measurement setup; it is not alone a repeated Windows workaround pass.

The earlier [wrapper-based repeated result](../../Docs/Testing/watchlist-article-audio-qualification.md)
did **not qualify the workaround**. Three rounds produced 21 planned rows and
20 actual launches: 13 natural playbacks and two Stops matched successfully,
including two same-artifact saved-bookmark resumes. Three natural recordings and
one Stop were unmatched, and one natural recording had a noisy baseline/two capture
discontinuities. The unmatched Stop prevented one Resume.
Passing measurements had maximum 2.438 ms seek error, 2.417 ms original-tail error
and 59.5 ms stopped-bookmark error. All started players/capture workers retired.

Those wrapper-based runs lacked reliable timeline evidence for all cases.
The packet-based follow-up below establishes the Windows endpoint pass.
The portable gate and macOS/Linux endpoint/listener qualification remain open.
The TASK-41177 adapter below adopts this profile for Windows controlled output.

## Packet-clock investigation and rerun, 2026-11-23

The gap investigation reproduced two capture mechanisms. SoundCard 0.4.6
inserts elapsed-time-derived zeros after an empty poll. A native 500 ms control
traced 3,871 added frames inside a matched source interval while the source
and device advanced exactly the same number of frames. Both waveform edges
correlated above 0.99999, and the wrapper timeline was 80.646 ms too long.
A second undelayed control lost 10,560 native frames and reported a
discontinuity. Existing legacy receipts are preserved.

Use native WASAPI packet frame positions, first-frame QPC timestamps, and
flags for Windows qualification. The pinned SoundCard setup still opens
the default-render loopback device. The measurement reader bypasses its
estimated-silence path, drains packets independently of analysis, validates
frame continuity and QPC timing, and counts stream-origin and subsequent
discontinuities separately. A native silent packet has measured frames.
Empty polls are monitoring observations. Quiet windows require drain coverage
within actual endpoint buffer capacity and a subsequent drain. Reject
unreliable timestamps and PCM samples.

The 500 ms and playing Stop preflights matched with zero alignment drift,
zero later discontinuities, and zero timestamp-error flags. The same 21-case
matrix then ran with the original 250 ms seek/bookmark, 20 ms tail/drift,
correlation, and 1.5 s Stop thresholds. All 18 launched cases had active
prelaunch audio, with RMS 0.004150–0.018304 against the 0.0002 quiet limit.
The three dependent resumes were skipped. All players and capture workers
retired, and native records reported zero later discontinuities or timestamp
errors. An active Windows render session was identified independently. A
retry after the user's initial pause still rejected all 18 base cases at
RMS 0.001626–0.009073 and skipped three resumes; the session still had a
nonzero peak. Both rejected receipts remain preserved.

After the user muted that session, the identical 21-case matrix passed all
Windows endpoint-loopback checks with every threshold unchanged. All 18
natural playbacks, including three dependent saved resumes, and three playing
Stops passed their applicable checks. Maximum absolute errors were 3.250 ms seek,
2.417 ms natural-content tail, 69.542 ms bookmark alignment and 25.492 ms
telemetry. Maximum process Stop latency was 10.003 ms and last detected
signal after Stop was 32.633 ms. All quiet measurements were zero RMS;
all source spans had zero alignment drift and no later discontinuities or
timestamp errors. All 21 players and capture workers retired.

The 250 ms profile therefore passes for this Windows build, executable,
PCM16 stereo 48 kHz and default-render route. A separate seven-case repeat
passed endpoint checks and the user confirmed audible playback, clean Stop
and finished Resume. This is human listener confirmation, not an instrumented
acoustic recording. It remains unqualified on macOS/Linux and other output
routes. The portable
feature gate remains open. Under the Windows-first amendment, dependent
implementation is unlocked by the passing current-profile startup-Stop supplement.
The [evidence report](../../Docs/Testing/watchlist-article-audio-qualification.md)
links the numerical controls and all three packet matrices.

## Native Linux measurement boundary, 2026-11-23

The supplied host has a real ALSA hardware output, PipeWire 1.4.2's PulseAudio
compatibility server and ffplay 7.1.5. The Windows-style sink-ID/loopback-ID
equality check rejects its valid monitor. Resolve the sink's native
monitor-source relationship and verify the exact capture route; never fall
back to a microphone or fuzzy device match. Keep capture dependencies and
generated files in a private temporary environment, with no system audio
configuration or application dependency change.

Use native Pulse fragments and read indexes for Linux measurement. Validate
negotiated stereo float32/48 kHz, index continuity, exact route, finite PCM,
peek/drop custody and actual buffer geometry. Carry the verified monitor's
native index through attachment and subsequent reads. Verify the owned
player's sink-input route as well as the recording stream's route; a moved
or unavailable player route invalidates its transport grades. Independently
matched monitor PCM may remain as explicitly unattributed diagnostics, with
no passing transport claim or failing tail/bookmark verdict derived from an
uncertain route. This is a
read-only check of the controlled player, with no routing-policy change.
Reject holes, corrupt indexes, route changes and missing capture coverage.
Require an observed trailing quiet boundary before grading a content end;
a capture ending inside active audio is unqualified. Select live matching
windows by a bounded frame span, independent of native fragment splitting.
Drain independently of analysis.
These indexes establish captured stream-frame continuity, not WASAPI device
timestamps. Original waveform seek/tail/drift and bookmark thresholds remain
unchanged. [Pulse fragment contract](https://freedesktop.org/software/pulseaudio/doxygen/stream_8h.html).

The native startup control observed a new owned input with `PA_INVALID_INDEX`
before it was assigned to the expected sink. This is an unassigned creation
state, not an observed move to another sink. Coalesced asynchronous changes
still leave initial routing coverage unqualified. A consumer read index is
not a production boundary for buffered PCM and cannot turn that unknown
history into a qualified route. Retain the detected source positions,
correlations and sample-domain end-boundary evidence separately, without
relaxing any acceptance criterion. A fuller PipeWire graph observer is a
possible future qualification instrument, not an application dependency
introduced by this follow-up.

Retain signed latency and completed timing-update brackets as diagnostics.
Monitor latency can be negative. PipeWire's timing reply does not expose the
age of its last process snapshot, so a short control round trip or configured
graph-buffer limit does not establish a wall-clock uncertainty bound. Keep
absolute telemetry and post-stop timing unqualified without that evidence.
Do not reuse the Windows 5 ms timestamp check or fabricate precise timestamps
from cumulative frame counts. Preserve skipped dependent resumes when their
Stop prerequisites are unqualified. The Linux aggregate cannot pass until
all required fields have qualified evidence. Preserve failure precedence:
a measured applicable failure remains a failure, while missing timing
evidence is unqualified.
[Pulse timing contract](https://freedesktop.org/software/pulseaudio/doxygen/streams.html),
[PipeWire 1.4.2 timing implementation](https://github.com/PipeWire/pipewire/blob/1.4.2/src/modules/module-protocol-pulse/pulse-server.c#L2042-L2081).

The native three-round Linux run produced 21 planned rows, 18 launched
players and three prerequisite-skipped resumes. All 18 valid captures
retained matched, explicitly unattributed source observations with quiet end
boundaries and zero waveform drift. Every player/capture retired. Complete
initial routing coverage and absolute timing remain unqualified, so this
does not qualify the Linux playback profile. Separate controls cover natural,
playing-Stop and 20 ms startup-Stop process behavior. The user has no connected
Linux output and no available macOS host; neither inherits the Windows
listener pass. All receipts were retained before removing the isolated
remote environment. Linux remains unqualified and unsupported for the first
delivery; the Windows-first amendment defines the revised Task 41176 gate.
See the updated [evidence report](../../Docs/Testing/watchlist-article-audio-qualification.md).

## Controlled adapter and shared output evidence, 2026-11-24

TASK-41177 implements the Windows retained-WAV adapter and app-owned admission
boundary. The adapter is separate from ordinary OS file delegation. Its native
controls and transfers are recorded in the
[controlled-output report](../../Docs/Testing/watchlist-controlled-audio-qualification.md).
The canonical 12 controls include seven independently matched Natural runs,
one-frame remaining transport with waveform fidelity explicitly unqualified,
exact logical EOF without launch, and startup/active/padding Stop. Saved Resume
reuses the same file, digest and identity. An owned-process premature zero-exit
fault truncates the observed source at 199.813 ms of 2,500 ms and returns
Uncertain, rather than Natural.

The six transfer conditions ran three times each through the actual controlled
and streaming-PCM adapters. Fifteen independently matched old/new source pairs
have positive endpoint gaps of 78.317–586.411 ms, beyond the unchanged 40 ms
combined edge allowance. Three startup cases independently observed a quiet old
channel. All final matrix rows record positive cleanup and zero channel-isolation
RMS. This qualifies the 250 ms controlled post-reap settling guard for the
recorded Windows default-render profile under the existing 1.5 s Stop bound.
It does not establish a hard real-time bound, per-run acoustic silence, OS-player
control, other devices or portable controlled playback.

Production callers reserve intent before asynchronous preparation and retain
exact native run ownership through cancellation. Failed replacement preparation
preserves healthy output. Realtime keeps its microphone gated until positive
output retirement; video EOF retains the audible process pair until it drains.
An external handoff remains unresolved until the exact acknowledgement. These
paths have guarded targeted tests; synthetic adapter/PCM endpoint transfers and
mounted acknowledgement tests provide different evidence and are not conflated.

The local `recovery_scope_uncertain` pytest failure was an execution-environment
admission failure, not a recovery-policy defect. The normal account with a fresh,
native-verified private home subtree and process-local TEMP/basetemp passes the
unchanged conftest and real-profile guards. `tools/run_guarded_pytest.py` records
that targeted workflow; no existing profile, marker or ACL is repaired or bypassed.
It permits only resolved repository test targets and bounded selectors/reporting
options, pins the repository pytest configuration and controls inherited pytest
option/plugin variables. Conflicting storage or conftest inputs never reach a
child process. Negative or expired controlled retirement publishes blocked
custody immediately; late positive proof can release only that exact lease.
The controlled adapter also checks native private permissions before reading.
New PCM-to-WAV copies set native owner-only permissions on their retained new
descriptor before writing any header or audio bytes.

Article storage, synthesis/queue orchestration and listening controls remain
TASK-41178 onward. This output foundation does not close issue #2864.

## Persistence implementation contract, 2026-11-24

TASK-41178 starts from SubscriptionsDB version 3 on dev `9fa2bf1b1d`.
Use the shipped v3-to-v4 SQL step, statement-by-statement inside the existing
IMMEDIATE transaction, and stamp only after successful DDL. Recheck the version
under the writer reservation, including concurrent initializers. Fresh and
upgraded stores must have the same installed listening catalog. Preserve every
qualified historical v2/v3 standalone and shared-ChaChaNotes catalog; append exact
v4 successors and retain their predecessor stamp associations. Recovery may
inspect unmigrated or rollback snapshots, so new queries are version-gated.

- Keep purpose-specific session, entry and article-audio records. One active
  session per explicit profile has a durable incarnation and monotonic revision.
  Clear retains an empty revision witness, so an old empty-state candidate cannot
  recreate state after create/clear. Checkpoints atomically update the identified
  foreground and queue bookmarks, cursor, return intent and revision. Read-only
  restoration projects unfinished state paused without rewriting snapshots.
  The profile key uses the installed owner's selector domain:
  `sha256(str(profile_paths.lexical_path(config_selector)).encode("utf-8"))[:24]`
  in hexadecimal. Display names and installation/catalog UUIDs are different
  identities. Profiles intentionally sharing a physical DB keep separate session
  and empty witnesses; the common DB lease serializes their live holders.
- Bind local DB integer item IDs explicitly; UI/server identifier strings grant
  no local lookup authority. Brief admission validates the saved briefing's
  selection/citation membership before fetching article bodies. Freeze bounded
  text/provenance and allowlisted nonsecret voice/dependency values. Equal bytes
  from different items never establish shared ownership.
  Admission carries saved content kind and format to the converter; change-report
  items are unavailable. Prepared snapshots retain the physical DB image binding
  as well as its selector/path and revision, so replacing an idle DB cannot admit
  text prepared from the previous image. Constructor-free recovery validates the
  same source/citation authority and strict integer/count/byte bounds before
  materializing saved entries.
- Use a stable private nonblocking OS lock outside replaceable asset trees,
  bound to the canonical SubscriptionsDB identity. DB aliases must converge on
  the same lock; custom DB locations do not move the profile's article asset
  directory. The exact holder can lend a checked capability to off-loop work;
  revocation refuses new borrowers and physical borrowers retain custody. Direct
  destructive DB/bundle operations coordinate through that boundary or fail busy.
  Supported raw-SQL deletion/cascades must not bypass source invalidation or the
  active-holder guard. Arbitrary external legacy writers remain outside the
  cooperative protocol.
  Public destructive methods admit their DB and lock companions before entering
  the transaction. Direct SQL affecting protected listening state uses an explicit
  destructive-transaction context; an ordinary transaction refuses unowned effects
  even when no competing holder exists. SQLite effect guards check an existing
  exact lease only: they do not acquire native resources or expand an already-open
  core operation's pathname authority. Ordinary non-destructive polling writes
  retain their existing transaction path.
  Retaining a physical pin through an outer transaction does not grant destructive
  SQL intent: that intent is scoped independently to the explicit destructive
  context, including after a nested checkpoint or reservation returns.
  The DB reaches the domain mutation context through its existing typed
  `Backup_Recovery.participants` seam; inert domain models keep the established
  layer rule. No broad upward-import exception or native-path grant is added.
- Source deletion scrubs affected speech snapshots and private provenance,
  detaches bookmarks/artifacts and revokes generation in the same transaction.
  Keep unavailable queue placeholders. Retain only generation-unique relative
  file keys in pending-delete audio records until post-commit safe unlink is
  confirmed; failed cleanup and crashes remain retryable. Brief/watchlist deletion
  retires that queue while preserving a valid unrelated foreground. Membership
  removal preserves source items and other listening references.
- Reserve each synthesis generation durably before later expensive work. The
  asset boundary uses bounded immutable normalized WAV input, strict flat opaque
  keys, full digest/frame/padding validation and the existing private staging and
  native no-replace publication helpers. Recheck source, exact reservation and
  attachment identity under the final IMMEDIATE transaction. A publication or DB
  failure cannot overwrite retained audio or attach a stale generation. Keep
  uncertain outcomes for owned reconciliation. The existing Windows NTFS native
  contract supports these primitives; its three focused no-replace/barrier cases
  passed without changing qualification policy. This is primitive evidence,
  not yet article-persistence or backup evidence.
  Final names are flat lowercase UUID-hex `.wav` keys; a stage is exactly
  `.<same-key>.stage`, created exclusively before native no-replace publication.
  Actual enumerated spelling matters on case-insensitive filesystems. A rowless
  UUID-shaped file or ambiguous preexisting collision grants no cleanup authority;
  preserve and report uncertain custody. Live cleanup needs the current profile's
  row-backed generation and proven file custody, even when data roots alias.
  Article publication and removal require a qualified same-object regular-file
  effect. On Windows, keep a private read/write/delete-capable handle with
  exclusive sharing through verification and no-replace rename or disposition.
  Rename retains the file through the pinned parent's durability barrier. For
  POSIX disposition on Windows, close that exact delete handle before flushing
  the retained parent: the name disappears on delete-handle close, as specified
  by [Microsoft's disposition contract](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ntddk/ns-ntddk-_file_disposition_information_ex).
  Do not reopen a checked basename for
  the effect, recurse through a replacement directory or repair its permissions.
  Existing generic backup primitives keep their current contracts. Article write
  and destructive cleanup refuse platforms without the qualified same-object
  primitive; read-only parsing remains portable for this Windows-first delivery.
  The unpublished v4 article-audio row gains one nullable bounded opaque custody
  `custody_witness`. Seal it from the issuing DB image, generation/key and the pinned
  parent/regular-file identities, creation time and verified payload before
  publication. Preserve it through cancellation and source-deletion tombstones,
  independently of scrubbed text, voice and payload metadata. Recompute it from
  the effect handle; a reserved name, copied row or witness string alone grants
  no authority. Unsealed partials and mismatched objects remain uncertain and
  preserved. Retiring even an absent-name retry requires the directory barrier.
  Incoming restore and detached acquisition clear foreign custody witnesses on
  their private DB candidates. Same-place snapshot rollback preserves DB bytes;
  copied receipts cannot pass a different physical-image check. Restored bytes
  remain readable after full artifact verification, but automatic cleanup keeps
  them uncertain until independently proven local custody exists. Preserve and
  report that uncertainty rather than minting authority from a pathname or digest.
  Startup reconciliation must establish a fresh/quiesced producer boundary;
  borrowing a live holder is insufficient to retire its pending synthesis claims.
  A worker rejecting its freshly created stage keeps that exclusive creation
  handle through committed invalidation and same-object disposal. For retry it
  may seal a separate `article-audio-rejected-stage-v1` cleanup-only witness from
  bounded measured raw bytes and the same image/key/native identity tuple. This
  variant authorizes only its exact stage name in an unreferenced deletion row;
  it cannot authorize a final, attachment or playback. Preserve an existing
  publication witness and keep crash-discovered unsealed partials uncertain.
  Elective pruning qualifies native cleanup before retiring reusable metadata;
  immediate source-deletion invalidation retains its independent semantics.
  The existing TTS package is lazy and its container validator imports no runtime
  owner or optional audio/UI dependency. Expose the same callable as
  `validate_controlled_wav`, retaining its physical-frame argument and private
  alias; recovery/storage reuse it directly. A fresh-interpreter regression blocks
  runtime imports and native DLL loading. No parser move or format change is needed.
- All entry roles protect their referenced artifacts. Missing/corrupt/DB-only
  restored audio remains unavailable with its old bookmark identity; only explicit
  regeneration binds new bytes at zero. Reconcile interrupted rows and managed
  orphan/temp files only under ownership. Apply seven-day/512 MiB LRU limits to
  unreferenced audio, retaining retryable cleanup evidence.
- Extend the existing `subscriptions.assets` owner with the profile data root's
  `article_audio` sibling tree. Preserve legacy briefing IDs and distinguish new
  article root/member identities, including absent/empty trees and identical
  basenames, consistently through discovery, staging, detached import, relocation
  and rollback. Relative article keys need no SQL pathname rewrite; keep the
  existing briefing relocation authorizer narrow. Do not infer declared peer
  identity from owner/basename alone or reopen historical source paths.
  Rollback establishes finite owner membership and metadata identities before
  reading content. Its committed tree digest uses the scoped bounded reader on
  each approved file, with an optional expected identity checked on the same
  descriptor before and after reading and against the final named entry. This
  contracts the existing read operation; it adds no path or inode authority.
  Unexpected stage or foreign member content is never recursively hashed before
  the topology check.
  A reviewed incoming candidate can rebind listening profile keys to the exact
  declared destination config selector through a separate narrow installed data
  update. Reject destination-key collisions, including foreign audio records when
  no source session exists. Same-place local-snapshot rollback does no rebinding
  and retains its original DB bytes. Detached import bridges the portable
  selector to the acquired selector on the normalized private image before sealing;
  the later restore then uses its reviewed destination mapping. Rebinding grants
  no playback, provider or filesystem authority.
  Selected selectors may share the same physical article directory, including
  a default data root. Derive each final member's logical owner from its one
  verified selected partition and exact config/DB peer, then reconcile the
  observations into one finite physical inventory. Distinct selected custom
  databases may supply distinct verified member claims to the same root. Never
  infer ownership merely from a basename, root alias or another selector's row.
  Preserve per-selector root identities for relocation. An unclaimed member,
  multiple claims or inconsistent physical root/peer remains unsupported;
  unselected sibling data does not gain backup authority through this grouping.
  This projection does not change native reads, effects or cleanup custody.
  A canonical installed article-root group may relocate its disjoint logical
  partitions to separately reviewed selector roots. When those selectors retain
  one shared destination, materialize and publish their exact verified member
  union once while retaining each member's config/DB edge. Reject overlapping or
  unexplained membership. This owner-specific projection preserves the default
  shared-root round trip; it does not enable generic directory merging or alter
  database, briefing-tree or individual-file alias rules.
  Shared publication alone grants no later destructive retirement authority.
  The existing later-rollback proof for a newly created root requires one exact
  selected config/generation. A multi-selector replacement root without that
  affirmative proof remains a conservative refusal, preserving its bytes and
  control state. The shared-root capture and isolated restore evidence does not
  claim successful later rollback for that case.
- A cheap installed producer gate closes intake and drains actual storage work
  before maintenance. Ordinary storage admission covers DB, lock and asset paths
  through physical retirement. Long-lived listening holders must release/drain
  ordinary authority before exclusive maintenance, and cannot regain authority
  merely because an observer timed out. Owner-absent recovery must work without
  constructing listening services. Resume of storage is never playback or synthesis.

These choices implement the accepted storage boundary. Provider synthesis,
transport orchestration and controls remain later deliveries; no new runtime
dependency, alternate manifest or independent backup owner is introduced.

## Speech preparation and synthesis contract (2026-11-24)

TASK-41179 implements generation on the accepted storage boundary, before the
transport service or listening UI. Its synchronous conversion runs off-loop,
reuses the existing HTML and Markdown parsers, and has a speech projection that
keeps visible labels and code prose while omitting targets, images and scripts.
The display projection keeps its existing behavior. Bound raw and prepared UTF-8
text before admission; never apply the briefing prompt's 800-character cap.

Frozen selection uses existing effective TTS admission. Persist stable selected
profile UUID/revision and a canonical nonsecret selection digest, plus reference
UUID/canonical-WAV digest and transcript/recipe digests where applicable. Keep
transcript bodies, paths, credentials, requests and materializations out of the
snapshot. Reacquire current repository and provider generations at request time;
they are not durable identity. Resolve the saved UUID even after the default
changes. Preserve the profile layer's provider/model ownership so clone authority
is not accidentally replaced by an explicit-provider request.
Existing reference materialization currently requires POSIX secure file/lock
primitives. This task does not qualify a new Windows clone path. First-delivery
Windows generation can use reconstructible named voices; a reference-backed
request may refuse under that existing platform policy before submission, with
no fallback. Stable reference identities remain representable, and already
retained authorized audio still requires no new materialization. Provider unit
tests on another OS do not qualify article playback there.

Keep existing v4 JSON and fingerprints unchanged for already-valid voices.
Extend the inert model for native null voice identifiers and the finite safe
scalar options required by an admitted effective selection, including the
ElevenLabs speaker-boost boolean. Use provider-specific primitive bounds, never
an arbitrary settings bag. A null server-default names a mode, not a guaranteed
voice: resolve a concrete identity when available, or pause an unreconstructible
pending selection. A typed bound clone may legitimately have no named voice.
Materialize implicit backend knobs only through their validated nonsecret
projection. Refuse ambiguous defaults, aliases or loose local references without
stable authorized identity instead of silently substituting current settings.

Verify retained source-bound audio before consulting provider catalogs, profiles,
credentials or references. Valid retained audio needs no synthesis permission.
Pending work revalidates its frozen dependencies before each request and again
before publication. Windows controlled-output and conversion readiness, text and
128-chunk limits are checked before the first synthesis submission.
The last source check must carry authority through the provider-start handoff:
source deletion and start need one observable ordering. Finishing a database
read in a worker and checking only profile state after resuming the event loop
does not provide that ordering. A deletion that wins forbids submission; a start
that wins must remain observable to the source mutation until handoff completes.

The first preparation delivery refuses new article requests through audio.cpp's
whole-response producer, whose internal collection and copy cannot enforce the
remaining article budget. It also refuses Kokoro generation while its implicit
engine selection and initialization fallback cannot preserve frozen identity,
and non-unit ElevenLabs speed while the backend does not apply that setting.
These refusals happen before backend startup or submission; verified retained
audio remains reusable. Existing TTS consumers keep their existing routes. A
later route extension must demonstrate bounded production and exact applied
settings before article synthesis can use it.

Reuse effective native/legacy TTS requests and the existing text splitter. Add
only the bounded collection/conversion seam needed for PCM16 stereo 48 kHz.
Retained output plus the current response, and the finished file with its header
and single 12,000-frame zero tail, must each fit the existing 64 MiB bound. Check
before retaining or allocating the next segment; an eager cast concatenation
followed by a final-size check is insufficient. No partial container can become
playable.

**Amendment, 2026-12-22.** The first version also charged every conversion and
join copy to that bound. One 1,800-character request is about two minutes of
speech, so it was refused after the provider had been paid. Conversion now works
through one second at a time, and the final join may briefly hold a second copy.
One file holds about 5.8 minutes, or about 5,200 characters at speed 1. Longer
text is refused before the first request; after each chunk the measured pace is
checked too, so a slower voice or script stops early. Raising the limit needs a
separate decision on memory, disk and cache size.

**Amendment, 2026-12-23: 30 minutes.** The owner asked for longer articles.
Listening now has its own 384 MiB file bound (34.9 minutes) in place of the
shared 64 MiB one, and refuses text estimated over 30 minutes, about 27,000
characters at speed 1, before the first request. The gap between the two keeps a
voice up to 14% slower than the estimate from being refused after it was paid.

- Disk and backups: 11.5 MB for each minute, so about 346 MB for 30 minutes. A
  saved queue protects every article in it. Audio nothing refers to stays within
  512 MiB and seven days, which can be a single long article.
- Memory: the final join holds two copies for a moment, about 0.7 GB at 30
  minutes. Backup and restore read files in pieces.
- Paid speech, list prices on 2026-12-23: 27,000 characters cost about $0.41 with
  OpenAI tts-1, $0.81 with tts-1-hd and $2.16 with ElevenLabs Multilingual v2.
  Pause, Stop or a failure during preparation pays again from the first piece.

**Amendment, 2026-12-23: review.** A Chinese, Japanese or Korean character counts
as three letters in the estimate, so about 9,000 of them fit. Other slow scripts,
code and link lists can still pass the estimate and be refused by the measured
pace after some pieces are paid for; that refusal is remembered until Chatbook
restarts, so retries do not pay again. A drive that is not NTFS, or has too little
free space for the estimated file, is refused before the first request. Markup that
takes more than three CPU seconds to parse is refused as too long. Conversion needs
only `audioop`, not pydub. Provider refusals carry a category (key refused, rate
limited, service down, request rejected) and never the provider's own text.
Stopping still waits for the response in flight, at most its connection and read
limits of 60 seconds each, because its connection and reservation are released by one owner.

Going further needs audio written to disk while it is made, and kept across a
stop, rather than a larger number.

A frozen OpenAI-compatible voice also records its server as a `destination`
dependency, because different servers reuse the same model and voice names.
Changing the server pauses instead of speaking with, or reusing, another voice.

One retained operation owns request, stream, response close, off-loop conversion
and finalization. Revocation stops new requests and publication immediately;
cancelled observers cannot release its physical slot or start a second request
while work remains. Cancellation and final attachment use the same issued claim
and mutation fence, rather than only checking a token before dispatching an
unfenced worker. Retain the original profile/root through cleanup. This task
never starts playback, creates a second manifest or introduces another provider
consent/credential system.

## Session ownership and crash recovery contract (2026-11-24)

TASK-41180 composes the accepted store, synthesis and controlled-output owners.
Both item and brief admission require an explicit local backend and current local
permission before reading bodies. The store already resolves the whole bounded
cited selection, including legacy membership; an agent-facing 50-row page is not
the queue source. Delayed intents and callbacks carry owner/session/run identity.
Successful owned writes advance their expected revision; unrelated writes do not
become permission to mutate a newer session. Manual restoration can adopt a fresh
local policy epoch by CAS while preserving durable roles, offsets and artifacts.

The service holds the existing exclusive native listening lease. Its storage,
synthesis, playback and destructive paths borrow the exact holder. Additional
finite asset paths obtain ordinary checked storage admission per operation;
immutable lease scopes are not widened. Old-profile physical cleanup and terminal
checkpoint capability is limited to the original image/profile/incarnation/run,
and grants no new admission, publication or playback. Intake revocation precedes
runtime/profile transitions; physical retirement precedes dependency teardown.
The output run retains its exact registered retire callback, with a narrow
checkpoint barrier before confirmed retirement releases the slot.

Native app death requires an additional boundary. The current Windows launcher
can leave ffplay alive after the app-owned file lock closes. Create the qualified
child suspended with a private, noninherited kill-on-close job supplied in the
creation attribute list. Do not assign it only after runnable birth. Before
resuming its first thread, flush a fixed-width, versioned, integrity-checked
predecessor record into the existing pinned private DB-lock companion. It names
only a bounded PID and native process-creation FILETIME, not article/session data.

While holding the native DB lease, a future owner must query that exact process
with observation-only rights. A matching live process, denied query, malformed
record or uncertain result refuses the grant. Exact signaled death, positive
absence or proved PID reuse can discharge the predecessor after the same qualified
250 ms post-exit interval. Clear only the matching record under its exact holder.
Never signal an arbitrary recorded PID, infer silence from job-close or app exit,
inherit the job/lock handle into ffplay, replace the stable locked inode, or
clear uncertain custody to force playback. Short writes, failed flush/start and
cleanup failures remain closed until physical retirement is established.

This is native retirement metadata in the existing companion, not a second queue
manifest. Recovery recognizes only legacy-empty or strictly valid bounded records
as intentionally excluded; malformed contents remain unsupported. Backup, detached
import and restore do not transport a device-local predecessor or erase a live
destination's record. Namespace-exclusive replacement observes the exact original
installed destination companion during target rechecks, without reopening an
ordinary lease. It refuses live or uncertain custody and observes exact death
plus the same settle interval without changing those bytes. Source/archive
discovery remains inert and never queries a transported PID.
Creation/containment readiness and the predecessor gate must
pass before a new provider request. Native evidence must kill a private app after
a checkpoint and before suspended-child release, retain the original child handle,
and prove death plus settling before the next grant and manual retained-WAV Resume.

This reuses Windows [creation attributes](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-updateprocthreadattribute),
[job lifetime](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects)
and [creation-time job assignment](https://devblogs.microsoft.com/oldnewthing/20230209-00/?p=107812).
An inherited file handle is not inherited [LockFileEx authority](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-lockfileex).
Normal source custody and pinned file identity still apply.

The UI projection is immutable and grants no authority. It may expose factual
stored-feed provenance, known observed timing and bounded error/action state;
publisher excerpt/full-text classification remains unknown without evidence.
Titles stay out of diagnostic representations. Explicit Retry distinguishes fresh
generation from regeneration of missing audio. Exact-EOF Resume starts no player;
Stop in padding cannot masquerade as successful foreground return. Play again
resets all saved entry bookmarks atomically, preserving reusable artifacts.

Cancellation before admission selection revokes that tentative request and
preserves the installed session. Once selected, a mutation retains its owned
serialized operation through physical retirement, SQLite completion and state
publication even if its observer detaches. Destructive source operations recheck
their original live authority at the mutation boundary; old-owner terminal
checkpoint authority cannot authorize deletion. Read-only brief guidance
distinguishes Resume, Play again and replacement without changing failure state
or requiring a new default voice for retained playback.

A preparation refusal with unconfirmed pin retirement carries its exact retained
attempt back to the service. An exception cannot discard that custody before a
run is returned. The service and its original holder stay blocked; this adds no
native handle retry or permission to start output. During shutdown, failed
listening retirement preserves its dependent TTS, pooled-session and database
barriers while independent owners still drain. Both lifecycle paths report the
original bounded failure after independent cleanup, rather than aborting all
cleanup at the first failed listening await.

## Alternatives

- A profile-local JSON queue manifest avoids SQL changes but splits atomic state,
  deletion, backup and recovery from the source owner. The user selected the DB.
- Shell/default-player handoff cannot stop, observe completion, or restore an
  exact media position, so it cannot implement the queue contract.
- Reusing the entire video pipeline brings video/demux lifecycle into an audio-only
  feature. Reuse its safe process patterns and existing output adapter instead.
- A new decoder/audio-device runtime or mandatory package remains an alternative
  only if the installed-player qualification fails; it needs a focused ADR update.
- Cross-item content dedup saves some disk space but makes source deletion
  ambiguous. Same-item reuse is sufficient for queue/foreground sharing.

## Consequences and verification

This needs coordinated storage, output and lifecycle changes, but keeps the
feature's state with its existing domain owner. The migration, asset policy and
restore contracts must ship together. Server playback and remote-browser audio
remain separate capability work.

TASK-41176 owns the first qualification gate. Native host evidence must name the
actual build, output route, capture method, numerical errors and limitations;
unsupported/unrun platforms remain unqualified. The implementation plan maps the
remaining deliverables to focused regression tests and mounted/native evidence.

Initial [Windows qualification evidence](../../Docs/Testing/watchlist-article-audio-qualification.md)
found missing final content despite successful process exits. Subsequent fixed-tail
controls and the wrapper-based Windows matrix remain insufficient for adoption.
The first packet-based attempts rejected the active background mix under the
existing baseline limit. After the user muted that session, all 21 Windows
cases passed with unchanged thresholds. This qualifies the recorded Windows
profile only. The Windows-first amendment's current-profile startup-Stop
supplement now passes and unlocks dependent implementation. Other platforms
await independent qualification. Windows now has explicit human listener
confirmation; no instrumented acoustic measurement was performed.

## Dated note: 2026-12-22 rebase onto dev

- **Schema number.** Dev shipped the Watchlist briefing clock as SubscriptionsDB v4
  (ADR-407) before this work landed. Saved listening is therefore the v4-to-v5 step,
  `subscriptions_v4_to_v5_article_listening.sql`. Where the text above says v3-to-v4
  or v4 for listening, read v4-to-v5 and v5. The v4 clock step is unchanged.
- **Source deletion.** The listening lock is taken only when a listening session or
  audio row exists. SQLite's writer lock already keeps one from appearing during the
  delete, and ordinary deletes gain no new way to fail.
- **Backup of unplayable files.** This replaces the rule above that every unclaimed
  article file is unsupported. A file whose own profile's row is deleted, missing or
  unfinished is now excluded. Restored bytes have no local cleanup proof, so on
  macOS and Linux they could never be removed and would have refused every later
  complete backup. Files no selected database knows still refuse, because they can
  belong to another profile.
- **Older archives.** An archive from before saved listening cannot declare article
  audio absent. When its subscriptions database replaces a target's, the target's
  article files are retired with it instead of being left without an owner.
- **Pruning** skips files without a local witness.

### Sessions (TASK-41180)

These replace the matching rules above.

- **Quitting.** Listening closes first, for at most five seconds, because a speech
  request on the wire cannot be recalled. The position is saved before that wait.
  Whether the close finishes, fails or runs out of time, every other owner is then
  closed as usual and the first error is raised afterwards. Holding back the
  database and network pools would only have delayed an exit that ends them anyway.
- **A failed position write** no longer blocks audio in the rest of the app. The
  player is confirmed dead at that point, so its output is released and the attempt
  ends with `checkpoint_unconfirmed`. At most the last second is lost.
- **Other audio during preparation** pauses playback but keeps speech that is being
  bought. The finished article is saved and Resume uses it. Pause, Stop, Skip,
  Clear and quitting still abandon the unfinished article, and its pieces are bought
  again next time.
- **Listen after Stop while a request is still running** waits for that request
  instead of refusing. It can be stopped while it waits.
- **Listen on the paused single article** continues at its position when its text and
  voice are unchanged. A queue entry for the same article is never touched.
- **Cleanup.** Seven days and 512 MiB are applied whenever the listening lock is
  taken, after Clear, after a delete, and at start-up when only old audio is left.
  Cleanup never hashes finished files, because playback checks each one, and a
  cleanup failure never blocks listening or a delete.
- **Two windows.** The window without the lock offers only Retry. When it gets the
  lock it reloads the session, and if that changed it shows the change before it
  acts. While another window holds a saved session, sources cannot be deleted here.
