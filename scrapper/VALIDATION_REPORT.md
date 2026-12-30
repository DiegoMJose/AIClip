# Tracer ("shazam") validation report

Run date: 2026-07-13 · per `VALIDATION_BRIEF.md` · haystack = the REAL corpus
(447 indexed sources, 44.2M landmark rows, 719 Twitch-native ground-truth edges).
All `find_source` calls searched the full corpus, not a toy index. Real-world cases
used **human-verified** edges as ground truth (read-only; verified edges untouched).
Controlled pairs were built with ffmpeg from 3 indexed sources (S1 = RDCWorld1
"One Piece Backstory" 221s, S2 = RDCWorld1 "Doctor Doom" 183s, S3 = MrBeast
"Hi Me In 10 Years" 194s) and 2 unindexed videos (U = Kai Cenat music video,
V = Kai Cenat vlog). Tolerance ±15s.

## Pass/fail matrix

| # | Case | Verdict | Signal | Offset err | Score/evidence |
|---|------|---------|--------|-----------|----------------|
| 1 | Twitch clip → own VOD (native GT, 5 clips) | **PASS** (5/5 recovery; 3/5 top-1) | audio | 0–4s | conc 0.27–0.33 vs VOD; matches 1.4k–2.8k |
| 2 | Same-platform repost (YT short → YT video) | **PASS** | audio | 0.1s | conc 0.886, 4665 matches, top-1 |
| 3 | Cross-platform (TikTok → YT video) | **PASS** | audio | 0.0s | conc 0.525, 1666 matches, top-1 |
| 4 | Raw reupload (TikTok → YT, offset 0) | **PASS** | audio | 0.0s | conc 0.898, 3813 matches, top-1 |
| 5 | Middle chunk deleted | **PASS** | audio | 0s both pieces | whole-clip: S1@60 conc 0.572; segmap: both segments exact |
| 6 | Compilation, 3 sources | **PASS** | audio | 0s all three | segmap: S1@40, S2@50, S3@60 all exact; whole-clip also listed all 3 in top-3 |
| 7 | Two non-adjacent windows, same source | **PASS** | audio | 0s both | segmap: S1@30 + S1@150 exact |
| 8a | Reaction, original audible | **PASS** | audio | ≈5s (window grid) | embedded S1 located child 45–165 → src@65 (consistent with truth 60–150→80) |
| 8b | Reaction, original MUTED | **PARTIAL** | motion | 15–45s | source ID correct in every hit window (m 0.51–0.78); offsets scatter |
| 9 | Audio-swapped | **PASS** | motion | 5.5s | corr 0.918; audio correctly returned nothing |
| 10 | Mirrored + audio-swapped | **PASS** | motion | 5.5s | corr 0.919 — motion curve is mirror-invariant, confirmed |
| 11 | Re-encoded 480p CRF35 | **PASS** | audio (+motion) | 0s / 5.5s | audio conc 0.94; motion corr 0.917 |
| 12 | 1.25× speed (known-hard) | **PARTIAL-PASS** | audio+motion | 5s / 12s | better than expected: audio conc 0.167 (201 matches) still top-1; motion 0.712 |
| 13 | Original content (negative) | **PASS** | — | — | audio: empty, motion: 0 hits |
| 14 | Source not in corpus (negative) | **PASS** | — | — | audio: empty, motion: 0 hits |
| 15 | Shared trending sound (negative) | **FAIL — FALSE ACCEPT** | — | — | see headline finding below |
| 16 | Self-exclusion | **PASS** | — | — | sanity: finds itself (conc 0.94); with exclude: absent |

**Negatives 13/14/16 were clean. Case 15 slipped — this is the headline finding.**

## 🚨 Headline finding: the confirm step cannot reject shared-audio false positives

Two unrelated clips (different video content) sharing the same music track:
`find_source` hit as expected (conc 0.96, 21.5k matches — shared audio aligns
perfectly, this is by design). The confirm (`align_clip_to_source` → `fuse_signals`)
then **accepted at confidence 1.00** with `method=audio+motion+transcript+visual`,
`n_agree=4` — every signal counted as "agreeing" on completely unrelated footage:

- **transcript** is not independent of audio: the swapped-in track carries the same
  lyrics, so Whisper produces identical words in both files.
- **motion/visual** at equal clip/region lengths have exactly one possible offset
  (0), which trivially "agrees" with the audio offset — and `fuse_signals` counts
  ANY nonzero score as agreement; there is no per-signal floor.
- Even without the degenerate-length artifact, a lone strong audio score (~0.96,
  reliability 1.0) exceeds `CONFIRM_MIN=0.55` on its own — **the confirm can never
  reject anything whose audio concentration is high, and shared-sound is precisely
  the case where audio concentration is high.**

`HASH_SOURCE_CAP=50` will stopword genuinely viral sounds at corpus scale (>50
sources), but not a sound shared by 2–49 sources. The fix must be in fusion:

1. **Per-signal score floors before a signal counts as agreeing** (e.g. motion
   ≥0.65, visual ≥0.75, transcript ≥0.3).
2. **Acceptance requires ≥1 audio-independent signal** (motion or visual) to agree.
   Transcript must not count as independent corroboration of audio (same waveform).
3. **Motion as a veto**: if the source has a stored motion curve and the clip's
   best motion correlation at the audio's offset is low (<~0.3), reject or route to
   human verify regardless of audio strength.

## Other findings

- **Ranking prefers sibling duplicates over the parent VOD** (case 1): when a clip
  of the same moment is itself indexed as a source, it outranks the VOD (1:1
  duration → concentration 0.92–0.97 vs the VOD's 0.27–0.33). The true VOD was
  still in the candidate list with the correct offset in 5/5. For the mesh this is
  arguably correct behavior (the sibling IS the same content) — but `trace_child`
  takes only `res[0]`, so the edge lands on the duplicate, not the canonical
  source. Recommendation: prefer long-form (`vod`/`video`) candidates when scores
  are comparable, or write edges to ALL strong candidates and let the graph resolve
  transitively (clip→sibling→VOD).
- **The whole-clip trace is semantically wrong for reactions** (case 8a): it
  reported "S1 @ offset 20", meaning "child starts at source 20s" — but the child
  *contains* S1 from child-60s onward; the container is the reactor's own content.
  The windowed segment map got this right. This confirms the `relation` field
  (`clipped_from` vs `contains`) in roadmap item 1 is needed, not cosmetic.
- **Motion correlations in the 0.45–0.62 band are unreliable**: spurious hits at
  0.51 (S3 in cases 9/10), a splice-spanning window artifact (case 5), and tail
  noise (case 8). True positives scored 0.62–0.92. Recommendation: raise motion
  accept threshold to ~0.65 AND require ≥2 consecutive windows with offsets
  progressing in step before emitting a motion-only segment.
- **Compilation/multi-section tracing is a solved problem with the windowed
  matcher** (cases 5–7): exact segment maps, zero offset error at the window grid,
  including three sources from two different creators in one child. The whole-clip
  `find_source` ALSO surfaced all 3 compilation sources in top-3 — so narrow-by-
  whole-clip + segment-map-per-candidate is a viable cheap pipeline.

## Confirmed limits

- **Muted reaction stretches** (8b): motion reliably identifies WHICH source is
  embedded (every hit window pointed at S1) but the offset scatters ±15–45s on
  mixed-content windows (reactor + embedded in one window). Clean full-window
  motion (9/10) achieves ~5s error at corr 0.92. Use motion for source ID +
  coarse localization; refine offsets with a finer-grained pass.
- **Speed change**: at 1.25× the audio evidence drops ~25× (matches 4503→201,
  conc 0.94→0.167) but remained top-1 on a 60s clip against the full corpus.
  Shorter clips or higher factors will fall below `min_matches=25`. Motion drops
  0.92→0.71. No time-warp handling exists; treat >±10% speed as best-effort.
- **Segment boundaries quantize to the window hop** (±8–15s at win 15–30 / hop
  8–15): fine for locating moments, not for frame-accurate cut recovery.
- Boundary windows occasionally produce unreadable ffmpeg output (3 of ~40 in case
  6); handled gracefully (audio still matched; motion skipped).

## Recommendations for the tracer upgrade (roadmap item 1)

1. Make the windowed segment map the default trace path for children > ~90s
   (validated by cases 5–8); emit `[(source, child_range, source_offset, relation,
   carried_by)]` and write one edge per segment.
2. Fix `fuse_signals` per the headline finding (floors + independence + motion
   veto) BEFORE any bulk corpus run — every shared-sound TikTok in a bulk run
   would currently mint a confident wrong edge.
3. Prefer canonical long-form sources (or emit multi-candidate edges) so
   `trace_child` doesn't hang edges on sibling duplicates.
4. Raise the motion segment threshold to ~0.65 + 2-window consistency.
5. Keep negatives clean at scale: re-run cases 13–15 after any fusion change;
   case 15 is the regression test for the fix.

## Addendum (2026-07-14): fixes applied + regression results

Recommendations 2 and 3 were implemented after the initial run:

- **`fuse_signals` rework** (`aligner.py`): per-signal floors (`SIGNAL_FLOOR`:
  audio 0.25, transcript 0.30, motion 0.65, visual 0.75) — a floored signal can
  neither propose nor corroborate; audio+transcript merge as ONE correlated signal
  (max, not product) since words ride on the waveform; and if no audio-independent
  signal (motion/visual) agrees, confidence is capped at `INDEP_CAP=0.45` — below
  both accept thresholds, so waveform-only matches route to human verify at most.
- **Canonical-source ranking** (`shazam.py`): new `pick_canonical` — if the top
  `find_source` hit is a derived copy (clip/short) but a long-form source
  (vod/video) is within `CANONICAL_RATIO=0.3` of its evidence, the edge targets
  the long-form; the outranked duplicate is recorded in `detail.outranked_duplicate`.

Regression on real media (same construction as the original cases):

| Check | Result |
|---|---|
| R1 shared sound end-to-end (was case 15's FALSE ACCEPT at conf 1.0) | **REJECTED** — capped at 0.45, `method=audio+transcript`, `independent=false` → PASS |
| R2 re-encode true positive | accept at conf 0.99, all 4 signals, offset err 0.02s → PASS (no recall loss) |
| R2 audio-swap true positive | accept at conf 0.854 via `motion+visual`, offset err 1.4s → PASS |
| R3 canonical ranking, both case-1 sibling-outranked clips | both now pick the **parent VOD** (offsets 377.0 exact / 1587 vs 1591 = 4s), duplicate recorded → PASS |

Case 15 is now the standing regression test for any future change to signal fusion.

## Hygiene

- DB: test node + its landmark rows deleted; motion curves added to S1–S3 for
  testing were stripped; no MediaEdge rows were created (all traces ran read-only);
  human-verified edges untouched.
- Disk: downloaded videos and constructed children deleted from scratchpad.
- Processes: no lingering python/yt-dlp/ffmpeg processes after the run.
