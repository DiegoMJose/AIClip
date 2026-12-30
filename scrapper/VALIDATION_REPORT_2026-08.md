# Tracer ("shazam") validation — run 2 (2026-08-05)

Re-validation of the tracer **after** the 2026-07-14 fixes (`fuse_signals` rework,
`pick_canonical`, `trace_child_segments`) landed. Written as a separate file so the
2026-07 report (`VALIDATION_REPORT.md`) stays intact for comparison.

Haystack = the **real corpus**, unchanged: 1,204 nodes · 447 indexed sources ·
**44,193,718 landmark rows** · 719 Twitch-native ground-truth edges · 18 human-verified
cross-platform edges. Every `find_source` call searched the whole corpus. Tolerance ±15 s.

**Ground truth sources** (no hand-waving — every hit is checked against a known answer):
- `twitch_native` edges (the platform's own `vod_offset`) for Twitch clip → VOD.
- Human-**verified** `av_confirmed` edges for cross-platform pairs.
- A **transitive** chain for the main goal: YT Short —(verified edge)→ Twitch clip
  —(native edge)→ VOD, giving an exact VOD-relative truth offset.
- ffmpeg **construction** for cases 5–16 (truth exact by construction) from indexed
  sources S1 = RDCWorld1 "One Piece Backstory" (221 s), S2 = RDCWorld1 "Doctor Doom"
  (183 s), S3 = MrBeast "Hi Me In 10 Years" (194 s), plus U = an **unindexed** Kai Cenat
  music video (161 s) as the unrelated/original-content donor.

---

## Pass/fail matrix

| # | Case | Verdict | Signal that carried it | Offset err | Score / evidence |
|---|------|---------|------------------------|-----------|------------------|
| 1a | Twitch clip → own VOD (native GT, 5 clips) | **PASS** 5/5 top-1 | audio | 0–3 s | conc 0.29–0.48, 1215–3000 matches |
| 1b | **MAIN GOAL** YT Short → own Twitch VOD (transitive GT) | **PASS** | audio | **0.85 s** | VOD conc 0.628 / 797 matches; `pick_canonical` promoted VOD over 1:1 sibling |
| 2 | Different creators, same platform (2 third-party YT reactions → indexed YT source) | **PASS** 2/2, verified by eye | audio | ≈0 s (visually confirmed at 2 points) | conc 0.882 / 0.371; 5438 / 1756 matches — but conf capped 0.45, relation mislabeled |
| 3 | Different platform **and** creator (3rd-party YT → Twitch source) | **UNTESTED** — no verifiable pair exists in this corpus | — | — | 3 real candidates tried, all `no_source` (their source moments are not indexed) |
| 4 | Raw reupload (TikTok of a YT video, offset≈0), 3 pairs | **PASS** 3/3 top-1 | audio | 0.0 / 0.05 / 0.0 s | verified GT edges |
| 5 | Sections cut out (middle removed) | **PASS** | audio | 0 s both pieces | whole-clip found S2; segmap 2 segments, offsets exact |
| 6 | Compilation of 3 different sources | **PASS** | audio | 0 s ×3 | all 3 sources + offsets exact (S1@40, S2@50, S3@60) |
| 7 | Two non-adjacent sections, one source | **PASS** | audio | 0 s both | `clipped_from`, cov 1.0, conf 0.92 |
| 8a | Reaction, embedded original AUDIBLE | **PASS** | audio | 0 s (boundary ±15 s) | `contains`, cov 0.667, conf 0.961 |
| 8b | Reaction, embedded original MUTED | **FAIL** (as-is) → PASS with the fps fix | motion | 0.1 s (fixed) | as-is corr 0.33 → nothing; fixed corr 0.70–0.80, 3/3 windows exact |
| 9 | Audio-swapped | **FAIL** (as-is) → PASS with the fps fix | motion | 0.1 s (fixed) | as-is motion 0.338 @wrong offset; fixed 0.713 @29.9 |
| 10a | Mirrored, audio intact | **PARTIAL** | audio (narrow only) | 0 s | narrow exact (conc 0.966) but confirm capped 0.45 → **not accepted** |
| 10b | Mirrored + audio-swapped | **FAIL** (as-is) → recoverable with the fps fix | motion | 0.1 s (fixed) | as-is conf 0.0; fixed motion 0.713 @29.9 (mirror-invariant confirmed) |
| 11 | Re-encoded 360p / CRF 35 | **PASS** | audio+transcript+visual | 0.0 s | narrow conc 0.923; confirm 0.968 → accept |
| 12 | Sped up 1.25× (known-hard) | **PARTIAL-PASS** | audio narrow + transcript/visual confirm | 8.6 s | conc 0.249 / 233 matches (28× decay); confirm 0.794 → accept |
| 13 | Original content (negative) | **PASS** — no FP | — | — | audio [], motion [], segmap `no_source` |
| 14 | Source not in corpus (negative) | **PASS** — no FP | — | — | audio [], motion [], segmap `no_source` |
| 15 | Shared trending sound (negative) | **PASS** — no false ACCEPT | — | — | capped at 0.45 `audio+transcript`, `independent=false` → verify band |
| 16 | Self-match excluded (negative) | **PASS** — no FP | — | — | finds itself w/o exclude (conc 0.962); absent with exclude |

**Negatives 13–16: zero false positives (mandatory bar met).** One caveat on 15, below.

---

## Real-world cross-creator results (cases 2 and 3)

**Case 2 — different creator, same platform.** Two genuine third-party YouTube reaction
videos of the indexed source S1, found on the open web (not constructed):

| child | poster | dur | source found | evidence | segment map |
|---|---|---|---|---|---|
| `dzqAA6VCmIg` | Izzy | 159 s | **S1 ✓** (only hit) | conc **0.882**, 5438 matches | 0–30→S1@0; **15–150→S1@0** (8 windows, 0.855) |
| `8En_G2kZxWg` | Pixel Party Pals | 212 s | **S1 ✓** (only hit) | conc 0.371, 1756 matches | 15–45→S1@0; 30–90→S1@0; 75–195→S1@29 (7 win) |

**Independently verified by eye**, not by the tracer's own score: frames pulled from the
child at the claimed mapping (`src_t = child_t − 15`) against frames from the source at
the corresponding times. Child 45 s ↔ source 30 s — same man, white shirt, beaded
necklace, same upward gaze, same wall. Child 75 s ↔ source 60 s — same distinctive
blue/tan patterned fleece and chain, same low angle. The alignment is real.

Two defects show up here that the constructed cases could not surface:

1. **`relation` is mislabeled for reaction videos.** Both were tagged `clipped_from`
   (coverage 0.99 / 1.0 ≥ `CONTAINER_COVERAGE=0.7`) when the truth is `contains` — the
   child is a reactor's own video that *embeds* S1, not a cut of S1. Coverage alone cannot
   tell "this IS the source, trimmed" from "this PLAYS the source, with commentary over
   it," because a reaction that pauses and talks still spans ~100 % of its own runtime.
   Case 8a only got `contains` because its container footage happened to be unindexed
   *and* the embedded part covered 67 %. A real reaction that plays most of the original
   will be labeled as a straight clip of it.
2. **Both true positives were capped at confidence 0.45** (`audio+transcript`,
   `independent=false`) — the same motion-bug starvation as case 10a. A correct,
   visually-confirmed cross-creator trace lands in the human verify queue, at exactly the
   same confidence as the case-15 shared-sound false positive. **Today the fusion cannot
   separate a true reaction match from a trending-sound coincidence** — both score 0.45.

**Case 3 — different platform AND creator: untested, no verifiable pair available.**
Three real third-party YouTube channels reposting Twitch content (Extra Emily Clips 57 s,
DoormRoomTV, fanfan clips) all returned `no_source`. That is consistent with correct
behaviour — their specific moments are not in the indexed corpus, i.e. case 14 — but it
does **not** demonstrate a cross-platform + cross-creator hit, so it must not be scored as
a pass. The two dimensions are validated independently: cross-*platform* by case 1b
(YouTube Short → Twitch VOD, 0.85 s) and case 4 (TikTok → YouTube, 0.0 s); cross-*creator*
by case 2. Combining them needs either a third-party repost whose source is indexed, or
broader index coverage — see finding 3.

---

## Headline finding: `motion_curve` reports a sample rate it did not use

`motion_curve(path, fps=4.0)` samples every `step = round(vfps/fps)` frames but returns
`dt = 1.0/fps` — the **requested** rate, not the **achieved** rate `vfps/step`.
`match_motion(clip, src, dt)` assumes both curves share `dt`, so whenever the child and
the source have different native frame rates the two curves are compared on grids that
run at different speeds.

Measured on the control pair (an unmodified 60 s cut of S1 vs S1 itself):

| | native fps | step | **real** rate | claimed rate |
|---|---|---|---|---|
| source S1 (NTSC) | 29.970 | 7 | **4.281/s** | 4.000/s |
| child (re-encoded) | 30.000 | 8 | **3.750/s** | 4.000/s |

A 14 % rate mismatch. Result on identical footage:

- **as-is**: offset **84.25 s** (truth 30 s), corr **0.339** — wrong place, and far below
  the `MOTION_WIN_MIN = 0.65` gate, so motion contributes nothing.
- **rate-corrected** (child resampled onto the source's real grid): offset **29.90 s**
  (err 0.1 s), corr **0.695**.

This is not a corner case — 29.97 vs 30 vs 60 fps is the normal state of affairs across
Twitch/YouTube/TikTok. **Every motion-dependent capability is currently dead:**

| Test (vs S1, truth 30 s) | as-is offset / corr | rate-corrected offset / corr |
|---|---|---|
| c9 audio-swapped | 84.25 / 0.338 | **29.9 / 0.713** |
| c10a mirrored | 84.25 / 0.340 | **29.9 / 0.695** |
| c10b mirrored + audio-swapped | 84.25 / 0.339 | **29.9 / 0.713** |
| c11 re-encoded 360p | 84.25 / 0.340 | **29.9 / 0.696** |
| c8b muted reaction (middle) | 84.25 / 0.330 | **29.9 / 0.706** |
| c12 1.25× speed | 91.0 / 0.359 | 81.3 / 0.336 (still fails — genuine time-warp limit) |

Windowed motion on the muted reaction container (135 s; truth = child[45,105] → S1@30),
rate-corrected — the segment tracer's own window grid:

| child window | offset | expected | corr | passes 0.65 gate |
|---|---|---|---|---|
| 0 s | 155.1 | — | 0.385 | no |
| 15 s | 74.5 | — | 0.273 | no |
| 30 s | 98.1 | — | 0.432 | no |
| **45 s** | **29.9** | 30.0 | **0.739** | **yes** |
| **60 s** | **45.1** | 45.0 | **0.702** | **yes** |
| **75 s** | **60.0** | 60.0 | **0.801** | **yes** |
| 90 s | 153.9 | 75.0 | 0.444 | no |
| 105 s | 92.7 | — | 0.349 | no |
| 120 s | 2.6 | — | 0.582 | no |

Exactly the three windows that contain embedded footage clear the gate, at exactly the
right offsets, and every window that does not contain it stays below. **Case 8b, 9 and
10b all become clean passes once the achieved rate is used** — this is the single
highest-value fix available.

### Knock-on effect: the independence cap now blocks true positives

`INDEP_CAP = 0.45` (added after run 1 to kill the shared-sound false accept) requires an
audio-**independent** signal — motion or whole-frame visual pHash — to agree before a
match can exceed 0.45. With motion broken, the only independent signal left is the pHash,
whose `SIGNAL_FLOOR` is 0.75 and which fails on any reframe or mirror. So:

- **10a** (mirrored, audio nailed the offset exactly): confirm = `audio+transcript`,
  `independent=false` → capped 0.45 → **below `CONFIRM_MIN=0.55`, edge rejected.**
- **9** (audio-swapped): pHash *did* anchor at 0.942 → conf 0.518, still under 0.55 →
  rejected.

The cap is doing its job; it is starved of the signal it was designed to consult. Fixing
the rate bug restores it (motion 0.695–0.713 clears both the 0.65 anchor floor and the
0.50 corroborate floor).

---

## Second finding: audio failures are silent

`media_fingerprint.audio_landmarks` catches **every** exception and returns `[]`, and
`find_source` maps "no landmarks" to "no candidates". During this run a broken
dependency import made `librosa.load` raise on every file; the tracer did not error —
it reported a confident, ordinary **`no_source`** on 5 clips whose ground truth was
known-good. The pairwise check (same clip, same VOD region, index bypassed) scored 0.928
once the environment was fixed.

A bulk corpus run in that state would silently mark thousands of children `no_source` and
look like it worked. `[]` must distinguish "this file genuinely has no decodable audio"
(legitimate — silent TikTok) from "decoding threw", and the latter should surface as
`trace_status='failed'` with `work_error`, not `no_source`.

---

## Third finding: source coverage, not the matcher, is the current ceiling

Of **138 Twitch VODs** in the corpus, exactly **2** carry landmarks, and one of those is
indexed only over t=302–3902 s (**12.6 %** of a 31,002 s VOD). 293 of the 719 native
ground-truth edges point at that VOD, but only **19** fall inside the indexed window.

The first pass of case 1 looked like a total failure (0/5) purely because the ground-truth
offsets (17k–27k s) lay outside the indexed span; the tracer was correctly reporting that
it had never seen that audio. Re-run inside the indexed window: 5/5 top-1.

This is worth stating plainly because it inverts the usual worry: the matcher is not the
bottleneck — **indexed coverage is**. Correct behaviour, wrong conclusion if unexamined.

---

## Segment maps (provenance) for cases 6, 7, 8

Format: `child_start–child_end → source @ source_offset, relation`.

**Case 6 — compilation of three sources** (truth: 0–30→S1@40, 30–60→S2@50, 60–90→S3@60):

| child range | → source @ offset | relation | carried by | conf |
|---|---|---|---|---|
| 0–30 s | **S1 @ 40 s** ✓ exact | `contains` | audio (1 win, 0.908) | 0.969 |
| 15–75 s | **S2 @ 35 s** → 50 s at child 30 ✓ exact | `contains` | audio (3 win, 0.906) | 0.872 |
| 60–105 s | **S3 @ 60 s** ✓ exact | `contains` | audio (2 win, 0.805) | 0.750 |

All three sources found, all three offsets exact, two of them from a different creator
than the third. Segment *boundaries* run early by one hop (15 s); the offset **mapping**
is exact (extrapolating each segment's line to the true boundary lands on the truth).

**Case 7 — two non-adjacent sections of one source** (truth: 0–60→S1@20, 60–120→S1@140):

| child range | → source @ offset | relation | carried by |
|---|---|---|---|
| 0–60 s | **S1 @ 20 s** ✓ exact | `clipped_from` (cov 1.0) | audio (3 win, 0.929) |
| 45–135 s | **S1 @ 125 s** → 140 s at child 60 ✓ exact | `clipped_from` | audio (5 win, 0.834) |

Brief's Recipe B (90 s windows, one source) agreed independently: window 0 → S1@20
(0.578), window 90 → S1@170 ✓ exact (0.909).

**Case 8a — reaction, original audible** (truth: child 45–105 → S1@30, container = U, unindexed):

| child range | → source @ offset | relation | carried by | conf |
|---|---|---|---|---|
| 30–120 s | **S1 @ 15 s** → 30 s at child 45 ✓ exact | **`contains`** | audio (5 win, 0.906) | 0.961 |

The container (the reactor's own footage) is correctly *absent* — it is not in the corpus.
`relation=contains` is right: the child embeds S1, it is not a cut of it. For contrast the
whole-clip trace reported "S1 @ offset 0", which is semantically wrong in the same way run 1
observed — the windowed map is what gets this right.

**Case 8b — same, original muted**: `no_source` as-is. With the rate fix, the map becomes
child 45–105 → S1 @ 30 ✓ (three windows, corr 0.70–0.80).

---

## Confirmed limits

- **Frame-rate mismatch kills motion entirely** (headline). Until fixed, treat the tracer
  as **audio-only**: audio-swapped, muted-playback and mirrored-without-audio children are
  not traceable, and reframed content cannot be *accepted* even when audio locates it exactly.
- **Segment boundaries quantize to the hop** (15 s at `WIN_S=30/HOP_S=15`): every boundary
  in cases 5/6/7/8a ran one hop early. Offsets are exact; ranges are ±1 hop. Fine for
  locating a moment, not for frame-accurate cut recovery.
- **Speed change is a real limit.** At 1.25× audio evidence fell ~28× (9196 → 233 matches,
  conc 0.966 → 0.249) yet stayed top-1 on a 48 s child against 44 M landmarks; motion fails
  outright even rate-corrected (0.336) because the curve is time-warped. Offset drifts with
  position in the clip (8.6 s error at the confirm). Shorter children or >1.25× will drop
  under `min_matches=25`. No time-warp handling exists — treat >±10 % speed as best-effort.
- **Case 15 still writes a verify-band edge.** No false *accept* (confidence 0.45, capped,
  `independent=false`), but `trace_child_segments` persists a `segment_trace` edge with
  `relation=clipped_from, coverage 1.0` for two clips that merely share a sound. It lands in
  the human queue rather than the graph proper, which is the designed behaviour — but a bulk
  run over trending-sound TikToks will fill that queue with confident-looking wrong provenance.
- **`_confirm_segment` fails open on network flakiness.** Two of three confirms in one c6 run
  died with a yt-dlp `CalledProcessError`; the code degrades to a structural confidence
  (0.75/0.5) and still emits the segment. Correct offsets survived, but "confirmed" and
  "download failed, assumed" are not distinguishable downstream except by reading `detail`.
- **Motion narrowing never fired on any edited child** (cases 5/6/7 whole-clip motion = []):
  concatenation breaks the curve, so motion cannot rescue a compilation at the whole-clip level.
  Windowed motion is the only viable visual narrowing.
- **`relation` cannot currently distinguish a reaction from a clip** (case 2): coverage-only
  labeling tagged both real reaction videos `clipped_from`. Confirmed on real media.
- **True cross-creator matches and shared-sound coincidences both score 0.45** — the verify
  queue cannot be ranked by confidence today. Root cause is the same motion bug.
- **Cross-platform + cross-creator remains unproven** (case 3): not a measured failure, a gap
  in what this corpus can prove.

---

## Recommendations for the tracer upgrade

1. **Fix `motion_curve`'s `dt` (highest value, smallest change).** Return the achieved rate
   `step/vfps`, and make `match_motion` resample when the two curves' rates differ instead of
   assuming a shared `dt`. This alone converts cases 8b/9/10b from FAIL to PASS and un-starves
   `INDEP_CAP`, which currently rejects legitimate reframed matches (10a). Re-run 8b/9/10a/10b
   as the regression test.
2. **Make audio-decode failure loud.** Have `audio_landmarks` distinguish "no audio stream"
   from "decode raised"; propagate the latter as `failed` + `work_error` rather than letting it
   collapse into `no_source`. Add a startup self-check (landmark a known-good fixture) to the
   worker so a broken environment fails on the first row, not the ten-thousandth.
3. **Index coverage before more matcher work.** 2 of 138 VODs indexed — and the tracer can only
   find what is indexed. `index_source_landmarks(span=...)` on 23 min of VOD took 162 s and
   383 k landmarks, so a full 6 h VOD is roughly 40 min / 6 M rows on this laptop: plan the
   backlog explicitly (and record indexed spans on the node, since a partially-indexed VOD is
   indistinguishable from an unindexed one today).
4. **Record which signal actually confirmed, and whether confirm ran at all.** Promote
   `confirm_error` out of `detail` into a column/flag so structural-only edges are filterable;
   a "verified" queue that mixes multi-signal confirms with download failures is hard to triage.
5. **Keep the negatives as standing regression tests** (13–16). Case 15 remains the fusion
   regression; add case 10a as its counterweight so a future tightening of `INDEP_CAP` cannot
   silently trade recall for precision without showing up.
6. **Consider snapping segment boundaries.** Since offsets are exact and only ranges are
   quantized, a cheap refinement pass (re-cut at the reported offset ±1 hop, re-match at finer
   granularity) would tighten `child_start/child_end` to a few seconds if cut recovery matters.
7. **Decide `relation` from evidence, not coverage alone.** Coverage ≥0.7 mislabels reaction
   videos as `clipped_from` (case 2, both children). Better signals: does the child's timeline
   advance *in step* with the source (a cut) or lag it (playback with pauses/commentary — both
   case-2 children showed source offsets advancing far slower than child time)? Is the source
   footage inset/letterboxed rather than full-frame? A duration ratio (child ≫ source span
   consumed) separates the two cheaply.
8. **Give the verify queue a reason, not just a number.** After fix #1, re-check whether true
   cross-creator matches (case 2) and shared-sound coincidences (case 15) still collide at
   0.45 — today they are indistinguishable by confidence alone, which makes the queue
   unsortable. If they still collide, the queue needs the per-signal detail surfaced in the UI.

---

## Hygiene

- **DB restored to baseline**: the 383,535 landmark rows indexed for the main-goal test were
  deleted, and the motion curves attached to S1/S2/S3 stripped. Node/edge/landmark/transcript
  counts verified equal to the pre-run baseline (1,204 nodes · 44,193,718 landmarks · 447
  indexed sources · 0 motion curves · 0 stored_path · 737 edges).
- **No edges written**: every trace ran `dry_run=True` or read-only; `segment_trace` edge count
  is 0. Human-verified edges untouched.
- **No source video kept**: all downloads and constructed children lived in `/tmp/shzval` and
  were deleted; `scrapper/source_store` was never populated (motion curves were computed from
  the temp copies without setting `stored_path`).
- **Processes**: no python/yt-dlp/ffmpeg processes left running (verified with `ps -A`).
- **Machine safety**: one heavy job at a time throughout, never concurrent; peak RSS observed
  185–375 MB. No freeze.

---

## Scoreboard

11 PASS · 2 PARTIAL · 3 FAIL (all three sharing one root cause) · 1 UNTESTED.

- **Audio tracing is solid and precise.** 15 s Short → 0.85 s inside a 6-hour VOD; 5/5 native
  clips top-1; 3/3 raw reuploads at ≤0.05 s; compilations and multi-section edits mapped with
  exact offsets; two real third-party reaction videos traced and visually confirmed.
- **Visual tracing is entirely non-functional**, and it is one bug, not a design failure —
  every motion number in this report is wrong in the same direction for the same reason, and
  every one of them recovers when the achieved sample rate is used.
- **Negatives held**: zero false accepts, including the run-1 regression case.
- The gap between "the tracer found it" and "the tracer will commit to it" is currently wide:
  cases 2, 9, 10a all located their source correctly and none of them would be accepted.
