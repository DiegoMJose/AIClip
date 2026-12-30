# CLAUDE.md — Viral Clipper AI

Standing context for every session. Refreshed 2026-12-23 (last full refresh; update it when
the build order or file map actually changes, not every session). The long-form recap is
`PROJECT_CATCHUP_2026-12.pdf` (architecture, history, decisions, plan; section 18 is a
paste-ready AI briefing).

**Where the work paused:** nothing changed in the repo from Sep to Dec 2026. About 570 lines of
August work (8 modified files + `worker.py`, `migrate_worker_queue.py`,
`VALIDATION_REPORT_2026-08.md`) are **uncommitted**. The user commits it (step 0 of the plan).

## What this project is
An ML pipeline that ingests a creator's long-form video, ranks the moments most likely to make
a viral clip, and cuts them into ready-to-post clips. Thesis: **the tool raises the *probability*
of picking a viral clip** vs. a human's picks (a rate, never a guarantee). It's a tool FOR
clippers/creators — output is a ranked clipping worklist (timestamps + predicted-strength score
+ why each moment was flagged).

**The two goals:** (1) connect any clip to its source through our own DB, Shazam-style; and
(2) predict which moments will beat a creator's own baseline and clip videos and live streams
automatically.

Three separate jobs — keep them distinct:
- **Analyzers / sensors** = senses. Measure the video. Numbers only, never judgment.
  (OpenCV+librosa in `base_analyzer.py`; Whisper words in `transcriber.py`; faces/pose/on-screen
  text in `visual_sensors.py`; chat velocity in `twitch_chat.py`.)
- **ML** = judgment. Takes the numbers, scores/ranks moments. Never touches the video file.
- **Clipper** = hands. Takes ML timestamps, renders the clip with ffmpeg. Never scores anything.

## The two pipelines — keep these straight
The repo has **two separate systems** that share `database_models.py`. Confusing them is the
most common way to get lost:

- **PRODUCT (`src/`)** — "given this creator's video, which moments should be clipped?"
  `analyzer.py` orchestrates: sensors → `suggestions.py` ranks → `clipper.py` renders.
- **CORPUS (`scrapper/`)** — "where did this clip actually come from?" Scrape across platforms,
  trace clips back to their true source by CONTENT (the "video Shazam"), human-verify, and mine
  verified clip↔source edges into `(X, y)` training rows. This is what feeds the product's ML
  real labels instead of synthetic ones. See `scrapper/README.md`.

## Current priority (this is the active work)
**Make the DB + landmark index work at scale, proven on a large VOD.** Everything else is
secondary until this is settled. The tracer's audio path is validated and accurate; the thing
that has never been tested is the index under real corpus volume.

Measured on the live DB (2026-08):

| | measured |
|---|---|
| Landmark index today | 44.2M rows · 5.9 GB · **139.6 bytes/row** · 447 indexed sources |
| Indexing rate | 1,400 s of source → **162.7 s wall**, 383,535 landmarks |
| `find_source` latency | **16–40 s** per trace against 44M rows |
| VODs already scraped | 138 VODs = **1,333 hours** (avg 9.7 h each) |
| Indexing just those | ≈ **155 CPU-hours · 1.31 BILLION rows · ~184 GB** |

Two hard facts that follow:
1. **Scraping is cheap; INDEXING is the expensive resource** (CPU-hours + Postgres storage), and
   indexed coverage — not matcher quality — is what bounds recall. Only 2 of 138 VODs are indexed
   today, one of them only 12.6% of its length.
2. **`find_source` does `WHERE hash IN (~20k values)` against that table.** At 44M rows it takes
   16–40 s. At 1.3B rows (30×) it is **unmeasured and a plausible showstopper.** If it degrades to
   minutes per trace, mass tracing is infeasible.

### Decided 2026-12-23: video storage is not the problem; index SIZE is
Shazam stores fingerprints, not songs, and so does the tracer: `find_source` never opens a video.
Stored video can't be searched (you'd compare a clip against every hour of every source), so the
index is needed either way and video adds cost without fixing search.

Where today's 5,885 MB goes (measured):

| part of `landmark_index` | size | per hash | note |
|---|---|---|---|
| heap rows | 3,963 MB (67%) | ~94 B | `source_id` is a 36-char string on every row + ~28 B Postgres row overhead |
| `id` primary key | 972 MB (17%) | ~22 B | **unused** — nothing looks up by id |
| `idx_landmark_hash` | 659 MB (11%) | ~15 B | the real lookup |
| `idx_landmark_source` | 290 MB (5%) | ~7 B | "is this source indexed?" |

Useful data is ~16 B/hash. At **274 hashes/s** that's ~1M rows and ~138 MB per source-hour —
more than the audio itself (~14 MB/h at 32 kbps mono; 360p video ≈ 300 MB/h). Target volume is
thousands of 30–60 min videos/month ≈ 1,500–3,750 source-hours/month → **200–520 GB/month** in
today's format. This laptop has 8 GB RAM and ~30 GB free disk, so the full index can't live here,
and once it outgrows RAM every lookup becomes thousands of random disk reads.

**Plan — compact the index BEFORE mass indexing, in the same re-index as the motion fix (#3):**
1. **Lean rows** (no accuracy change): int source key instead of the string, drop `id` + its pkey,
   4-byte time (and drop `idx_landmark_source` — `index_status` already says if a source is
   indexed). ~140 → ~60 B/hash.
2. **Fewer hashes** (~5×, keep the strongest peaks): 25 agreeing hashes confirm a match; a 15 s
   clip gives ~4,100 today, ~450 at 30/s. Only the INDEX needs to be sparse; the query clip can
   stay dense. Risk is hard cases (very short clips, ducked reactions, loud commentary).
   **Pick the density with the validation matrix**: run it at 2–3 densities, keep the lowest that
   holds the pass rate.
3. Optional later: packed storage (hashes grouped, not one row each), ~10–15 B/hash.

Result ≈ 17–45 GB/month (lean + sparse), 3–11 GB with packing.

**Smaller ≠ constant-speed.** Each trace still checks every row sharing its hashes, so lookups
slow as the corpus grows. Levers: **metadata-first search** (most clips name the creator — search
that creator's sources first, fall back to global) and **hash-range partitioning** once it
outgrows one machine.

**De-risk before committing budget:** re-index ONE full ~10 h VOD in the new format (~70 min at
the measured rate, ~10M rows today), re-benchmark `find_source`, and re-run the validation matrix
incl. negatives. Proves accuracy held and shows how lookups scale before the 155-hour commitment.

Also unmeasured at scale: `HASH_SOURCE_CAP=50` stopwords any hash appearing in >50 sources — at
30× corpus, genuinely viral sounds cross that line and get silently dropped, which would kill
recall on exactly the trending content that matters most.

### Storage rule (2026-12-23)
- **Keep permanently:** fingerprints (landmarks, transcript n-grams, motion curve, sampled pHash),
  metadata, source URL + timestamps. Motion curves are tiny.
- **Recommended, user has NOT confirmed:** low-bitrate mono audio per indexed source (~14 MB/h,
  ~19 GB for all 1,333 h) as re-index insurance — Twitch VODs expire (days to ~2 months), and a
  source can't be re-fingerprinted after a code change once its VOD is gone.
- **Never:** video files. Fetch from the platform when cutting a final clip.
- **Live streams:** rolling buffer of the last N minutes on disk; fingerprint + score as it
  streams, cut, discard.
- Download less: Twitch's audio-only rendition for audio; lowest-quality video for motion.
- This supersedes the June 2026 plan to keep 360p source copies (`MediaNode.stored_path`).

## Tracer status (validated 2026-08 — see `scrapper/VALIDATION_REPORT_2026-08.md`)
16-case matrix against the real corpus with verifiable ground truth: **11 PASS · 2 PARTIAL ·
3 FAIL · 1 UNTESTED**.

**Works, with real numbers:** a 15 s YouTube Short located to **0.85 s** inside a 6-hour Twitch
VOD; 5/5 native Twitch clips top-1 at 0–3 s; 3/3 raw reuploads at ≤0.05 s; compilations of 3
sources mapped with exact offsets; two real third-party reaction videos traced and confirmed by
eye. Zero false positives on all negatives, including the shared-trending-sound regression.

**Known defects — fix in this order** (status as of 2026-12-23, checked against the code):
1. **`relation` mislabels reactions as `clipped_from`** (coverage-only rule). *Fix first* — it
   writes wrong-direction edges that become wrong ML labels. Recall you can re-run; corrupted
   labels contaminate everything trained on them.
   **PROVISIONAL (uncommitted):** `shazam.py` now also requires lockstep ≥ `LOCKSTEP_MIN` (0.85)
   and no rewinds. Threshold still needs measuring on the two real reaction videos (one was
   hand-measured at ~0.83, right at the line).
2. **Audio failures are silent.** `audio_landmarks` swallowed every exception → `no_source`.
   **FIXED (uncommitted):** decode errors raise `AudioDecodeError`; `shazam.py` / `corpus.py` mark
   the node `failed` with `work_error`; `worker.py` self-checks the audio stack on startup. No
   recorded validation run since the fix.
3. **`motion_curve` returns the requested sample rate, not the achieved one** (`1.0/fps` instead
   of `step/vfps`). 29.97 fps source vs 30 fps child = 14% mismatch → all visual tracing dead.
   Costs recall (audio-swap, muted reaction, mirrored). Cheap fix, big win. **STILL OPEN**
   (`media_fingerprint.py` `motion_curve`). Must land before mass indexing — motion can't be
   recomputed once a VOD expires. Regression cases 8b, 9, 10a, 10b.
4. **Verify queue can't be ranked** — a true cross-creator match and a shared-sound false positive
   both score 0.45. Same root cause as #3; recheck after fixing it. **OPEN.**

Other open issues: the user has reported **Twitch and live-server issues** not yet written down
here (known so far: live timestamps assume full-length segments, so ad gaps make offsets drift —
use each segment's measured duration). Creator handles are stored in mixed case (KaiCenat /
kaicenat, RDCWorld1 / rdcworld1), which splits per-creator baselines — normalize. None of the 737
edges has `relation` set: the windowed tracer has only run in dry-run validation.

Do NOT "loosen the caps" to fix #3/#4. `INDEP_CAP=0.45` is correct — it is what kills the
shared-sound false positive. It is starved of motion, not too strict.

## Build order — status
- **Step 1 Consolidate — DONE.** `base_analyzer.py` holds the shared OpenCV/librosa layer;
  analyzers inherit it; `analyzer.py` imports the real ML (now `classifier.py`, `suggestions.py`, `ranker.py`).
- **Step 2 Clipper — DONE.** `clipper.py` exists (analysis low-res, final clips high-res).
- **Step 3 Whisper — DONE.** `transcriber.py` (own module, cheap-filter-first, VAD-gated).
- **Step 4 Relative thresholds — standing rule.** NO hardcoded `if energy > X`. Rank moments
  relative to the video's own distribution (top-X% of THIS video). Learned thresholds via the ML.
- **Step 5 ML — wired, not trained on real data.** Train on `SyntheticDataGenerator` first, but
  scrutinize its assumptions — they become the model's starting beliefs. Swap in real labels from
  the corpus miner as verified edges accumulate. PyTorch faithfully learns garbage if fed garbage.
- **Step 6 (now) — corpus at scale.** See *Current priority* and the phases below.

## Phases from here (user's order, set 2026-12-23)
Expected pace: code fixes in a few days, ~a week for the user to review and understand them, then
validation and training. Training is limited by data, not code (labels need ~a week for views to
settle; 6 training rows exist today).
- **A. Fix:** (0) user commits the August work → (1) measure `LOCKSTEP_MIN` on real reactions →
  (2) fix #3, recheck #4 → (3) Twitch/live issues + normalize handles → (4) compact the index
  (lean rows; hash density chosen via the matrix; metadata-first search; settle audio retention).
- **B. Validate:** (5) re-index one full ~10 h VOD in the new format, re-benchmark, full matrix →
  (6) choose hosting (cloud VM + Postgres), corpus run, human verification.
- **C. Train:** (7) mine → ranker v1 (M4); must beat the heuristic, simple baselines (rank by chat
  spike, by loudness) and random on held-out VODs → (8) automate the loops below → (9)
  selection-comparison proof.
- **D. Website:** (10) reports + quick approve/deny over the weekly report and verify queue.

**Automation design (not built):** *daily* — catalog new content, `worker.py` index + trace
(promptly; VODs expire), Twitch-native edges self-verify, re-poll views into ClipPerformance for
a week. *Weekly* — mine settled verified edges, retrain with recent examples weighted more,
**promotion gate** (new model must rank held-out recent clips better on NDCG / precision@k or the
old one stays), KS drift check, one-page report. The user oversees: reads the report, ~15 min in
verify_ui, approves promotions. Before it runs unattended: alarms for zero matches / error spikes,
defect #1 settled, a server instead of the laptop (launchd overnight meanwhile), a fixed Apify budget.

**Parked until coding is done (user's call) — training-data checks:** poster reach skews views
(label uses the creator's median, not the poster's reach); unclipped moments are unknown, not
negative; beat simple baselines; split train/test by VOD and time; measure live-clipping speed vs
real time; monitor for scraping breakage. Don't start these unasked; raise them when phase C begins.

## NOT now (do not build, do not drift toward)
- No frontend, accounts, billing, or OAuth posting yet. (`verify_ui.py` is internal human-verify
  tooling, not a product frontend. `FlashAPI.py` is a demo over fake data — defer.) The first
  website (reports + approve/deny) is phase D, after validation and automated training.
- No "guaranteed virality" / "minimum views" claims anywhere — claims are about *probability/rate*.
- Do not wire output to auto-post to any channel.

## Architecture rules (cheap now, save a rewrite later)
- **Never store video/clip files in Postgres.** DB holds metadata, fingerprints, scores,
  relationships, performance. No source video is kept at all (see *Storage rule*); rendered
  clips → disk now, object storage later.
- **BytesIO is RAM, for small in-flight data (audio) only.** Video stays a file on disk
  (OpenCV/ffmpeg read from paths). Do not convert videos to BytesIO.
- **Heavy work (download/analyze/index) must be a clean callable function**, separable from any
  future web request.
- **Populate ClipPerformance from day one** whenever performance data exists — seeds the
  per-creator learning loop (the real differentiator).
- **Idempotent indexing + resumable jobs.** Log attempted IDs so an interrupt resumes, not restarts.

## Machine constraints (a prior run FROZE this MacBook Air)
- **8 GB RAM, ~30 GB free disk** (2026-12). The full-size landmark index will not fit here.
- **One heavy job at a time. Never concurrent.** Sequential, or ≤3 worker processes (`worker.py`
  caps at 3). 4+ workers or a second heavy job = freeze.
- **Store NO source videos.** Download to `/tmp`, delete after.
- Long jobs: `nohup … &` + poll the logfile; don't block. `pkill` when done, confirm with
  `ps -A | grep python`.
- **Always** `/Users/diegojose/beyond_images/venv/bin/python`. Never bare `python`/`uvicorn`.
- Scratch scripts must not shadow installed package names (a scratch `coverage.py` once shadowed
  the real `coverage`, broke numba→librosa, and turned every trace into a silent `no_source`).

## Proof design (context, not a build task)
- **Primary (clean): selection comparison.** Run the engine on Twitch VODs that clippers already
  clipped; check it rediscovers known-viral moments AND surfaces overlooked ones. Public view
  counts already answer "was it good."
- **Secondary (noisier): same-VOD A/B.** On a controlled account, post engine-picked vs
  human-picked clips FROM THE SAME VOD; compare rates. Needs dozens per side. Same source,
  different selector — never different videos.
- Judge **selection** and **cut/format** quality separately.

## File map

**`src/` — the product**
- `analyzer.py` — ProductionAnalyzer orchestrator; wired to the real ML.
- `base_analyzer.py` — shared OpenCV + librosa sensor layer (the consolidated base class).
- `youtCV.py` / `tiktCV.py` / `twitCV.py` — platform analyzers, inherit BaseAnalyzer. twitCV most
  advanced (VOD segmentation, live recording, ad detection).
- `transcriber.py` — Whisper words sense (frozen pre-trained sensor; we never train it).
- `visual_sensors.py` — rich visual senses (faces / pose / on-screen text), lazily loaded + self-gated.
- `twitch_chat.py` — chat velocity as a viral signal (real chat via GQL, not OCR).
- `features.py` (FeatureExtractor) · `networks.py` (the three nets) · `classifier.py`
  (ContentClassifier) · `suggestions.py` (ClipSuggestionEngine) · `fingerprint.py` (ranker input +
  label) · `ranker.py` (ClipRanker, train_ranker) · `synthetic_data.py` · `training.py`
  (ModelTrainer). Split from the old `deeplearning.py`. Ranking is UNTRAINED: the scores behind
  `rank_windows` come from random weights, so clip order means nothing yet.
- `clipper.py` — renders clips from ML timestamps (ffmpeg).
- `caption_generator.py` — Claude API captions (only paid call; tiny cost). Uses the older
  `claude-3-5-haiku-20241022`; check it's still served before relying on it.
- `database_models.py` — SQLAlchemy schema, shared by BOTH pipelines. Creator→Streamer→Clip→
  ClipPerformance, plus MediaNode / MediaEdge / LandmarkIndex / TranscriptIndex for the corpus side.
- `FlashAPI.py` — FastAPI demo over fake data; defer to frontend phase.
- `PROJECT_REFERENCE.md` — longer roadmap doc. NOTE: its file-by-file section is stale (still says
  the Clipper doesn't exist); trust this file over it.
- `PROJECT_CATCHUP_2026-12.pdf` — the Dec 2026 catch-up document (generated; untracked until the
  user commits it).

**`scrapper/` — the corpus / tracer**
- `media_fingerprint.py` — the hash functions: `audio_landmarks` (Shazam-style peak-pair hashing),
  `motion_curve`, visual pHash, `transcript_signature`.
- `shazam.py` — global index (`index_source_landmarks`) + `find_source` (corpus-wide lookup) +
  `trace_child_segments` (the windowed multi-source segment tracer) + `pick_canonical`.
- `aligner.py` — `align_clip_to_source` / `fuse_signals`: multi-signal confirmation by
  offset-agreement, with per-signal floors and the independence cap. Download helpers (`_ytdl`).
- `twitch_connector.py` / `youtube_scraper.py` / `tiktok_scraper.py` — per-platform ingest.
  TikTok goes through Apify and **costs credits** — run sparingly.
- `corpus.py` — orchestrator: `catalog_creator` (cheap, metadata only) and `process_creator`
  (heavy: ingest → index → trace).
- `worker.py` — claim-queue worker (`SELECT … FOR UPDATE SKIP LOCKED`), max 3 workers, startup
  audio self-check. Uncommitted; its queue columns come from `migrate_worker_queue.py` (already
  applied to the DB).
- `miner.py` — verified edges → `(X, y)` training rows.
- `verify_ui.py` — human verify queue: `cd scrapper && ../venv/bin/python -m uvicorn verify_ui:app --reload`
- `VALIDATION_REPORT.md` (2026-07) / `VALIDATION_REPORT_2026-08.md` (current) — tracer validation.

Tests are live-network custom harnesses (not pytest), slow/flaky; migrate to pytest + mocks later.

## Git
- **The user handles git themselves.** Do not stage, commit, or push. Leave changes in the
  working tree and say what changed.
- Run a parse check before handing work back:
  `python -c "import ast; ast.parse(open('FILE').read())"`. Show diffs before applying.
