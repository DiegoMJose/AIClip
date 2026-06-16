# Viral Clipper AI — Project Reference & Roadmap

*A complete map of the current code, the packages it uses, what to improve, and the sequenced plan for what to build next. Keep this open while working in Claude Code.*

---

## 1. What this project is (the corrected vision)

**The engine:** ingest a creator's long-form video → analyze it → an ML layer ranks the strongest candidate moments → cut those moments into ready-to-post vertical clips with generated titles/descriptions → save for review or post to the channel that **owns the source content** → track results → ML reports back what content works for that creator.

**Three jobs, kept separate (this is the core mental model):**
- **Analyzers** = the *senses*. Measure the video (bright, loud, high-motion, what's said).
- **ML** = the *judgment*. Takes measurements (numbers only) and scores/ranks moments.
- **Clipper** = the *hands*. Takes timestamps from the ML and physically renders the clip (ffmpeg). **This does not exist yet — it is the next thing to build.**

**The proof goal:** show the engine finds and formats clips as good as or better than human clippers on the *same source content*. Proven by **clip performance / selection quality**, NOT by you monetizing anyone's content. Test on your own content, a consenting creator's channel (clips go to *them*), or Creative Commons video.

**The business (much later):** sell the tool to creators as a subscription; tiers gated by usage quota; per-creator performance-learning as the premium feature. The platforms (YouTube/TikTok/Twitch) are where *customers'* clips go — not where your revenue comes from.

**Phase 2 (later):** compilation / auto-edit videos. Different, larger build. Not part of v1.

---

## 2. File-by-file breakdown

### Core pipeline files

#### `youtCV.py` (1,642 lines) — YouTube analyzer
- **Class:** `VideoAnalyzer`
- **What it does:** Downloads YouTube videos (yt-dlp), extracts audio to in-memory `BytesIO`, analyzes frames with OpenCV (brightness, vibrancy, edge density, optical-flow motion), analyzes audio with librosa (energy, spectral, MFCC, silence, vocal presence).
- **Key methods:** `extract_metadata`, `download_video`, `extract_audio_to_bytesio`, `process_video`, `process_multiple_videos`, `analyze_video_opencv`, `analyze_audio_librosa`, plus stat helpers.
- **⚠️ CRITICAL BUG — duplicate nested class:** Lines ~580–1394 contain a **second, fully-indented copy of `class VideoAnalyzer` inside the file**, with its own re-declared methods. This is a copy-paste accident. Delete the indented block; keep the top-level class.
- **Improvements:** see consolidation note below — this file's real analysis methods are identical to the other two analyzers.

#### `tiktCV.py` (960 lines) — TikTok analyzer
- **Class:** `TikTokAnalyzer`
- **What it does:** Same analysis pipeline as YouTube, but ingests TikTok via the **Apify** scraper (needs `APIFY_API_KEY`). Normalizes TikTok metadata. Has context-manager support (`__enter__`/`__exit__`).
- **Key methods:** `extract_metadata`, `_normalize_tiktok_metadata`, `download_video`, `process_video`, then the **same** `analyze_video_opencv` / `analyze_audio_librosa` / stat helpers as youtCV.

#### `twitCV.py` (1,826 lines) — Twitch analyzer (most advanced)
- **Classes:** `VideoSegment`, `SegmentedVOD`, `TwitchAnalyzer`
- **What it does:** Uses the **official Twitch API** with OAuth (`TWITCH_ID`, `TWITCH_SECRET`). Handles long VODs by chopping them into linked `VideoSegment` objects inside a `SegmentedVOD`. Can record live streams, detect ads, and run a segmented processing pipeline.
- **Unique methods:** `get_oauth_token`, `make_twitch_api_request`, `process_vod_with_pipeline`, `process_live_stream`, `record_live_segment`, `is_channel_live`, `wait_for_stream_start`, `detect_ads_in_segment`, `analyze_segment`.
- **Shared methods:** same OpenCV + librosa analysis block as the other two.
- **Note:** Because the Kai-Cenat-style use case is streamer content, this is likely your **spine** for v1.

#### `analyzer.py` (1,032 lines) — orchestrator
- **Classes:** `ContentClassifier` (PLACEHOLDER), `ClipSuggestionEngine` (placeholder version), `ProductionAnalyzer`
- **What it does:** `ProductionAnalyzer` is the conductor — detects platform from URL, routes to the right analyzer (`TikTokAnalyzer`/`VideoAnalyzer`/`TwitchAnalyzer`), runs ML, stores suggestions, and exposes the workflow: `analyze_video`, `approve_clip`, `reject_clip`, `approve_all_clips`, `track_performance`, `get_top_viral_clips`, `search_clips`.
- **⚠️ CRITICAL ISSUE — placeholder ML:** The `ContentClassifier` and `calculate_viral_score` here are explicitly marked `### REPLACE WITH YOUR AI MODEL ###`. The viral score is hand-tuned if/else thresholds (views > 100000 → +3.0, etc.), NOT learning. This is what's currently wired into the orchestrator — meaning **the real PyTorch models in `deeplearning.py` are dead code until you rewire this.**
- **Fix:** Delete the placeholder classes; import the real ones from `deeplearning.py`. Note the constructor differs: placeholder is `ContentClassifier()`, real is `ContentClassifier(models_dir="./models")` — adjust the call site in `ProductionAnalyzer.__init__`.

#### `deeplearning.py` (1,629 lines) — the real ML stack
- **Networks (PyTorch):**
  - `ContentClassifierNet` — input 22 features → 64 → 32 → **8 content classes**.
  - `ViralPredictorNet` — input 27 features → 64 → 32 → 16 → 1 → Sigmoid → **×10 (0–10 viral score)**.
  - `ClipApprovalNet` — input 22 → 48 → 24 → **2 classes (reject/approve)**.
- **Support classes:** `FeatureConfig` (feature counts), `FeatureExtractor` (turns OpenCV/librosa output into fixed-length vectors, with normalize/fit/save/load), `ContentClassifier` (real wrapper: load models, predict, `calculate_viral_score`, `predict_approval`, `get_content_probabilities`, `get_features_for_storage`), `ClipSuggestionEngine` (real version with strategies: full-video, opening-hook, peak-moment, content-specific, high-motion, audio-energy), `SyntheticDataGenerator` (fake training data so you can train before you have real labels), `ModelTrainer` (train classifier/regressor + evaluation).
- **This is the strong part of the project.** The synthetic-data generator is genuinely smart — it lets you build and test the whole training pipeline before collecting real data.

#### `database_models.py` (560 lines) — persistence (SQLAlchemy / Postgres)
- **Tables:** `Platform`, `Creator`, `Streamer`, `VideoQueue`, `Stream`, `Clip`, `ClipConnection`, `ClipPerformance`.
- **Design:** one `Creator` → many platform accounts (`Streamer`) → many `Clip`s → `ClipPerformance` records. Cross-platform by design.
- **Helper functions:** `get_creator_cross_platform_analytics`, `add_creator_with_accounts`, `find_cross_platform_viral_patterns`, `get_unwatched_videos`, `mark_video_as_processed`, `process_queue`, `get_connected_segments`, `create_continuous_narrative`, `add_stream_segments`, `add_youtube_video`, `find_similar_clips`.
- **This is the most production-minded part of the codebase.** `ClipPerformance` + cross-platform tracking is what enables the **per-creator learning loop** — your real differentiator.

### API & support files

#### `FlashAPI.py` (99 lines) — FastAPI web layer
- Endpoints: `GET /`, `POST /analyze-url`, `GET /videos/{id}`, `GET /videos`. Uses in-memory dict as fake DB.
- **Status:** thin demo over fake data. **You can defer this** — for the backend proof you only need a plain Python script (link → analyze → clip → post). The API matters once a frontend/scheduler needs to trigger the pipeline.

#### `caption_generator.py` (63 lines) — AI captions
- Calls Claude (`claude-3-5-haiku`) via the Anthropic API to generate TikTok/Twitter/YouTube captions from metadata. Uses `os.getenv("ANTHROPIC_API_KEY")` (good — secret not hardcoded).
- **This is your only paid API call**, and it's tiny (fractions of a cent/video).

### Test files
- `test_youtCV.py` (398), `test_tiktCV.py` (584), `test_twitCV.py` (904) — custom harnesses (not pytest) that hit **live URLs** and `sleep` for rate-limiting → slow and flaky by design. `test_youtCV.py` was uploaded twice.
- **Improvement:** migrate to pytest with **mocked** downloads for analysis logic (fast, reliable); keep live calls as a separate opt-in integration suite.

### Early experiments / utilities (keep but not core)
- `api_explorer.py` — learning script for HTTP GET/POST against a fake API.
- `test_setup.py` — checks internet + file read/write.
- `find_ffmpeg.py` — locates the ffmpeg binary on macOS (relevant: ffmpeg is what the **clipper** will use).
- `librosa_test.py` — proves librosa.feature functions work.
- `database_test.py` — tests Postgres + SQLAlchemy connections.

---

## 3. Packages used (master list)

| Package | Role in project | Notes / improvement |
|---|---|---|
| **yt-dlp** | Download YouTube (and TikTok fallback) video | Breaks when platforms change; pin + update regularly |
| **opencv-python (cv2)** | Frame analysis: brightness, vibrancy, edges, optical-flow motion | Detects *intensity*, not *meaning* |
| **librosa** | Audio analysis: energy, spectral, MFCC, silence, vocal presence | Hears **sound**, not **words** — see Whisper below |
| **numpy** | Numeric arrays underpinning all analysis | — |
| **torch (PyTorch)** | The three neural nets + training | Runs free & local |
| **sqlalchemy** | ORM / database models | — |
| **psycopg** | PostgreSQL driver | — |
| **fastapi** + **uvicorn** | Web API layer | Defer until frontend phase |
| **pydantic** | Request/response validation in FastAPI | — |
| **anthropic** | Claude API for caption generation | Only paid call; keep cheap |
| **python-dotenv** | Load secrets from `.env` | Keep using for all keys |
| **requests** | HTTP (Twitch API, etc.) | — |
| **apify-client** *(used, MISSING from requirements)* | TikTok scraping | Add to requirements |
| **ffmpeg** *(external binary)* | Audio extraction now; **clip cutting next** | The clipper depends on this |
| **NOT YET ADDED: Whisper** | Speech-to-text transcription | **Highest-leverage addition** — finds clips by what's *said* + auto-captions |

**⚠️ `requirements.txt` is broken:** it's pasted `pip list` output (note the "PPackage" typo, phantom entries `binary`/`f`) and **missing the heavy real deps**: `torch`, `opencv-python`, `librosa`, `numpy`, `sqlalchemy`, `psycopg`, `apify-client`. Regenerate with a clean `pip freeze` or hand-write a correct one.

---

## 4. Known issues to fix (consolidated)

1. **Duplicate nested `VideoAnalyzer` class in `youtCV.py`** (~lines 580–1394). Delete it.
2. **Two competing ML stacks** with the same class names. `analyzer.py` uses placeholders; `deeplearning.py` has the real models. Rewire orchestrator to import the real ones (mind the constructor signature).
3. **Massive duplication across the 3 analyzers** — the entire OpenCV + librosa analysis block is character-for-character identical in youtCV/tiktCV/twitCV. Extract a shared `BaseAnalyzer`; subclasses override only `extract_metadata` + `download_video`. Cuts the codebase >50%.
4. **Duplicated bugs (exist in all 3 because the code was copy-pasted):**
   - `process_multiple_videos`: iterates a **list** of futures but indexes it like a dict (`url = futures[future]`) → `TypeError` whenever processing multiple videos.
   - `mean_interval = np.mean(onset_times)` likely meant `onset_intervals`.
   - `analyze_all_audio` reads `audio_analysis['summary']`, a key `analyze_audio_librosa` never creates → `KeyError`.
   - Fix each **once** after consolidating.
5. **Broken/incomplete `requirements.txt`** (section 3).
6. **Inconsistent project layout** — imports mix `from src.youtCV import` with flat `from caption_generator import`; tests do `sys.path` gymnastics. Pick `src/`-based layout and standardize.
7. **Tests are live-network, non-pytest, slow/flaky**; one uploaded twice. Migrate to pytest + mocks.

---

## 5. Target structure (where to move toward)

```
ingestion/      platform analyzers behind one BaseAnalyzer (yt/tiktok/twitch)
processing/     analysis (OpenCV/librosa) + the NEW clip-cutter (ffmpeg)
intelligence/   ML (deeplearning.py, single source of truth) + Whisper transcription
api/            FastAPI — THIN: validates + enqueues, no heavy work (defer)
workers/        job queue consumer that does slow video work (SaaS phase)
storage/        Postgres for metadata + object storage (S3-type) for video/clip files
frontend/       React, talks to api/ (last phase)
```

**Golden rule:** the web request never does heavy work. Link in → validate → enqueue → worker downloads/analyzes/clips → results to storage → frontend polls. (Synchronous processing inside a request will time out on long VODs.)

---

## 6. Build roadmap — the 40–50 day proof

*Single platform spine first (likely Twitch, given streamer use case). One clean end-to-end pipeline. Guard scope ruthlessly — scope creep is the #1 timeline killer.*

**Week 1 (Days 1–7) — Consolidate.** Fastest win, ideal first Claude Code task.
- Delete the duplicate class in `youtCV.py`.
- Build `BaseAnalyzer`; refactor all three analyzers onto it.
- Rewire `analyzer.py` to import the real ML from `deeplearning.py`.
- Fix the three duplicated bugs (once).
- Write a correct `requirements.txt`. Standardize the import layout.

**Weeks 2–3 (Days 8–20) — The clipper (the missing heart).**
- New module: take ML timestamps → ffmpeg cut → vertical crop → output file.
- **Milestone: one real clip out of one real video.** This is the proof the project is real.

**Weeks 3–4 (Days 21–32) — Whisper transcription.**
- Add Whisper (local, free) as a NEW module (separate from librosa).
- Find candidate moments by *what's said*; burn in auto-captions.
- Cheap-filter-first: librosa energy finds candidate windows → transcribe only those.

**Weeks 5–6 (Days 33–45) — ML ranking + posting.**
- Train/run the real nets on real features; rank clips by predicted performance with confidence.
- OAuth posting to ONE platform (creator's own channel).

**Week 7 (Days 46–50) — Buffer + demo.**
- Video tooling always fights back; keep slack.
- Clean end-to-end run + the head-to-head benchmark (below).

### The proof benchmark (runnable solo, no monetization, no big creator)
Take a VOD human clippers have already clipped → run your engine on the same VOD → compare:
- **Selection:** did your AI surface the same moments? Find good ones they missed? (Quantify: "matched 80% of human picks + N extras.")
- **Format:** crop / captions / title quality.
- Judge selection and format **separately** — selection is where the ML earns its keep.

---

## 7. The single open decision

**Which platform is the spine of v1?** Streamer content (the Kai example) points to **Twitch** as ingest (long VODs → clips out to YouTube/TikTok), which also matches your most-developed analyzer (`twitCV.py`). Lock this before day one in Claude Code.

---

## 8. What's innovative (your moat)

Almost no clipping tool closes the loop. Your DB already has `ClipPerformance` + cross-platform tracking. If you feed **real post-performance back into `ViralPredictorNet`** so predictions improve **per-creator** over time — *that's* the differentiator and the strong ML story. Keep the ambition in the **ranking + learning**, not in any "guaranteed virality / minimum views" promise (that breaks the first time a clip underperforms).

---

*Cost during the proof phase ≈ near zero (Whisper/OpenCV/librosa/PyTorch all run free & local; only Claude captions cost a few cents). Real compute/storage/bandwidth costs and per-user rate-limiting are SaaS-phase concerns you've correctly deferred.*