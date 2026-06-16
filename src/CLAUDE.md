# CLAUDE.md — Viral Clipper AI

Standing context for every session. (Written once; Claude Code reads it automatically — the user does not update it each session.)

## What this project is
An ML pipeline that ingests a creator's long-form video, ranks the moments most likely to make a viral clip, and cuts them into ready-to-post clips. Thesis: **the tool raises the *probability* of picking a viral clip** vs. a human's picks (a rate, never a guarantee). It's a tool FOR clippers/creators — output should be a ranked clipping worklist (timestamps + predicted-strength score + why each moment was flagged).

Three separate jobs — keep them distinct:
- **Analyzers** = senses. Measure the video (OpenCV: brightness/motion/etc.; librosa: audio energy). Numbers only.
- **ML** = judgment. Takes the numbers, scores/ranks moments. Never touches the video file.
- **Clipper** = hands. Takes ML timestamps, renders the clip with ffmpeg. **DOES NOT EXIST YET — core thing to build (step 2).**

## Phase 1 scope (the only thing we're building now)
- **Source platform: Twitch (LOCKED).** Chosen as the hardest + richest source — long VODs, live monitoring, OAuth, ad detection, segmentation. Nailing it makes YouTube/TikTok cheap to add later and gives the ML the richest data. `twitCV.py` is already the most developed analyzer.
- Start with **older VODs** (e.g. Speed's early streams with known popular clips; gaming streams) — a fixed target to test against — before live monitoring.
- **Single-clip output.** No multi-platform, no converter yet.
- End-to-end: Twitch VOD -> analyze -> rank moments -> cut one captioned clip -> output a ranked worklist.
- LATER (not now): converter that turns a Twitch VOD into YouTube videos, YouTube Shorts, and TikToks — strict per-target rules. Build only after single-platform ML is proven, then retest per target.

## NOT in Phase 1 (do not build, do not drift toward)
- No frontend, accounts, billing, OAuth posting, or job queue.
- No "guaranteed virality" / "minimum views" claims anywhere — claims are about *probability/rate*.
- Do not wire output to auto-post to any channel.
- Do not start requirements.txt cleanup yet (env already has packages; do it before moving machines).

## Build order (sequential — earlier steps unblock later ones)

### Step 1 — Consolidate (DO FIRST)
- **youtCV.py is already repaired** (provided clean): duplicate nested class removed, audio methods de-duplicated, 3 bugs fixed (mean_interval, process_multiple_videos futures, the missing `summary` key), and the previously-dead helpers (classify_audio_type, compute_audio_complexity, estimate_vocal_presence) wired into the `summary` section. Use it as the reference for what a clean analyzer looks like.
- **Create base_analyzer.py** with `class BaseAnalyzer` holding every method that is IDENTICAL across youtCV.py, tiktCV.py, twitCV.py: all OpenCV methods (analyze_video_opencv, calculate_vibrancy, calculate_edge_density, calculate_optical_flow, calculate_brightness_stats, calculate_color_stats, calculate_edge_stats, calculate_motion_stats) and all librosa methods (analyze_audio_librosa, compute_mfcc_stats, compute_spectral_entropy, compute_silence_ratio, classify_audio_type, compute_audio_complexity, estimate_vocal_presence, analyze_audio_for_video, analyze_all_audio, extract_audio_to_bytesio, process_multiple_videos). **Logic does NOT change — it MOVES.**
- Make each analyzer inherit: `class VideoAnalyzer(BaseAnalyzer)`, `class TikTokAnalyzer(BaseAnalyzer)`, `class TwitchAnalyzer(BaseAnalyzer)`. Each keeps ONLY what's unique — its extract_metadata and download_video (and Twitch's VOD-segmentation / live / ad-detection extras).
- **Check tiktCV.py and twitCV.py for the same 3 bugs** the repaired youtCV had, and apply the fixes once in the shared base.
- Rewire analyzer.py to import the REAL ML from deeplearning.py; delete its placeholder ContentClassifier/ClipSuggestionEngine (marked "### REPLACE WITH YOUR AI MODEL ###"). Constructor differs: real is ContentClassifier(models_dir="./models"), not ContentClassifier() — fix the call site.
- After every change, verify files parse: python -c "import ast; ast.parse(open('FILE').read())". Show diffs before applying.

### Step 2 — Clipper (the missing heart)
- New module: take ML timestamps -> ffmpeg cut -> format -> caption burn-in (later). Use ffmpeg (have find_ffmpeg.py); ffmpeg-python or moviepy are fine wrappers.
- Milestone: produce ONE real clip from ONE real Twitch VOD.

### Step 3 — Whisper transcription (NEW module, NOT a librosa change)
- librosa hears sound, not words, and cannot be tuned to read dialogue. Add Whisper (local, free) as its own module for transcript + timestamps -> find quotable moments + auto-captions.
- Cheap-filter-first: use librosa energy to pick candidate windows, run Whisper only on those.

### Step 4 — Thresholds = relative, not fixed
- Different content has different baselines. NO hardcoded `if energy > X`. Rank moments *relative to the video's own distribution* (e.g. top-X% of this video). Learned thresholds come later via the ML.

### Step 5 — ML (mostly built in deeplearning.py)
- "Finish" = wire in + train. Train on SyntheticDataGenerator output FIRST (scrutinize its assumptions — they become the model's starting beliefs; PyTorch faithfully learns garbage if fed garbage). Swap in real performance data as it accumulates.
- PyTorch is a library, not a service: nets are math functions with tunable weights; training nudges weights to reduce error; save_models/load_models write/read weights as .pth files. We own data quality, not PyTorch.

## Architecture rules (cheap now, save a rewrite later)
- **Never store video/clip files in Postgres.** DB holds metadata, scores, relationships, performance. Files -> disk now, object storage later.
- **BytesIO is RAM, for small in-flight data (audio) only.** Video stays a file on disk (OpenCV/ffmpeg read from paths). Do not convert videos to BytesIO.
- **Heavy work (download/analyze) must be a clean callable function**, separable from any future web request.
- **Populate the ClipPerformance table from day one** whenever any performance data exists — seeds the per-creator learning loop (the real differentiator).

## Proof design (context, not a build task)
- **Primary (clean): selection comparison.** Run engine on Twitch VODs that clippers already clipped; check it rediscovers the known-viral moments AND surfaces overlooked ones. Public view counts already answer "was it good."
- **Secondary (noisier): same-VOD A/B.** On a controlled account, post engine-picked vs. human-picked clips FROM THE SAME VOD; compare rates. Needs many clips (dozens/side) for the rate to be real. Same source, different selector — never different videos.
- Judge **selection** and **cut/format** quality separately.

## File map (current)
- youtCV.py / tiktCV.py / twitCV.py — platform analyzers. twitCV most advanced (VOD segmentation, live recording, ad detection). youtCV is now the clean reference.
- analyzer.py — ProductionAnalyzer orchestrator (currently wired to PLACEHOLDER ML — fix in step 1).
- deeplearning.py — real PyTorch stack: ContentClassifierNet, ViralPredictorNet, ClipApprovalNet, FeatureExtractor, SyntheticDataGenerator, ModelTrainer. Strong; underused until wired in.
- database_models.py — SQLAlchemy schema (Creator->Streamer->Clip->ClipPerformance). Most production-ready part.
- caption_generator.py — Claude API captions (only paid call; tiny cost).
- FlashAPI.py — FastAPI demo over fake data; DEFER until frontend phase.
- api_explorer.py, test_setup.py, find_ffmpeg.py, librosa_test.py, database_test.py — learning/utility scripts; not core.
- Tests are live-network custom harnesses (not pytest), slow/flaky; migrate to pytest + mocks later.

## Git
- Ask before each commit (default). Don't push to remote without explicit approval.
- Run a parse check / tests before committing. Conventional commit messages.