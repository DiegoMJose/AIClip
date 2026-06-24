"""
WHAT THIS DOES:
1. User requests: "Analyze this video"
2. System downloads and analyzes video
3. AI suggests potential clips
4. User approves/rejects suggestions
5. System saves approved clips to database
6. User reports performance later
7. AI learns from feedback

The ML judgment (ContentClassifier + ClipSuggestionEngine) lives in
deeplearning.py and is imported below. This module is the orchestrator: it
routes a URL to the right platform analyzer, runs the shared OpenCV/librosa
measurements, hands the numbers to the ML, and persists the results.
"""

import os
import io
import json
import tempfile
import subprocess
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, List, Optional, Tuple, Callable
from concurrent.futures import ThreadPoolExecutor

# External libraries
from sqlalchemy import create_engine, func, desc, and_, or_
from sqlalchemy.orm import Session
from dotenv import load_dotenv

# My existing data base modules
from database_models import (
    Platform, Creator, Streamer, VideoQueue, Stream, Clip,
    ClipPerformance, ClipConnection,
    create_database_engine, create_tables, get_session
)

# Platform analyzers
from tiktCV import TikTokAnalyzer
from youtCV import VideoAnalyzer
from twitCV import TwitchAnalyzer

# Real ML stack (PyTorch) — judgment engine
from deeplearning import (ContentClassifier, ClipSuggestionEngine, build_fingerprint,
                          fingerprint_to_vector, ClipRanker, build_model_input)
from transcriber import Transcriber
from clipper import Clipper
from visual_sensors import VisualCoordinator
from twitch_chat import TwitchChat


# ============================================================================
# MAIN SYSTEM - User-Driven Analysis & Clip Management
#
# NOTE: ContentClassifier (PyTorch nets + FeatureExtractor) and
# ClipSuggestionEngine now live in deeplearning.py and are imported above.
# The placeholder heuristic versions that used to live here were removed in
# Step 1 (Consolidate); this orchestrator drives the real ML.
# ============================================================================

def _parse_twitch_duration(s: Optional[str]) -> Optional[int]:
    """Twitch VOD duration like '3h21m12s' -> total seconds (None if unparseable)."""
    if not s or not isinstance(s, str):
        return None
    import re
    m = re.fullmatch(r'(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?', s.strip())
    if not m or not any(m.groups()):
        return None
    h, mi, se = (int(g) if g else 0 for g in m.groups())
    return h * 3600 + mi * 60 + se


class ProductionAnalyzer:
    """
    Complete production system for user-driven video analysis.

    User workflow:
    1. analyze_video(url) - System analyzes and suggests clips
    2. User reviews suggestions
    3. approve_clip() - User approves clips they want
    4. reject_clip() - User rejects clips they don't want
    5. track_performance() - User reports how clip performed
    6. System learns from feedback
    """

    # Arguments are: SQALchemy DB, API Keys, and Storage for Permanent Content
    def __init__(self, db_session: Session, api_keys: Dict[str, str],
                 storage_dir: str = "./permanent_content"):
        """
        Initialize the production analyzer.

        Args:
            db_session: SQLAlchemy database session
            api_keys: Dict with platform API keys
            storage_dir: Where to save permanent content
        """
        self.db = db_session
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(exist_ok=True, parents=True)

        # Initialize platform analyzers
        self.youtube = VideoAnalyzer()
        self.twitch = TwitchAnalyzer(api_keys['TWITCH_ID'], api_keys['TWITCH_SECRET'])
        self.tiktok = TikTokAnalyzer(api_keys['APIFY_API_KEY'])

        # Initialize AI classifier (real PyTorch stack from deeplearning.py)
        self.classifier = ContentClassifier(models_dir="./models")

        # Initialize suggestion engine
        self.suggestion_engine = ClipSuggestionEngine(self.classifier)

        # Trained RANKER (M1 wiring): consumes the real 32-dim fingerprint +
        # source/baseline context. Untrained for now → heuristic z-score ranking
        # still drives ordering; once a trained model is loaded (M4) it activates
        # and every suggestion gets a `model_score`.
        self.ranker = ClipRanker()
        try:
            ranker_path = os.path.join("./models", "clip_ranker")
            if os.path.exists(ranker_path + ".pth"):
                self.ranker.load(ranker_path)
                print("✅ ClipRanker: trained model loaded")
        except Exception as e:
            print(f"   (ClipRanker untrained — heuristic ranking in use: {e})")

        # Whisper "words" sensor. Construction is cheap (model loads lazily on
        # first transcription). If faster-whisper isn't installed, transcription
        # is skipped gracefully and ranking falls back to content-only.
        self.transcriber = Transcriber(model_size="base")

        # Clipper "hands" — renders accepted clips at full quality on demand.
        self.clipper = Clipper(output_dir=str(self.storage_dir / "clips"))

        # Rich VISUAL sensors (Face/Pose/OCR). Models load lazily on first use;
        # runs only on the top shortlisted windows (visual = most expensive sensor).
        self.visual = VisualCoordinator(models_dir="./models")

        # Twitch chat (real chat data, not OCR) — chat velocity = a top viral signal.
        self.chat = TwitchChat()

        print("✅ ProductionAnalyzer initialized")
        print(f"   Storage: {self.storage_dir}")

    # ========================================================================
    # MAIN USER FUNCTIONS
    # ========================================================================

    def analyze_video(self, url: str, max_segments: Optional[int] = None) -> Dict[str, Any]:
        """
        USER FUNCTION: Analyze a video/VOD and get clip suggestions.

        Routes by source shape:
          - YouTube / TikTok  -> ONE-SHOT: download the whole video, analyze once.
          - Twitch VOD        -> SEGMENTED: VODs are hours long, so we download and
            analyze time-slices, offset each to absolute VOD time, and aggregate
            one worklist (same segment engine the live path uses).

        Args:
            url: Video URL (YouTube, Twitch, or TikTok)
            max_segments: cap on Twitch VOD segments (None = whole VOD; useful for
                          testing a slice without processing an 8h VOD).

        Returns: {success, video_queue_id, video_info, analysis, suggested_clips,
                  raw_suggestions}
        """
        print(f"\n{'='*70}")
        print(f"🎬 USER REQUESTED VIDEO ANALYSIS")
        print(f"{'='*70}")
        print(f"URL: {url}\n")

        try:
            platform = self._detect_platform(url)
            print(f"📱 Platform: {platform}")

            print("\n📊 Extracting metadata...")
            metadata = self._extract_metadata(url, platform)
            print(f"   Title: {str(metadata.get('title', 'Unknown'))[:50]}")
            print(f"   Duration: {metadata.get('duration', 0)}s")
            print(f"   Views: {metadata.get('view_count', 0):,}")

            if platform == "twitch":
                suggestions, analysis_info = self._collect_twitch_vod(
                    url, metadata, max_segments=max_segments)
            else:
                suggestions, analysis_info = self._collect_oneshot(url, platform, metadata)

            return self._finalize_analysis(url, platform, metadata, suggestions, analysis_info)

        except Exception as e:
            print(f"\n❌ Error during analysis: {e}")
            import traceback
            traceback.print_exc()
            return {'success': False, 'error': str(e), 'url': url}

    def _collect_oneshot(self, url: str, platform: str,
                         metadata: Dict) -> Tuple[List[Dict], Dict]:
        """One-shot path (YouTube/TikTok): download whole video, analyze once."""
        print("\n📥 Downloading video...")
        video_path = self._download_video(url, platform, metadata)
        print(f"   Saved to: {video_path.name}")

        print("\n🔊 Extracting audio...")
        audio_bytesio = self._extract_audio(video_path, platform)
        print(f"   Audio extracted: {len(audio_bytesio.getvalue()) / 1024:.1f} KB")

        # Single decode pass -> per-window feature timeline.
        print("\n🎥 Windowed analysis (single-pass OpenCV + Librosa)...")
        windowed = self._analyze_windowed(video_path, audio_bytesio, platform)
        windows = windowed['windows']
        # Presence-union gate: drop dead air only; keep all content-bearing windows
        # (so quiet/awkward moments survive to the sensors).
        live = self.suggestion_engine.gate_presence(windows, windowed['scene_changes'])
        print(f"   Built {len(windows)} windows | {len(live)} live (presence-gated) "
              f"| scene changes: {len(windowed['scene_changes'])}")

        print("\n🤖 Ranking windows (relative scoring + dedupe)...")
        suggestions = self.suggestion_engine.rank_windows(live, metadata, video_path)

        suggestions = self._transcribe_and_enrich(suggestions, audio_bytesio)
        suggestions = self._add_visual_features(suggestions, video_path)

        analysis_info = {
            'video_info': windowed.get('video_info', {}),
            'scene_changes': windowed['scene_changes'],
            'window_count': len(windows),
        }
        return suggestions, analysis_info

    def _collect_twitch_vod(self, url: str, metadata: Dict,
                            segment_minutes: int = 10,
                            max_segments: Optional[int] = None,
                            top_k: int = 20) -> Tuple[List[Dict], Dict]:
        """
        Segmented path for Twitch VODs (they're too long to download/decode whole).

        For each time-slice: download_content(start, dur) at low-res -> windowed
        analysis -> rank -> transcribe/enrich -> offset timestamps to ABSOLUTE VOD
        time -> DELETE the file -> next. Aggregate one ranked worklist across all
        segments. Same loop as the live path, fed by downloaded slices instead of
        recordings.
        """
        import math
        total = float(metadata.get('duration', 0) or 0)
        seg_seconds = segment_minutes * 60
        n = max(1, math.ceil(total / seg_seconds)) if total > 0 else 1
        if max_segments:
            n = min(n, max_segments)

        def _mmss(t):
            t = int(t)
            return f"{t // 60}:{t % 60:02d}"

        print(f"\n🎞️  Twitch VOD: {total/3600:.1f}h → {n} segment(s) of {segment_minutes} min")

        all_suggestions: List[Dict] = []
        for idx in range(n):
            start = idx * seg_seconds
            dur = seg_seconds if total <= 0 else min(seg_seconds, total - start)
            if dur <= 0:
                break
            print(f"\n[VOD segment {idx}] {_mmss(start)}–{_mmss(start + dur)} — download + analyze...")
            seg_path = None
            try:
                seg_path = self.twitch.download_content(
                    url, 'vod', start_time=int(start), duration=int(dur), segment_index=idx)
                audio = self.twitch.extract_audio_to_bytesio(seg_path)
                windowed = self.twitch.analyze_windowed(seg_path, audio)
                live = self.suggestion_engine.gate_presence(windowed['windows'], windowed['scene_changes'])
                segs = self.suggestion_engine.rank_windows(live, metadata, seg_path)
                segs = self._transcribe_and_enrich(segs, audio)
                # Visual sensors on the segment file, BEFORE offsetting times
                # (coordinator needs times relative to seg_path).
                segs = self._add_visual_features(segs, seg_path)
                # Shift segment-relative times to ABSOLUTE VOD time.
                for s in segs:
                    s['start_time'] += start
                    s['end_time'] += start
                    s['segment_offset'] = start
                # Chat velocity (real chat data) — uses absolute VOD times.
                segs = self._add_chat_features(segs, url, start, start + dur)
                all_suggestions.extend(segs)
                print(f"   +{len(segs)} candidate clips")
            except Exception as e:
                print(f"   ⚠️  Segment {idx} failed (skipped): {e}")
            finally:
                if seg_path:
                    try:
                        Path(seg_path).unlink()  # delete -> disk stays flat
                    except OSError:
                        pass

        # Aggregate across segments. Segments don't overlap in time, so this is
        # mainly combine + rank + top_k. NOTE: viral_score is relative WITHIN each
        # segment; a global re-normalization across the whole VOD is a future
        # refinement (same rolling-baseline idea as live).
        all_suggestions.sort(key=lambda s: s['viral_score'], reverse=True)
        final = all_suggestions[:top_k]
        analysis_info = {
            'segments_processed': n,
            'total_duration': total,
            'candidate_count': len(all_suggestions),
        }
        return final, analysis_info

    def _transcribe_and_enrich(self, suggestions: List[Dict], audio_bytesio) -> List[Dict]:
        """Pass-2 refinement (cheap-filter-first): transcribe the shortlist and let
        the words re-rank it. Degrades to content-only if Whisper is unavailable."""
        try:
            self.transcriber.transcribe_candidates(suggestions, audio_bytesio)
            suggestions = self.suggestion_engine.enrich_with_transcripts(suggestions)
        except ImportError as e:
            print(f"   ⚠️  Transcription unavailable, content-only ranking: {e}")
        except Exception as e:
            print(f"   ⚠️  Transcription failed, content-only ranking: {e}")
        return suggestions

    def _add_visual_features(self, suggestions: List[Dict], video_path,
                             top_k: int = 6, sample_fps: float = 1.0) -> List[Dict]:
        """
        Run the rich visual sensors (Face/Pose/OCR) on the TOP suggestions and
        attach s['visual'] = {face, pose, text}. Cheap-filter-first: visual is the
        most expensive sensor, so we only run it on the strongest candidates
        (suggestions are already sorted by score). `start_time`/`end_time` must be
        RELATIVE TO video_path. Non-fatal — a visual failure leaves the suggestion
        on content-only ranking.
        """
        for s in suggestions[:top_k]:
            try:
                s['visual'] = self.visual.analyze_window(
                    video_path, float(s['start_time']), float(s['end_time']),
                    sample_fps=sample_fps)
            except Exception as e:
                print(f"   ⚠️  Visual analysis skipped for a clip: {e}")
        return suggestions

    def _add_chat_features(self, suggestions: List[Dict], url: str,
                           range_start: float, range_end: float) -> List[Dict]:
        """Attach Twitch chat-velocity features to each suggestion (absolute VOD
        times). Fetches the segment's chat range once. Non-fatal on failure."""
        try:
            msgs = self.chat.fetch(url, start_time=range_start, end_time=range_end)
            for s in suggestions:
                s['chat'] = self.chat.window_features(msgs, s['start_time'], s['end_time'])
        except Exception as e:
            print(f"   ⚠️  Chat fetch skipped: {e}")
        return suggestions

    def _finalize_analysis(self, url: str, platform: str, metadata: Dict,
                           suggestions: List[Dict], analysis_info: Dict) -> Dict[str, Any]:
        """Shared tail: print summary, save to DB (if a session exists), build result."""
        # Tag each suggestion with its source so the Clipper can re-fetch the
        # full-quality span on approval (analysis source was low-res + deleted).
        for s in suggestions:
            s.setdefault('source_url', url)
            s.setdefault('platform', platform)
            s['fingerprint'] = build_fingerprint(s)  # canonical record (ML/DB/similarity)

        # Trained ranker (when available) scores each candidate from the real
        # fingerprint. Attached as `model_score` but NOT used for ordering until
        # we trust it (M4) — heuristic ranking still drives the worklist for now.
        self._attach_model_scores(suggestions, metadata)

        print(f"\n✅ Analysis complete! Found {len(suggestions)} potential clips")
        for i, sug in enumerate(suggestions, 1):
            print(f"   {i}. {sug.get('suggested_title', 'Clip')} - Score: {sug['viral_score']:.1f}/10")

        # Save only when we actually have a DB session (tests run with None).
        video_queue_id = None
        if self.db is not None:
            print("\n💾 Saving to database (pending user review)...")
            video_queue_id = self._save_pending_analysis(url, platform, metadata, None, suggestions)
        else:
            print("\n(no DB session — skipping save)")

        return {
            'success': True,
            'video_queue_id': video_queue_id,
            'video_info': {
                'title': metadata.get('title', 'Unknown'),
                'duration': metadata.get('duration', 0),
                'platform': platform,
                'uploader': metadata.get('uploader', 'Unknown'),
                'views': metadata.get('view_count', 0),
                'url': url,
            },
            'analysis': analysis_info,
            'suggested_clips': [self._format_suggestion(s) for s in suggestions],
            'raw_suggestions': suggestions,
        }

    def _ranker_context(self, metadata: Dict) -> Dict:
        """Source/baseline context for the ranker. Baseline is filled from the DB
        once enough performance data exists (M3/M4); 0 = cold-start neutral."""
        return {
            'source_views': metadata.get('view_count', 0) or metadata.get('views', 0),
            'source_followers': metadata.get('uploader_followers', 0),
            'baseline_median_views': 0,   # TODO(M4): creator/niche median from ClipPerformance
        }

    def _attach_model_scores(self, suggestions: List[Dict], metadata: Dict) -> None:
        """If a trained ranker is loaded, score each candidate from its REAL
        fingerprint and attach `model_score`. No-op while untrained (ordering stays
        on the heuristic z-score until we trust the model in M4)."""
        if not getattr(self, 'ranker', None) or not self.ranker.is_trained or not suggestions:
            return
        try:
            scores = self.ranker.score_batch(suggestions, self._ranker_context(metadata))
            for s, sc in zip(suggestions, scores):
                s['model_score'] = sc
        except Exception as e:
            print(f"   ⚠️  ranker scoring skipped: {e}")

    def analyze_live_stream(self, channel_name: str, segment_minutes: int = 2,
                            max_segments: Optional[int] = None,
                            top_k_per_segment: int = 3,
                            on_suggestion: Optional[Callable[[Dict], None]] = None
                            ) -> Dict[str, Any]:
        """
        USER FUNCTION: monitor a LIVE Twitch stream and emit clip suggestions
        as the stream goes, one at a time.

        Same pipeline as a VOD (windows -> rank -> transcribe -> enrich), but fed
        by rolling recorded segments instead of one downloaded file. Uses twitCV's
        recording primitives in a 2-worker pattern: record segment N+1 while we
        analyze segment N, so analysis never blocks capture.

        Suggestions are emitted ONE BY ONE (via on_suggestion, else printed) the
        moment each segment is analyzed -- a live worklist the user can accept or
        decline in real time -- rather than a batch list like a VOD.

        NOTE (deferred to later phases, on purpose): this does NOT write to a DB,
        and ranking is per-segment relative (no cross-segment rolling baseline yet,
        no training). The goal here is only to prove the LIVE path flows through
        the pipeline cleanly. When the stream ends, the consolidated list is
        returned (an ended live stream is effectively a new VOD).

        Args:
            channel_name: Twitch channel (e.g. "agent00"), not a full URL.
            segment_minutes: length of each rolling recording.
            max_segments: stop after this many segments (None = until stream ends).
            top_k_per_segment: max suggestions to surface per segment.
            on_suggestion: callback(suggestion_dict) for each suggestion as found.
        """
        tw = self.twitch
        tw.stop_event.clear()

        stream_info = tw.is_channel_live(channel_name)
        if not stream_info:
            raise ValueError(f"{channel_name} is not currently live")

        stream_meta = {
            'platform': 'twitch',
            'video_type': 'live_stream',
            'channel': channel_name,
            'stream_id': stream_info.get('id'),        # match key for live->VOD upsert
            'user_id': stream_info.get('user_id'),
            'title': stream_info.get('title', ''),
            'game': stream_info.get('game_name', ''),
            'viewer_count': stream_info.get('viewer_count', 0),
            'duration': 0,
        }
        print(f"\n{'='*70}\n🔴 LIVE: {channel_name} — {stream_meta['title'][:50]}\n{'='*70}")

        seg_seconds = segment_minutes * 60
        all_suggestions: List[Dict] = []

        # 2-worker pipeline: record the next segment while analyzing the current.
        # Hardened: every blocking/network/analysis call is guarded so a single
        # failure ends the session cleanly instead of crashing or hanging. The
        # loop is bounded by max_segments AND by result() timeouts, so it can
        # never spin forever.
        with ThreadPoolExecutor(max_workers=2) as ex:
            record_future = ex.submit(tw.record_live_segment, channel_name, segment_minutes, 0)
            chat_future = ex.submit(self.chat.capture_live, channel_name, seg_seconds)
            recording_idx = 0
            active = True
            # Running offset into the AD-FREE content timeline. We advance it by
            # each segment's ACTUAL recorded duration (streamlink already dropped
            # the ads), so absolute times stay exact across ad discontinuities and
            # line up with the post-stream VOD.
            content_offset = 0.0
            try:
                while active:
                    # Wait for the current recording (bounded -> never hangs forever).
                    try:
                        seg_path = record_future.result(timeout=seg_seconds + 180)
                    except Exception as e:
                        print(f"   ⚠️  Recording {recording_idx} failed/timed out: {e}")
                        seg_path = None
                    try:
                        chat_msgs = chat_future.result(timeout=seg_seconds + 180) if chat_future else []
                    except Exception as e:
                        print(f"   ⚠️  Chat capture {recording_idx} failed: {e}")
                        chat_msgs = []

                    analyzing_idx = recording_idx
                    recording_idx += 1

                    # Kick off the NEXT recording (Worker 1) if still live (guard the check).
                    try:
                        still_live_now = tw.is_channel_live(channel_name) is not None
                    except Exception as e:
                        print(f"   ⚠️  Live check failed (treating as ended): {e}")
                        still_live_now = False

                    if (seg_path is not None and not tw.stop_event.is_set()
                            and (max_segments is None or recording_idx < max_segments)
                            and still_live_now):
                        record_future = ex.submit(tw.record_live_segment, channel_name,
                                                  segment_minutes, recording_idx)
                        chat_future = ex.submit(self.chat.capture_live, channel_name, seg_seconds)
                    else:
                        record_future = None
                        chat_future = None
                        active = False

                    # Analyze the finished recording chunk with OUR pipeline (never fatal).
                    # Terminology: a "recording chunk" is one ~N-minute slice of the
                    # live stream; each chunk yields several "candidate clips".
                    if seg_path:
                        offset = content_offset
                        def _mmss(t):
                            t = int(t)
                            return f"{t // 60}:{t % 60:02d}"
                        print(f"\n[recording chunk {analyzing_idx}] "
                              f"content {_mmss(offset)}+ — analyzing...")
                        try:
                            seg_suggestions, seg_duration = self._analyze_live_segment(
                                seg_path, stream_meta, offset, top_k_per_segment, chat_msgs)
                        except Exception as e:
                            print(f"   ⚠️  Analysis of chunk {analyzing_idx} failed (skipped): {e}")
                            seg_suggestions, seg_duration = [], float(seg_seconds)
                        # Advance the content clock by ACTUAL recorded duration
                        # (ad-free); fall back to nominal if unknown.
                        content_offset += seg_duration if seg_duration > 0 else float(seg_seconds)
                        for j, s in enumerate(seg_suggestions, 1):
                            all_suggestions.append(s)
                            if on_suggestion:
                                on_suggestion(s)
                            else:
                                tr = s.get("transcript", {})
                                print(f"   💡 candidate clip {analyzing_idx}.{j}  "
                                      f"@ {_mmss(s['start_time'])}–{_mmss(s['end_time'])}  "
                                      f"score={s['viral_score']:.1f}  words={tr.get('word_count', 0)}")
                                if tr.get("transcript"):
                                    print(f'      "{tr["transcript"][:90]}"')
                        try:
                            Path(seg_path).unlink()
                        except OSError:
                            pass
                    else:
                        active = False  # recording failed -> stream likely ended
            finally:
                # Signal any in-flight recording to stop BEFORE the executor waits on it.
                tw.stop_event.set()

        print(f"\n{'='*70}\n✅ STREAM ENDED — {len(all_suggestions)} total suggestions\n{'='*70}")
        result = {
            'success': True,
            'stream_info': stream_meta,
            'suggestions': all_suggestions,      # consolidated (ended stream ≈ a new VOD)
            'raw_suggestions': all_suggestions,
        }
        # Persist as a PARTIAL capture (no VOD id yet); reconcile_live_to_vod
        # upgrades it in place once the finished VOD is published + re-analyzed.
        if self.db is not None and all_suggestions:
            for s in all_suggestions:
                s.setdefault('source_url', f"https://www.twitch.tv/{channel_name}")
                s.setdefault('platform', 'twitch')
            stream_id, vq_id = self._save_live_analysis(stream_meta, all_suggestions)
            result['stream_id'] = stream_id
            result['video_queue_id'] = vq_id
        return result

    def _analyze_live_segment(self, seg_path: Path, stream_meta: Dict,
                              offset: float, top_k: int,
                              chat_msgs: Optional[List] = None) -> Tuple[List[Dict], float]:
        """Run the FULL pipeline on one recorded live segment (parity with VOD):
        windows → presence gate → rank → transcribe → visual → chat.

        Returns (suggestions, actual_content_duration). Suggestion timestamps are
        shifted by `offset` into the ad-free content timeline; the returned
        duration lets the caller advance the offset exactly across ad gaps.
        `chat_msgs` are LIVE chat captured over this segment (relative to the
        segment's start), attached before the offset shift.
        """
        audio = self.twitch.extract_audio_to_bytesio(seg_path)
        windowed = self.twitch.analyze_windowed(seg_path, audio)
        duration = float(windowed.get("video_info", {}).get("duration_seconds", 0.0))
        # Presence-union gate: drop dead air only.
        live = self.suggestion_engine.gate_presence(windowed["windows"], windowed.get("scene_changes"))
        suggestions = self.suggestion_engine.rank_windows(live, stream_meta, seg_path, top_k=top_k)
        try:
            self.transcriber.transcribe_candidates(suggestions, audio)
            suggestions = self.suggestion_engine.enrich_with_transcripts(suggestions)
        except Exception as e:
            print(f"   ⚠️  Transcription skipped (content-only): {e}")
        # Visual sensors (segment-relative times on seg_path).
        suggestions = self._add_visual_features(suggestions, seg_path)
        # Live chat velocity (chat_msgs are relative to this segment's start, so
        # window with the still-segment-relative suggestion times).
        if chat_msgs:
            for s in suggestions:
                s["chat"] = self.chat.window_features(chat_msgs, s["start_time"], s["end_time"])

        # Shift segment-relative times into the absolute (ad-free) content timeline.
        for s in suggestions:
            s["start_time"] += offset
            s["end_time"] += offset
            s["segment_offset"] = offset
        return suggestions, duration

    def approve_clip(self, video_queue_id: str, suggestion: Dict,
                     custom_title: str = None,
                     start_override: float = None,
                     end_override: float = None) -> str:
        """
        USER FUNCTION: Approve a suggested clip -> RENDER it at full quality.

        This is where the Clipper ("hands") runs: it re-fetches ONLY the chosen
        [start, end] span from the original source at full quality and writes the
        final clip. The user can fine-tune the in/out points via start_override /
        end_override (frame-accurate). The rendered clip is then recorded in the
        DB (only if a DB session exists).

        Returns: the DB clip id, or — when running without a DB — the clip file path.

        Example:
            result = analyzer.analyze_video(url)
            analyzer.approve_clip(result['video_queue_id'],
                                  result['raw_suggestions'][0],
                                  start_override=887, end_override=924)
        """
        # --- Render the real clip (the deliverable) ---
        platform = suggestion.get('platform')
        headers = self._twitch_auth_headers() if platform == 'twitch' else None
        start = float(start_override if start_override is not None else suggestion['start_time'])
        end = float(end_override if end_override is not None else suggestion['end_time'])

        print(f"🎬 Rendering clip [{start:.0f}-{end:.0f}s] at full quality...")
        clip_path = self.clipper.clip_suggestion(
            suggestion,
            source_url=suggestion.get('source_url'),
            extra_headers=headers,
            start_override=start,
            end_override=end,
        )

        # --- Persist (guarded: tests run without a DB session) ---
        if self.db is None:
            print(f"✅ Clip rendered: {clip_path} (no DB — not recorded)")
            return str(clip_path)

        # Update the EXISTING suggested candidate row (no duplicate): the clip we
        # scored becomes the approved/rendered one.
        clip = self._find_clip(suggestion, video_queue_id)
        if clip is None:
            print(f"⚠️  No persisted candidate matched; rendered {clip_path} but not linked in DB")
            return str(clip_path)

        adjusted = start_override is not None or end_override is not None
        clip.status = 'approved'
        clip.file_path = str(clip_path)
        if custom_title:
            clip.title = custom_title[:500]
        clip.start_time = int(start)
        clip.end_time = int(end)
        clip.duration = int(max(1, round(end - start)))
        clip.notes = f"approved {datetime.now(timezone.utc).isoformat()}; in_out_adjusted={adjusted}"
        clip.updated_at = datetime.now(timezone.utc)
        self.db.commit()

        print(f"✅ Clip approved & rendered: {clip.title} (ID {clip.id})")
        return clip.id

    def _find_clip(self, suggestion: Dict, video_queue_id: Optional[str] = None):
        """Locate the persisted candidate Clip for a suggestion: by clip_id first
        (set in _persist_clips), else by (source_video_id + start_time)."""
        cid = suggestion.get('clip_id')
        if cid:
            c = self.db.query(Clip).filter_by(id=cid).first()
            if c:
                return c
        if video_queue_id:
            return (self.db.query(Clip)
                    .filter_by(source_video_id=video_queue_id,
                               start_time=int(float(suggestion.get('start_time', -1))))
                    .first())
        return None

    def _twitch_auth_headers(self) -> Optional[Dict[str, str]]:
        """Auth headers for yt-dlp to fetch Twitch VOD spans (None if no token)."""
        token = getattr(self.twitch, 'access_token', None)
        if not token:
            return None
        return {'Authorization': f'Bearer {token}',
                'Client-Id': getattr(self.twitch, 'twitch_id', '')}

    def reject_clip(self, video_queue_id: str, suggestion: Dict, reason: str = None):
        """
        USER FUNCTION: Reject a suggested clip.

        Flips the EXISTING candidate row to status='rejected' but KEEPS it — a
        rejected clip is negative training signal (the human said "not this one"),
        which the ranker needs as much as the positives. Nothing is deleted.

        Args:
            video_queue_id: ID from analyze_video()
            suggestion: Suggestion to reject (carries clip_id from analysis)
            reason: Optional reason, stored on the row.
        """
        if self.db is None:
            print(f"🗑️  Rejection noted (no DB): {suggestion.get('suggested_title', '')}")
            return None

        clip = self._find_clip(suggestion, video_queue_id)
        if clip is None:
            print("⚠️  No persisted candidate matched to reject")
            return None

        clip.status = 'rejected'
        clip.notes = reason or 'rejected'
        clip.updated_at = datetime.now(timezone.utc)
        self.db.commit()
        print(f"🗑️  Clip rejected (kept as negative signal): {clip.title} (ID {clip.id})")
        return clip.id

    def approve_all_clips(self, video_queue_id: str, suggestions: List[Dict]) -> List[str]:
        """
        USER FUNCTION: Approve all suggested clips at once.

        Returns:
            List of clip IDs

        Example:
            result = analyzer.analyze_video(url)
            clip_ids = analyzer.approve_all_clips(
                video_queue_id=result['video_queue_id'],
                suggestions=result['raw_suggestions']
            )
        """
        # Create an array of CLIP IDs
        clip_ids = []
        # All suggessted clips get stored in the clip_id array
        for suggestion in suggestions:
            clip_id = self.approve_clip(video_queue_id, suggestion)
            clip_ids.append(clip_id)

        # Mark video as processed by going through every single one, than committing them
        video_queue = self.db.query(VideoQueue).filter_by(id=video_queue_id).first()
        if video_queue:
            video_queue.is_processed = True
            video_queue.processed_at = datetime.now(timezone.utc)
            video_queue.clips_generated = len(clip_ids)
            self.db.commit()

        print(f"\n✅ Approved all {len(clip_ids)} clips")
        return clip_ids

    def track_performance(self, clip_id: str, views: int, likes: int = 0,
                         comments: int = 0, shares: int = 0) -> str:
        """
        USER FUNCTION: Report how a clip performed after uploading.

        This creates feedback for ML model improvement!

        Args:
            clip_id: Clip ID from approve_clip()
            views: Number of views it got
            likes: Number of likes
            comments: Number of comments
            shares: Number of shares

        Returns:
            performance_id: Database ID

        Example:
            # After uploading clip to YouTube/TikTok
            analyzer.track_performance(
                clip_id=clip_id,
                views=50000,
                likes=2000,
                comments=150,
                shares=500
            )
        """
        # Retrieve every clip uploaded
        clip = self.db.query(Clip).filter_by(id=clip_id).first()

        if not clip:
            raise ValueError(f"Clip not found: {clip_id}")

        # Save performance data of clip uploaded
        performance = ClipPerformance(
            clip_id=clip_id,
            views=views,
            likes=likes,
            comments=comments,
            shares=shares,
            recorded_at=datetime.now(timezone.utc)
        )
        # Commit information to the table
        self.db.add(performance)
        self.db.commit()

        # Compare to prediction
        predicted_score = clip.ai_viral_score

        # Calculate actual score RELATIVE to this creator's own baseline.
        # Fixed thresholds (e.g. views/10000) are meaningless across creators of
        # different sizes: 10k views is huge for a small streamer and tiny for a
        # large one. Instead we score this clip against the median performance of
        # the SAME creator's other clips, so the target the ML learns is
        # "how well did this do FOR THIS creator", not an absolute view count.
        actual_score = self._relative_performance_score(clip, views)

        print(f"\n📊 Performance tracked for: {clip.title}")
        print(f"   Predicted score: {predicted_score:.1f}/10")
        print(f"   Actual score: {actual_score:.1f}/10")
        print(f"   Accuracy: {'✅ Good' if abs(predicted_score - actual_score) < 2 else '⚠️  Needs improvement'}")

        # This data is now in the database for retraining your model!

        return performance.id

    def _relative_performance_score(self, clip: Clip, views: int) -> float:
        """
        Score a clip's performance RELATIVE to its own creator's baseline.

        Returns a 0-10 score where ~5.0 means "typical for this creator" and
        higher means "outperformed this creator's usual clips". This is the
        target the ML should learn — a within-creator rate, not an absolute
        view count — so it transfers across creators of very different sizes.

        Falls back to a neutral 5.0 when there's no baseline yet (the creator's
        first tracked clip), so early data doesn't get a misleadingly extreme
        score.
        """
        creator_id = clip.streamer.creator_id

        # Gather views for all of THIS creator's clips that have performance data.
        peer_views = [
            p.views
            for p in self.db.query(ClipPerformance)
                .join(Clip, ClipPerformance.clip_id == Clip.id)
                .join(Streamer, Clip.streamer_id == Streamer.id)
                .filter(Streamer.creator_id == creator_id)
                .all()
            if p.views is not None
        ]

        # No baseline yet (this is the only / first record) -> neutral.
        if len(peer_views) <= 1:
            return 5.0

        peer_views.sort()
        n = len(peer_views)
        mid = n // 2
        median = peer_views[mid] if n % 2 else (peer_views[mid - 1] + peer_views[mid]) / 2

        # Avoid divide-by-zero if the creator's median is 0.
        if median <= 0:
            return 5.0

        # ratio of 1.0 (== median) maps to 5.0; 2x median maps to 10.0 (clamped).
        ratio = views / median
        return float(min(max(ratio * 5.0, 0.0), 10.0))

    # ========================================================================
    # DATA RETRIEVAL FUNCTIONS
    # ========================================================================

    def get_all_clips_from_video(self, video_url: str) -> List[Dict]:
        """
        Get all clips created from a specific video.

        Args:
            video_url: Original video URL

        Returns:
            List of clips
        """
        video_queue = self.db.query(VideoQueue).filter_by(video_url=video_url).first()

        if not video_queue:
            return []

        clips = self.db.query(Clip).filter_by(source_video_id=video_queue.id).all()
        # Attempting to find every single video in database. If not found search through clips of videos to retrieve all
        return [{
            'id': clip.id,
            'title': clip.title,
            'duration': clip.duration,
            'start_time': clip.start_time,
            'end_time': clip.end_time,
            'file_path': clip.file_path,
            'viral_score': clip.ai_viral_score,
            'content_type': clip.content_category
        } for clip in clips]

    def get_top_viral_clips(self, min_score: float = 7.0, limit: int = 20) -> List[Dict]:
        """
        Get clips with highest viral scores.

        Args:
            min_score: Minimum viral score
            limit: Max clips to return

        Returns:
            List of top clips
        """
        # Order the best performing clip from top to bottom using the query filter and order by methods
        clips = self.db.query(Clip).filter(
            Clip.ai_viral_score >= min_score
        ).order_by(Clip.ai_viral_score.desc()).limit(limit).all()

        return [{
            'id': clip.id,
            'title': clip.title,
            'viral_score': clip.ai_viral_score,
            'content_type': clip.content_category,
            'file_path': clip.file_path,
            'creator': clip.streamer.creator.name
        } for clip in clips]

    def search_clips(self,
                    creator_name: str = None,
                    platform: str = None,
                    content_type: str = None,
                    min_viral_score: float = None,
                    limit: int = 50) -> List[Dict]:
        """
        Search clips with filters.

        Example:
            clips = analyzer.search_clips(
                creator_name="MrBeast",
                platform="youtube",
                content_type="reaction",
                min_viral_score=7.0
            )
        """
        query = self.db.query(Clip).join(Streamer).join(Creator).join(Platform)

        if creator_name:
            query = query.filter(Creator.name == creator_name)

        if platform:
            query = query.filter(Platform.name == platform)

        if content_type:
            query = query.filter(Clip.content_category == content_type)

        if min_viral_score is not None:
            query = query.filter(Clip.ai_viral_score >= min_viral_score)

        clips = query.order_by(Clip.ai_viral_score.desc()).limit(limit).all()

        # You can now search for clips using various database methods. Had to match the name with the database
        return [{
            'id': clip.id,
            'title': clip.title,
            'creator': clip.streamer.creator.name,
            'platform': clip.streamer.platform_name,
            'content_type': clip.content_category,
            'viral_score': clip.ai_viral_score,
            'file_path': clip.file_path
        } for clip in clips]

    # ========================================================================
    # INTERNAL HELPER FUNCTIONS
    # ========================================================================
    # Detect platforms using simple if/or method
    def _detect_platform(self, url: str) -> str:
        """Detect platform from URL"""
        url_lower = url.lower()

        if "youtube.com" in url_lower or "youtu.be" in url_lower:
            return "youtube"
        elif "twitch.tv" in url_lower:
            return "twitch"
        elif "tiktok.com" in url_lower:
            return "tiktok"
        else:
            raise ValueError(f"Unsupported platform: {url}")

    def _extract_metadata(self, url: str, platform: str) -> Dict:
        """Extract metadata using platform-specific analyzer"""
        if platform == "youtube":
            return self.youtube.extract_metadata(url)
        elif platform == "twitch":
            return self.twitch.extract_metadata(url)
        elif platform == "tiktok":
            return self.tiktok.extract_metadata(url)

    def _download_video(self, url: str, platform: str, metadata: Dict) -> Path:
        """Download a WHOLE video (one-shot path: YouTube/TikTok only).

        Twitch is NOT handled here: VODs are long and go through the segmented
        path (_collect_twitch_vod -> download_content per time-slice). This branch
        exists only to fail loudly if something routes Twitch here by mistake.
        """
        if platform == "youtube":
            return self.youtube.download_video(url)
        elif platform == "tiktok":
            return self.tiktok.download_video(url, metadata=metadata)
        elif platform == "twitch":
            raise RuntimeError("Twitch uses the segmented VOD path "
                               "(_collect_twitch_vod), not _download_video.")
        else:
            raise ValueError(f"Unsupported platform: {platform}")

    def _extract_audio(self, video_path: Path, platform: str) -> io.BytesIO:
        """Extract audio using platform-specific analyzer"""
        if platform == "youtube":
            return self.youtube.extract_audio_to_bytesio(video_path)
        elif platform == "twitch":
            return self.twitch.extract_audio_to_bytesio(video_path)
        elif platform == "tiktok":
            return self.tiktok.extract_audio_to_bytesio(video_path)

    def _analyze_windowed(self, video_path: Path, audio_bytesio: io.BytesIO,
                          platform: str) -> Dict:
        """
        Run the single-pass windowed analysis using the platform-specific analyzer.

        Returns {'video_info': {...}, 'scene_changes': [...], 'windows': [...]}.
        Decodes the video ONCE into a per-second timeline, then slices it into
        overlapping 30s/10s windows with per-window video + audio features.
        """
        if platform == "youtube":
            analyzer = self.youtube
        elif platform == "twitch":
            analyzer = self.twitch
        elif platform == "tiktok":
            analyzer = self.tiktok
        else:
            raise ValueError(f"Unsupported platform: {platform}")

        return analyzer.analyze_windowed(
            video_path,
            audio_bytesio,
            window_seconds=30.0,
            hop_seconds=10.0,
            sample_fps=2.0
        )

    def _save_pending_analysis(self, url: str, platform: str, metadata: Dict,
                               video_path: Path, suggestions: List[Dict]) -> str:
        """Save analysis to database as pending user review"""

        # Get or create platform
        db_platform = self.db.query(Platform).filter_by(name=platform).first()
        if not db_platform:
            db_platform = Platform(name=platform, is_active=True)
            self.db.add(db_platform)
            self.db.commit()

        # Get or create creator
        creator_name = metadata.get('uploader', 'Unknown')
        creator = self.db.query(Creator).filter_by(name=creator_name).first()
        if not creator:
            creator = Creator(name=creator_name, primary_platform=platform)
            self.db.add(creator)
            self.db.commit()

        # Get or create streamer
        streamer = self.db.query(Streamer).filter_by(
            creator_id=creator.id,
            platform_id=db_platform.id
        ).first()
        if not streamer:
            streamer = Streamer(
                creator_id=creator.id,
                platform_id=db_platform.id,
                platform_name=platform,
                username=metadata.get('uploader_username', creator_name),
                follower_count=metadata.get('uploader_followers', 0)
            )
            self.db.add(streamer)
            self.db.commit()

        # Source (VideoQueue). platform_video_id -> None (not '') when absent, so
        # the UNIQUE upsert index doesn't collide across id-less sources.
        video_queue = VideoQueue(
            streamer_id=streamer.id,
            video_url=url,
            platform_video_id=metadata.get('video_id') or metadata.get('platform_video_id') or None,
            title=(metadata.get('title') or '')[:500],
            duration=metadata.get('duration', 0),
            thumbnail_url=metadata.get('thumbnail', ''),
            is_processed=True,       # analysis done; candidates below are pending user review
            processed_at=datetime.now(timezone.utc),
            clips_generated=len(suggestions),
            discovered_at=datetime.now(timezone.utc),
        )
        self.db.add(video_queue)
        self.db.commit()

        # Persist EVERY candidate clip (positives + negatives) with its fingerprint.
        self._persist_clips(streamer.id, video_queue.id, suggestions)
        print(f"   ✅ Saved source + {len(suggestions)} candidate clips (queue ID: {video_queue.id})")
        return video_queue.id

    def _persist_clips(self, streamer_id: str, source_video_id: str,
                       suggestions: List[Dict]) -> None:
        """Persist every candidate clip (status='suggested') with its fingerprint +
        32-dim similarity vector. Mutates each suggestion with its DB `clip_id` so
        approve_clip/reject_clip update the SAME row later. Nothing is discarded —
        low-scoring/rejected candidates are kept as negative training signal."""
        for s in suggestions:
            fp = s.get('fingerprint') or build_fingerprint(s)
            start, end = float(s.get('start_time', 0)), float(s.get('end_time', 0))
            clip = Clip(
                streamer_id=streamer_id,
                source_video_id=source_video_id,
                title=(s.get('suggested_title') or 'Clip')[:500],
                ai_title=(s.get('suggested_title') or '')[:250],
                duration=int(max(1, round(end - start))),
                start_time=int(start),
                end_time=int(end),
                ai_viral_score=float(s.get('viral_score') or 0.0),
                ai_confidence=float(s.get('confidence') or 0.0),
                visual_features=s.get('visual_features'),
                audio_features=s.get('audio_features'),
                text_analysis={
                    'content_type': s.get('content_type'),
                    'transcript_text': fp.get('transcript_text'),
                    'ocr_text': fp.get('ocr_text'),
                },
                fingerprint=fp,
                fingerprint_vector=fingerprint_to_vector(fp),
                chat_features=s.get('chat'),
                model_version=s.get('model_version'),
                status='suggested',
            )
            self.db.add(clip)
            self.db.flush()             # assign clip.id
            s['clip_id'] = clip.id      # so approve/reject can update this row
        self.db.commit()

    def _save_live_analysis(self, stream_meta: Dict, suggestions: List[Dict]):
        """Persist a LIVE capture: upsert the Stream (by platform_stream_id) +
        create a 'partial' VideoQueue + its candidate clips. Returns
        (stream_id, video_queue_id). The partial record is upgraded IN-PLACE by
        reconcile_live_to_vod when the finished VOD is published (matched on
        stream_id) — so the same row + clips carry over, no duplicate."""
        platform = stream_meta.get('platform', 'twitch')
        db_platform = self.db.query(Platform).filter_by(name=platform).first()
        if not db_platform:
            db_platform = Platform(name=platform, is_active=True)
            self.db.add(db_platform); self.db.commit()
        creator_name = stream_meta.get('channel', 'Unknown')
        creator = self.db.query(Creator).filter_by(name=creator_name).first()
        if not creator:
            creator = Creator(name=creator_name, primary_platform=platform)
            self.db.add(creator); self.db.commit()
        streamer = self.db.query(Streamer).filter_by(
            creator_id=creator.id, platform_id=db_platform.id).first()
        if not streamer:
            streamer = Streamer(creator_id=creator.id, platform_id=db_platform.id,
                                platform_name=platform, username=creator_name)
            self.db.add(streamer); self.db.commit()

        sid = stream_meta.get('stream_id')
        stream = None
        if sid:
            stream = self.db.query(Stream).filter_by(platform_stream_id=str(sid)).first()
        if stream is None:
            stream = Stream(
                streamer_id=streamer.id,
                platform_stream_id=str(sid) if sid else None,
                title=(stream_meta.get('title') or '')[:500],
                category=(stream_meta.get('game') or '')[:100],
                is_live=True, status='partial',
                started_at=datetime.now(timezone.utc),
            )
            self.db.add(stream); self.db.commit()

        video_queue = VideoQueue(
            streamer_id=streamer.id,
            video_url=f"https://www.twitch.tv/{creator_name}",
            platform_video_id=None,              # no VOD id until the stream ends
            content_type='live',
            parent_stream_id=stream.id,
            title=(stream_meta.get('title') or '')[:500],
            status='partial',
            is_processed=True,
            processed_at=datetime.now(timezone.utc),
            clips_generated=len(suggestions),
            discovered_at=datetime.now(timezone.utc),
        )
        self.db.add(video_queue); self.db.commit()
        self._persist_clips(streamer.id, video_queue.id, suggestions)
        print(f"   ✅ Live capture saved (partial): stream={stream.id} "
              f"queue={video_queue.id} clips={len(suggestions)}")
        return stream.id, video_queue.id

    def reconcile_live_to_vod(self, vod_id: str, vod_url: str = None,
                              vod_meta: Dict = None) -> Optional[str]:
        """Live→VOD upsert, keyed on stream_id (verified mechanism). When a live
        session's VOD is published, match our partial Stream by the VOD's
        stream_id and upgrade the partial VideoQueue IN-PLACE to the completed
        VOD — clips stay linked, no duplicate. Returns the video_queue_id, or
        None when no live capture matches (caller treats it as a fresh VOD)."""
        if self.db is None:
            return None
        if vod_meta is None:
            data = self.twitch.make_twitch_api_request("videos", {"id": str(vod_id)})
            vod_meta = (data.get("data") or [{}])[0]
        stream_id = vod_meta.get("stream_id")
        if not stream_id:
            print(f"   ⚠️  VOD {vod_id} has no stream_id; treat as fresh VOD")
            return None
        stream = self.db.query(Stream).filter_by(platform_stream_id=str(stream_id)).first()
        if stream is None:
            print(f"   ℹ️  No live capture for stream_id {stream_id}; fresh VOD")
            return None

        vq = (self.db.query(VideoQueue)
              .filter_by(parent_stream_id=stream.id, status='partial').first()
              or self.db.query(VideoQueue).filter_by(parent_stream_id=stream.id).first())
        if vq is not None:
            vq.status = 'completed'
            vq.content_type = 'video'
            vq.platform_video_id = str(vod_id)
            vq.video_url = vod_url or f"https://www.twitch.tv/videos/{vod_id}"
            vq.title = (vod_meta.get('title') or vq.title or '')[:500]
            dur = _parse_twitch_duration(vod_meta.get('duration'))
            if dur:
                vq.duration = dur
        stream.status = 'completed'
        stream.is_live = False
        stream.resulting_vod_id = vq.id if vq else None
        stream.ended_at = datetime.now(timezone.utc)
        self.db.commit()
        print(f"   ✅ Reconciled live→VOD: stream {stream.id} → VOD {vod_id} "
              f"(queue {vq.id if vq else None} now completed)")
        return vq.id if vq else None

    def _move_to_permanent_storage(self, temp_path: Path, identifier: str) -> Path:
        """Move file from temp to permanent storage"""
        import shutil

        permanent_path = self.storage_dir / f"{identifier}{temp_path.suffix}"
        shutil.copy2(temp_path, permanent_path)

        return permanent_path

    def _format_suggestion(self, suggestion: Dict) -> Dict:
        """Format suggestion for display to user"""
        return {
            'title': suggestion['suggested_title'],
            'time_range': f"{suggestion['start_time']}s - {suggestion['end_time']}s",
            'duration': f"{suggestion['duration']}s",
            'content_type': suggestion['content_type'],
            'viral_score': f"{suggestion['viral_score']:.1f}/10",
            'confidence': f"{suggestion['confidence']:.0%}",
            'reason': suggestion['reason']
        }

    def cleanup(self):
        """Clean up resources"""
        self.youtube.cleanup()
        self.twitch.cleanup()
        self.tiktok.cleanup()
