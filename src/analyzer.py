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
from typing import Dict, Any, List, Optional, Tuple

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
from deeplearning import ContentClassifier, ClipSuggestionEngine
from transcriber import Transcriber


# ============================================================================
# MAIN SYSTEM - User-Driven Analysis & Clip Management
#
# NOTE: ContentClassifier (PyTorch nets + FeatureExtractor) and
# ClipSuggestionEngine now live in deeplearning.py and are imported above.
# The placeholder heuristic versions that used to live here were removed in
# Step 1 (Consolidate); this orchestrator drives the real ML.
# ============================================================================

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

        # Whisper "words" sensor. Construction is cheap (model loads lazily on
        # first transcription). If faster-whisper isn't installed, transcription
        # is skipped gracefully and ranking falls back to content-only.
        self.transcriber = Transcriber(model_size="base")

        print("✅ ProductionAnalyzer initialized")
        print(f"   Storage: {self.storage_dir}")

    # ========================================================================
    # MAIN USER FUNCTIONS
    # ========================================================================

    def analyze_video(self, url: str) -> Dict[str, Any]:
        """
        USER FUNCTION: Analyze a video and get clip suggestions.

        This is the main function users call to request analysis.

        Args:
            url: Video URL (YouTube, Twitch, or TikTok)

        Returns:
            Dict with:
            {
                'success': bool,
                'video_queue_id': str,  # Use this for approve/reject
                'video_info': {...},
                'suggested_clips': [...],
                'raw_suggestions': [...]  # For approve_clip()
            }

        IMPORTANT: This does NOT delete anything!
        All files kept for user review.

        Example:
            result = analyzer.analyze_video("https://youtube.com/watch?v=ABC")

            if result['success']:
                print(f"Found {len(result['suggested_clips'])} clips")
                for clip in result['suggested_clips']:
                    print(f"  - {clip['title']}: {clip['viral_score']}/10")
        """
        print(f"\n{'='*70}")
        print(f"🎬 USER REQUESTED VIDEO ANALYSIS")
        print(f"{'='*70}")
        print(f"URL: {url}\n")

        try:
            # Step 1: Detect platform i'm attempting to use
            platform = self._detect_platform(url)
            print(f"📱 Platform: {platform}")

            # Step 2: Extract metadata from specific site
            print("\n📊 Step 1/5: Extracting metadata...")
            metadata = self._extract_metadata(url, platform)
            print(f"   Title: {metadata.get('title', 'Unknown')[:50]}")
            print(f"   Duration: {metadata.get('duration', 0)}s")
            print(f"   Views: {metadata.get('view_count', 0):,}")

            # Step 3: Download video (temporary)
            print("\n📥 Step 2/5: Downloading video...")
            video_path = self._download_video(url, platform, metadata)
            print(f"   Saved to: {video_path.name}")

            # Step 4: Extract audio
            print("\n🔊 Step 3/5: Extracting audio...")
            audio_bytesio = self._extract_audio(video_path, platform)
            print(f"   Audio extracted: {len(audio_bytesio.getvalue()) / 1024:.1f} KB")

            # Step 5: Windowed analysis (ONE decode pass -> per-window feature timeline)
            # Instead of one whole-video aggregate, the video is decoded a single
            # time into a per-second timeline, then sliced into overlapping windows
            # (30s window, 10s hop). Each window is a clip CANDIDATE with real
            # start/end timestamps anchored on seconds.
            print("\n🎥 Step 4/5: Analyzing video in windows (single-pass OpenCV + Librosa)...")
            windowed = self._analyze_windowed(video_path, audio_bytesio, platform)
            windows = windowed['windows']
            scene_changes = windowed['scene_changes']
            print(f"   Built {len(windows)} candidate windows")
            print(f"   Scene changes detected: {len(scene_changes)}")

            # Step 6: Rank windows relative to THIS video's own distribution
            # Content-only scoring (no engagement metadata leakage): each window is
            # scored by the approval net's confidence, z-scored against the video's
            # own windows, then deduplicated (NMS) and merged into distinct clips.
            print("\n🤖 Step 5/5: Ranking windows (relative scoring + dedupe)...")
            suggestions = self.suggestion_engine.rank_windows(
                windows, metadata, video_path
            )

            # Step 7: Two-pass refinement with Whisper (cheap-filter-first).
            # Pass 1 (above) ranked on cheap content features and picked the
            # shortlist. Now transcribe ONLY that shortlist (VAD skips dead air /
            # wordless hype) and let the words re-rank it (bounded, relative).
            # Degrades gracefully to content-only if faster-whisper isn't installed.
            print("\n🗣️  Transcribing shortlist (Whisper + VAD)...")
            try:
                self.transcriber.transcribe_candidates(suggestions, audio_bytesio)
                suggestions = self.suggestion_engine.enrich_with_transcripts(suggestions)
                print(f"   Refined {len(suggestions)} clips with transcripts")
            except ImportError as e:
                # faster-whisper not installed -> expected, content-only ranking.
                print(f"   ⚠️  Transcription unavailable, content-only ranking: {e}")
            except Exception as e:
                # Any other transcription failure is non-fatal: keep the
                # content-only ranking rather than failing the whole analysis.
                print(f"   ⚠️  Transcription failed, content-only ranking: {e}")

            print(f"\n✅ Analysis complete!")
            print(f"   Found {len(suggestions)} potential clips")
            for i, sug in enumerate(suggestions, 1):
                print(f"   {i}. {sug['suggested_title']} - Score: {sug['viral_score']:.1f}/10")

            # Step 8: Save to database as "pending review"
            print("\n💾 Saving to database (pending user review)...")
            video_queue_id = self._save_pending_analysis(
                url, platform, metadata, video_path, suggestions
            )

            # Return results to user
            return {
                'success': True,
                'video_queue_id': video_queue_id,
                'video_info': {
                    'title': metadata.get('title', 'Unknown'),
                    'duration': metadata.get('duration', 0),
                    'platform': platform,
                    'uploader': metadata.get('uploader', 'Unknown'),
                    'views': metadata.get('view_count', 0),
                    'url': url
                },
                'analysis': {
                    'video_info': windowed.get('video_info', {}),
                    'scene_changes': scene_changes,
                    'window_count': len(windows)
                },
                'suggested_clips': [self._format_suggestion(s) for s in suggestions],
                'raw_suggestions': suggestions  # For approve_clip()
            }
        # Error since im working with files
        except Exception as e:
            print(f"\n❌ Error during analysis: {e}")
            import traceback
            traceback.print_exc()

            return {
                'success': False,
                'error': str(e),
                'url': url
            }

    def approve_clip(self, video_queue_id: str, suggestion: Dict,
                    custom_title: str = None) -> str:
        """
        USER FUNCTION: Approve a suggested clip.

        This saves the clip permanently to the database.

        Args:
            video_queue_id: ID from analyze_video() result
            suggestion: One of the raw_suggestions from analyze_video()
            custom_title: Optional custom title (overrides AI suggestion)

        Returns:
            clip_id: Database ID of the saved clip

        Example:
            result = analyzer.analyze_video(url)

            # User approves first suggestion
            clip_id = analyzer.approve_clip(
                video_queue_id=result['video_queue_id'],
                suggestion=result['raw_suggestions'][0],
                custom_title="My Awesome Reaction"
            )

            print(f"Clip saved: {clip_id}")
        """
        # Store the entirety of the video queues in a new video_queue
        video_queue = self.db.query(VideoQueue).filter_by(id=video_queue_id).first()
        # Raise error if not found in Video Queue
        if not video_queue:
            raise ValueError(f"Video not found: {video_queue_id}")

        # Move video to permanent storage (if not already there)
        video_path = Path(suggestion.get('video_path', ''))
        if video_path.exists() and not str(video_path).startswith(str(self.storage_dir)):
            permanent_path = self._move_to_permanent_storage(video_path, video_queue_id)
        else:
            permanent_path = video_path

        # Create Clip record with proper dict to store in the database
        clip = Clip(
            streamer_id=video_queue.streamer_id,
            source_video_id=video_queue.id,
            title=custom_title or suggestion['suggested_title'],
            duration=suggestion['duration'],
            start_time=suggestion['start_time'],
            end_time=suggestion['end_time'],
            file_path=str(permanent_path),
            ai_viral_score=suggestion['viral_score'],
            ai_confidence=suggestion['confidence'],
            content_category=suggestion['content_type'],
            ai_title=suggestion['suggested_title'],
            metadata_json={
                'original_suggestion': suggestion,
                'user_approved': True,
                'approved_at': datetime.now(timezone.utc).isoformat()
            }
        )

        self.db.add(clip)
        self.db.commit()

        print(f"✅ Clip approved: {clip.title}")
        print(f"   Clip ID: {clip.id}")

        return clip.id

    def reject_clip(self, video_queue_id: str, suggestion: Dict, reason: str = None):
        """
        USER FUNCTION: Reject a suggested clip.

        This logs the rejection for ML learning but doesn't save the clip.

        Args:
            video_queue_id: ID from analyze_video()
            suggestion: Suggestion to reject
            reason: Optional reason for rejection

        Example:
            analyzer.reject_clip(
                video_queue_id=result['video_queue_id'],
                suggestion=result['raw_suggestions'][1],
                reason="Not interesting enough"
            )
        """
        print(f"🗑️  Clip rejected: {suggestion['suggested_title']}")
        if reason:
            print(f"   Reason: {reason}")

        # Log rejection for ML training
        # You can save this to a separate table for model improvement
        # For now, just print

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
        """Download video using platform-specific analyzer"""
        if platform == "youtube":
            return self.youtube.download_video(url)
        elif platform == "twitch":
            return self.twitch.download_video(url, metadata=metadata)
        elif platform == "tiktok":
            return self.tiktok.download_video(url, metadata=metadata)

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

        # Create VideoQueue (pending review)
        video_queue = VideoQueue(
            streamer_id=streamer.id,
            video_url=url,
            platform_video_id=metadata.get('video_id', ''),
            title=metadata.get('title', '')[:500],
            duration=metadata.get('duration', 0),
            thumbnail_url=metadata.get('thumbnail', ''),
            is_processed=False,  # Waiting for user
            discovered_at=datetime.now(timezone.utc)
        )

        self.db.add(video_queue)
        self.db.commit()

        print(f"   ✅ Saved to database (ID: {video_queue.id})")

        return video_queue.id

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
