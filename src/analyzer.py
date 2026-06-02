"""
WHAT THIS DOES:
1. User requests: "Analyze this video"
2. System downloads and analyzes video
3. AI suggests potential clips
4. User approves/rejects suggestions
5. System saves approved clips to database
6. User reports performance later
7. AI learns from feedback

SECTIONS YOU NEED TO CUSTOMIZE:
- Search for "### REPLACE WITH YOUR AI MODEL ###"
- These sections have placeholder AI logic
- Replace with your trained models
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
import numpy as np
import cv2
import librosa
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


# ============================================================================
# AI MODEL - REPLACE THIS SECTION WITH YOUR TRAINED MODEL
# ============================================================================

class ContentClassifier:
    """
    Machine Learning model for content classification and viral prediction.

    ### REPLACE WITH YOUR AI MODEL ###

    Current implementation: Simple rule-based heuristics (PLACEHOLDER)

    What YOU need to implement:
    1. Load your trained model in __init__()
    2. Extract features in _extract_features()
    3. Predict content type in predict_content_type()
    4. Predict viral score in calculate_viral_score()

    Your model should be trained on data from the database:
    - Features: visual_features + audio_features from Clip table
    - Labels: content_category (what you labeled it as)
    - Target: ai_viral_score (how viral it actually was)
    """

    def __init__(self):
        """
        Initialize your ML model here.

        ### REPLACE WITH YOUR AI MODEL ###

        Examples:

        # For scikit-learn:
        import joblib
        self.content_model = joblib.load('models/content_classifier.pkl')
        self.viral_model = joblib.load('models/viral_predictor.pkl')
        self.label_encoder = joblib.load('models/label_encoder.pkl')

        # For PyTorch:
        import torch
        self.model = ContentNet(input_size=15, num_classes=10)
        self.model.load_state_dict(torch.load('models/content_model.pth'))
        self.model.eval()

        # For TensorFlow:
        import tensorflow as tf
        self.model = tf.keras.models.load_model('models/content_model')
        """

        # PLACEHOLDER: No real model loaded
        self.model = None

        # Define your content types
        # CUSTOMIZE THIS based on what you want to detect
        self.content_types = [
            'reaction',          # Reacting to content
            'gameplay',          # Playing games
            'tutorial',          # Teaching/explaining
            'commentary',        # Discussion/talking
            'highlight',         # Best moments
            'viral_moment',      # Clip-worthy specific moment
            'chatting',          # Casual conversation
            'irl',              # Real life content
            'music',            # Music performance
            'mixed_content'     # Multiple types
        ]

        print("⚠️  WARNING: Using placeholder AI model")
        print("   Replace ContentClassifier with your trained model!")

    def predict_content_type(self, analysis_results: Dict[str, Any]) -> str:
        """
        Predict what type of content this is.

        ### REPLACE WITH YOUR AI MODEL ###

        Args:
            analysis_results: Dict containing:
                {
                    'metadata': {
                        'title': str,
                        'view_count': int,
                        'duration': int,
                        ...
                    },
                    'video_analysis': {
                        'motion_analysis': {'avg_motion': float, ...},
                        'brightness_stats': {'mean': float, ...},
                        'scene_changes': {'count': int, ...},
                        ...
                    },
                    'audio_analysis': {
                        'summary': {'complexity_score': float, 'has_speech': bool, ...},
                        'rhythm_analysis': {'estimated_tempo_bpm': float, ...},
                        ...
                    }
                }

        Returns:
            Content type label (e.g., "reaction", "gameplay")

        Implementation example:

        # Extract features
        features = self._extract_features(analysis_results)

        # Get prediction from YOUR model
        prediction = self.content_model.predict([features])[0]

        # Decode label
        content_type = self.label_encoder.inverse_transform([prediction])[0]

        return content_type
        """

        # PLACEHOLDER IMPLEMENTATION - Replace with your model!
        # This is just simple rule-based logic for demonstration

        video = analysis_results.get('video_analysis', {})
        audio = analysis_results.get('audio_analysis', {})
        metadata = analysis_results.get('metadata', {})

        # Extract some basic features
        motion = video.get('motion_analysis', {}).get('avg_motion', 0)
        has_speech = audio.get('summary', {}).get('has_speech', False)
        tempo = audio.get('rhythm_analysis', {}).get('estimated_tempo_bpm', 0)
        duration = metadata.get('duration', 0)

        # Simple rules (NOT machine learning - just for testing)
        if has_speech and motion > 50:
            return "reaction"
        elif motion > 60 and tempo > 100:
            return "gameplay"
        elif has_speech and motion < 30:
            return "commentary"
        elif duration < 60:
            return "highlight"
        else:
            return "mixed_content"

    def calculate_viral_score(self, metadata: Dict, analysis: Dict) -> float:
        """
        Predict viral potential (0-10 scale).

        ### REPLACE WITH YOUR AI MODEL ###

        Args:
            metadata: Video metadata (views, likes, duration, etc.)
            analysis: Combined video + audio analysis

        Returns:
            Float between 0.0 and 10.0 indicating viral potential

        Implementation example:

        # Extract features
        features = self._extract_features_for_viral(metadata, analysis)

        # Get prediction from YOUR regression model
        score = self.viral_model.predict([features])[0]

        # Ensure 0-10 range
        return float(np.clip(score, 0, 10))
        """

        # PLACEHOLDER IMPLEMENTATION - Replace with your model!

        score = 0.0

        # Factor 1: Engagement metrics
        views = metadata.get('view_count', 0)
        likes = metadata.get('like_count', 0)
        comments = metadata.get('comment_count', 0)

        if views > 0:
            engagement_rate = (likes + comments) / views
            score += min(engagement_rate * 100, 3.0)

        # Factor 2: Absolute numbers
        if views > 100000:
            score += 3.0
        elif views > 50000:
            score += 2.0
        elif views > 10000:
            score += 1.0

        # Factor 3: Audio complexity
        audio_complexity = analysis.get('audio_analysis', {}).get('summary', {}).get('complexity_score', 0)
        score += audio_complexity * 2

        # Factor 4: Visual activity
        motion = analysis.get('video_analysis', {}).get('motion_analysis', {}).get('avg_motion', 0)
        score += min(motion / 20, 2.0)

        return min(max(score, 0.0), 10.0)

    def _extract_features(self, analysis_results: Dict) -> List[float]:
        """
        Extract features for your ML model.

        ### REPLACE WITH YOUR FEATURE EXTRACTION ###

        This should match the features you used during training!

        Example implementation:

        features = []

        # Video features
        features.append(analysis['video_analysis']['motion_analysis']['avg_motion'])
        features.append(analysis['video_analysis']['brightness_stats']['mean'])
        features.append(analysis['video_analysis']['scene_changes']['count'])

        # Audio features
        features.append(analysis['audio_analysis']['rhythm_analysis']['estimated_tempo_bpm'])
        features.append(analysis['audio_analysis']['summary']['complexity_score'])
        features.append(int(analysis['audio_analysis']['summary']['has_speech']))

        # Metadata features
        features.append(analysis['metadata']['duration'])
        features.append(analysis['metadata'].get('view_count', 0))

        return features
        """

        # PLACEHOLDER - implement this based on your training
        return []


# ============================================================================
# CLIP SUGGESTION ENGINE - Uses AI to suggest clips
# ============================================================================

class ClipSuggestionEngine:
    """
    Generates clip suggestions based on analysis results.

    This uses the ContentClassifier to identify interesting moments.

    ### YOU CAN CUSTOMIZE ###
    - Add more suggestion strategies
    - Change thresholds
    - Add domain-specific rules
    """

    def __init__(self, classifier: ContentClassifier):
        self.classifier = classifier

    def generate_suggestions(self,
                            metadata: Dict,
                            video_analysis: Dict,
                            audio_analysis: Dict,
                            video_path: Path) -> List[Dict]:
        """
        Generate clip suggestions from video analysis.

        Args:
            metadata: Video metadata
            video_analysis: OpenCV analysis results
            audio_analysis: Librosa analysis results
            video_path: Path to video file

        Returns:
            List of suggestion dicts, each containing:
            {
                'start_time': int,  # Seconds
                'end_time': int,    # Seconds
                'duration': int,    # Seconds
                'content_type': str,
                'viral_score': float,
                'confidence': float,
                'suggested_title': str,
                'reason': str
            }
        """
        suggestions = []

        # Combine for AI classification
        combined = {
            'metadata': metadata,
            'video_analysis': video_analysis,
            'audio_analysis': audio_analysis
        }

        # Get overall predictions
        content_type = self.classifier.predict_content_type(combined)
        viral_score = self.classifier.calculate_viral_score(metadata, combined)

        duration = metadata.get('duration', 0)

        # Strategy 1: Entire video if short and high score
        if duration <= 120 and viral_score >= 7.0:
            suggestions.append({
                'start_time': 0,
                'end_time': duration,
                'duration': duration,
                'content_type': content_type,
                'viral_score': viral_score,
                'confidence': 0.9,
                'suggested_title': metadata.get('title', 'Clip')[:50],
                'reason': 'Short video with high viral potential',
                'video_path': str(video_path)
            })

        # Strategy 2: Content-specific suggestions
        if content_type == 'reaction':
            # Reactions: First 60 seconds usually best
            suggestions.append({
                'start_time': 0,
                'end_time': min(60, duration),
                'duration': min(60, duration),
                'content_type': 'reaction',
                'viral_score': viral_score,
                'confidence': 0.85,
                'suggested_title': 'Initial Reaction',
                'reason': 'Opening reactions are most engaging',
                'video_path': str(video_path)
            })

            # If long, suggest middle too
            if duration > 180:
                mid = duration // 2
                suggestions.append({
                    'start_time': mid - 30,
                    'end_time': mid + 30,
                    'duration': 60,
                    'content_type': 'reaction',
                    'viral_score': viral_score * 0.9,
                    'confidence': 0.75,
                    'suggested_title': 'Peak Reaction',
                    'reason': 'Middle segment often has peak reactions',
                    'video_path': str(video_path)
                })

        # Strategy 3: Scene changes indicate new topics
        scene_changes = video_analysis.get('scene_changes', {}).get('count', 0)
        if scene_changes > 3 and duration > 180:
            # Suggest clips around scene changes
            num_clips = min(scene_changes, 5)
            segment_length = duration / num_clips

            for i in range(num_clips):
                start = int(i * segment_length)
                end = min(start + 60, duration)

                suggestions.append({
                    'start_time': start,
                    'end_time': end,
                    'duration': end - start,
                    'content_type': content_type,
                    'viral_score': viral_score * 0.8,
                    'confidence': 0.70,
                    'suggested_title': f'Segment {i+1}',
                    'reason': 'Scene change - new topic/segment',
                    'video_path': str(video_path)
                })

        # Strategy 4: High motion segments (action/gameplay)
        avg_motion = video_analysis.get('motion_analysis', {}).get('avg_motion', 0)
        if avg_motion > 50 and content_type in ['gameplay', 'highlight']:
            suggestions.append({
                'start_time': 0,
                'end_time': min(90, duration),
                'duration': min(90, duration),
                'content_type': content_type,
                'viral_score': viral_score,
                'confidence': 0.88,
                'suggested_title': 'High Action Moment',
                'reason': 'High motion detected - action sequence',
                'video_path': str(video_path)
            })

        # If no suggestions, at least suggest something
        if not suggestions and viral_score >= 5.0:
            suggestions.append({
                'start_time': 0,
                'end_time': min(60, duration),
                'duration': min(60, duration),
                'content_type': content_type,
                'viral_score': viral_score,
                'confidence': 0.65,
                'suggested_title': metadata.get('title', 'Clip')[:50],
                'reason': 'Opening segment',
                'video_path': str(video_path)
            })

        return suggestions


# ============================================================================
# MAIN SYSTEM - User-Driven Analysis & Clip Management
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

        # Initialize AI classifier
        self.classifier = ContentClassifier()

        # Initialize suggestion engine
        self.suggestion_engine = ClipSuggestionEngine(self.classifier)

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

            # Step 5: Analyze video (OpenCV)
            print("\n🎥 Step 4/5: Analyzing video (OpenCV)...")
            video_analysis = self._analyze_video(video_path, platform)
            print(f"   Motion: {video_analysis.get('motion_analysis', {}).get('avg_motion', 0):.1f}")
            print(f"   Scene changes: {video_analysis.get('scene_changes', {}).get('count', 0)}")

            # Step 6: Analyze audio (Librosa)
            print("\n🔊 Step 5/5: Analyzing audio (Librosa)...")
            audio_analysis = self._analyze_audio(audio_bytesio, platform)
            print(f"   Tempo: {audio_analysis.get('rhythm_analysis', {}).get('estimated_tempo_bpm', 0):.0f} BPM")
            print(f"   Has speech: {audio_analysis.get('summary', {}).get('has_speech', False)}")

            # Step 7: Generate suggestions
            print("\n🤖 Generating AI suggestions...")
            suggestions = self.suggestion_engine.generate_suggestions(
                metadata, video_analysis, audio_analysis, video_path
            )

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
                    'video': video_analysis,
                    'audio': audio_analysis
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

        # Calculate actual score (simple formula - customize this!)
        actual_score = min((views / 10000) + (likes / 1000), 10.0)

        print(f"\n📊 Performance tracked for: {clip.title}")
        print(f"   Predicted score: {predicted_score:.1f}/10")
        print(f"   Actual score: {actual_score:.1f}/10")
        print(f"   Accuracy: {'✅ Good' if abs(predicted_score - actual_score) < 2 else '⚠️  Needs improvement'}")

        # This data is now in the database for retraining your model!

        return performance.id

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

    def _analyze_video(self, video_path: Path, platform: str) -> Dict:
        """Analyze video using platform-specific analyzer"""
        if platform == "youtube":
            return self.youtube.analyze_video_opencv(video_path, sample_rate=2)
        elif platform == "twitch":
            return self.twitch.analyze_video_opencv(video_path, sample_rate=2)
        elif platform == "tiktok":
            return self.tiktok.analyze_video_opencv(video_path, sample_rate=2)

    def _analyze_audio(self, audio_bytesio: io.BytesIO, platform: str) -> Dict:
        """Analyze audio using platform-specific analyzer"""
        if platform == "youtube":
            return self.youtube.analyze_audio_librosa(audio_bytesio)
        elif platform == "twitch":
            return self.twitch.analyze_audio_librosa(audio_bytesio)
        elif platform == "tiktok":
            return self.tiktok.analyze_audio_librosa(audio_bytesio)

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
