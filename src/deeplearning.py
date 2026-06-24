"""
ml_models.py

Complete ML Models and Integration for Viral Clip Detection System

This file contains:
1. FeatureConfig - Configuration for feature names and order
2. FeatureExtractor - Converts OpenCV/Librosa output to ML features
3. PyTorch Neural Networks - ContentClassifierNet, ViralPredictorNet, ClipApprovalNet
4. ContentClassifier - Production wrapper class (used by mainProduction.py)
5. ClipSuggestionEngine - ML-driven clip suggestions (used by mainProduction.py)
6. SyntheticDataGenerator - For testing before real data
7. ModelTrainer - Training utilities

Usage in mainProduction.py:
    from ml_models import ContentClassifier, ClipSuggestionEngine

    classifier = ContentClassifier(models_dir="./models")
    suggestion_engine = ClipSuggestionEngine(classifier)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
import pickle
import json


# ============================================================================
# SECTION 1: FEATURE CONFIGURATION
# Single source of truth for feature names and order
# ============================================================================

@dataclass
class FeatureConfig:
    """
    Configuration for feature extraction.

    IMPORTANT: The order of features here MUST match the order in FeatureExtractor.
    If you add/remove features, update both places.

    Machine Learning takes data and turns them into matrixes/tensors. Using these numerical
    values, it comes with outputs. Order is a MUST because AI learns position of the value.
    """

    # 11 Visual features extracted from OpenCV analysis
    VISUAL_FEATURES: List[str] = field(default_factory=lambda: [
        'brightness_mean',          # From brightness_analysis
        'brightness_std',           # From brightness_analysis
        'brightness_variation',     # From brightness_analysis
        'avg_saturation',           # From color_analysis
        'avg_vibrancy',             # From color_analysis
        'color_consistency',        # From color_analysis
        'edge_density',             # From edge_analysis
        'edge_intensity',           # From edge_analysis
        'avg_motion',               # From motion_analysis
        'motion_variation',         # From motion_analysis
        'motion_energy',            # From motion_analysis
    ])

    # 11 Audio features extracted from Librosa analysis
    AUDIO_FEATURES: List[str] = field(default_factory=lambda: [
        'rms_mean',                 # From energy_analysis
        'rms_std',                  # From energy_analysis
        'loud_percentage',          # From energy_analysis
        'silence_ratio',            # From energy_analysis
        'zcr_mean',                 # From activity_analysis
        'is_speech',                # From activity_analysis
        'onset_rate',               # From event_analysis
        'spectral_centroid',        # From spectral_analysis
        'spectral_bandwidth',       # From spectral_analysis
        'harmonic_ratio',           # From spectral_analysis
        'tempo',                    # From rhythm_analysis
    ])

    # 5 Metadata features for viral prediction
    METADATA_FEATURES: List[str] = field(default_factory=lambda: [
        'log_views',
        'log_likes',
        'log_comments',
        'engagement_rate',
        'duration_normalized',
    ])

    # Content type labels for classification
    CONTENT_TYPES: List[str] = field(default_factory=lambda: [
        'reaction',
        'gameplay',
        'tutorial',
        'commentary',
        'highlight',
        'viral_moment',
        'chatting',
        'mixed_content'
    ])

    # This Method Takes Visual properties and turns them into ints for Machine Learning
    @property
    def num_visual_features(self) -> int:
        return len(self.VISUAL_FEATURES)

    # Same as method above but turns audio into ints
    @property
    def num_audio_features(self) -> int:
        return len(self.AUDIO_FEATURES)

    @property
    def num_base_features(self) -> int:
        """Features for content classification and clip approval (no metadata)."""
        return self.num_visual_features + self.num_audio_features  # 22

    @property
    def num_viral_features(self) -> int:
        """Features for viral prediction (includes metadata)."""
        return self.num_base_features + len(self.METADATA_FEATURES)  # 27

    @property
    def num_content_types(self) -> int:
        return len(self.CONTENT_TYPES)


# Global config instance - import this when you need feature info
FEATURE_CONFIG = FeatureConfig()


# ============================================================================
# SECTION 2: FEATURE EXTRACTOR
# Converts raw OpenCV/Librosa output to normalized feature vectors
# ============================================================================

class FeatureExtractor:
    """
    Extracts ML-ready features from your analyzer output.

    This is the bridge between your CV analyzers (tiktCV, youtCV, twitCV)
    and the PyTorch models.

    The feature order MUST be consistent between training and inference.

    This section turns numerical data from section one to a proper array.
    """

    def __init__(self, config: FeatureConfig = None):
        self.config = config or FEATURE_CONFIG

        # Normalization parameters (fitted during training)
        self.feature_means: Optional[np.ndarray] = None
        self.feature_stds: Optional[np.ndarray] = None
        self.is_fitted = False

    def extract_features(
        self,
        video_analysis: Dict[str, Any],
        audio_analysis: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None
    ) -> np.ndarray:

        # Safely extract nested dictionaries
        brightness = video_analysis.get('brightness_analysis', {})
        color = video_analysis.get('color_analysis', {})
        edge = video_analysis.get('edge_analysis', {})
        motion = video_analysis.get('motion_analysis', {})

        energy = audio_analysis.get('energy_analysis', {})
        activity = audio_analysis.get('activity_analysis', {})
        events = audio_analysis.get('event_analysis', {})
        spectral = audio_analysis.get('spectral_analysis', {})
        rhythm = audio_analysis.get('rhythm_analysis', {})

        # Build feature vector - ORDER MUST MATCH FEATURE_CONFIG
        features = np.array([
            # === VISUAL FEATURES (11) ===
            # brightness_analysis
            self._safe_normalize(brightness, 'mean', 128.0, 255.0),
            self._safe_normalize(brightness, 'std', 30.0, 100.0),
            self._safe_get(brightness, 'brightness_variation', 0.2),

            # color_analysis
            self._safe_normalize(color, 'avg_saturation', 100.0, 255.0),
            self._safe_get(color, 'avg_vibrancy', 0.3),
            self._safe_get(color, 'color_consistency', 0.5),

            # edge_analysis
            self._safe_get(edge, 'avg_density', 0.1),
            self._safe_normalize(edge, 'avg_intensity', 50.0, 150.0),

            # motion_analysis
            self._safe_normalize(motion, 'avg_motion', 5.0, 50.0),
            self._safe_normalize(motion, 'motion_variation', 2.0, 20.0),
            self._log_normalize(motion, 'total_motion_energy', 1000.0, 20.0),

            # === AUDIO FEATURES (11) ===
            # energy_analysis
            self._safe_get(energy, 'rms_mean', 0.1),
            self._safe_get(energy, 'rms_std', 0.05),
            self._safe_normalize(energy, 'loud_percentage', 30.0, 100.0),
            self._safe_get(energy, 'silence_ratio', 0.1),

            # activity_analysis
            self._safe_get(activity, 'zcr_mean', 0.05),
            float(self._safe_get(activity, 'is_predominantly_speech', False)),

            # event_analysis
            self._safe_normalize(events, 'onset_rate_per_second', 2.0, 10.0),

            # spectral_analysis
            self._safe_normalize(spectral, 'spectral_centroid_mean', 2000.0, 8000.0),
            self._safe_normalize(spectral, 'spectral_bandwidth_mean', 2000.0, 8000.0),
            self._safe_get(spectral, 'harmonic_ratio', 0.5),

            # rhythm_analysis
            self._safe_normalize(rhythm, 'estimated_tempo_bpm', 120.0, 200.0),

        ], dtype=np.float32)

        # Clean up any NaN or Inf values
        features = np.nan_to_num(features, nan=0.0, posinf=1.0, neginf=0.0)

        # Clip to reasonable range
        features = np.clip(features, -5.0, 5.0)

        return features

    def extract_metadata_features(self, metadata: Dict[str, Any]) -> np.ndarray:
        """
        Extract metadata features (5 features) for viral prediction.

        Args:
            metadata: Video metadata with view_count, like_count, etc.

        Returns:
            numpy array of shape (5,)
        """
        views = float(metadata.get('view_count', 0))
        likes = float(metadata.get('like_count', 0))
        comments = float(metadata.get('comment_count', 0))
        shares = float(metadata.get('share_count', 0))
        duration = float(metadata.get('duration', 60))

        # Calculate engagement rate
        engagement_rate = (likes + comments + shares) / max(views, 1)

        # Log-transform to handle large values, then normalize so everything has equal importance
        features = np.array([
            np.log1p(views) / 20.0,           # log_views normalized
            np.log1p(likes) / 15.0,           # log_likes normalized
            np.log1p(comments) / 10.0,        # log_comments normalized
            min(engagement_rate * 10, 1.0),   # engagement_rate capped
            min(duration / 600.0, 1.0),       # duration normalized (cap at 10 min)
        ], dtype=np.float32)

        return features

    def extract_viral_features(
        self,
        video_analysis: Dict[str, Any],
        audio_analysis: Dict[str, Any],
        metadata: Dict[str, Any]
    ) -> np.ndarray:
        """
        Extract all features (27 total) for viral prediction.

        Returns:
            numpy array of shape (27,) = 22 base + 5 metadata
        """
        base_features = self.extract_features(video_analysis, audio_analysis, metadata)
        meta_features = self.extract_metadata_features(metadata)

        return np.concatenate([base_features, meta_features])

    def _safe_get(self, d: Dict, key: str, default: float) -> float:
        """Safely get a value from dict."""
        val = d.get(key, default)
        if val is None:
            return float(default)
        try:
            return float(val)
        except (ValueError, TypeError):
            return float(default)

    # Normalization is important so ML doesn't think one data outweigh the other
    def _safe_normalize(self, d: Dict, key: str, default: float, max_val: float) -> float:
        """Get and normalize a value to 0-1 range."""
        val = self._safe_get(d, key, default)
        return min(val / max_val, 1.0)

    def _log_normalize(self, d: Dict, key: str, default: float, divisor: float) -> float:
        """Get, log-transform, and normalize a value."""
        val = self._safe_get(d, key, default)
        return np.log1p(val) / divisor

    # === Normalization fitting methods ===

    def fit(self, features_batch: np.ndarray):
        """
        Fit normalization parameters on training data.

        Args:
            features_batch: Training features of shape (n_samples, n_features)
        """
        self.feature_means = np.mean(features_batch, axis=0)
        self.feature_stds = np.std(features_batch, axis=0)
        # Avoid division by zero
        self.feature_stds[self.feature_stds < 1e-6] = 1.0
        self.is_fitted = True

    def transform(self, features: np.ndarray) -> np.ndarray:
        """Apply fitted normalization."""
        if not self.is_fitted:
            return features
        return (features - self.feature_means) / self.feature_stds

    def fit_transform(self, features_batch: np.ndarray) -> np.ndarray:
        """Fit and transform in one step."""
        self.fit(features_batch)
        return self.transform(features_batch)

    # === Persistence methods ===

    def save(self, path: str):
        """Save normalization parameters to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'means': self.feature_means,
                'stds': self.feature_stds,
                'is_fitted': self.is_fitted
            }, f)

    def load(self, path: str):
        """Load normalization parameters from disk."""
        if Path(path).exists():
            with open(path, 'rb') as f:
                data = pickle.load(f)
                self.feature_means = data['means']
                self.feature_stds = data['stds']
                self.is_fitted = data['is_fitted']


# ============================================================================
# SECTION 3: PYTORCH NEURAL NETWORKS
# Raw network architectures - no business logic here
# ============================================================================
    """
    Section 3 Takes the inputs from Section 2, and ends up making a
    prediction based off probability. It gives a numerical output
    """
class ContentClassifierNet(nn.Module):
    """
    Multi-class classifier for content type prediction.

    Input: 22 features (visual + audio)
    Output: 8 classes (reaction, gameplay, tutorial, etc.)
    """

    def __init__(self, input_size: int = 22, num_classes: int = 8):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ViralPredictorNet(nn.Module):
    """
    Regression network for viral score prediction.

    Input: 27 features (22 base + 5 metadata)
    Output: 1 value (viral score 0-10)
    """

    def __init__(self, input_size: int = 27):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 1),
            nn.Sigmoid()  # Output 0-1, then scale to 0-10
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) * 10.0  # Scale to 0-10


class ClipApprovalNet(nn.Module):
    """
    Binary classifier for clip approval prediction.

    Input: 22 features (visual + audio)
    Output: 2 classes (reject, approve)
    """

    def __init__(self, input_size: int = 22):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_size, 48),
            nn.BatchNorm1d(48),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(48, 24),
            nn.BatchNorm1d(24),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(24, 2)  # 2 classes: reject=0, approve=1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ============================================================================
# SECTION 4: CONTENT CLASSIFIER
# Production wrapper class - this is what mainProduction.py imports
# ============================================================================

class ContentClassifier:
    """
    Production-ready ML content classifier.

    This is the main class imported by mainProduction.py.
    It wraps the PyTorch models and provides easy-to-use methods.

    Usage:
        from ml_models import ContentClassifier

        classifier = ContentClassifier(models_dir="./models")

        # These methods are called by ClipSuggestionEngine
        content_type = classifier.predict_content_type(analysis_results)
        viral_score = classifier.calculate_viral_score(metadata, analysis)
    """

    def __init__(self, models_dir: str = "./models", device: Optional[str] = None):
        """
        Initialize the content classifier.

        Args:
            models_dir: Directory for saving/loading trained models
            device: 'cuda' or 'cpu' (auto-detect if None)
        """
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # Feature extractor
        self.feature_extractor = FeatureExtractor()

        # Content types (exposed for compatibility with mainProduction.py)
        self.content_types = FEATURE_CONFIG.CONTENT_TYPES

        # Initialize PyTorch networks
        self._init_networks()

        # Try to load pre-trained models
        self.is_trained = False
        self._try_load_models()

        print(f"✅ ContentClassifier initialized")
        print(f"   Device: {self.device}")
        print(f"   Models dir: {self.models_dir}")
        print(f"   Trained: {self.is_trained}")

    def _init_networks(self):
        """Initialize all neural networks."""
        self.content_net = ContentClassifierNet(
            input_size=FEATURE_CONFIG.num_base_features,
            num_classes=FEATURE_CONFIG.num_content_types
        ).to(self.device)

        self.viral_net = ViralPredictorNet(
            input_size=FEATURE_CONFIG.num_viral_features
        ).to(self.device)

        self.approval_net = ClipApprovalNet(
            input_size=FEATURE_CONFIG.num_base_features
        ).to(self.device)

        # Set to eval mode by default
        self.content_net.eval()
        self.viral_net.eval()
        self.approval_net.eval()

    def _try_load_models(self):
        """Attempt to load pre-trained models from disk."""
        try:
            content_path = self.models_dir / 'content_classifier.pth'
            viral_path = self.models_dir / 'viral_predictor.pth'
            approval_path = self.models_dir / 'clip_approval.pth'
            extractor_path = self.models_dir / 'feature_extractor.pkl'

            loaded_count = 0

            if content_path.exists():
                self.content_net.load_state_dict(
                    torch.load(content_path, map_location=self.device, weights_only=True)
                )
                loaded_count += 1

            if viral_path.exists():
                self.viral_net.load_state_dict(
                    torch.load(viral_path, map_location=self.device, weights_only=True)
                )
                loaded_count += 1

            if approval_path.exists():
                self.approval_net.load_state_dict(
                    torch.load(approval_path, map_location=self.device, weights_only=True)
                )
                loaded_count += 1

            if extractor_path.exists():
                self.feature_extractor.load(str(extractor_path))

            if loaded_count == 3:
                self.is_trained = True
                print(f"   ✅ Loaded all pre-trained models")
            elif loaded_count > 0:
                print(f"   ⚠️ Partially loaded models ({loaded_count}/3)")

        except Exception as e:
            print(f"   ⚠️ Could not load models: {e}")

    # ===========================================
    # MAIN PREDICTION METHODS (called by ClipSuggestionEngine)
    # ===========================================

    def predict_content_type(self, analysis_results: Dict[str, Any]) -> str:
        """
        Predict content type from analysis results.

        This method is called by ClipSuggestionEngine.generate_suggestions()

        Args:
            analysis_results: Dict containing:
                - 'metadata': video metadata
                - 'video_analysis': OpenCV output
                - 'audio_analysis': Librosa output

        Returns:
            Content type string (e.g., 'reaction', 'gameplay', 'tutorial')
        """
        # Extract features from analyzer output
        features = self.feature_extractor.extract_features(
            analysis_results.get('video_analysis', {}),
            analysis_results.get('audio_analysis', {}),
            analysis_results.get('metadata', {})
        )

        # Apply normalization if the extractor was fitted
        if self.feature_extractor.is_fitted:
            features = self.feature_extractor.transform(features)

        # Convert to tensor and predict
        x = torch.FloatTensor(features).unsqueeze(0).to(self.device)

        self.content_net.eval()
        with torch.no_grad():
            logits = self.content_net(x)
            probs = F.softmax(logits, dim=1)
            pred_idx = torch.argmax(probs, dim=1).item()

        return self.content_types[pred_idx]

    def calculate_viral_score(
        self,
        metadata: Dict[str, Any],
        analysis: Dict[str, Any]
    ) -> float:
        """
        Calculate viral potential score (0-10).

        This method is called by ClipSuggestionEngine.generate_suggestions()

        Args:
            metadata: Video metadata (views, likes, duration, etc.)
            analysis: Dict with 'video_analysis' and 'audio_analysis' keys

        Returns:
            Float between 0.0 and 10.0
        """
        # Extract all features (base + metadata)
        features = self.feature_extractor.extract_viral_features(
            analysis.get('video_analysis', {}),
            analysis.get('audio_analysis', {}),
            metadata
        )

        # Apply normalization to base features only
        if self.feature_extractor.is_fitted:
            base_features = features[:FEATURE_CONFIG.num_base_features]
            meta_features = features[FEATURE_CONFIG.num_base_features:]
            base_features = self.feature_extractor.transform(base_features)
            features = np.concatenate([base_features, meta_features])

        # Convert to tensor and predict
        x = torch.FloatTensor(features).unsqueeze(0).to(self.device)

        self.viral_net.eval()
        with torch.no_grad():
            score = self.viral_net(x).item()

        return float(np.clip(score, 0.0, 10.0))

    def predict_approval(
        self,
        video_analysis: Dict[str, Any],
        audio_analysis: Dict[str, Any]
    ) -> Tuple[bool, float]:
        """
        Predict if a clip should be approved.

        Args:
            video_analysis: OpenCV analysis output
            audio_analysis: Librosa analysis output

        Returns:
            Tuple of (approved: bool, confidence: float 0-1)
        """
        features = self.feature_extractor.extract_features(
            video_analysis, audio_analysis
        )

        if self.feature_extractor.is_fitted:
            features = self.feature_extractor.transform(features)

        x = torch.FloatTensor(features).unsqueeze(0).to(self.device)

        self.approval_net.eval()
        with torch.no_grad():
            logits = self.approval_net(x)
            probs = F.softmax(logits, dim=1)
            approved = probs[0, 1] > probs[0, 0]
            confidence = probs[0, 1].item() if approved else probs[0, 0].item()

        return bool(approved), float(confidence)

    def get_content_probabilities(
        self,
        video_analysis: Dict[str, Any],
        audio_analysis: Dict[str, Any]
    ) -> Dict[str, float]:
        """
        Get probabilities for all content types.

        Returns:
            Dict mapping content_type -> probability
        """
        features = self.feature_extractor.extract_features(
            video_analysis, audio_analysis
        )

        if self.feature_extractor.is_fitted:
            features = self.feature_extractor.transform(features)

        x = torch.FloatTensor(features).unsqueeze(0).to(self.device)

        self.content_net.eval()
        with torch.no_grad():
            logits = self.content_net(x)
            probs = F.softmax(logits, dim=1)[0].cpu().numpy()

        return {
            self.content_types[i]: float(probs[i])
            for i in range(len(self.content_types))
        }

    def get_features_for_storage(
        self,
        video_analysis: Dict[str, Any],
        audio_analysis: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Get extracted features formatted for database storage.

        Use this when saving clips or rejections to store the features
        for later ML training.

        Returns:
            Dict with 'visual_features' and 'audio_features' lists
        """
        features = self.feature_extractor.extract_features(
            video_analysis, audio_analysis
        )

        # Split into visual and audio
        num_visual = FEATURE_CONFIG.num_visual_features

        return {
            'visual_features': features[:num_visual].tolist(),
            'audio_features': features[num_visual:].tolist()
        }

    """
    These last two sections take ML numerical data and converts it to USER FRIENDLY data. Giving 
    a name to the numerical content it found as a probability, or giving a range of probability of clip
    becoming viral.
    """
    # ===========================================
    # MODEL PERSISTENCE
    # ===========================================

    def save_models(self):
        """Save all models to disk."""
        torch.save(
            self.content_net.state_dict(),
            self.models_dir / 'content_classifier.pth'
        )
        torch.save(
            self.viral_net.state_dict(),
            self.models_dir / 'viral_predictor.pth'
        )
        torch.save(
            self.approval_net.state_dict(),
            self.models_dir / 'clip_approval.pth'
        )
        self.feature_extractor.save(str(self.models_dir / 'feature_extractor.pkl'))

        print(f"💾 All models saved to {self.models_dir}")

    def load_models(self):
        """Explicitly load models from disk."""
        self._try_load_models()


# ============================================================================
# SECTION 5: CLIP SUGGESTION ENGINE
# ML-driven suggestion logic - this is what mainProduction.py imports
# ============================================================================

class ClipSuggestionEngine:
    """
    ML-driven clip suggestion engine.

    This replaces the rule-based ClipSuggestionEngine in mainProduction.py.

    Uses ML predictions to:
    1. Identify optimal clip segments
    2. Score viral potential
    3. Classify content type
    4. Generate intelligent suggestions

    Usage:
        from ml_models import ContentClassifier, ClipSuggestionEngine

        classifier = ContentClassifier()
        engine = ClipSuggestionEngine(classifier)

        suggestions = engine.generate_suggestions(
            metadata, video_analysis, audio_analysis, video_path
        )
    """

    def __init__(self, classifier: ContentClassifier):
        """
        Initialize with a ContentClassifier instance.

        Args:
            classifier: Trained ContentClassifier
        """
        self.classifier = classifier

    # ===========================================
    # WINDOWED RANKING  (preferred path)
    # Ranks pre-built candidate windows from BaseAnalyzer.build_windows.
    # Content-only scoring (no engagement leak) + within-video relative
    # scoring + non-maximum suppression + adjacent merge.
    # ===========================================

    @staticmethod
    def gate_presence(windows: List[Dict[str, Any]],
                      scene_changes: Optional[List[float]] = None,
                      drop_pct: float = 0.20) -> List[Dict[str, Any]]:
        """
        PRESENCE-UNION gate — decides which windows get rich analysis WITHOUT
        deciding importance. Keep a window if it shows ANY presence:
            speech  OR  a scene change  OR  motion above the video's low floor
            OR  audio energy above the low floor.
        Drop ONLY dead air (low on *everything*). This is the safe gate: quiet-but-
        real moments (awkward pauses, interviews, deadpan lines) survive to the
        sensors — the (eventually trained) ranker decides importance, not the gate.

        Floors are RELATIVE to this video (drop_pct percentile), so it adapts to
        each video instead of using fixed thresholds.
        """
        if not windows:
            return windows
        # Too few windows (short video, e.g. a TikTok) -> nothing to gate: the
        # whole short clip IS the candidate, and relative floors are meaningless
        # with so few samples. Keep them all.
        if len(windows) < 5:
            return windows
        scene_changes = scene_changes or []

        def motion(w):
            return float(w.get("video_analysis", {}).get("motion_analysis", {}).get("avg_motion", 0.0))

        def energy(w):
            return float(w.get("audio_analysis", {}).get("energy_analysis", {}).get("rms_mean", 0.0))

        def speech(w):
            return bool(w.get("audio_analysis", {}).get("activity_analysis", {}).get("is_predominantly_speech", False))

        motions = [motion(w) for w in windows]
        energies = [energy(w) for w in windows]
        m_floor = float(np.percentile(motions, drop_pct * 100)) if motions else 0.0
        e_floor = float(np.percentile(energies, drop_pct * 100)) if energies else 0.0

        kept = []
        for w in windows:
            scene = any(w["start_time"] <= sc < w["end_time"] for sc in scene_changes)
            alive = speech(w) or scene or motion(w) >= m_floor or energy(w) >= e_floor
            if alive:
                kept.append(w)
        return kept

    def rank_windows(
        self,
        windows: List[Dict[str, Any]],
        metadata: Dict[str, Any],
        video_path: Path,
        top_k: int = 10,
        overlap_threshold: float = 0.2,
        merge_adjacent: bool = False,
        max_clip_seconds: float = 90.0,
    ) -> List[Dict[str, Any]]:
        """
        Rank pre-built candidate windows into a clip worklist.

        Scoring is CONTENT-ONLY (no engagement metadata): a brand-new clip has no
        views/likes, so each window's strength comes from the content nets only
        (the approval net's clip-worthiness confidence). Windows are then scored
        RELATIVE to this video's own distribution (a window is "hot" only if it
        stands out *within this video*), de-duplicated via non-maximum
        suppression, optionally merged when several hot windows are adjacent, and
        the top_k returned -- each with real start_time/end_time for the clipper.
        """
        if not windows:
            return []

        scored: List[Dict[str, Any]] = []
        for w in windows:
            va = w.get("video_analysis", {})
            aa = w.get("audio_analysis", {})
            # Skip windows we couldn't fully analyze (e.g. too-short audio sliver).
            if not va or not aa:
                continue

            content_type = self.classifier.predict_content_type({
                "metadata": metadata, "video_analysis": va, "audio_analysis": aa
            })
            approved, confidence = self.classifier.predict_approval(va, aa)
            features = self.classifier.get_features_for_storage(va, aa)

            scored.append({
                "start_time": w["start_time"],
                "end_time": w["end_time"],
                "duration": w["duration"],
                "content_type": content_type,
                "raw_score": float(confidence),   # 0-1, content-only
                "ml_approved": bool(approved),
                "confidence": float(confidence),
                "suggested_title": metadata.get("title", "Clip")[:50],
                "video_path": str(video_path),
                "strategy": "windowed",
                "visual_features": features["visual_features"],
                "audio_features": features["audio_features"],
            })

        if not scored:
            return []

        # --- Relative scoring: compare each window against THIS video's own
        #     distribution (z-score -> mapped into 0-10). "Hot for this video". ---
        raw = np.array([s["raw_score"] for s in scored])
        mean, std = float(raw.mean()), float(raw.std())
        for s in scored:
            z = (s["raw_score"] - mean) / std if std > 1e-6 else 0.0
            s["viral_score"] = float(min(max((z + 3.0) / 6.0 * 10.0, 0.0), 10.0))
            s["reason"] = self._explain(s, z)

        # --- Non-maximum suppression: keep the best windows, dropping any that
        #     overlap an already-kept one. overlap_threshold is LOW (0.2) so the
        #     survivors are effectively DISTINCT, non-overlapping clips -- not a
        #     run of near-duplicates that a later merge could chain into one blob.
        scored.sort(key=lambda x: x["viral_score"], reverse=True)
        kept: List[Dict[str, Any]] = []
        for cand in scored:
            if all(self._overlap(cand, k) < overlap_threshold for k in kept):
                kept.append(cand)

        # --- Optional, LENGTH-CAPPED merge of adjacent hot windows. OFF by
        #     default: the old unbounded chain-merge fused every contiguous
        #     window into one segment-long blob (which also defeats
        #     cheap-filter-first downstream). When enabled, a merged clip can
        #     never exceed max_clip_seconds, so a blob is impossible.
        if merge_adjacent:
            kept = self._merge_adjacent(kept, max_clip_seconds=max_clip_seconds)

        kept.sort(key=lambda x: x["viral_score"], reverse=True)
        return kept[:top_k]

    @staticmethod
    def _overlap(a: Dict[str, Any], b: Dict[str, Any]) -> float:
        """Intersection-over-union of two time spans (0..1)."""
        s = max(a["start_time"], b["start_time"])
        e = min(a["end_time"], b["end_time"])
        inter = max(0.0, e - s)
        union = (a["end_time"] - a["start_time"]) + (b["end_time"] - b["start_time"]) - inter
        return inter / union if union > 0 else 0.0

    def _merge_adjacent(self, suggestions: List[Dict[str, Any]],
                        max_clip_seconds: float = 90.0,
                        gap_tolerance: float = 1.0) -> List[Dict[str, Any]]:
        """
        Fuse adjacent/overlapping kept windows into longer clips -- but ONLY while
        the result stays within max_clip_seconds. The length cap is the safety
        that makes a segment-long blob impossible: once a merged clip would exceed
        the cap, we stop and start a new clip instead of chaining further.
        """
        if not suggestions:
            return suggestions
        ordered = sorted(suggestions, key=lambda x: x["start_time"])
        merged = [dict(ordered[0])]
        for cur in ordered[1:]:
            last = merged[-1]
            adjacent = cur["start_time"] <= last["end_time"] + gap_tolerance
            fused_len = max(last["end_time"], cur["end_time"]) - last["start_time"]
            if adjacent and fused_len <= max_clip_seconds:
                stronger = cur if cur["viral_score"] > last["viral_score"] else last
                last["end_time"] = max(last["end_time"], cur["end_time"])
                last["duration"] = last["end_time"] - last["start_time"]
                last["viral_score"] = stronger["viral_score"]
                last["confidence"] = stronger["confidence"]
                last["content_type"] = stronger["content_type"]
                last["ml_approved"] = last["ml_approved"] or cur["ml_approved"]
                last["reason"] = stronger.get("reason", last.get("reason", ""))
            else:
                merged.append(dict(cur))
        return merged

    @staticmethod
    def _explain(s: Dict[str, Any], z: float) -> str:
        rel = ("well above" if z >= 1.0 else
               "above" if z > 0 else
               "below" if z > -1 else "well below")
        return (f"{s['content_type']} moment, {rel} this video's average "
                f"(clip-worthiness {s['confidence']:.0%})")

    # ------------------------------------------------------------------
    # Pass 2: refine the shortlist's ranking using Whisper transcripts.
    # ------------------------------------------------------------------
    def enrich_with_transcripts(
        self,
        suggestions: List[Dict[str, Any]],
        transcript_key: str = "transcript",
        max_nudge: float = 1.5,
    ) -> List[Dict[str, Any]]:
        """
        Two-pass ranking, Pass 2: let the WORDS refine the content-only ranking.

        rank_windows (Pass 1) ranks every window on cheap content features and
        returns the shortlist. The Transcriber then transcribes only that shortlist
        and attaches a speech-feature dict under suggestion[transcript_key]. This
        method converts those words into a BOUNDED, RELATIVE adjustment to
        viral_score and re-sorts:

          - relative: each window's speech signal is z-scored against the
            SHORTLIST's own distribution (consistent with "hot for this video").
          - bounded: capped at +/- max_nudge points, so words refine but never
            dominate the content score. The speech path is an untrained heuristic
            until Step 5, and some viral moments are action (no words), so we do
            NOT overtrust speech.

        The raw speech features are also carried onto each suggestion so Step 5
        training can fold them into the net input later. If nothing was
        transcribed, this is a no-op.
        """
        if not suggestions:
            return suggestions

        # Default to a blank no-speech dict where a transcript is absent.
        feats = [s.get(transcript_key) or {} for s in suggestions]

        # No speech anywhere -> nothing to refine.
        if not any(f.get("has_speech") for f in feats):
            return suggestions

        # Per-window component signals (heuristic, tunable).
        density = np.array([float(f.get("words_per_second", 0.0)) for f in feats])
        emphasis = np.array([float(f.get("question_count", 0)) +
                             float(f.get("exclamation_count", 0)) for f in feats])
        variety = np.array([float(f.get("unique_word_ratio", 0.0)) for f in feats])

        def _z(arr: np.ndarray) -> np.ndarray:
            m, sd = float(arr.mean()), float(arr.std())
            return (arr - m) / sd if sd > 1e-6 else np.zeros_like(arr)

        # Weighted blend of relative component z-scores (~unit scale after /2.5).
        combined = (1.0 * _z(density) + 1.0 * _z(emphasis) + 0.5 * _z(variety)) / 2.5

        for s, f, c in zip(suggestions, feats, combined):
            nudge = float(min(max(float(c), -1.0), 1.0) * max_nudge)
            base = float(s.get("viral_score", 0.0))
            s["content_score"] = base          # keep the content-only score visible
            s["speech_nudge"] = nudge
            s["viral_score"] = float(min(max(base + nudge, 0.0), 10.0))
            # Carry speech features forward (display + Step 5 training).
            s["has_speech"] = bool(f.get("has_speech", False))
            s["word_count"] = int(f.get("word_count", 0))
            s["words_per_second"] = float(f.get("words_per_second", 0.0))
            s["reason"] = self._append_speech_reason(s.get("reason", ""), f, nudge)

        suggestions.sort(key=lambda x: x["viral_score"], reverse=True)
        return suggestions

    @staticmethod
    def _append_speech_reason(reason: str, feats: Dict[str, Any], nudge: float) -> str:
        if not feats.get("has_speech"):
            note = "no speech"
        else:
            bits = [f"{feats.get('word_count', 0)} words"]
            if feats.get("question_count") or feats.get("exclamation_count"):
                bits.append("with hooks")
            note = ", ".join(bits)
        direction = ("boosted by speech" if nudge > 0.05 else
                     "lowered (weak speech)" if nudge < -0.05 else
                     "speech neutral")
        return f"{reason}; {direction} ({note})"

    def generate_suggestions(
        self,
        metadata: Dict[str, Any],
        video_analysis: Dict[str, Any],
        audio_analysis: Dict[str, Any],
        video_path: Path
    ) -> List[Dict[str, Any]]:
        """
        Generate clip suggestions using ML analysis.

        This is the main method called by ProductionAnalyzer.

        Args:
            metadata: Video metadata
            video_analysis: OpenCV analysis results
            audio_analysis: Librosa analysis results
            video_path: Path to video file

        Returns:
            List of suggestion dicts, sorted by viral_score (highest first)

            Each suggestion contains:
            {
                'start_time': int,
                'end_time': int,
                'duration': int,
                'content_type': str,
                'viral_score': float,
                'confidence': float,
                'suggested_title': str,
                'reason': str,
                'video_path': str,
                'strategy': str
            }
        """
        # Package analysis for classifier
        combined_analysis = {
            'metadata': metadata,
            'video_analysis': video_analysis,
            'audio_analysis': audio_analysis
        }

        # Get ML predictions
        content_type = self.classifier.predict_content_type(combined_analysis)
        viral_score = self.classifier.calculate_viral_score(metadata, combined_analysis)
        ml_approved, ml_confidence = self.classifier.predict_approval(
            video_analysis, audio_analysis
        )

        # Extract features for storage
        features_for_storage = self.classifier.get_features_for_storage(
            video_analysis, audio_analysis
        )

        duration = metadata.get('duration', 0)
        suggestions = []

        # Run each suggestion strategy
        strategies = [
            self._strategy_full_video,
            self._strategy_opening_hook,
            self._strategy_peak_moment,
            self._strategy_content_specific,
            self._strategy_high_motion,
            self._strategy_audio_energy,
        ]

        for strategy in strategies:
            try:
                strategy_suggestions = strategy(
                    metadata=metadata,
                    video_analysis=video_analysis,
                    audio_analysis=audio_analysis,
                    video_path=video_path,
                    content_type=content_type,
                    viral_score=viral_score,
                    ml_approved=ml_approved,
                    ml_confidence=ml_confidence,
                    features=features_for_storage
                )
                suggestions.extend(strategy_suggestions)
            except Exception as e:
                print(f"⚠️ Strategy {strategy.__name__} failed: {e}")

        # Remove duplicates (same start/end time)
        seen = set()
        unique_suggestions = []
        for s in suggestions:
            key = (s['start_time'], s['end_time'])
            if key not in seen:
                seen.add(key)
                unique_suggestions.append(s)

        # Sort by viral score (highest first)
        unique_suggestions.sort(key=lambda x: x['viral_score'], reverse=True)

        # Return top 10
        return unique_suggestions[:10]

    # ===========================================
    # SUGGESTION STRATEGIES
    # ===========================================

    def _strategy_full_video(self, **kwargs) -> List[Dict]:
        """Suggest full video if short and high score."""
        metadata = kwargs['metadata']
        viral_score = kwargs['viral_score']
        content_type = kwargs['content_type']
        video_path = kwargs['video_path']
        ml_approved = kwargs['ml_approved']
        ml_confidence = kwargs['ml_confidence']
        features = kwargs['features']

        duration = metadata.get('duration', 0)
        suggestions = []

        # Short video with high viral potential
        if duration <= 90 and viral_score >= 6.5 and ml_approved:
            suggestions.append({
                'start_time': 0,
                'end_time': duration,
                'duration': duration,
                'content_type': content_type,
                'viral_score': viral_score,
                'confidence': ml_confidence,
                'suggested_title': metadata.get('title', 'Clip')[:50],
                'reason': f'Short video ({duration}s) with high viral potential ({viral_score:.1f}/10)',
                'video_path': str(video_path),
                'strategy': 'full_video',
                'visual_features': features['visual_features'],
                'audio_features': features['audio_features']
            })

        return suggestions

    def _strategy_opening_hook(self, **kwargs) -> List[Dict]:
        """First 15-30 seconds as hook."""
        metadata = kwargs['metadata']
        viral_score = kwargs['viral_score']
        content_type = kwargs['content_type']
        video_path = kwargs['video_path']
        ml_confidence = kwargs['ml_confidence']
        features = kwargs['features']

        duration = metadata.get('duration', 0)
        suggestions = []

        if duration > 30:
            hook_duration = min(30, max(15, duration // 4))
            hook_score = viral_score * 0.95

            suggestions.append({
                'start_time': 0,
                'end_time': hook_duration,
                'duration': hook_duration,
                'content_type': content_type,
                'viral_score': hook_score,
                'confidence': ml_confidence * 0.9,
                'suggested_title': f"Opening - {metadata.get('title', 'Clip')[:35]}",
                'reason': 'Opening segment captures immediate attention',
                'video_path': str(video_path),
                'strategy': 'opening_hook',
                'visual_features': features['visual_features'],
                'audio_features': features['audio_features']
            })

        return suggestions

    def _strategy_peak_moment(self, **kwargs) -> List[Dict]:
        """Middle section often has peak moments."""
        metadata = kwargs['metadata']
        video_analysis = kwargs['video_analysis']
        viral_score = kwargs['viral_score']
        content_type = kwargs['content_type']
        video_path = kwargs['video_path']
        features = kwargs['features']

        duration = metadata.get('duration', 0)
        suggestions = []

        if duration > 120:
            mid = duration // 2
            segment_length = min(45, duration // 4)

            motion = video_analysis.get('motion_analysis', {})
            motion_burstiness = motion.get('motion_burstiness', 1.0)

            # Boost score based on motion variance
            peak_score = viral_score * min(0.9 + (motion_burstiness * 0.03), 1.0)

            suggestions.append({
                'start_time': max(0, mid - segment_length // 2),
                'end_time': min(duration, mid + segment_length // 2),
                'duration': segment_length,
                'content_type': content_type,
                'viral_score': peak_score,
                'confidence': 0.75,
                'suggested_title': 'Peak Moment',
                'reason': 'Middle segment often contains peak engagement',
                'video_path': str(video_path),
                'strategy': 'peak_moment',
                'visual_features': features['visual_features'],
                'audio_features': features['audio_features']
            })

        return suggestions

    def _strategy_content_specific(self, **kwargs) -> List[Dict]:
        """Content-type specific suggestions."""
        metadata = kwargs['metadata']
        viral_score = kwargs['viral_score']
        content_type = kwargs['content_type']
        video_path = kwargs['video_path']
        features = kwargs['features']

        duration = metadata.get('duration', 0)
        suggestions = []

        if content_type == 'reaction' and duration > 60:
            suggestions.append({
                'start_time': 0,
                'end_time': min(60, duration),
                'duration': min(60, duration),
                'content_type': 'reaction',
                'viral_score': viral_score * 0.95,
                'confidence': 0.88,
                'suggested_title': 'Initial Reaction',
                'reason': 'First reactions are most engaging',
                'video_path': str(video_path),
                'strategy': 'content_reaction',
                'visual_features': features['visual_features'],
                'audio_features': features['audio_features']
            })

        elif content_type == 'gameplay' and duration > 45:
            suggestions.append({
                'start_time': 0,
                'end_time': min(45, duration),
                'duration': min(45, duration),
                'content_type': 'gameplay',
                'viral_score': viral_score * 0.9,
                'confidence': 0.82,
                'suggested_title': 'Gameplay Highlight',
                'reason': 'Short gameplay clips perform well',
                'video_path': str(video_path),
                'strategy': 'content_gameplay',
                'visual_features': features['visual_features'],
                'audio_features': features['audio_features']
            })

        elif content_type == 'tutorial' and duration > 90:
            start = duration // 4
            suggestions.append({
                'start_time': start,
                'end_time': min(start + 60, duration),
                'duration': min(60, duration - start),
                'content_type': 'tutorial',
                'viral_score': viral_score * 0.85,
                'confidence': 0.78,
                'suggested_title': 'Key Explanation',
                'reason': 'Core tutorial content after intro',
                'video_path': str(video_path),
                'strategy': 'content_tutorial',
                'visual_features': features['visual_features'],
                'audio_features': features['audio_features']
            })

        elif content_type == 'commentary' and duration > 60:
            mid = duration // 2
            suggestions.append({
                'start_time': max(0, mid - 30),
                'end_time': min(duration, mid + 30),
                'duration': 60,
                'content_type': 'commentary',
                'viral_score': viral_score * 0.88,
                'confidence': 0.75,
                'suggested_title': 'Key Commentary',
                'reason': 'Mid-video often has best quotes',
                'video_path': str(video_path),
                'strategy': 'content_commentary',
                'visual_features': features['visual_features'],
                'audio_features': features['audio_features']
            })

        return suggestions

    def _strategy_high_motion(self, **kwargs) -> List[Dict]:
        """High motion segments for action content."""
        metadata = kwargs['metadata']
        video_analysis = kwargs['video_analysis']
        viral_score = kwargs['viral_score']
        content_type = kwargs['content_type']
        video_path = kwargs['video_path']
        features = kwargs['features']

        duration = metadata.get('duration', 0)
        motion = video_analysis.get('motion_analysis', {})

        suggestions = []

        avg_motion = motion.get('avg_motion', 0)

        # High motion content
        if avg_motion > 8.0 and duration > 30:
            boost = min(0.15, avg_motion / 100)

            suggestions.append({
                'start_time': 0,
                'end_time': min(45, duration),
                'duration': min(45, duration),
                'content_type': content_type,
                'viral_score': min(viral_score * (1 + boost), 10.0),
                'confidence': 0.85,
                'suggested_title': 'High Action',
                'reason': f'High motion detected ({avg_motion:.1f})',
                'video_path': str(video_path),
                'strategy': 'high_motion',
                'visual_features': features['visual_features'],
                'audio_features': features['audio_features']
            })

        return suggestions

    def _strategy_audio_energy(self, **kwargs) -> List[Dict]:
        """Audio-based suggestions (loud moments, energy)."""
        metadata = kwargs['metadata']
        audio_analysis = kwargs['audio_analysis']
        viral_score = kwargs['viral_score']
        content_type = kwargs['content_type']
        video_path = kwargs['video_path']
        features = kwargs['features']

        duration = metadata.get('duration', 0)
        energy = audio_analysis.get('energy_analysis', {})
        rhythm = audio_analysis.get('rhythm_analysis', {})

        suggestions = []

        loud_percentage = energy.get('loud_percentage', 0)
        tempo = rhythm.get('estimated_tempo_bpm', 0)

        # High energy audio
        if loud_percentage > 40 and tempo > 100 and duration > 30:
            suggestions.append({
                'start_time': 0,
                'end_time': min(30, duration),
                'duration': min(30, duration),
                'content_type': content_type,
                'viral_score': viral_score * 0.92,
                'confidence': 0.80,
                'suggested_title': 'High Energy',
                'reason': f'High audio energy ({loud_percentage:.0f}% loud, {tempo:.0f} BPM)',
                'video_path': str(video_path),
                'strategy': 'audio_energy',
                'visual_features': features['visual_features'],
                'audio_features': features['audio_features']
            })

        return suggestions


# ============================================================================
# SECTION 6: SYNTHETIC DATA GENERATOR
# For testing before you have real training data
# ============================================================================

class SyntheticDataGenerator:
    """
    Generate synthetic training data for testing the ML pipeline.

    Use this to verify your models work before collecting real data.
    """

    def __init__(self, config: FeatureConfig = None):
        self.config = config or FEATURE_CONFIG

    def generate_classification_data(
        self,
        n_samples: int = 1000
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic data for content classification.

        Returns:
            X: Features of shape (n_samples, 22)
            y: Labels of shape (n_samples,) with values 0-7
        """
        n_classes = self.config.num_content_types
        samples_per_class = n_samples // n_classes

        features_list = []
        labels_list = []

        for class_idx in range(n_classes):
            # Base random features
            features = np.random.randn(
                samples_per_class,
                self.config.num_base_features
            ).astype(np.float32) * 0.3

            # Add class-specific patterns
            if class_idx == 0:  # reaction
                features[:, 8] += 0.8   # high motion
                features[:, 14] += 0.5  # loud
            elif class_idx == 1:  # gameplay
                features[:, 8] += 1.2   # very high motion
                features[:, 20] += 0.6  # fast tempo
            elif class_idx == 2:  # tutorial
                features[:, 8] -= 0.3   # low motion
                features[:, 15] += 0.8  # speech
            elif class_idx == 3:  # commentary
                features[:, 15] += 1.0  # lots of speech
                features[:, 8] -= 0.5   # low motion
            elif class_idx == 4:  # highlight
                features[:, 8] += 0.6   # medium-high motion
                features[:, 12] += 0.4  # loud
            elif class_idx == 5:  # viral_moment
                features[:, 8] += 0.9   # high motion
                features[:, 12] += 0.6  # loud
            elif class_idx == 6:  # chatting
                features[:, 15] += 0.7  # speech
                features[:, 8] -= 0.4   # low motion
            # class 7 (mixed_content) stays random

            features_list.append(features)
            labels_list.extend([class_idx] * samples_per_class)

        X = np.vstack(features_list)
        y = np.array(labels_list)

        # Shuffle
        indices = np.random.permutation(len(y))
        return X[indices], y[indices]

    def generate_viral_data(
        self,
        n_samples: int = 1000
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic data for viral score prediction.

        Returns:
            X: Features of shape (n_samples, 27)
            y: Scores of shape (n_samples,) with values 0-10
        """
        X = np.random.randn(
            n_samples,
            self.config.num_viral_features
        ).astype(np.float32) * 0.3

        # Score based on features (simplified model)
        y = (
            4.0 +                    # base score
            X[:, 8] * 1.5 +          # motion contribution
            X[:, 22] * 2.5 +         # views contribution (metadata)
            X[:, 23] * 1.5 +         # likes contribution
            X[:, 12] * 0.8 +         # loud_percentage
            np.random.randn(n_samples) * 0.8  # noise
        )

        y = np.clip(y, 0, 10).astype(np.float32)

        return X, y

    def generate_approval_data(
        self,
        n_samples: int = 1000,
        approval_rate: float = 0.6
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic data for clip approval prediction.

        Returns:
            X: Features of shape (n_samples, 22)
            y: Labels of shape (n_samples,) with values 0 or 1
        """
        n_approved = int(n_samples * approval_rate)
        n_rejected = n_samples - n_approved

        # Approved clips: higher motion, better audio
        approved = np.random.randn(
            n_approved,
            self.config.num_base_features
        ).astype(np.float32) * 0.3
        approved[:, 8] += 0.5   # motion
        approved[:, 12] += 0.3  # loud_percentage
        approved[:, 4] += 0.2   # vibrancy

        # Rejected clips: lower quality signals
        rejected = np.random.randn(
            n_rejected,
            self.config.num_base_features
        ).astype(np.float32) * 0.3
        rejected[:, 8] -= 0.3   # low motion
        rejected[:, 13] += 0.4  # high silence

        X = np.vstack([approved, rejected])
        y = np.array([1] * n_approved + [0] * n_rejected)

        # Shuffle
        indices = np.random.permutation(n_samples)
        return X[indices], y[indices]


# ============================================================================
# SECTION 7: MODEL TRAINER
# Training utilities for all models
# ============================================================================

class ModelTrainer:
    """
    Training utilities for the ML models.

    Usage:
        trainer = ModelTrainer()

        # Train content classifier
        history = trainer.train_classifier(
            model, X_train, y_train, epochs=50
        )

        # Train viral predictor
        history = trainer.train_regressor(
            model, X_train, y_train, epochs=50
        )
    """

    def __init__(self, device: Optional[str] = None):
        self.device = torch.device(
            device or ('cuda' if torch.cuda.is_available() else 'cpu')
        )

    def train_classifier(
        self,
        model: nn.Module,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 50,
        batch_size: int = 32,
        lr: float = 0.001
    ) -> Dict[str, List[float]]:
        """
        Train a classification model (content or approval).

        Returns:
            History dict with 'loss', 'accuracy' (and 'val_loss', 'val_accuracy' if validation provided)
        """
        model.to(self.device)
        model.train()

        # Create data loader
        dataset = torch.utils.data.TensorDataset(
            torch.FloatTensor(X_train),
            torch.LongTensor(y_train)
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # Optimizer and loss
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5
        )
        criterion = nn.CrossEntropyLoss()

        history = {'loss': [], 'accuracy': []}
        if X_val is not None:
            history['val_loss'] = []
            history['val_accuracy'] = []

        for epoch in range(epochs):
            model.train()
            total_loss = 0
            correct = 0
            total = 0

            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                optimizer.zero_grad()
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += y_batch.size(0)
                correct += predicted.eq(y_batch).sum().item()

            avg_loss = total_loss / len(loader)
            accuracy = correct / total

            history['loss'].append(avg_loss)
            history['accuracy'].append(accuracy)

            # Validation
            if X_val is not None:
                val_loss, val_acc = self._evaluate_classifier(
                    model, X_val, y_val, criterion
                )
                history['val_loss'].append(val_loss)
                history['val_accuracy'].append(val_acc)
                scheduler.step(val_loss)

                if (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs} | "
                          f"Loss: {avg_loss:.4f} Acc: {accuracy:.4f} | "
                          f"Val Loss: {val_loss:.4f} Val Acc: {val_acc:.4f}")
            else:
                scheduler.step(avg_loss)
                if (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} Acc: {accuracy:.4f}")

        return history

    def train_regressor(
        self,
        model: nn.Module,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 50,
        batch_size: int = 32,
        lr: float = 0.001
    ) -> Dict[str, List[float]]:
        """
        Train a regression model (viral predictor).

        Returns:
            History dict with 'loss' (and 'val_loss' if validation provided)
        """
        model.to(self.device)
        model.train()

        dataset = torch.utils.data.TensorDataset(
            torch.FloatTensor(X_train),
            torch.FloatTensor(y_train).view(-1, 1)
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5
        )
        criterion = nn.MSELoss()

        history = {'loss': []}
        if X_val is not None:
            history['val_loss'] = []

        for epoch in range(epochs):
            model.train()
            total_loss = 0

            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                optimizer.zero_grad()
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(loader)
            history['loss'].append(avg_loss)

            if X_val is not None:
                val_loss = self._evaluate_regressor(model, X_val, y_val, criterion)
                history['val_loss'].append(val_loss)
                scheduler.step(val_loss)

                if (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f}")
            else:
                scheduler.step(avg_loss)
                if (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")

        return history

    def _evaluate_classifier(
        self,
        model: nn.Module,
        X: np.ndarray,
        y: np.ndarray,
        criterion: nn.Module
    ) -> Tuple[float, float]:
        """Evaluate classification model."""
        model.eval()

        X_tensor = torch.FloatTensor(X).to(self.device)
        y_tensor = torch.LongTensor(y).to(self.device)

        with torch.no_grad():
            outputs = model(X_tensor)
            loss = criterion(outputs, y_tensor).item()
            _, predicted = outputs.max(1)
            accuracy = predicted.eq(y_tensor).sum().item() / len(y)

        return loss, accuracy

    def _evaluate_regressor(
        self,
        model: nn.Module,
        X: np.ndarray,
        y: np.ndarray,
        criterion: nn.Module
    ) -> float:
        """Evaluate regression model."""
        model.eval()

        X_tensor = torch.FloatTensor(X).to(self.device)
        y_tensor = torch.FloatTensor(y).view(-1, 1).to(self.device)

        with torch.no_grad():
            outputs = model(X_tensor)
            loss = criterion(outputs, y_tensor).item()

        return loss


# ============================================================================
# CONVENIENCE FUNCTION
# ============================================================================

def create_classifier(models_dir: str = "./models") -> ContentClassifier:
    """
    Factory function to create a ContentClassifier.

    Usage:
        from ml_models import create_classifier, ClipSuggestionEngine

        classifier = create_classifier("./models")
        engine = ClipSuggestionEngine(classifier)
    """
    return ContentClassifier(models_dir=models_dir)


# ============================================================================
# MAIN - Quick test when run directly
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("ML Models - Quick Test")
    print("=" * 60)

    # Test config
    print(f"\n📊 Feature Configuration:")
    print(f"   Visual features: {FEATURE_CONFIG.num_visual_features}")
    print(f"   Audio features: {FEATURE_CONFIG.num_audio_features}")
    print(f"   Base features: {FEATURE_CONFIG.num_base_features}")
    print(f"   Viral features: {FEATURE_CONFIG.num_viral_features}")
    print(f"   Content types: {FEATURE_CONFIG.num_content_types}")

    # Test feature extractor
    print(f"\n🔧 Testing FeatureExtractor...")
    extractor = FeatureExtractor()

    mock_video = {
        'brightness_analysis': {'mean': 128, 'std': 30, 'brightness_variation': 0.2},
        'color_analysis': {'avg_saturation': 100, 'avg_vibrancy': 0.3, 'color_consistency': 0.5},
        'edge_analysis': {'avg_density': 0.1, 'avg_intensity': 50},
        'motion_analysis': {'avg_motion': 10, 'motion_variation': 5, 'total_motion_energy': 5000}
    }

    mock_audio = {
        'energy_analysis': {'rms_mean': 0.1, 'rms_std': 0.05, 'loud_percentage': 30, 'silence_ratio': 0.1},
        'activity_analysis': {'zcr_mean': 0.05, 'is_predominantly_speech': True},
        'event_analysis': {'onset_rate_per_second': 2},
        'spectral_analysis': {'spectral_centroid_mean': 2000, 'spectral_bandwidth_mean': 2000, 'harmonic_ratio': 0.6},
        'rhythm_analysis': {'estimated_tempo_bpm': 120}
    }

    features = extractor.extract_features(mock_video, mock_audio)
    print(f"   Extracted {len(features)} features")
    print(f"   Range: [{features.min():.3f}, {features.max():.3f}]")

    # Test classifier
    print(f"\n🤖 Testing ContentClassifier...")
    classifier = ContentClassifier(models_dir="./test_models")

    analysis = {
        'metadata': {'view_count': 10000, 'like_count': 500, 'duration': 60},
        'video_analysis': mock_video,
        'audio_analysis': mock_audio
    }

    content_type = classifier.predict_content_type(analysis)
    viral_score = classifier.calculate_viral_score(analysis['metadata'], analysis)

    print(f"   Content type: {content_type}")
    print(f"   Viral score: {viral_score:.2f}/10")

    # Test suggestion engine
    print(f"\n💡 Testing ClipSuggestionEngine...")
    engine = ClipSuggestionEngine(classifier)

    suggestions = engine.generate_suggestions(
        metadata={'title': 'Test Video', 'duration': 120, 'view_count': 10000},
        video_analysis=mock_video,
        audio_analysis=mock_audio,
        video_path=Path("./test.mp4")
    )

    print(f"   Generated {len(suggestions)} suggestions")

    print("\n✅ All tests passed!")

def build_fingerprint(suggestion: dict) -> dict:
    """
    Consolidate ALL of a clip's signals into one uniform record — the canonical
    representation used for (a) ML input once the net widens at Phase 4, (b) DB
    storage, (c) audiovisual similarity / cross-reference.

    Numeric features are prefixed 'f_' (the learnable vector). Missing signals
    (e.g. visual runs only on the top-K, so lower clips lack it) default to
    neutral 0.0 so EVERY clip has the same schema. Raw text is kept separately for
    keyword/similarity use. The existing cheap aggregate vectors (the 22 OpenCV+
    librosa features) ride along under cheap_*_features.
    """
    s = suggestion
    tr = s.get("transcript") or {}
    vis = s.get("visual") or {}
    face = vis.get("face") or {}
    pose = vis.get("pose") or {}
    text = vis.get("text") or {}
    expr = face.get("expression") or {}

    fp = {
        # --- identity / context ---
        "start_time": s.get("start_time"),
        "end_time": s.get("end_time"),
        "duration": s.get("duration"),
        "content_type": s.get("content_type"),
        "content_score": s.get("content_score", s.get("viral_score")),
        "viral_score": s.get("viral_score"),

        # --- learnable numeric vector (f_*) ---
        # speech (Whisper)
        "f_has_speech": float(bool(tr.get("has_speech"))),
        "f_word_count": float(tr.get("word_count", 0)),
        "f_words_per_sec": float(tr.get("words_per_second", 0.0)),
        "f_questions": float(tr.get("question_count", 0)),
        "f_exclamations": float(tr.get("exclamation_count", 0)),
        "f_unique_word_ratio": float(tr.get("unique_word_ratio", 0.0)),
        # face / expression
        "f_face_present": float(bool(face.get("has_faces"))),
        "f_face_count": float(face.get("max_faces", 0)),
        "f_reaction_intensity": float(face.get("reaction_intensity", 0.0)),
        "f_smile": float(expr.get("smile", 0.0)),
        "f_mouth_open": float(expr.get("mouth_open", 0.0)),
        "f_eye_wide": float(expr.get("eye_wide", 0.0)),
        "f_brow_down": float(expr.get("brow_down", 0.0)),
        "f_brow_up": float(expr.get("brow_up", 0.0)),
        # pose / body
        "f_person_present": float(bool(pose.get("has_person"))),
        "f_person_count": float(pose.get("max_persons", 0)),
        "f_body_activity": float(pose.get("body_activity", 0.0)),
        "f_upper_body": float(pose.get("upper_body_activity", 0.0)),
        "f_lower_body": float(pose.get("lower_body_activity", 0.0)),
        "f_vertical_motion": float(pose.get("vertical_motion", 0.0)),
        "f_burstiness": float(pose.get("burstiness", 0.0)),
        # on-screen text (OCR)
        "f_has_text": float(bool(text.get("has_text"))),
        "f_text_boxes": float(text.get("avg_text_boxes", 0.0)),
        "f_text_area": float(text.get("text_area_frac", 0.0)),
        # Twitch chat (real chat data) — velocity is a top viral signal
        "f_chat_present": float(bool((s.get("chat") or {}).get("chat_present"))),
        "f_chat_msg_rate": float((s.get("chat") or {}).get("chat_msg_rate", 0.0)),
        "f_chat_hype_ratio": float((s.get("chat") or {}).get("chat_hype_ratio", 0.0)),
        "f_chat_chatters": float((s.get("chat") or {}).get("chat_unique_chatters", 0)),

        # --- location (where it happens, normalized 0..1) ---
        "f_face_x": face.get("face_x"), "f_face_y": face.get("face_y"),
        "f_person_x": pose.get("person_x"), "f_person_y": pose.get("person_y"),

        # --- raw text (keywords + audiovisual similarity, not a net input) ---
        "transcript_text": tr.get("transcript", ""),
        "ocr_text": text.get("text", ""),
    }
    # The existing cheap aggregate vectors (22 OpenCV+librosa features), if present.
    if s.get("visual_features"):
        fp["cheap_visual_features"] = s["visual_features"]
    if s.get("audio_features"):
        fp["cheap_audio_features"] = s["audio_features"]
    return fp


# Fixed feature order = the 32-dim similarity vector (Clip.fingerprint_vector).
# Order is STABLE so vectors are comparable across all clips; if you change it,
# you must re-embed existing clips.
FINGERPRINT_FEATURE_KEYS = [
    "f_has_speech", "f_word_count", "f_words_per_sec", "f_questions",
    "f_exclamations", "f_unique_word_ratio",
    "f_face_present", "f_face_count", "f_reaction_intensity", "f_smile",
    "f_mouth_open", "f_eye_wide", "f_brow_down", "f_brow_up",
    "f_person_present", "f_person_count", "f_body_activity", "f_upper_body",
    "f_lower_body", "f_vertical_motion", "f_burstiness",
    "f_has_text", "f_text_boxes", "f_text_area",
    "f_face_x", "f_face_y", "f_person_x", "f_person_y",
    "f_chat_present", "f_chat_msg_rate", "f_chat_hype_ratio", "f_chat_chatters",
]


def fingerprint_to_vector(fp: dict) -> list:
    """Flatten a fingerprint into the fixed-order numeric vector for pgvector.
    None (e.g. absent face location) -> 0.0, so every clip yields a uniform
    32-float vector usable for nearest-neighbor similarity."""
    return [float(fp.get(k) or 0.0) for k in FINGERPRINT_FEATURE_KEYS]


# ============================================================================
# M1: MODEL INPUT/LABEL CONTRACT + ClipRanker
# Connects the net to the REAL 32-dim fingerprint (+ source/baseline context),
# normalized. Order is FIXED (the net learns positions); changing it = a new
# model version. Untrained here — trained in M2/M4. Does NOT touch the working
# heuristic ranking; it only activates for ordering once a trained model loads.
# ============================================================================
import math as _math

MODEL_CONTEXT_KEYS = [
    "ctx_source_log_views",      # log10(1+source video views at clip time) — popularity prior
    "ctx_source_log_followers",  # log10(1+creator follower_count)
    "ctx_duration_norm",         # clip length (minutes), capped
    "ctx_baseline_log_median",   # log10(1+creator/niche median clip views) — RELATIVE baseline as a feature
]
MODEL_INPUT_KEYS = FINGERPRINT_FEATURE_KEYS + MODEL_CONTEXT_KEYS   # 32 + 4
MODEL_INPUT_DIM = len(MODEL_INPUT_KEYS)                            # 36

# Label contract (stored in ModelVersion.label_definition): relative outperformance
# vs the creator/niche baseline. ~0 at baseline, >0 above, <0 below.
LABEL_DEFINITION = "log10((1+clip_views)/(1+baseline_median_views))"


def _log10p(x) -> float:
    return _math.log10(1.0 + max(0.0, float(x or 0)))


def build_model_input(suggestion: dict, context: dict = None) -> list:
    """The model's input vector: 32-dim content fingerprint + 4 source/baseline
    context features. context keys: source_views, source_followers,
    baseline_median_views. Missing -> 0 (cold-start neutral)."""
    fp = suggestion.get("fingerprint") or build_fingerprint(suggestion)
    vec = fingerprint_to_vector(fp)            # 32
    ctx = context or {}
    dur = float(suggestion.get("end_time", 0)) - float(suggestion.get("start_time", 0))
    vec += [
        _log10p(ctx.get("source_views", 0)),
        _log10p(ctx.get("source_followers", 0)),
        min(max(dur, 0.0), 600.0) / 60.0,
        _log10p(ctx.get("baseline_median_views", 0)),
    ]
    return vec


def compute_relative_label(clip_views, baseline_median_views) -> float:
    """Label contract: a clip's OUTPERFORMANCE vs its creator/niche baseline.
    log-ratio -> 0 at baseline, >0 above, <0 below. This is what teaches the model
    RELATIVE (not absolute) performance, comparable across creator sizes."""
    return _math.log10((1.0 + max(0.0, float(clip_views or 0))) /
                       (1.0 + max(1.0, float(baseline_median_views or 0))))


class FeatureNormalizer:
    """Z-score scaler for the 36-dim model input. The dims have wildly different
    ranges (word_count vs face_x in [0,1]); without scaling the net can't learn.
    Fit on TRAIN only, reused at inference. Identity until fitted."""

    def __init__(self):
        self.mean = None
        self.std = None
        self.fitted = False

    def fit(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float32)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-6
        self.fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        return (X - self.mean) / self.std if self.fitted else X

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def save(self, path: str):
        np.savez(path, mean=self.mean, std=self.std, fitted=self.fitted)

    def load(self, path: str):
        d = np.load(path, allow_pickle=True)
        self.mean, self.std, self.fitted = d["mean"], d["std"], bool(d["fitted"])
        return self


class ClipRanker:
    """The trained ranker (M1 = wiring; M2/M4 = training). Consumes the REAL 32-dim
    fingerprint + source/baseline context, normalized, and outputs a
    clip-worthiness score. Untrained = random weights (plumbing only)."""

    INPUT_DIM = MODEL_INPUT_DIM

    def __init__(self, device: Optional[str] = None):
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.net = ViralPredictorNet(input_size=MODEL_INPUT_DIM).to(device)
        self.normalizer = FeatureNormalizer()
        self.is_trained = False

    def _matrix(self, suggestions: List[dict], context: dict = None) -> np.ndarray:
        return np.array([build_model_input(s, context) for s in suggestions], dtype=np.float32)

    def score_batch(self, suggestions: List[dict], context: dict = None) -> List[float]:
        if not suggestions:
            return []
        X = self.normalizer.transform(self._matrix(suggestions, context))
        self.net.eval()
        with torch.no_grad():
            t = torch.tensor(X, dtype=torch.float32, device=self.device)
            out = self.net(t).cpu().numpy().ravel()
        return [float(v) for v in out]

    def score(self, suggestion: dict, context: dict = None) -> float:
        return self.score_batch([suggestion], context)[0]

    def save(self, path: str):
        torch.save(self.net.state_dict(), path + ".pth")
        self.normalizer.save(path + ".norm.npz")

    def load(self, path: str):
        self.net.load_state_dict(torch.load(path + ".pth", map_location=self.device))
        self.normalizer.load(path + ".norm.npz")
        self.is_trained = True
        return self


# ============================================================================
# M2: SYNTHETIC RANKING SET + RANKER TRAINER (the learner's "2+2=4" test)
# Generates fingerprint-shaped data with a DECLARED, non-leaky rule, then trains
# the ClipRanker to rediscover that rule's ORDER. The trainer is REUSED in M4 on
# real (X, y) — only the data source changes.
# ============================================================================

def _rand_fingerprint(rng) -> dict:
    """One realistically-shaped fake fingerprint (each f_* key in its real range)."""
    has_speech = rng.random() < 0.7
    return {
        "f_has_speech": float(has_speech),
        "f_word_count": float(rng.uniform(0, 150)) if has_speech else 0.0,
        "f_words_per_sec": float(rng.uniform(0, 4)) if has_speech else 0.0,
        "f_questions": float(rng.integers(0, 3)),
        "f_exclamations": float(rng.integers(0, 5)),
        "f_unique_word_ratio": float(rng.uniform(0.3, 1.0)),
        "f_face_present": float(rng.random() < 0.6),
        "f_face_count": float(rng.integers(0, 3)),
        "f_reaction_intensity": float(rng.uniform(0, 1)),
        "f_smile": float(rng.uniform(0, 1)),
        "f_mouth_open": float(rng.uniform(0, 1)),
        "f_eye_wide": float(rng.uniform(0, 1)),
        "f_brow_down": float(rng.uniform(0, 1)),
        "f_brow_up": float(rng.uniform(0, 1)),
        "f_person_present": float(rng.random() < 0.7),
        "f_person_count": float(rng.integers(0, 3)),
        "f_body_activity": float(rng.uniform(0, 1)),
        "f_upper_body": float(rng.uniform(0, 1)),
        "f_lower_body": float(rng.uniform(0, 1)),
        "f_vertical_motion": float(rng.uniform(0, 1)),
        "f_burstiness": float(rng.uniform(0, 3)),
        "f_has_text": float(rng.random() < 0.3),
        "f_text_boxes": float(rng.integers(0, 5)),
        "f_text_area": float(rng.uniform(0, 0.5)),
        "f_face_x": float(rng.uniform(0, 1)), "f_face_y": float(rng.uniform(0, 1)),
        "f_person_x": float(rng.uniform(0, 1)), "f_person_y": float(rng.uniform(0, 1)),
        "f_chat_present": float(rng.random() < 0.5),
        "f_chat_msg_rate": float(rng.uniform(0, 10)),
        "f_chat_hype_ratio": float(rng.uniform(0, 1)),
        "f_chat_chatters": float(rng.uniform(0, 50)),
    }


def _synthetic_rule_label(fp: dict, rng) -> float:
    """DECLARED ground-truth rule (content-only, NON-LEAKY — no views as input).
    The 'right answer' the model must rediscover. A GUESS for the test harness,
    NOT a claim about real virality."""
    dead_air = 1.0 if (fp["f_has_speech"] < 0.5 and fp["f_body_activity"] < 0.1
                       and fp["f_chat_present"] < 0.5) else 0.0
    return (2.0 * fp["f_reaction_intensity"]
            + 1.5 * fp["f_chat_hype_ratio"]
            + 1.0 * min(fp["f_words_per_sec"] / 3.0, 1.0)
            + 0.8 * min(fp["f_exclamations"] / 3.0, 1.0)
            + 0.6 * fp["f_body_activity"]
            - 1.5 * dead_air
            + float(rng.normal(0, 0.3)))                  # noise: nothing is perfectly predictable


def make_synthetic_ranking_set(n: int = 2000, seed: int = 0):
    """Returns (X[n,36], y[n]) built through the REAL input contract
    (build_model_input), so M2 exercises the exact path real data will use.
    Context dims are randomized but irrelevant to the rule — the model must learn
    to IGNORE them."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for _ in range(n):
        fp = _rand_fingerprint(rng)
        sug = {"fingerprint": fp, "start_time": 0.0, "end_time": float(rng.uniform(8, 90))}
        ctx = {"source_views": rng.uniform(0, 5e6),
               "source_followers": rng.uniform(0, 2e6),
               "baseline_median_views": rng.uniform(0, 2e5)}
        X.append(build_model_input(sug, ctx))
        y.append(_synthetic_rule_label(fp, rng))
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def _spearman(a, b) -> float:
    """Rank correlation: did predicted ORDER match true ORDER? (1.0 = perfect)."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 2:
        return 0.0
    ra, rb = a.argsort().argsort(), b.argsort().argsort()
    return float(np.corrcoef(ra, rb)[0, 1])


def precision_at_k(pred, true, k: int = 10) -> float:
    """Of the model's top-k picks, what fraction are in the TRUE top-k?"""
    pred, true = np.asarray(pred), np.asarray(true)
    k = min(k, len(pred))
    top_pred = set(pred.argsort()[::-1][:k])
    top_true = set(true.argsort()[::-1][:k])
    return len(top_pred & top_true) / k


def train_ranker(ranker: "ClipRanker", X, y, steps: int = 1500, pairs_per_step: int = 512,
                 lr: float = 2e-3, val_frac: float = 0.2, seed: int = 0, verbose: bool = True):
    """Train the ClipRanker with PAIRWISE ranking loss: each STEP samples random
    pairs (i,j) and pushes score(i) > score(j) when y_i > y_j. Learns ORDER, not
    absolute scores. One step = one gradient update (M2 showed ~80 was far too few;
    ~1500 converges on the synthetic rule). Normalizer fit on TRAIN only.
    Returns (history, val_rankcorr, val_p@k, val_preds, val_true)."""
    rng = np.random.default_rng(seed)
    n = len(X); idx = rng.permutation(n); cut = int(n * (1 - val_frac)) if val_frac > 0 else n
    tr, va = idx[:cut], (idx[cut:] if val_frac > 0 else idx[:cut])
    Xtr = ranker.normalizer.fit_transform(X[tr]); ytr = y[tr]
    Xva = ranker.normalizer.transform(X[va]);     yva = y[va]
    dev = ranker.device
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=dev)
    ytr_t = torch.tensor(ytr, dtype=torch.float32, device=dev)
    Xva_t = torch.tensor(Xva, dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(ranker.net.parameters(), lr=lr)
    loss_fn = nn.MarginRankingLoss(margin=0.1)
    history = []
    log_every = max(1, steps // 60)
    for ep in range(steps):
        ranker.net.train()
        i = rng.integers(0, len(tr), size=pairs_per_step)
        j = rng.integers(0, len(tr), size=pairs_per_step)
        si = ranker.net(Xtr_t[i]).squeeze(1)
        sj = ranker.net(Xtr_t[j]).squeeze(1)
        target = torch.where(ytr_t[i] >= ytr_t[j], 1.0, -1.0)
        loss = loss_fn(si, sj, target)
        opt.zero_grad(); loss.backward(); opt.step()
        if ep % log_every == 0 or ep == steps - 1:
            ranker.net.eval()
            with torch.no_grad():
                pv = ranker.net(Xva_t).squeeze(1).cpu().numpy()
            rc, pk = _spearman(pv, yva), precision_at_k(pv, yva, 10)
            history.append((ep, float(loss.item()), rc, pk))
            if verbose:
                print(f"  step {ep:4d}  pair_loss={loss.item():.4f}  val_rankcorr={rc:.3f}  val_p@10={pk:.2f}")
    ranker.is_trained = True
    ranker.net.eval()
    with torch.no_grad():
        pv = ranker.net(Xva_t).squeeze(1).cpu().numpy()
    return history, _spearman(pv, yva), precision_at_k(pv, yva, 10), pv, yva
