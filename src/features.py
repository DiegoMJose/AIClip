"""Turns raw OpenCV and librosa measurements into fixed-order feature vectors.
"""

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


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
