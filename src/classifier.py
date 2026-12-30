"""Loads the three content networks and exposes simple predict methods.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from features import FEATURE_CONFIG, FeatureExtractor
from networks import ClipApprovalNet, ContentClassifierNet, ViralPredictorNet


class ContentClassifier:
    """
    Production-ready ML content classifier.

    It wraps the PyTorch models and provides easy-to-use methods.

    Usage:
        from classifier import ContentClassifier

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

        # Content types
        self.content_types = FEATURE_CONFIG.CONTENT_TYPES

        # Initialize PyTorch networks
        self._init_networks()

        # Try to load pre-trained models
        self.is_trained = False
        self._try_load_models()

        print(f"ContentClassifier initialized")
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
                print(f"   Loaded all pre-trained models")
            elif loaded_count > 0:
                print(f"   Warning: Partially loaded models ({loaded_count}/3)")

        except Exception as e:
            print(f"   Warning: Could not load models: {e}")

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

        print(f"All models saved to {self.models_dir}")

    def load_models(self):
        """Explicitly load models from disk."""
        self._try_load_models()
