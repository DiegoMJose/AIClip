"""Made-up data with known rules, used to check that training works before real labels exist.
"""

from typing import Tuple

import numpy as np

from features import FEATURE_CONFIG, FeatureConfig
from fingerprint import build_model_input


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
    (build_model_input), so it exercises the exact path real data will use.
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
