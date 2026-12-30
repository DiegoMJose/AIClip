"""Filters out dead air, scores windows relative to their own video, and removes overlaps.

The networks behind the scores are untrained, so the order is not meaningful yet.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from classifier import ContentClassifier


class ClipSuggestionEngine:
    """
    Turns candidate windows into a ranked list of clip suggestions.

    Uses ML predictions to:
    1. Identify optimal clip segments
    2. Score viral potential
    3. Classify content type
    4. Generate intelligent suggestions

    Usage:
        engine = ClipSuggestionEngine(ContentClassifier())
        live = engine.gate_presence(windows, scene_changes)
        suggestions = engine.rank_windows(live, metadata, video_path)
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
    # Refine the shortlist's ranking using Whisper transcripts.
    # ------------------------------------------------------------------
    def enrich_with_transcripts(
        self,
        suggestions: List[Dict[str, Any]],
        transcript_key: str = "transcript",
        max_nudge: float = 1.5,
    ) -> List[Dict[str, Any]]:
        """
        Second ranking pass: let the words refine the content-only ranking.

        rank_windows, the first pass, ranks every window on cheap content features and
        returns the shortlist. The Transcriber then transcribes only that shortlist
        and attaches a speech-feature dict under suggestion[transcript_key]. This
        method converts those words into a BOUNDED, RELATIVE adjustment to
        viral_score and re-sorts:

          - relative: each window's speech signal is z-scored against the
            SHORTLIST's own distribution (consistent with "hot for this video").
          - bounded: capped at +/- max_nudge points, so words refine but never
            dominate the content score. The speech path is an untrained heuristic
            until the ranker is trained, and some viral moments are action (no words), so we do
            NOT overtrust speech.

        The raw speech features are also carried onto each suggestion so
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
            # Carry speech features forward (display + training).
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
