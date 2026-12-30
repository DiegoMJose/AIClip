"""
visual_sensors.py — the rich VISUAL sensors (the "visual whisper" layer).

WHERE THIS SITS (senses vs judgment vs hands):
    OpenCV / librosa  -> cheap senses (base_analyzer)   — low-level stats, always on
    Whisper           -> rich audio sense (transcriber)  — words, gated
    THIS FILE         -> rich VISUAL senses               — faces / pose / text, gated
    networks         -> judgment
    clipper           -> hands

Each rich sensor mirrors transcriber.py: a heavy model loaded LAZILY (once),
SELF-GATED with a cheap presence check (no face -> skip the expensive part), and
emits SUMMARIZED scalar features into the clip "fingerprint". The coordinator
runs these only on candidate windows (cheap-filter-first).

This module starts with FaceSensor (MediaPipe Face Landmarker + blendshapes ->
expressions). Pose and OCR sensors will follow the same shape.
"""

import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import cv2

# Blendshape categories (MediaPipe) we fold into interpretable expression signals.
# A reaction's "feel" lives mostly in: smiling/laughing, mouth agape (shout/laugh/
# surprise), eyes wide (shock), brows down (anger/focus), brows up (surprise).
_BLEND = {
    "smile":     ("mouthSmileLeft", "mouthSmileRight"),
    "mouth_open": ("jawOpen",),
    "eye_wide":  ("eyeWideLeft", "eyeWideRight"),
    "brow_down": ("browDownLeft", "browDownRight"),
    "brow_up":   ("browInnerUp",),
}

_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
              "face_landmarker/float16/1/face_landmarker.task")
_POSE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                   "pose_landmarker_full/float16/1/pose_landmarker_full.task")

# MediaPipe Pose landmark index groups -> movement-character features.
_POSE_UPPER = (11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22)  # shoulders/elbows/wrists/hands
_POSE_LOWER = (23, 24, 25, 26, 27, 28, 29, 30, 31, 32)          # hips/knees/ankles/feet
_POSE_VERT = (0, 11, 12, 23, 24)                                 # nose/shoulders/hips (vertical)


def _sample_frames(video_path, start_time, end_time, sample_fps) -> List["np.ndarray"]:
    """Sample BGR frames from [start_time, end_time) of a file at sample_fps.
    Shared by all visual sensors (one cheap decode helper)."""
    cap = cv2.VideoCapture(str(video_path))
    frames: List[np.ndarray] = []
    if not cap.isOpened():
        return frames
    step = 1.0 / sample_fps
    t = start_time
    while t < end_time:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
        t += step
    cap.release()
    return frames


class FaceSensor:
    """
    Faces + expressions + positions, per window. Lazy-loaded; self-gates on face
    presence (no face -> cheap empty result). Summarizes to scalars for the
    fingerprint; the largest face is treated as the "primary" subject (usually the
    reactor / main person), while face COUNT captures extra people (e.g. people in
    the content being reacted to).
    """

    def __init__(self,
                 models_dir: str = "./models",
                 max_faces: int = 5,
                 min_confidence: float = 0.5):
        self.models_dir = Path(models_dir)
        self.max_faces = max_faces
        self.min_confidence = min_confidence
        self._landmarker = None  # lazy

    # ------------------------------------------------------------------
    def _ensure_model(self):
        if self._landmarker is not None:
            return
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ImportError as e:
            raise ImportError("mediapipe is not installed. pip install mediapipe") from e

        self.models_dir.mkdir(parents=True, exist_ok=True)
        model_path = self.models_dir / "face_landmarker.task"
        if not model_path.exists():
            print(f"Downloading MediaPipe face model -> {model_path}...")
            urllib.request.urlretrieve(_MODEL_URL, str(model_path))

        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            output_face_blendshapes=True,      # expression coefficients
            num_faces=self.max_faces,          # reactor + content people
            min_face_detection_confidence=self.min_confidence,
            running_mode=vision.RunningMode.IMAGE,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._mp = mp
        print("MediaPipe FaceLandmarker loaded.")

    # ------------------------------------------------------------------
    def analyze_frames(self, frames: List[np.ndarray]) -> Dict[str, Any]:
        """
        frames: list of BGR images (as from cv2). Returns summarized face features.
        Self-gating: frames with no detected face contribute nothing; if NO frame
        has a face, returns has_faces=False cheaply.
        """
        self._ensure_model()

        face_counts: List[int] = []
        primary_expr: List[Dict[str, float]] = []   # strongest/largest face per frame
        primary_pos: List[tuple] = []               # (cx, cy) normalized

        for bgr in frames:
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            res = self._landmarker.detect(mp_img)

            n = len(res.face_landmarks) if res.face_landmarks else 0
            face_counts.append(n)
            if n == 0:
                continue

            # Pick the LARGEST face (bounding span of landmarks) as primary.
            best_i, best_area = 0, -1.0
            for i, lms in enumerate(res.face_landmarks):
                xs = [p.x for p in lms]; ys = [p.y for p in lms]
                area = (max(xs) - min(xs)) * (max(ys) - min(ys))
                if area > best_area:
                    best_area, best_i = area, i
            lms = res.face_landmarks[best_i]
            xs = [p.x for p in lms]; ys = [p.y for p in lms]
            primary_pos.append(((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2))

            # Blendshapes for the primary face -> our expression signals.
            scores = {}
            if res.face_blendshapes and best_i < len(res.face_blendshapes):
                scores = {c.category_name: c.score for c in res.face_blendshapes[best_i]}
            primary_expr.append({
                name: float(np.mean([scores.get(k, 0.0) for k in keys]))
                for name, keys in _BLEND.items()
            })

        return self._summarize(face_counts, primary_expr, primary_pos, len(frames))

    def analyze_window(self, video_path, start_time: float, end_time: float,
                       sample_fps: float = 2.0) -> Dict[str, Any]:
        """Sample frames in [start_time, end_time) of a file and analyze them."""
        frames = _sample_frames(video_path, start_time, end_time, sample_fps)
        return self.analyze_frames(frames)

    # ------------------------------------------------------------------
    @staticmethod
    def _summarize(face_counts, primary_expr, primary_pos, n_frames) -> Dict[str, Any]:
        frames_with_face = sum(1 for c in face_counts if c > 0)
        if frames_with_face == 0:
            return {"has_faces": False, "face_frac": 0.0, "max_faces": 0,
                    "avg_faces": 0.0, "expression": {}, "expression_peak": {},
                    "reaction_intensity": 0.0, "face_x": None, "face_y": None}

        keys = list(_BLEND.keys())
        avg_expr = {k: float(np.mean([e[k] for e in primary_expr])) for k in keys}
        peak_expr = {k: float(np.max([e[k] for e in primary_expr])) for k in keys}
        # reaction_intensity = how much expression MOVES across the window
        # (sum of per-signal std) -> a calm face scores low, a big reaction high.
        reaction = float(np.sum([np.std([e[k] for e in primary_expr]) for k in keys]))
        cx = float(min(max(np.mean([p[0] for p in primary_pos]), 0.0), 1.0))
        cy = float(min(max(np.mean([p[1] for p in primary_pos]), 0.0), 1.0))

        return {
            "has_faces": True,
            "face_frac": frames_with_face / max(1, n_frames),
            "max_faces": int(max(face_counts)),
            "avg_faces": float(np.mean(face_counts)),
            "expression": avg_expr,
            "expression_peak": peak_expr,
            "reaction_intensity": reaction,
            "face_x": cx,          # normalized 0..1 (location)
            "face_y": cy,
        }


class PoseSensor:
    """
    Body language + physicality, per window. Lazy-loaded; self-gates on person
    presence (no person -> cheap empty result). The headline feature is
    body_activity ("physical vs. lackadaisical") = how much the body moves across
    the window. Person COUNT captures extra people (reactor + people in the
    reacted content). The largest person is treated as primary (usually the
    reactor / main subject).
    """

    def __init__(self,
                 models_dir: str = "./models",
                 max_persons: int = 4,
                 min_confidence: float = 0.5):
        self.models_dir = Path(models_dir)
        self.max_persons = max_persons
        self.min_confidence = min_confidence
        self._landmarker = None  # lazy

    # ------------------------------------------------------------------
    def _ensure_model(self):
        if self._landmarker is not None:
            return
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ImportError as e:
            raise ImportError("mediapipe is not installed. pip install mediapipe") from e

        self.models_dir.mkdir(parents=True, exist_ok=True)
        model_path = self.models_dir / "pose_landmarker_full.task"
        if not model_path.exists():
            print(f"Downloading MediaPipe pose model -> {model_path}...")
            urllib.request.urlretrieve(_POSE_MODEL_URL, str(model_path))

        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            num_poses=self.max_persons,        # reactor + content people
            min_pose_detection_confidence=self.min_confidence,
            running_mode=vision.RunningMode.IMAGE,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._mp = mp
        print("MediaPipe PoseLandmarker loaded.")

    # ------------------------------------------------------------------
    def analyze_frames(self, frames: List[np.ndarray]) -> Dict[str, Any]:
        """frames: list of BGR images. Returns summarized body/pose features."""
        self._ensure_model()

        person_counts: List[int] = []
        primary_kps: List[Optional[list]] = []   # primary person's (x,y,vis) per frame
        primary_pos: List[tuple] = []

        for bgr in frames:
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            res = self._landmarker.detect(mp_img)

            n = len(res.pose_landmarks) if res.pose_landmarks else 0
            person_counts.append(n)
            if n == 0:
                primary_kps.append(None)
                continue

            # Largest person (bounding span of landmarks) = primary subject.
            best_i, best_area = 0, -1.0
            for i, lms in enumerate(res.pose_landmarks):
                xs = [p.x for p in lms]; ys = [p.y for p in lms]
                area = (max(xs) - min(xs)) * (max(ys) - min(ys))
                if area > best_area:
                    best_area, best_i = area, i
            lms = res.pose_landmarks[best_i]
            xs = [p.x for p in lms]; ys = [p.y for p in lms]
            primary_pos.append(((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2))
            primary_kps.append([(p.x, p.y, getattr(p, "visibility", 1.0)) for p in lms])

        return self._summarize(person_counts, primary_kps, primary_pos, len(frames))

    def analyze_window(self, video_path, start_time: float, end_time: float,
                       sample_fps: float = 2.0) -> Dict[str, Any]:
        frames = _sample_frames(video_path, start_time, end_time, sample_fps)
        return self.analyze_frames(frames)

    # ------------------------------------------------------------------
    @staticmethod
    def _summarize(person_counts, primary_kps, primary_pos, n_frames) -> Dict[str, Any]:
        frames_with_person = sum(1 for c in person_counts if c > 0)
        if frames_with_person == 0:
            return {"has_person": False, "person_frac": 0.0, "max_persons": 0,
                    "avg_persons": 0.0, "body_activity": 0.0, "activity_peak": 0.0,
                    "upper_body_activity": 0.0, "lower_body_activity": 0.0,
                    "vertical_motion": 0.0, "burstiness": 0.0,
                    "person_x": None, "person_y": None}

        # Per consecutive frame-pair: mean keypoint displacement OVERALL and by
        # body REGION, plus vertical motion. This turns raw magnitude ("how much
        # movement") into CHARACTER: arms vs legs vs up/down, steady vs bursty —
        # distinguishing sitting / walking / running-in-place / gesturing WITHOUT
        # an action-recognition model (all from keypoints we already extract).
        all_d, upper_d, lower_d, vert_d = [], [], [], []
        prev = None
        for kps in primary_kps:
            if kps is None:
                prev = None
                continue
            if prev is not None and len(prev) == len(kps):
                disp, dy = {}, {}
                for i, ((x0, y0, v0), (x1, y1, v1)) in enumerate(zip(prev, kps)):
                    if v0 > 0.5 and v1 > 0.5:
                        disp[i] = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
                        dy[i] = abs(y1 - y0)
                if disp:
                    all_d.append(float(np.mean(list(disp.values()))))
                    up = [disp[i] for i in _POSE_UPPER if i in disp]
                    lo = [disp[i] for i in _POSE_LOWER if i in disp]
                    vt = [dy[i] for i in _POSE_VERT if i in dy]
                    if up: upper_d.append(float(np.mean(up)))
                    if lo: lower_d.append(float(np.mean(lo)))
                    if vt: vert_d.append(float(np.mean(vt)))
            prev = kps

        body_activity = float(np.mean(all_d)) if all_d else 0.0
        activity_peak = float(np.max(all_d)) if all_d else 0.0
        # burstiness = peak vs typical: sudden spikes (reaction) vs steady (walking).
        burstiness = float(activity_peak / (body_activity + 1e-6)) if all_d else 0.0
        cx = float(min(max(np.mean([p[0] for p in primary_pos]), 0.0), 1.0))
        cy = float(min(max(np.mean([p[1] for p in primary_pos]), 0.0), 1.0))

        return {
            "has_person": True,
            "person_frac": frames_with_person / max(1, n_frames),
            "max_persons": int(max(person_counts)),
            "avg_persons": float(np.mean(person_counts)),
            "body_activity": body_activity,                                  # overall
            "activity_peak": activity_peak,                                  # biggest burst
            "upper_body_activity": float(np.mean(upper_d)) if upper_d else 0.0,  # arms/gestures
            "lower_body_activity": float(np.mean(lower_d)) if lower_d else 0.0,  # legs/locomotion
            "vertical_motion": float(np.mean(vert_d)) if vert_d else 0.0,        # jumps/stand-up
            "burstiness": burstiness,                                        # sudden vs steady
            "person_x": cx,
            "person_y": cy,
        }


class OCRSensor:
    """
    On-screen BAKED-IN text per window (game scores, headers, text on a shirt,
    burned-in captions). Lazy-loaded RapidOCR; self-gates (no text -> empty).
    NOTE: for Twitch CHAT use the real chat data, not OCR — OCR is for text that's
    part of the video pixels. Summarizes to density/area scalars + the text itself
    (for keyword/sentiment + the fingerprint). Low-confidence reads are dropped to
    cut OCR garbage on busy frames.
    """

    def __init__(self, min_score: float = 0.5):
        self.min_score = min_score
        self._ocr = None  # lazy

    def _ensure_engine(self):
        if self._ocr is not None:
            return
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as e:
            raise ImportError("rapidocr-onnxruntime not installed. "
                              "pip install rapidocr-onnxruntime") from e
        print("Loading RapidOCR...")
        self._ocr = RapidOCR()
        print("RapidOCR loaded.")

    # ------------------------------------------------------------------
    def analyze_frames(self, frames: List[np.ndarray]) -> Dict[str, Any]:
        self._ensure_engine()
        box_counts: List[int] = []
        char_counts: List[int] = []
        area_fracs: List[float] = []
        texts_per_frame: List[str] = []

        for bgr in frames:
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            frame_area = float(max(1, h * w))
            res, _ = self._ocr(bgr)
            items = [it for it in (res or []) if float(it[2]) >= self.min_score]
            box_counts.append(len(items))
            if not items:
                char_counts.append(0); area_fracs.append(0.0); texts_per_frame.append("")
                continue
            chars, area, texts = 0, 0.0, []
            for box, text, _score in items:
                texts.append(text); chars += len(text)
                xs = [p[0] for p in box]; ys = [p[1] for p in box]
                area += (max(xs) - min(xs)) * (max(ys) - min(ys))
            char_counts.append(chars)
            area_fracs.append(min(area / frame_area, 1.0))
            texts_per_frame.append(" ".join(texts))

        return self._summarize(box_counts, char_counts, area_fracs, texts_per_frame, len(frames))

    def analyze_window(self, video_path, start_time: float, end_time: float,
                       sample_fps: float = 1.0) -> Dict[str, Any]:
        # OCR is heavier + text changes slowly -> sample fewer frames by default.
        frames = _sample_frames(video_path, start_time, end_time, sample_fps)
        return self.analyze_frames(frames)

    # ------------------------------------------------------------------
    @staticmethod
    def _summarize(box_counts, char_counts, area_fracs, texts_per_frame, n_frames):
        frames_with_text = sum(1 for c in box_counts if c > 0)
        if frames_with_text == 0:
            return {"has_text": False, "text_frac": 0.0, "avg_text_boxes": 0.0,
                    "max_text_boxes": 0, "avg_text_chars": 0.0, "text_area_frac": 0.0,
                    "text": ""}
        # representative text = the frame with the most characters
        best_idx = int(np.argmax(char_counts))
        return {
            "has_text": True,
            "text_frac": frames_with_text / max(1, n_frames),
            "avg_text_boxes": float(np.mean(box_counts)),
            "max_text_boxes": int(max(box_counts)),
            "avg_text_chars": float(np.mean(char_counts)),
            "text_area_frac": float(np.mean(area_fracs)),  # how much screen is text
            "text": texts_per_frame[best_idx],             # for keywords + fingerprint
        }


class VisualCoordinator:
    """
    Light coordinator (NOT a registry) — the visual half of the clip fingerprint.

    Decodes each candidate window's frames ONCE, then feeds them to the gated rich
    sensors (Face, Pose, OCR) and merges their summaries. Each sensor self-gates,
    so absent signals cost ~nothing. A failing sensor degrades gracefully (its
    section is empty) instead of breaking the others. The orchestrator calls this
    only on candidate windows (cheap-filter-first).
    """

    def __init__(self, models_dir: str = "./models",
                 enable_face: bool = True, enable_pose: bool = True,
                 enable_ocr: bool = True):
        self.face = FaceSensor(models_dir=models_dir) if enable_face else None
        self.pose = PoseSensor(models_dir=models_dir) if enable_pose else None
        self.ocr = OCRSensor() if enable_ocr else None

    def analyze_window(self, video_path, start_time: float, end_time: float,
                       sample_fps: float = 2.0, ocr_every: int = 2) -> Dict[str, Any]:
        frames = _sample_frames(video_path, start_time, end_time, sample_fps)  # ONE decode
        out: Dict[str, Any] = {}
        out["face"] = self._safe(self.face, frames, "face")
        out["pose"] = self._safe(self.pose, frames, "pose")
        # OCR is heavier -> a thinned subset of the same frames.
        out["text"] = self._safe(self.ocr, frames[::max(1, ocr_every)], "ocr")
        return out

    @staticmethod
    def _safe(sensor, frames, name) -> Dict[str, Any]:
        if sensor is None:
            return {}
        try:
            return sensor.analyze_frames(frames)
        except Exception as e:
            print(f"   Warning: visual sensor '{name}' failed (skipped): {e}")
            return {}
