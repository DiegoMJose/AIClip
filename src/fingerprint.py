"""Defines what the ranker sees and what it learns.

Each clip becomes 32 content numbers plus 4 context numbers. The order is fixed:
the network learns positions, so changing it means training a new model. The label
is performance relative to the creator's usual clip, not raw views.
"""

import math


def build_fingerprint(suggestion: dict) -> dict:
    """
    Consolidate ALL of a clip's signals into one uniform record — the canonical
    representation used for (a) ranker input, (b) DB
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
    return math.log10(1.0 + max(0.0, float(x or 0)))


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
    return math.log10((1.0 + max(0.0, float(clip_views or 0))) /
                       (1.0 + max(1.0, float(baseline_median_views or 0))))
