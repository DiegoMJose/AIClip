"""
Alignment fingerprint — a time-indexed IDENTITY signature used to match a clip to
the source VOD/video window it came from.

This is DIFFERENT from deeplearning.build_fingerprint (the 32-dim CONTENT
fingerprint that judges clip-worthiness). This one answers a different question:
"is this the SAME footage as that VOD window, and WHERE?"

Multi-signal by design (each survives different edits):
  - visual pHash per sampled frame  -> survives AUDIO replacement (TikTok "use sound")
  - audio chroma per ~second        -> survives CROP / reframe / captions / zoom

Built from cv2 + librosa + numpy only — no new dependencies. Matching slides the
clip's short sequence over the source sequence to find the best time offset; each
signal yields its own (offset, score), so one can rescue the other.

Brute-force sliding here is fine for validation on short media. For a full 7-hour
VOD this gets narrowed first (pgvector candidates / FFT cross-correlation) — a
later optimization, not needed to prove the fingerprint discriminates.
"""
# --- path bootstrap: find sibling scrapper modules + shared src/ modules ---
import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__))
for _p in (_HERE, _os.path.join(_HERE, _os.pardir, "src")):
    if _p not in _sys.path: _sys.path.insert(0, _p)
from pathlib import Path
import subprocess
import numpy as np
import cv2


class AudioDecodeError(Exception):
    """The file HAS an audio stream but it could not be decoded.

    This is a FAILURE, and it must never be confused with "this file has no audio"
    (a silent TikTok/GIF), which is a legitimate empty result. Collapsing the two is
    how a broken environment produces a whole run of confident false negatives: every
    trace returns `no_source` and the run looks like a success. Callers must record
    this as failed/retryable work, not as "traced, found nothing"."""


def _has_audio_stream(path) -> bool:
    """True if the container actually carries an audio stream — the check that tells
    a legitimately silent file from a decode failure. If ffprobe itself cannot answer,
    assume audio IS present so the failure surfaces loudly rather than silently."""
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                            "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)],
                           capture_output=True, text=True, timeout=60)
        return "audio" in r.stdout
    except Exception:
        return True


# ----------------------------------------------------------------------------
# Visual signature: a 64-bit DCT perceptual hash per sampled frame.
# ----------------------------------------------------------------------------
def _frame_phash(gray: np.ndarray) -> np.ndarray:
    """64-bit perceptual hash of one grayscale frame (returns 64 uint8 bits)."""
    img = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(img)
    low = d[:8, :8]                       # keep low-frequency block
    med = np.median(low.flatten()[1:])    # median excluding the DC term
    return (low > med).flatten().astype(np.uint8)


def visual_signature(path, sample_fps: float = 1.0):
    """Time-indexed visual signature: list of (t_seconds, 64-bit hash)."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / sample_fps)))
    out, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            out.append((idx / fps, _frame_phash(gray)))
        idx += 1
    cap.release()
    return out


# ----------------------------------------------------------------------------
# Audio signature: L2-normalized chroma vector per ~second.
# ----------------------------------------------------------------------------
def audio_signature(path, hop_seconds: float = 1.0, sr: int = 22050) -> np.ndarray:
    """Time-indexed audio signature: (T, 12) chroma, one row ~ per hop_seconds."""
    import librosa
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    if y.size == 0:
        return np.zeros((0, 12), dtype=np.float32)
    hop = int(hop_seconds * sr)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=hop, n_fft=2048)  # 12 x T
    chroma = chroma / (np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-8)
    return chroma.T.astype(np.float32)


# ----------------------------------------------------------------------------
# Matching: slide the clip's sequence over the source, best offset per signal.
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# Audio LANDMARK fingerprint (Shazam-style) — robust to re-encoding, precise on
# offset, and discriminative. Spectral-peak pairs → hashes; alignment = the time
# offset where the most hashes coincide. Replaces the coarse 1s-chroma matcher.
# ----------------------------------------------------------------------------
def _landmarks_from_audio(y, sr, t_offset=0.0):
    """Constellation landmarks from a loaded waveform; times shifted by t_offset
    (so chunks stitch into one source-relative timeline)."""
    import librosa
    from scipy.ndimage import maximum_filter
    if y.size < sr:
        return []
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) + 1e-6)
    nb = maximum_filter(S, size=(20, 20))
    peaks = (S == nb) & (S > S.mean() + 10.0)
    f_idx, t_idx = np.where(peaks)
    order = np.argsort(t_idx)
    f_idx, t_idx = f_idx[order], t_idx[order]
    hop_t = 512.0 / sr
    out, fan = [], 8
    for i in range(len(t_idx)):
        for j in range(i + 1, min(i + 1 + fan, len(t_idx))):
            dt_frames = int(t_idx[j] - t_idx[i])
            if 1 <= dt_frames <= 100:
                h = ((int(f_idx[i]) & 0x3FF) | ((int(f_idx[j]) & 0x3FF) << 10)
                     | ((dt_frames & 0xFFF) << 20))
                out.append((h, float(t_idx[i] * hop_t + t_offset)))
    return out


def audio_landmarks(path, sr: int = 22050):
    """Landmarks for a short file (clip) — loads it whole.

    Returns [] ONLY when the file genuinely carries no audio stream (silent
    TikTok/GIF, muted reupload) so the caller can fall back to transcript/motion.
    If audio IS present but decoding fails — broken codec, truncated download, a
    broken librosa/numba install — raises AudioDecodeError so the caller records a
    FAILURE instead of a silent `no_source`."""
    import librosa
    try:
        y, _ = librosa.load(str(path), sr=sr, mono=True)
    except Exception as e:
        if not _has_audio_stream(path):
            return []
        raise AudioDecodeError(f"{path}: {type(e).__name__}: {e}") from e
    return _landmarks_from_audio(y, sr)


def audio_landmarks_chunked(path, sr: int = 22050, chunk_s: float = 600.0):
    """Landmarks for a LONG source, loaded in chunks so memory stays bounded
    (24h at once would be ~7GB — this loads ~50MB at a time). Audio-only upstream."""
    import librosa
    try:
        dur = librosa.get_duration(path=str(path))
        out, t = [], 0.0
        while t < dur:
            y, _ = librosa.load(str(path), sr=sr, mono=True, offset=t, duration=chunk_s)
            if y.size == 0:
                break
            out.extend(_landmarks_from_audio(y, sr, t_offset=t))
            t += chunk_s
    except Exception as e:      # same rule as audio_landmarks: silent file vs real failure
        if not _has_audio_stream(path):
            return []
        raise AudioDecodeError(f"{path}: {type(e).__name__}: {e}") from e
    return out


def match_audio_landmarks(clip_lm, source_lm):
    """Align by histogram of (source_time - clip_time) over coinciding hashes.
    Returns (offset_seconds, score) where score = fraction of clip landmarks that
    line up at the winning offset (random audio yields no consistent offset)."""
    if not clip_lm or not source_lm:
        return (None, 0.0)
    from collections import defaultdict
    src = defaultdict(list)
    for h, t in source_lm:
        src[h].append(t)
    bins = defaultdict(int)
    for h, ct in clip_lm:
        for st in src.get(h, ()):
            bins[round(st - ct)] += 1
    if not bins:
        return (None, 0.0)
    best_off = max(bins, key=bins.get)
    near = sum(bins.get(best_off + d, 0) for d in (-1, 0, 1))   # group ±1s jitter
    total = sum(bins.values())
    if near < 5:                                                # too little evidence
        return (None, 0.0)
    # score = how DOMINANT the winning offset is (concentration), not raw fraction.
    # A true match piles coincidences at one offset; noise scatters them.
    return (float(max(0.0, best_off)), float(min(1.0, near / max(1, total))))


def _hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


def _slide_visual(clip, source):
    """Return (offset_seconds, similarity 0-1) of best visual alignment."""
    if not clip or not source or len(source) < len(clip):
        return (None, 0.0)
    cb = [b for _, b in clip]
    sb = [b for _, b in source]
    st = [t for t, _ in source]
    L = len(cb)
    best = (None, -1.0)
    for off in range(0, len(sb) - L + 1):
        sim = np.mean([1.0 - _hamming(cb[k], sb[off + k]) / 64.0 for k in range(L)])
        if sim > best[1]:
            best = (st[off], float(sim))
    return best


def _slide_audio(clip: np.ndarray, source: np.ndarray, hop_seconds: float = 1.0):
    """Return (offset_seconds, cosine similarity 0-1) of best audio alignment."""
    if clip.shape[0] == 0 or source.shape[0] < clip.shape[0]:
        return (None, 0.0)
    L = clip.shape[0]
    best = (None, -1.0)
    for off in range(0, source.shape[0] - L + 1):
        sim = float(np.mean(np.sum(clip * source[off:off + L], axis=1)))  # cosine (rows are unit)
        if sim > best[1]:
            best = (off * hop_seconds, sim)
    return best


# ----------------------------------------------------------------------------
# Transcript signature (Whisper): the 3rd signal. Survives BOTH reframe AND audio
# swap as long as there's speech — the one case visual+audio can't cover together.
# Useless for silent/music-only clips (returns empty -> score 0), by design.
# ----------------------------------------------------------------------------
_WHISPER = None


def _whisper():
    global _WHISPER
    if _WHISPER is None:
        from faster_whisper import WhisperModel
        _WHISPER = WhisperModel("base", device="cpu", compute_type="int8")
    return _WHISPER


def transcript_signature(path):
    """Time-stamped spoken words: list of (word_lower, start_seconds). Empty if silent.
    vad_filter=True runs Silero VAD first so Whisper only transcribes SPEECH windows
    (skips silence/music/gaps) — the cheap-filter-first design; big speedup, timestamps
    are still mapped back to absolute time by faster-whisper."""
    segments, _ = _whisper().transcribe(str(path), word_timestamps=True, vad_filter=True)
    words = []
    for seg in segments:
        for w in (seg.words or []):
            tok = w.word.strip().lower()
            if tok:
                words.append((tok, float(w.start)))
    return words


def _match_transcript(clip_words, source_words):
    """Find the clip's word sequence inside the source's. Returns
    (offset_seconds, score 0-1). score = fraction of clip words matched in order."""
    import difflib
    if len(clip_words) < 3 or len(source_words) < 3:
        return (None, 0.0)                       # too little speech to be reliable
    cw, ct = [w for w, _ in clip_words], [t for _, t in clip_words]
    sw, stime = [w for w, _ in source_words], [t for _, t in source_words]
    sm = difflib.SequenceMatcher(None, sw, cw, autojunk=False)
    blocks = sm.get_matching_blocks()
    best = max(blocks, key=lambda b: b.size)
    if best.size == 0:
        return (None, 0.0)
    offset = stime[best.a] - ct[best.b]          # source time the clip starts at
    score = sum(b.size for b in blocks) / len(cw)
    return (round(max(0.0, offset), 1), round(min(1.0, score), 3))


def match(clip_path, source_path, sample_fps: float = 1.0, use_transcript: bool = True) -> dict:
    """Locate `clip_path` inside `source_path` with up to 3 signals, each returning
    its own (offset, score). Visual survives audio swaps; audio survives crops;
    transcript survives BOTH (when there's speech). Confident match = max signal
    high + offsets agree; the caller applies the accept/verify/reject thresholds."""
    v = _slide_visual(visual_signature(clip_path, sample_fps),
                      visual_signature(source_path, sample_fps))
    a = match_audio_landmarks(audio_landmarks(clip_path), audio_landmarks(source_path))
    out = {
        "visual_offset_s": v[0], "visual_score": round(v[1], 3),
        "audio_offset_s": a[0], "audio_score": round(a[1], 3),
    }
    mc, dt = motion_curve(clip_path)
    ms, _ = motion_curve(source_path)
    mo = match_motion(mc, ms, dt)
    out["motion_offset_s"], out["motion_score"] = mo[0], round(mo[1], 3)
    if use_transcript:
        t = _match_transcript(transcript_signature(clip_path),
                              transcript_signature(source_path))
        out["transcript_offset_s"], out["transcript_score"] = t[0], t[1]
    return out


# ----------------------------------------------------------------------------
# MOTION CURVE — the temporal visual signature that actually works. Frame-to-frame
# change over time (magnitude only), cross-correlated against a candidate region.
# Magnitude + fuzzy correlation (never a hash) → survives FPS/format re-encoding AND
# reframe/crop. Validated: correct window corr 0.957 @offset vs wrong window 0.122.
# (The combinatorial visual HASH failed — visual doesn't quantize into stable keys
# like audio peaks; this is the fuzzy-temporal answer.)
# ----------------------------------------------------------------------------
def motion_curve(path, fps: float = 4.0):
    """Returns (curve, dt): per-sample mean abs frame difference at `fps`."""
    cap = cv2.VideoCapture(str(path))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(vfps / fps)))
    idx, prev, vals = 0, None, []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if idx % step == 0:
            g = cv2.cvtColor(cv2.resize(fr, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev is not None:
                vals.append(float(np.mean(np.abs(g - prev))))
            prev = g
        idx += 1
    cap.release()
    return np.asarray(vals, dtype=np.float32), 1.0 / fps


def match_motion(clip_curve, src_curve, dt: float, min_len: int = 8):
    """Slide the clip's motion curve across the source's (normalized cross-correlation).
    Returns (offset_seconds, score) with score = peak correlation (0..1)."""
    cc, cs = clip_curve, src_curve
    if len(cc) < min_len or len(cs) < len(cc):
        return (None, 0.0)
    a = (cc - cc.mean()) / (cc.std() + 1e-9)
    best_c, best_lag = -1e9, 0
    for lag in range(0, len(cs) - len(cc) + 1):
        b = cs[lag:lag + len(cc)]
        b = (b - b.mean()) / (b.std() + 1e-9)
        c = float(np.dot(a, b) / len(a))
        if c > best_c:
            best_c, best_lag = c, lag
    return (max(0.0, best_lag * dt), max(0.0, best_c))
