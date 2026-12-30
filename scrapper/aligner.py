"""
Aligner — connect a child clip to the source window it came from, writing
media_edges. Reuses media_fingerprint's 3 signals (transcript + audio + visual)
and fuses them by OFFSET-AGREEMENT: signals that point to the same timestamp
corroborate each other (true matches agree, e.g. 30/30/30; false matches scatter,
80/71/21). For long sources it narrows with the transcript first (find the clip's
words in the source → jump to the region) so a 30s clip can be located in a
multi-hour VOD without a brute-force slide.

Confidence routes the edge: accept (auto), verify (human queue), reject. Writes
nothing to train — this only builds the graph's edges.
"""
# --- path bootstrap: find sibling scrapper modules + shared src/ modules ---
import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__))
for _p in (_HERE, _os.path.join(_HERE, _os.pardir, "src")):
    if _p not in _sys.path: _sys.path.insert(0, _p)
import os
import pickle
import shutil
import tempfile
import subprocess
import difflib
from pathlib import Path

import numpy as np

import media_fingerprint as mf
from database_models import MediaNode, MediaEdge

ACCEPT, VERIFY = 0.75, 0.40          # confidence thresholds (uncertain → human verify)
_INDEX_DIR = Path(__file__).parent / "storage" / "align_index"   # cached source landmark indexes

# Per-signal reliability on REAL (re-encoded) clips: transcript + landmark-audio are
# trustworthy; whole-frame visual pHash is noisy across encodings → corroboration only.
# motion = temporal frame-diff cross-correlation (validated 0.957 vs 0.122, reframe/
# re-encode robust) → weighted above the crude whole-frame pHash "visual", below the
# heavy lifters audio/transcript. pose/body-activity was dropped (failed: NEG>POS).
RELIABILITY = {"transcript": 1.0, "audio": 1.0, "motion": 0.7, "visual": 0.55}

# Floors on RAW scores (VALIDATION_REPORT.md), two tiers: PROPOSING an offset alone
# demands the strict floor (true motion scored 0.62-0.92, spurious <=0.62; random
# pHash sim ~0.5). CORROBORATING an offset another signal anchored is safe at a
# looser floor — a spurious signal rarely lands within tolerance of the anchor by
# chance (measured: Twitch clip->VOD motion corr 0.60 @7s from the audio offset —
# real, but sub-floor + out-of-tolerance under single-tier rules).
SIGNAL_FLOOR = {"transcript": 0.30, "audio": 0.25, "motion": 0.65, "visual": 0.75}
CORROBORATE_FLOOR = {"transcript": 0.30, "audio": 0.25, "motion": 0.50, "visual": 0.60}
# Per-signal agreement tolerance (s): motion curves (4fps frame-diff on low-res
# renditions) localize more coarsely than landmark audio.
AGREE_TOL = {"transcript": 5.0, "audio": 5.0, "motion": 10.0, "visual": 5.0}

# Max confidence when NO audio-independent signal (motion/visual) agrees. Audio and
# transcript share the waveform — a swapped-in trending sound carries its own lyrics —
# so together they can only route a match to human verify, never auto-accept.
# (The case-15 shared-sound false positive: audio+transcript alone hit conf 1.0.)
INDEP_CAP = 0.45


def route(conf: float) -> str:
    return "accept" if conf >= ACCEPT else ("verify" if conf >= VERIFY else "reject")


def fuse_signals(m: dict, agree_tol: float = None) -> dict:
    """Fuse per-signal (offset, score) → one (offset, confidence, method).
    A signal must clear SIGNAL_FLOOR to ANCHOR a candidate offset, and only the
    looser CORROBORATE_FLOOR to agree with one (offset agreement is itself
    evidence). Agreeing signals combine with a probabilistic OR (1 - ∏(1-s)),
    EXCEPT audio+transcript, which are one correlated signal (words ride on the
    waveform) and merge as max, not product. If no audio-independent signal
    (motion/visual) agrees, confidence is capped at INDEP_CAP — shared-audio
    matches can route to verify, never accept."""
    sig = []
    for n in ("transcript", "audio", "motion", "visual"):
        o, s = m.get(f"{n}_offset_s"), m.get(f"{n}_score") or 0.0
        if o is not None and s >= CORROBORATE_FLOOR[n]:
            sig.append((n, o, s * RELIABILITY[n], s))   # weighted + raw
    anchors = [off for n, off, _, raw in sig if raw >= SIGNAL_FLOOR[n]]
    if not anchors:
        return {"offset": None, "confidence": 0.0, "method": None, "n_agree": 0,
                "independent": False, "detail": m}
    best = None
    for off in anchors:
        tol = agree_tol
        agree = [(n, o, s) for n, o, s, _ in sig
                 if abs(o - off) <= (tol if tol is not None else AGREE_TOL[n])]
        names = {n for n, _, _ in agree}
        independent = bool(names & {"motion", "visual"})
        waveform = [s for n, _, s in agree if n in ("audio", "transcript")]
        groups = ([max(waveform)] if waveform else []) \
            + [s for n, _, s in agree if n in ("motion", "visual")]
        prod = 1.0
        for s in groups:
            prod *= (1.0 - min(0.99, s))
        conf = 1.0 - prod
        if not independent:
            conf = min(conf, INDEP_CAP)
        cand = {"offset": float(np.median([o for _, o, _ in agree])),
                "confidence": round(conf, 3),
                "method": "+".join(sorted(names)),
                "n_agree": len(agree), "independent": independent, "detail": m}
        if best is None or cand["confidence"] > best["confidence"]:
            best = cand
    return best


def align_clip_to_source(child_path, source_path, sample_fps: float = 1.0) -> dict:
    """Precise multi-signal match of a child against a (manageable) source/region."""
    return fuse_signals(mf.match(child_path, source_path, sample_fps))


def narrow_by_transcript(child_words, source_words, min_run: int = 4) -> list:
    """Candidate source offsets where the child's words occur in the source's —
    fast text search that makes long sources tractable. Returns offsets (seconds)."""
    if len(child_words) < min_run or len(source_words) < min_run:
        return []
    cw, ct = [w for w, _ in child_words], [t for _, t in child_words]
    sw, st = [w for w, _ in source_words], [t for _, t in source_words]
    sm = difflib.SequenceMatcher(None, sw, cw, autojunk=False)
    return [st[b.a] - ct[b.b] for b in sm.get_matching_blocks() if b.size >= min_run]


# --- download helpers (low-res; clips/regions only, never whole VODs) -----------
# Invoke yt-dlp via the venv's Python (PATH-independent) so it works even when the
# venv isn't activated / yt-dlp isn't on PATH (the small-run bug).
import sys
YTDLP = [sys.executable, "-m", "yt_dlp"]


def _hdr_args(headers):
    out = []
    for k, v in (headers or {}).items():
        out += ["--add-header", f"{k}:{v}"]
    return out


def _ytdl(url, out, headers=None, audio_only=False, timeout=300):
    # audio_only avoids YouTube's video n-challenge (HTTP 403) and is all tracing needs.
    # timeout: 300s suits clips/shorts; full-source downloads (indexing) must pass more.
    fmt = "worstaudio/worst" if audio_only else "worst"
    args = _hdr_args(headers) + ["-q", "-f", fmt, "-o", out, url]
    subprocess.run(YTDLP + args, check=True, timeout=timeout)


def _ytdl_section(url, start, end, out, audio_only=False, headers=None):
    fmt = "worstaudio/worst" if audio_only else "worst"
    # NOTE: no --force-keyframes-at-cuts — it throws ffmpeg code 8 on YouTube, and we
    # don't need frame-accuracy here (buffers + audio-landmark give the precise offset).
    args = _hdr_args(headers) + ["-q", "-f", fmt, "--download-sections", f"*{start}-{end}", "-o", out, url]
    subprocess.run(YTDLP + args, check=True, timeout=600)


def index_source_audio(node, db, span=None, chunk_s=600):
    """Build + cache a source's AUDIO-LANDMARK index (audio-only, chunked → memory
    stays bounded on multi-hour VODs). This is the SCALABLE narrowing: index a
    source once, then every clip locates against it instantly — Whisper never
    touches the whole source, only the matched region later. `span`=(start,end)
    limits the indexed range (used for tractable validation). Returns the
    landmark list; caches it to disk + node.align_fp_path."""
    _INDEX_DIR.mkdir(parents=True, exist_ok=True)
    cache = _INDEX_DIR / f"{node.id}.pkl"
    if node.align_fp_path and Path(node.align_fp_path).exists():
        with open(node.align_fp_path, "rb") as f:
            return pickle.load(f)
    tmp = tempfile.mkdtemp(prefix="idx_")
    af = os.path.join(tmp, "src_audio.m4a")
    try:
        if span:
            _ytdl_section(node.url, span[0], span[1], af, audio_only=True)
        else:
            # full source audio (yt-dlp picks worst incl. audio) — multi-hour VODs
            _ytdl(node.url, af, timeout=3600)
        lm = mf.audio_landmarks_chunked(af, chunk_s=chunk_s)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    with open(cache, "wb") as f:
        pickle.dump(lm, f)
    node.align_fp_path = str(cache)
    db.commit()
    return lm


def align_child(child_node, db, buffer=90, child_dur=40, max_sources=15,
                source_span=None) -> dict:
    """Align one child MediaNode to a same-creator source; write a media_edge.
    NARROWS via the cached audio-landmark index (instant lookup, no Whisper on the
    source), then runs the precise multi-signal match on just the located region.
    Confidence routes the edge. `source_span` limits indexing for validation."""
    sources = (db.query(MediaNode)
               .filter(MediaNode.creator_handle == child_node.creator_handle,
                       MediaNode.media_type.in_(("vod", "video")),
                       MediaNode.id != child_node.id).limit(max_sources).all())
    if not sources:
        return {"status": "no_sources"}

    tmp = tempfile.mkdtemp(prefix="align_")
    try:
        child_f = os.path.join(tmp, "child.mp4")
        _ytdl(child_node.url, child_f)
        child_lm = mf.audio_landmarks(child_f)

        best = None
        span0 = source_span[0] if source_span else 0
        for src in sources:
            try:
                src_lm = index_source_audio(src, db, span=source_span)   # cheap, cached
            except Exception:
                continue
            off, ascore = mf.match_audio_landmarks(child_lm, src_lm)      # instant narrowing
            if off is None:
                continue
            abs_off = span0 + off
            start = max(0, abs_off - buffer)
            region = os.path.join(tmp, f"r_{src.id[:6]}_{int(abs_off)}.mp4")
            try:
                _ytdl_section(src.url, start, abs_off + child_dur + buffer, region)
                res = align_clip_to_source(child_f, region)               # precise multi-signal on region
            except Exception:
                res = None
            if res and res["offset"] is not None:
                res["abs_offset"] = start + res["offset"]
            else:                       # region match failed → fall back to the landmark hit
                res = {"offset": off, "abs_offset": abs_off, "confidence": round(ascore, 3),
                       "method": "audio", "n_agree": 1, "detail": {"audio_score": ascore}}
            res["source_id"] = src.id
            if best is None or res["confidence"] > best["confidence"]:
                best = res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if best is None:
        return {"status": "no_match"}
    decision = route(best["confidence"])
    if decision != "reject":
        db.add(MediaEdge(child_id=child_node.id, parent_id=best["source_id"],
                         offset_seconds=best["abs_offset"], confidence=best["confidence"],
                         method=best["method"], verified=False, detail=best["detail"]))
        db.commit()
    return {"status": decision, "confidence": best["confidence"],
            "offset": best.get("abs_offset"), "method": best["method"],
            "source_id": best["source_id"]}
