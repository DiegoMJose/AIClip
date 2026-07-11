"""
Shazam-for-clips — the GLOBAL audio-landmark index + source tracing.

`index_source_landmarks` pours a source's landmark hashes into the LandmarkIndex
table (the "Shazam library"). `find_source` takes ANY clip and traces it to its
origin across the WHOLE corpus by content — regardless of who posted it, what the
channel is called, or whether it has any metadata. That content-based tracing is
the thing a normal scraper can't do.

Reuses media_fingerprint (the hash function) + aligner's download helpers.
"""
# --- path bootstrap: find sibling scrapper modules + shared src/ modules ---
import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__))
for _p in (_HERE, _os.path.join(_HERE, _os.pardir, "src")):
    if _p not in _sys.path: _sys.path.insert(0, _p)
import os
import tempfile
from collections import defaultdict

import zlib
import shutil

import numpy as np
import media_fingerprint as mf
from aligner import _ytdl, _ytdl_section, align_clip_to_source
from database_models import LandmarkIndex, MediaNode, MediaEdge, TranscriptIndex

SOURCE_STORE = _os.path.join(_HERE, "source_store")   # low-res source videos (local dev; cloud object-store later)

NGRAM_N = 3       # 3-word phrases: distinctive enough to be individual, short enough to survive Whisper errors
CONFIRM_MIN = 0.55   # multi-signal (audio+visual+transcript) agreement required to ACCEPT a traced match
HASH_SOURCE_CAP = 50  # a landmark hash in >this many sources is non-distinctive noise → ignore (stopword)
MIN_CONCENTRATION = 0.02  # a candidate whose matches SCATTER (near/total below this) is coincidental noise,
                          # not an aligned segment — long sources otherwise leak 25+ random matches. Observed
                          # noise ~0.005; real aligned matches are far higher, so this only culls junk.


def index_source_landmarks(node, db, span=None, chunk_s=600, batch=5000):
    """Index a source into the global LandmarkIndex (idempotent — skips if already
    indexed). Stores ABSOLUTE source times so offsets are comparable across spans.
    Audio-only + chunked so multi-hour VODs stay memory-safe."""
    if db.query(LandmarkIndex.id).filter_by(source_id=node.id).first():
        return {"source": node.id, "status": "already_indexed"}
    tmp = tempfile.mkdtemp(prefix="shz_")
    af = os.path.join(tmp, "src.m4a")
    try:
        if span:
            _ytdl_section(node.url, span[0], span[1], af, audio_only=True)
        else:
            _ytdl(node.url, af, timeout=3600)   # full source audio — multi-hour VODs
        lm = mf.audio_landmarks_chunked(af, chunk_s=chunk_s)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    base = span[0] if span else 0
    rows = [{"hash": int(h), "source_id": node.id, "t_seconds": float(t) + base} for h, t in lm]
    for i in range(0, len(rows), batch):
        db.bulk_insert_mappings(LandmarkIndex, rows[i:i + batch])
    db.commit()
    return {"source": node.id, "landmarks": len(lm)}


def find_source(clip_path, db, min_matches=25, top_k=3, exclude_source_id=None):
    """Trace a clip to its source across the entire indexed corpus.

    One query against the hash index gathers every coinciding landmark, then per
    candidate source we histogram (source_time - clip_time): the source whose
    histogram has the tallest bin is the origin, that bin's offset is WHERE, and its
    height is the evidence. Returns ranked candidates (empty = not in our corpus).
    """
    clip_lm = mf.audio_landmarks(clip_path)
    if not clip_lm:
        return []
    clip_by_hash = defaultdict(list)
    for h, t in clip_lm:
        clip_by_hash[int(h)].append(t)
    hashes = list(clip_by_hash.keys())

    rows = []   # chunk the IN(...) — psycopg caps bind params at 65535 (long clips exceed it)
    for i in range(0, len(hashes), 20000):
        rows += (db.query(LandmarkIndex.hash, LandmarkIndex.source_id, LandmarkIndex.t_seconds)
                 .filter(LandmarkIndex.hash.in_(hashes[i:i + 20000])).all())

    # POSTING CAP: a hash that resolves to too many sources is non-distinctive noise
    # (generic sound / silence / trending music) — drop it, like a search-engine stopword.
    # Bounds query work as the corpus grows AND rejects shared-audio false positives.
    src_per_hash = defaultdict(set)
    for h, sid, st in rows:
        src_per_hash[h].add(sid)
    noisy = {h for h, srcs in src_per_hash.items() if len(srcs) > HASH_SOURCE_CAP}

    per_source = defaultdict(lambda: defaultdict(int))   # source -> offset_bin -> count
    for h, sid, st in rows:
        if h in noisy:
            continue
        for ct in clip_by_hash.get(h, ()):
            per_source[sid][round(st - ct)] += 1

    out = []
    for sid, bins in per_source.items():
        if sid == exclude_source_id:          # a node indexed as a source matches ITSELF perfectly
            continue
        best = max(bins, key=bins.get)
        near = sum(bins.get(best + d, 0) for d in (-1, 0, 1))   # ±1s jitter
        total = sum(bins.values())
        if near >= min_matches and (near / max(1, total)) >= MIN_CONCENTRATION:
            out.append({"source_id": sid, "offset": float(max(0, best)),
                        "matches": near, "score": round(near / max(1, len(clip_lm)), 3),
                        "concentration": round(near / max(1, total), 3)})
    out.sort(key=lambda r: r["matches"], reverse=True)
    return out[:top_k]


def index_source_motion(node, db, fps: float = 4.0, headers=None):
    """Store a source's frame-diff MOTION CURVE (float32 bytes) so the visual side can
    NARROW when audio fails (reactions / audio-swaps). Downloads the low-res video once
    and keeps it (stored_path) — the source-video backbone. Idempotent."""
    if node.motion_curve is not None:
        return {"source": node.id, "status": "already_motion_indexed"}
    _os.makedirs(SOURCE_STORE, exist_ok=True)
    path = node.stored_path if (node.stored_path and _os.path.exists(node.stored_path)) \
        else _os.path.join(SOURCE_STORE, f"{node.id}.mp4")
    if not _os.path.exists(path):
        try:
            # low-res VIDEO (frames needed for motion); full source → long timeout
            _ytdl(node.url, path, headers=headers, timeout=3600)
        except Exception as e:
            return {"source": node.id, "status": "download_failed", "error": str(e)[:150]}
    cc, dt = mf.motion_curve(path, fps=fps)
    if len(cc) < 8:
        return {"source": node.id, "status": "too_short"}
    node.motion_curve = np.asarray(cc, dtype=np.float32).tobytes()
    node.motion_dt = float(dt)
    node.stored_path = path
    db.commit()
    return {"source": node.id, "status": "ok", "samples": len(cc)}


def find_source_by_motion(clip_path, db, exclude_source_id=None, min_corr: float = 0.45, top_k=3):
    """VISUAL narrowing fallback: correlate the clip's motion curve against every source
    that has a stored motion curve. No global index (that's the constellation that failed) —
    a bounded all-pairs 1D correlation, cheap because curves are tiny. Rescues audio-fails
    (reaction commentary, trending-sound swaps) where find_source/find_source_by_text return
    nothing. Return shape matches find_source so trace_child's confirm path is unchanged."""
    cc, dt = mf.motion_curve(clip_path)
    if len(cc) < 8:
        return []
    out = []
    for node in db.query(MediaNode).filter(MediaNode.motion_curve.isnot(None)):
        if node.id == exclude_source_id:
            continue
        sc = np.frombuffer(node.motion_curve, dtype=np.float32)
        off, corr = mf.match_motion(cc, sc, dt)
        if off is not None and corr >= min_corr:
            out.append({"source_id": node.id, "offset": float(off),
                        "matches": 0, "score": round(corr, 3), "concentration": round(corr, 3)})
    out.sort(key=lambda r: r["score"], reverse=True)
    return out[:top_k]


def trace_child(child_node, db, headers=None, force=False, confirm=True, buffer=90):
    """Trace a child to its source, then CONFIRM with visual+transcript before
    accepting — kills audio-coincidence false positives (e.g. comedy skits sharing
    music). Flow: audio narrows (or transcript fallback) → download the narrowed
    region → multi-signal match (audio+visual+transcript) must agree (>=CONFIRM_MIN)
    → write verified=False edge. Downloads VIDEO (frames needed for the visual check)."""
    existing = db.query(MediaEdge).filter_by(child_id=child_node.id).all()
    if existing and not force:
        return {"status": "already_edged"}
    for e in existing:                 # force=True → replace the old edge(s)
        db.delete(e)
    if existing:
        db.commit()
    tmp = tempfile.mkdtemp(prefix="trace_")
    f = os.path.join(tmp, "child.mp4")
    try:
        _ytdl(child_node.url, f, headers=headers)        # video (audio + frames)
    except Exception as e:
        shutil.rmtree(tmp, ignore_errors=True)
        return {"status": "download_failed", "error": str(e)}

    # 1) NARROW: audio landmarks → transcript n-grams (audio-swap rescue) → MOTION curve
    #    (visual rescue: reactions / trending-sound swaps where audio+words are gone but the
    #    footage on screen still moves the same way). Motion narrows only against sources that
    #    were motion-indexed; confirm still runs afterward.
    res = find_source(f, db, exclude_source_id=child_node.id)
    if not res:
        res = find_source_by_text(f, db, exclude_source_id=child_node.id)
    if not res:
        res = find_source_by_motion(f, db, exclude_source_id=child_node.id)
    if not res:
        shutil.rmtree(tmp, ignore_errors=True)
        return {"status": "no_source"}
    best = res[0]
    src = db.get(MediaNode, best["source_id"])
    if src is None:    # stale index rows (source node deleted after indexing)
        shutil.rmtree(tmp, ignore_errors=True)
        return {"status": "no_source", "stale_source_id": best["source_id"]}

    # 2) CONFIRM: multi-signal match on just the narrowed region; reject if signals disagree
    if confirm and src is not None:
        dur = int(child_node.duration or 40)
        start = max(0.0, best["offset"] - buffer)
        region = os.path.join(tmp, "region.mp4")
        cr = None
        try:
            _ytdl_section(src.url, start, best["offset"] + dur + buffer, region, headers=headers)
            cr = align_clip_to_source(f, region)         # fused audio+visual+transcript
        except Exception:
            cr = None
        if not cr or cr.get("offset") is None or cr["confidence"] < CONFIRM_MIN:
            shutil.rmtree(tmp, ignore_errors=True)
            return {"status": "rejected_confirm", "audio_candidate": best["source_id"],
                    "confirm_conf": round((cr or {}).get("confidence", 0.0), 3)}
        abs_off = start + cr["offset"]
        edge_conf, edge_method = cr["confidence"], "av_confirmed"   # signals listed in detail.confirm.method
        detail = {"narrow": {k: best.get(k) for k in ("matches", "score", "concentration")},
                  "confirm": {k: cr.get(k) for k in ("confidence", "method", "n_agree")}}
    else:
        abs_off, edge_conf = best["offset"], best.get("concentration", 0.0)
        edge_method, detail = "audio_trace", best

    db.add(MediaEdge(child_id=child_node.id, parent_id=src.id, offset_seconds=abs_off,
                     confidence=edge_conf, method=edge_method, verified=False, detail=detail))
    db.commit()
    shutil.rmtree(tmp, ignore_errors=True)
    return {"status": "traced", "source_id": src.id, "offset": abs_off,
            "confidence": edge_conf, "method": edge_method}


def trace_pending_children(db, limit=50, platforms=("youtube", "tiktok"), headers=None):
    """Trace all children (shorts/clips/tiktoks) that have no edge yet → verify queue.
    Twitch clips already carry native edges, so default to YouTube/TikTok."""
    edged = db.query(MediaEdge.child_id)
    children = (db.query(MediaNode)
                .filter(MediaNode.media_type.in_(("short", "clip")),
                        MediaNode.platform.in_(platforms),
                        ~MediaNode.id.in_(edged))
                .limit(limit).all())
    out = {"traced": 0, "no_source": 0, "failed": 0}
    for c in children:
        r = trace_child(c, db, headers=headers)
        if r["status"] == "traced":
            out["traced"] += 1
        elif r["status"] == "no_source":
            out["no_source"] += 1
        else:
            out["failed"] += 1
    return out


# ============================================================================
# Transcript n-gram index — "Shazam for words" (the audio-swapped-TikTok rescue).
# Same inverted-index + offset-histogram design as the audio index, but the keys
# are n-grams of the spoken words instead of audio peak-pairs. Heavier to BUILD
# (Whisper on the whole source), so use it where audio matching fails.
# ============================================================================
def _ngrams(words, n=NGRAM_N):
    """Yield (crc32(phrase), time_of_first_word) for each n-gram of [(word,t),...]."""
    for i in range(len(words) - n + 1):
        phrase = " ".join(w for w, _ in words[i:i + n])
        yield zlib.crc32(phrase.encode()), words[i][1]


def index_source_transcript(node, db, span=None, n=NGRAM_N, batch=5000):
    """Whisper-transcribe a source → n-gram inverted index. Idempotent. Heavier than
    the audio index (Whisper on the source), but rescues audio-swapped clips."""
    if db.query(TranscriptIndex.id).filter_by(source_id=node.id).first():
        return {"source": node.id, "status": "already_indexed"}
    tmp = tempfile.mkdtemp(prefix="shztr_")
    af = os.path.join(tmp, "src.m4a")
    try:
        if span:
            _ytdl_section(node.url, span[0], span[1], af, audio_only=True)
        else:
            _ytdl(node.url, af, timeout=3600)   # full source audio — multi-hour VODs
        words = mf.transcript_signature(af)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    base = span[0] if span else 0
    rows = [{"ngram": int(h), "source_id": node.id, "t_seconds": float(t) + base}
            for h, t in _ngrams(words, n)]
    for i in range(0, len(rows), batch):
        db.bulk_insert_mappings(TranscriptIndex, rows[i:i + batch])
    db.commit()
    return {"source": node.id, "ngrams": len(rows), "words": len(words)}


def find_source_by_text(clip_path, db, min_matches=10, top_k=3, exclude_source_id=None):
    """Trace a clip by its SPOKEN WORDS (n-gram lookup) — for audio-swapped clips
    where the audio fingerprint dies but speech survives. Empty if too little speech
    or not in the corpus."""
    words = mf.transcript_signature(clip_path)
    if len(words) < NGRAM_N + 2:
        return []
    clip_by_ngram = defaultdict(list)
    for h, t in _ngrams(words):
        clip_by_ngram[h].append(t)
    grams = list(clip_by_ngram.keys())
    rows = []   # chunk the IN(...) for the same param-limit reason
    for i in range(0, len(grams), 20000):
        rows += (db.query(TranscriptIndex.ngram, TranscriptIndex.source_id, TranscriptIndex.t_seconds)
                 .filter(TranscriptIndex.ngram.in_(grams[i:i + 20000])).all())
    src_per_gram = defaultdict(set)   # posting cap: common phrases ("what's up guys") are stopwords
    for h, sid, st in rows:
        src_per_gram[h].add(sid)
    noisy = {h for h, srcs in src_per_gram.items() if len(srcs) > HASH_SOURCE_CAP}
    per_source = defaultdict(lambda: defaultdict(int))
    for h, sid, st in rows:
        if h in noisy:
            continue
        for ct in clip_by_ngram.get(h, ()):
            per_source[sid][round(st - ct)] += 1
    out = []
    for sid, bins in per_source.items():
        if sid == exclude_source_id:
            continue
        best = max(bins, key=bins.get)
        near = sum(bins.get(best + d, 0) for d in (-2, -1, 0, 1, 2))   # word timing looser than audio
        total = sum(bins.values())
        if near >= min_matches:
            out.append({"source_id": sid, "offset": float(max(0, best)), "matches": near,
                        "method": "transcript", "concentration": round(near / max(1, total), 3)})
    out.sort(key=lambda r: r["matches"], reverse=True)
    return out[:top_k]
