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
import subprocess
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
CANONICAL_TYPES = ("vod", "video")   # long-form originals — preferred edge targets
CANONICAL_RATIO = 0.3     # a long-form candidate with >=30% of the top hit's evidence outranks a
                          # 1:1 sibling duplicate (validated: true VODs carried 0.5-0.65x the
                          # matches of an indexed sibling clip of the same moment)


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


def pick_canonical(res, db):
    """Choose the edge target from find_source candidates: if the top hit is a
    derived copy (clip/short) but a LONG-FORM source is close behind, prefer the
    long-form — a sibling clip of the same moment matches 1:1 and outranks its own
    parent VOD on raw evidence. Returns (best, node, outranked_top_or_None)."""
    best = res[0]
    node = db.get(MediaNode, best["source_id"])
    if node is None or node.media_type in CANONICAL_TYPES:
        return best, node, None
    strength = lambda r: r["matches"] or r.get("score") or 0.0   # audio: matches; motion: score
    for r in res[1:]:
        n = db.get(MediaNode, r["source_id"])
        if (n is not None and n.media_type in CANONICAL_TYPES
                and strength(r) >= CANONICAL_RATIO * strength(best)):
            return r, n, best["source_id"]
    return best, node, None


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
    try:
        res = find_source(f, db, exclude_source_id=child_node.id)
    except mf.AudioDecodeError as e:
        # audio EXISTS but would not decode -> a failure, never a silent "no_source"
        shutil.rmtree(tmp, ignore_errors=True)
        return {"status": "failed", "error": f"AudioDecodeError: {e}"}
    if not res:
        res = find_source_by_text(f, db, exclude_source_id=child_node.id)
    if not res:
        res = find_source_by_motion(f, db, exclude_source_id=child_node.id)
    if not res:
        shutil.rmtree(tmp, ignore_errors=True)
        return {"status": "no_source"}
    best, src, outranked = pick_canonical(res, db)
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
                  "confirm": {k: cr.get(k) for k in ("confidence", "method", "n_agree", "independent")}}
    else:
        abs_off, edge_conf = best["offset"], best.get("concentration", 0.0)
        edge_method, detail = "audio_trace", dict(best)
    if outranked:      # sibling duplicate that outranked the canonical source on raw evidence
        detail["outranked_duplicate"] = outranked

    db.add(MediaEdge(child_id=child_node.id, parent_id=src.id, offset_seconds=abs_off,
                     confidence=edge_conf, method=edge_method, verified=False, detail=detail))
    db.commit()
    shutil.rmtree(tmp, ignore_errors=True)
    return {"status": "traced", "source_id": src.id, "offset": abs_off,
            "confidence": edge_conf, "method": edge_method}


# ============================================================================
# SEGMENT TRACING — the upgraded tracer (VALIDATION_REPORT cases 5-8). Instead of
# sliding the WHOLE child (which dilutes compilations/reactions and reports
# semantically wrong offsets for embedded footage), chunk the child into windows,
# trace each window against the whole corpus, and group windows into per-source
# SEGMENTS. Each source gets ONE edge with the segment list and a RELATION:
#   clipped_from — the child IS a cut of that source (covers >= CONTAINER_COVERAGE)
#   contains     — the child EMBEDS that source's footage (reaction, compilation)
# ============================================================================
WIN_S, HOP_S = 30.0, 15.0
SEG_PROGRESS_TOL = 10.0    # window offsets must progress in step with child time
MOTION_WIN_MIN = 0.65      # validated: true motion windows 0.62-0.92, spurious <=0.62
CONTAINER_COVERAGE = 0.7   # one source covering >= this fraction of the child -> clipped_from
LOCKSTEP_MIN = 0.85        # GLOBAL source span per second of child span. ~1.0 = a straight cut,
                           # >1 = a multi-piece edit that skips forward (still a cut), <1 = the
                           # source is LAGGING, i.e. playback with commentary. Coverage alone
                           # mislabeled both real reaction videos as clipped_from.
                           # PROVISIONAL: direction validated on controls; the exact threshold
                           # still needs measuring against the two real reaction videos
                           # (w2a measured ~0.83 by hand — close to this line).


def _ffprobe_duration(path):
    r = subprocess.run(["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def _cut_window(child_path, t, length, out):
    # re-encode (not -c copy): frame-accurate and guarantees decodable audio per window
    subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-ss", str(t), "-i", str(child_path),
                    "-t", str(length), "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "28", "-c:a", "aac", out], check=True, timeout=180)


def _group_segments(hits):
    """Group per-window hits into segments: same source, offsets progressing in step.
    Motion-only evidence needs >=2 agreeing windows (single-window motion is noise)."""
    segs = []
    for h in hits:
        last = segs[-1] if segs else None
        if (last is not None and last["source_id"] == h["sid"]
                and abs((h["off"] - last["_off"]) - (h["t"] - last["_t"])) <= SEG_PROGRESS_TOL):
            last["child_end"] = h["t"] + h["win"]
            last["_off"], last["_t"] = h["off"], h["t"]
            last["windows"] += 1
            last["_scores"].append(h["score"])
            last["_by"].add(h["by"])
        else:
            segs.append({"source_id": h["sid"], "child_start": h["t"], "child_end": h["t"] + h["win"],
                         "src_offset": h["off"], "windows": 1, "_win": h["win"],
                         "_scores": [h["score"]], "_by": {h["by"]}, "_off": h["off"], "_t": h["t"]})
    out = []
    for s in segs:
        s["by"] = "+".join(sorted(s.pop("_by")))
        s["mean_score"] = round(float(np.mean(s.pop("_scores"))), 3)
        # where the segment ENDS in the source = last window's offset + one window.
        # Kept (not discarded) so callers can compare source span against child span —
        # the lockstep test that separates `clipped_from` from `contains`.
        s["src_end_offset"] = round(float(s.pop("_off")) + float(s.pop("_win")), 2)
        s.pop("_t")
        if "audio" in s["by"] or s["windows"] >= 2:
            out.append(s)
    return out


def _confirm_segment(child_file, src, seg, tmp, buffer, headers):
    """Fuse-confirm one segment: the child PIECE vs the downloaded source region.
    fuse_signals caps waveform-only agreement, so shared-sound matches land in the
    verify band here. Returns (confidence, detail) or (None, None) if it couldn't run."""
    try:
        piece = os.path.join(tmp, "confirm_piece.mp4")
        plen = max(10.0, seg["child_end"] - seg["child_start"])
        _cut_window(child_file, seg["child_start"], plen, piece)
        start = max(0.0, seg["src_offset"] - buffer)
        region = os.path.join(tmp, "confirm_region.mp4")
        _ytdl_section(src.url, start, seg["src_offset"] + plen + buffer, region, headers=headers)
        cr = align_clip_to_source(piece, region)
        if not cr or cr.get("offset") is None:
            return None, {"confirm_error": "no_agreeing_signals"}
        return cr["confidence"], {k: cr.get(k) for k in ("confidence", "method", "n_agree", "independent")}
    except Exception as e:   # confirm is best-effort, but the reason must survive
        return None, {"confirm_error": f"{type(e).__name__}: {str(e)[:120]}"}


def trace_child_segments(child_node, db, headers=None, force=False, confirm=True,
                         win=WIN_S, hop=HOP_S, buffer=90, child_path=None, dry_run=False):
    """The upgraded tracer: windowed multi-source segment mapping. Returns
    {status, sources, results:[{source_id, relation, coverage, offset, confidence,
    segments}]} and (unless dry_run) writes one method='segment_trace' edge per
    source, verified=False -> human verify queue. `child_path` skips the download
    (testing); `dry_run` computes without touching edges."""
    if not dry_run:
        existing = db.query(MediaEdge).filter_by(child_id=child_node.id).all()
        if existing and not force:
            return {"status": "already_edged"}
        for e in existing:
            db.delete(e)
        if existing:
            db.commit()
    tmp = tempfile.mkdtemp(prefix="segtr_")
    try:
        f = child_path
        if f is None:
            f = os.path.join(tmp, "child.mp4")
            try:
                _ytdl(child_node.url, f, headers=headers)
            except Exception as e:
                return {"status": "download_failed", "error": str(e)[:200]}
        total = _ffprobe_duration(f)
        if total < 5:
            return {"status": "too_short"}

        # 1) NARROW per window: audio against the whole corpus, motion as fallback
        eff_win = min(win, total)
        hits, t = [], 0.0
        while True:
            wf = os.path.join(tmp, f"w{int(t)}.mp4")
            try:
                _cut_window(f, t, eff_win, wf)
                res = find_source(wf, db, exclude_source_id=child_node.id)
                if res:
                    best, node, _ = pick_canonical(res, db)
                    if node is not None:
                        hits.append({"t": t, "win": eff_win, "sid": node.id, "off": best["offset"],
                                     "by": "audio", "score": best["concentration"]})
                else:
                    mres = find_source_by_motion(wf, db, exclude_source_id=child_node.id,
                                                 min_corr=MOTION_WIN_MIN)
                    if mres:
                        hits.append({"t": t, "win": eff_win, "sid": mres[0]["source_id"],
                                     "off": mres[0]["offset"], "by": "motion", "score": mres[0]["score"]})
            except mf.AudioDecodeError:
                # NOT a skippable window: audio decoding is broken, so every remaining
                # window would "miss" too and the child would be filed as no_source.
                raise
            except Exception as e:
                print(f"   window at {t:.0f}s skipped: {type(e).__name__}: {e}")
            finally:
                try:
                    os.remove(wf)
                except OSError:
                    pass
            t += hop
            if t >= total - 4 or total <= eff_win:
                break

        segs = _group_segments(hits)
        if not segs:
            return {"status": "no_source"}

        # 2) per-source aggregation: coverage -> relation; confirm the strongest segment
        by_src = defaultdict(list)
        for s in segs:
            by_src[s["source_id"]].append(s)
        results = []
        for sid, ss in by_src.items():
            src = db.get(MediaNode, sid)
            if src is None:
                continue
            covered = sum(min(s["child_end"], total) - s["child_start"] for s in ss)
            coverage = round(min(1.0, covered / total), 3)
            # LOCKSTEP: coverage alone CANNOT tell a cut from a reaction — a reaction that
            # plays the whole original also covers ~100% of its own runtime (measured: two
            # real reaction videos scored coverage 0.99 and 1.00). The discriminator is how
            # much SOURCE time each second of CHILD consumed: a true cut advances through the
            # source in step with child time (~1.0), while playback with commentary pauses,
            # so the source falls behind.
            # Compare GLOBAL spans, never per-segment sums: summing per segment cancels the
            # very evidence we need, because each individual playing stretch of a paused
            # reaction is itself lockstep-1.0 — the lag lives in the GAPS BETWEEN segments.
            # (Worked example, a real reaction: per-segment sums give 210/210 = 1.0 and
            # mislabel it; global spans give 149/180 = 0.83 and catch it.)
            src_lo = min(s["src_offset"] for s in ss)
            src_hi = max(s["src_end_offset"] for s in ss)
            child_span = max(s["child_end"] for s in ss) - min(s["child_start"] for s in ss)
            lockstep = round((src_hi - src_lo) / child_span, 3) if child_span > 0 else 0.0
            # A cut may SKIP FORWARD (lockstep > 1 for a multi-piece edit) but never REWINDS.
            # Playback with commentary stalls and scrubs back, which is the giveaway.
            ordered = sorted(ss, key=lambda s: s["child_start"])
            rewinds = any(b["src_offset"] + SEG_PROGRESS_TOL < a["src_offset"]
                          for a, b in zip(ordered, ordered[1:]))
            relation = ("clipped_from"
                        if (coverage >= CONTAINER_COVERAGE
                            and lockstep >= LOCKSTEP_MIN and not rewinds)
                        else "contains")
            strongest = max(ss, key=lambda s: (s["windows"], s["mean_score"]))
            conf, cdetail = (_confirm_segment(f, src, strongest, tmp, buffer, headers)
                             if confirm else (None, None))
            if conf is None:
                # structural evidence only: multi-window progressing offsets are strong,
                # a single window stays in the verify band
                structural = strongest["mean_score"] if "audio" in strongest["by"] \
                    else 0.7 * strongest["mean_score"]
                conf = min(0.75 if strongest["windows"] >= 2 else 0.5, structural)
            first = min(ss, key=lambda s: s["child_start"])
            results.append({"source_id": sid, "relation": relation, "coverage": coverage,
                            "lockstep": lockstep, "rewinds": rewinds,
                            "offset": float(first["src_offset"]), "confidence": round(float(conf), 3),
                            "segments": ss, "confirm": cdetail})
        if not results:
            return {"status": "no_source"}
        results.sort(key=lambda r: r["coverage"], reverse=True)

        if not dry_run:
            for r in results:
                db.add(MediaEdge(child_id=child_node.id, parent_id=r["source_id"],
                                 offset_seconds=r["offset"], confidence=r["confidence"],
                                 method="segment_trace", relation=r["relation"], verified=False,
                                 detail={"coverage": r["coverage"], "lockstep": r["lockstep"],
                                         "rewinds": r["rewinds"], "segments": r["segments"],
                                         "confirm": r["confirm"]}))
            db.commit()
        return {"status": "traced", "sources": len(results), "results": results}
    except mf.AudioDecodeError as e:
        # audio present but undecodable: record FAILED (retryable) — never no_source
        return {"status": "failed", "error": f"AudioDecodeError: {e}"}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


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
