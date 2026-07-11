"""
M3 miner — turns the media graph into (X, y) training rows. PURE DATA COLLECTION:
it writes TrainingExample rows and trains NOTHING.

For a source node (VOD/video) it:
  - POSITIVES: takes its clip edges (each = an offset + view count), fingerprints
    that window, label = clip views relative to the creator's baseline.
  - NEGATIVES: samples un-clipped windows, fingerprints them, label = below baseline.
Cost-aware: only downloads + fingerprints the windows it needs (not the whole VOD).
Reuses the production sensor stack (ProductionAnalyzer._analyze_live_segment) so the
fingerprint is identical to what the live pipeline produces. Platform-agnostic —
works for Twitch now and YouTube/TikTok edges later, unchanged.
"""
# --- path bootstrap: find sibling scrapper modules + shared src/ modules ---
import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__))
for _p in (_HERE, _os.path.join(_HERE, _os.pardir, "src")):
    if _p not in _sys.path: _sys.path.insert(0, _p)
import os
import random
import shutil
import tempfile
import subprocess
from pathlib import Path

import numpy as np
from sqlalchemy import or_

from database_models import MediaNode, MediaEdge, TrainingExample
from deeplearning import build_fingerprint, build_model_input, compute_relative_label


def creator_baseline(db, creator_handle, floor=10.0):
    """Per-CREATOR baseline = median of clips that actually got traction (views>0),
    across ALL their VODs, floored so it never collapses to ~0. A per-VOD median
    gets dragged toward zero by the many never-watched clips, which inflates every
    label and destroys discrimination — this avoids that."""
    vod_ids = [n.id for n in db.query(MediaNode)
               .filter_by(creator_handle=creator_handle, media_type="vod").all()]
    if not vod_ids:
        return floor
    views = [(e.detail or {}).get("views") or 0
             for e in db.query(MediaEdge).filter(MediaEdge.parent_id.in_(vod_ids)).all()]
    viewed = [v for v in views if v > 0]          # drop the dead/never-watched clips
    if not viewed:
        return floor
    return max(floor, float(np.median(viewed)))


def _download_window(url, start, end, out):
    """Download just [start,end] of a source at low res (no full-VOD download)."""
    import sys
    subprocess.run(
        # venv's yt-dlp (PATH-independent); no --force-keyframes-at-cuts (ffmpeg code 8 on YouTube)
        [sys.executable, "-m", "yt_dlp", "-q", "-f", "worst",
         "--download-sections", f"*{start}-{end}", "-o", out, url],
        check=True, timeout=240,
    )


def _fingerprint_window(file, analyzer, context):
    """Fingerprint one window file via the production sensor path. Returns (fp, X)
    or None if the window gated out as dead air."""
    sugg, _ = analyzer._analyze_live_segment(Path(file), {"platform": "twitch", "channel": ""}, 0.0, 1)
    if not sugg:
        return None
    s = sugg[0]
    fp = s.get("fingerprint") or build_fingerprint(s)
    x = build_model_input({**s, "fingerprint": fp}, context)
    return fp, x


def mine_vod(vod_external_id, db, analyzer, n_pos=5, n_neg=10, win=30):
    """Mine one VOD into TrainingExample rows. Writes data only; no training."""
    vod = (db.query(MediaNode)
           .filter_by(platform="twitch", media_type="vod", external_id=str(vod_external_id)).first())
    if not vod:
        return {"error": "VOD not in media graph (run the connector first)"}
    # GATE: only mine from human-VERIFIED edges (or twitch_native, which are ground
    # truth from Twitch's own vod_offset). Unverified aligner output is never turned
    # into training data — so nothing bad reaches the model, nothing needs resetting.
    edges = (db.query(MediaEdge)
             .filter(MediaEdge.parent_id == vod.id,
                     or_(MediaEdge.verified.is_(True), MediaEdge.method == "twitch_native"))
             .all())
    if not edges:
        return {"error": "no verified/native edges for this VOD (verify in the UI first)"}

    baseline = creator_baseline(db, vod.creator_handle)   # per-creator, floored
    context = {"source_views": vod.views or 0, "source_followers": 0,
               "baseline_median_views": baseline}
    pos_offsets = {int(e.offset_seconds) for e in edges if e.offset_seconds is not None}
    pos_edges = sorted(edges, key=lambda e: (e.detail or {}).get("views") or 0, reverse=True)[:n_pos]

    tmp = tempfile.mkdtemp(prefix="mine_")
    written = {"pos": 0, "neg": 0, "skipped": 0}

    def _store(off, is_pos, views):
        f = os.path.join(tmp, f"{'pos' if is_pos else 'neg'}_{off}.mp4")
        try:
            _download_window(vod.url, off, off + win, f)
            r = _fingerprint_window(f, analyzer, context)
            if r is None:
                written["skipped"] += 1
                return
            fp, x = r
            db.add(TrainingExample(
                source_node_id=vod.id, platform="twitch",
                window_start=off, window_end=off + win, is_positive=is_pos,
                label=compute_relative_label(views or 0, baseline),
                clip_views=(views if is_pos else None), baseline_views=baseline,
                fingerprint=fp, model_input=x, model_input_dim=len(x)))
            written["pos" if is_pos else "neg"] += 1
        except Exception as e:
            print(f"   window {off}s failed: {type(e).__name__} {e}")
        finally:
            try:
                os.remove(f)
            except OSError:
                pass

    # positives
    for e in pos_edges:
        _store(int(e.offset_seconds), True, (e.detail or {}).get("views") or 0)

    # negatives: random offsets not within `win` of any clipped moment
    dur = vod.duration or 0
    tries = 0
    while written["neg"] < n_neg and tries < n_neg * 5 and dur > win * 2:
        tries += 1
        off = random.randint(0, dur - win)
        if any(abs(off - p) < win for p in pos_offsets):
            continue
        _store(off, False, None)

    db.commit()
    shutil.rmtree(tmp, ignore_errors=True)
    return {"vod": str(vod_external_id), "baseline_views": baseline, **written}
