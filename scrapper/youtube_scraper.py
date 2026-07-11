"""
YouTube scraper — collects a creator's channel videos + shorts (with view counts)
into the media graph as nodes. COLLECTION ONLY: it does not match/align (the
aligner does that) and does not train anything.

YouTube videos don't expire, so this is the durable historical anchor: shorts here
can be backtracked to their source (a YT video, or a Twitch VOD in the graph) by
the aligner later, with the YT view count as the destination-platform label.

Uses yt-dlp --flat-playlist (fast channel listing; includes view_count + duration
for YouTube). No new dependencies.
"""
# --- path bootstrap: find sibling scrapper modules + shared src/ modules ---
import os as _os, sys as _sys
_HERE=_os.path.dirname(_os.path.abspath(__file__))
for _p in (_HERE, _os.path.join(_HERE, _os.pardir, "src")):
    if _p not in _sys.path: _sys.path.insert(0, _p)
import json
import subprocess
import datetime as dt

from twitch_connector import _upsert_node   # shared get-or-create for MediaNode
from database_models import MediaNode


def _ytdlp_channel(url, max_items):
    """Flat (fast) listing of a channel tab → list of entry dicts."""
    import sys
    r = subprocess.run(
        [sys.executable, "-m", "yt_dlp", "-J", "--flat-playlist", "--playlist-end", str(max_items), url],
        capture_output=True, text=True, timeout=300,
    )
    if r.returncode != 0 or not r.stdout.strip():
        return []
    try:
        data = json.loads(r.stdout)
    except json.JSONDecodeError:
        return []
    return data.get("entries") or []


def fetch_youtube_metrics(url):
    """Per-item full metadata (accurate view/like/comment/duration). The flat
    channel listing often omits view_count; this single-video extract returns it —
    and views ARE the training label, so they must be real."""
    import sys
    r = subprocess.run([sys.executable, "-m", "yt_dlp", "-J", "--no-playlist", "--skip-download", url],
                       capture_output=True, text=True, timeout=90)
    if r.returncode != 0 or not r.stdout.strip():
        return None
    try:
        d = json.loads(r.stdout)
    except json.JSONDecodeError:
        return None
    return {"views": d.get("view_count"), "likes": d.get("like_count"),
            "comments": d.get("comment_count"), "duration": d.get("duration")}


def refresh_missing_views(db, platform="youtube", limit=200, only_missing=True):
    """Backfill accurate view counts (+ likes/comments/duration) for nodes that
    lack them, so labels are trustworthy before mining. YouTube here; Twitch/TikTok
    already carry accurate metrics from ingest. Returns a summary."""
    import datetime as dt
    q = db.query(MediaNode).filter(MediaNode.platform == platform)
    if only_missing:
        q = q.filter(MediaNode.views.is_(None))
    nodes = q.limit(limit).all()
    now, fixed = dt.datetime.now(dt.timezone.utc), 0
    for n in nodes:
        m = fetch_youtube_metrics(n.url)
        if m and m.get("views") is not None:
            n.views = m["views"]
            n.likes = m.get("likes")
            n.comments = m.get("comments")
            if m.get("duration") and not n.duration:
                n.duration = m["duration"]
            n.metrics_captured_at = now
            fixed += 1
    db.commit()
    return {"platform": platform, "checked": len(nodes), "fixed": fixed}


def scrape_youtube_url(url, db, media_type="video", creator_handle=None, max_items=80):
    """Scrape ANY playlist or channel-tab URL into MediaNodes of the given
    media_type. Use this to point straight at a specific playlist (e.g. a creator's
    'Mafiathon 2' full-stream playlist) rather than guessing the handle's tabs."""
    now = dt.datetime.now(dt.timezone.utc)
    n = 0
    for e in _ytdlp_channel(url, max_items):
        vid = e.get("id")
        if not vid:
            continue
        dur = e.get("duration")
        _upsert_node(
            db, "youtube", media_type, vid,
            url=e.get("url") or f"https://www.youtube.com/watch?v={vid}",
            title=(e.get("title") or "")[:500],
            duration=int(dur) if dur else None,
            creator_handle=(creator_handle or e.get("channel") or e.get("uploader")),
            views=e.get("view_count"), metrics_captured_at=now)
        n += 1
    db.commit()
    return {"url": url, "media_type": media_type, "nodes": n}


def scrape_youtube_channel(handle, db, max_items=60):
    """Scrape @handle's /videos and /shorts → upsert MediaNodes. Returns counts.
    `handle` is the channel handle without '@' (e.g. 'MrBeast')."""
    handle = handle.lstrip("@")
    now = dt.datetime.now(dt.timezone.utc)
    counts = {"videos": 0, "shorts": 0}
    for tab, media_type in (("videos", "video"), ("shorts", "short")):
        url = f"https://www.youtube.com/@{handle}/{tab}"
        for e in _ytdlp_channel(url, max_items):
            vid = e.get("id")
            if not vid:
                continue
            dur = e.get("duration")
            _upsert_node(
                db, "youtube", media_type, vid,
                url=e.get("url") or f"https://www.youtube.com/watch?v={vid}",
                title=(e.get("title") or "")[:500],
                duration=int(dur) if dur else None,
                creator_handle=handle,
                views=e.get("view_count"),
                metrics_captured_at=now,
            )
            counts[tab] += 1
        db.commit()
    return {"handle": handle, **counts}
